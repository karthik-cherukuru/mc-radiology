"""MC-RADIOlogy: training-free, multi-cue improvements to RADIOlogy.

RADIOlogy (Figueira et al., arXiv 2610.40580) scores ONE 448 px forward pass of
a frozen C-RADIOv4-H against ONE generic prompt ensemble, judges EACH image on
its own, and takes the image score from the global token only. We address four
problems, each with a small training-free change whose settings are fixed
before any test result is seen:

  P1 low resolution      -> C1 multi-scale tiles (MS): 2x2 tiles of an 896 px
                            resize, each through the unchanged refinement,
                            stitched to 56x56 and averaged with the base map.
  P2 generic prompts     -> C2 defect vocabulary (DV): the anomaly state words
                            are extended with defect names taken from the
                            MVTec AD taxonomy (fixed before touching VisA).
  P3 isolated images     -> C3 cross-image consensus (XC): in an unlabeled
                            batch of the same product, normal patches recur and
                            defects do not; each patch is scored by its distance
                            to the closest patch of the other test images
                            (mean of the 30 % closest images, MuSc-style).
  P4 map ignored for the -> C4 evidence-coupled image score (EC): average the
     image decision         global-token margin with the mean of the top 1 %
                            of the pixel map (same cosine-margin units).

Settings
  strict zero-shot  : C1 + C2 + C4 (one image at a time)
  batch zero-shot   : + C3 (needs the unlabeled test set of the category; no labels)

Everything is cached per category in an .npz, so all variants and ablations
are scored offline without re-encoding.

Lives in the root of a clone of https://github.com/jacomof/RADIOlogy.
"""

import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm.auto import tqdm

REPO = os.path.dirname(os.path.abspath(__file__))
for p in (REPO, os.path.join(REPO, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.basis import BasisConfig, blur, deployed_basis           # noqa: E402
from src.data_mvtec import MVTecAD, collate_samples                # noqa: E402
from src.metrics import compute_image_metrics                      # noqa: E402
from src.pixel_metrics import PixelAccumulator                     # noqa: E402
from src.utils import neighborhood_aggregate                       # noqa: E402
from src.zeroshot import STATE_VOCABULARIES, fgbg_anchors, text_anchors  # noqa: E402
from zs_combine import _colour_fg                                   # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
TEXT_GATE = {"industrial": 0.016, "clinical": 0.014}     # values from the paper
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# C2: defect words from the MVTec AD defect-type names (broken_large, crack,
# scratch, bent_wire, cut_lead, contamination, color, oil/liquid, hole,
# missing_*, misplaced, faulty_imprint/print, glue, fold, rough, squeeze).
# Written down before any VisA run; nothing is chosen per VisA category.
DEFECT_STATES = [
    "broken {}", "cracked {}", "scratched {}", "bent {}", "cut {}",
    "contaminated {}", "discolored {}", "stained {}", "{} with a hole",
    "{} with a missing part", "{} with a misplaced part", "{} with a faulty print",
    "{} with glue residue", "{} with a fold", "{} with a rough patch", "squeezed {}",
]

W_MS = 0.5        # C1 fusion weight (fixed a priori)
W_XC = 0.5        # C3 fusion weight (fixed a priori)
XC_FRAC = 0.3     # C3: mean over the 30 % closest other images (MuSc default)
XC_CTX = 3        # C3: 3x3 local context on trunk tokens before matching
TOP_FRAC = 0.01   # C4: top 1 % of pixels


# --------------------------------------------------------------------------
# Data: the 448 px image exactly as the paper, plus an n*448 px copy
# --------------------------------------------------------------------------
class TwoScaleDataset(Dataset):
    """Dataset wrapper returning both the base (448 px) and high-res (hi px) views."""

    def __init__(self, root: str, category: str, base: int = 448, hi: int = 896,
                 limit: Optional[int] = None):
        self.ds = MVTecAD(root, category, train=False, img_size=base)
        n = len(self.ds)
        # Uniformly subsample indices when `limit` is set for quick smoke tests.
        self.idx = (np.arange(n) if not limit or limit >= n
                    else np.unique(np.linspace(0, n - 1, limit).round().astype(int)))
        self.hi = T.Compose([T.Resize((hi, hi), interpolation=T.InterpolationMode.BICUBIC,
                                      antialias=True), T.ToTensor()])

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, j: int) -> dict:
        i = int(self.idx[j])
        item = self.ds[i]
        with Image.open(item["path"]) as img:
            item["image_hi"] = self.hi(img.convert("RGB"))
        item["ds_index"] = i
        return item


def _collate(batch: List[dict]) -> dict:
    """Collate base samples alongside stacked high-resolution tensors and indices."""
    out = collate_samples(batch)
    out["image_hi"] = torch.stack([b["image_hi"] for b in batch])
    out["ds_index"] = [b["ds_index"] for b in batch]
    return out


def tiles_from(images_hi: torch.Tensor, n: int = 2) -> torch.Tensor:
    """(B, C, n*h, n*w) -> (B*n*n, C, h, w), tile order (row, col) per image."""
    b, c, H, W = images_hi.shape
    h, w = H // n, W // n
    t = images_hi.reshape(b, c, n, h, n, w).permute(0, 2, 4, 1, 3, 5)
    return t.reshape(b * n * n, c, h, w)


def stitch(field: torch.Tensor, b: int, n: int, gh: int, gw: int) -> torch.Tensor:
    """(B*n*n, gh*gw, ...) per-tile fields -> (B, (n*gh)*(n*gw), ...)."""
    rest = field.shape[2:]
    f = field.reshape(b, n, n, gh, gw, *rest).permute(0, 1, 3, 2, 4, *range(5, 5 + len(rest)))
    return f.reshape(b, n * gh * n * gw, *rest)


# --------------------------------------------------------------------------
# One RADIOlogy pass, scored against K text directions at once
# --------------------------------------------------------------------------
@torch.inference_mode()
def radiology_pass(backbone, images, t_dirs, t_gate, cfg: BasisConfig,
                   dtype: torch.dtype, device: str, want_tokens: bool = False):
    """t_dirs: (K, D) text directions t_a - t_n.  Returns
    margin (B, N, K), global margin (B, K), gate (B,), grid, trunk tokens or None."""
    images = images.to(device, non_blocking=True)
    use_amp = device.startswith("cuda") and dtype != torch.float32
    with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                        dtype=dtype, enabled=use_amp):
        feats = backbone.encode(images)
        basis = deployed_basis(feats, cfg)                       # (B, N, D)
    T_ = t_dirs.float()
    margin = basis.float() @ T_.t()
    g = F.normalize(feats.clip_summary.float(), dim=-1)
    tok = None
    if want_tokens:
        # Aggregate 3x3 local patch context and store in fp16 to save memory.
        tok = neighborhood_aggregate(feats.patch_tokens.float(), feats.grid, XC_CTX)
        tok = F.normalize(tok, dim=-1).half()
    return margin, g @ T_.t(), g @ t_gate.float(), tuple(feats.grid), tok


@torch.inference_mode()
def cross_image_consensus(tokens: torch.Tensor, frac: float = XC_FRAC) -> torch.Tensor:
    """C3. tokens (N, P, D) L2-normalised on GPU -> (N, P) patch anomaly score.

    For patch p of image i and every other image j: d_ij(p) = 1 - max_q <x_ip, x_jq>.
    Score = mean of the smallest ceil(frac * (N-1)) values over j (robust to the
    other images being defective elsewhere). No labels are used.
    """
    N, P, D = tokens.shape
    flat = tokens.reshape(N * P, D)
    k = max(1, int(np.ceil(frac * (N - 1))))
    out = torch.empty(N, P, device=tokens.device)
    for i in range(N):
        best = (tokens[i] @ flat.t()).view(P, N, P).amax(-1).float()   # (P, N)
        # Mask self-similarity below [-1, 1] so image i is excluded from its own consensus.
        best[:, i] = -2.0
        out[i] = (1.0 - best).topk(k, dim=1, largest=False).values.mean(1)
    return out


def _sync(device: str) -> float:
    """Synchronize CUDA before reading wall-clock time for accurate pass latencies."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


def encode_category(backbone, root: str, category: str, out_dir: str, *,
                    base: int = 448, n_tiles: int = 2, do_hr: bool = False,
                    batch_size: int = 4, num_workers: int = 2, dtype: str = "fp16",
                    states: str = "industrial", gate_vocab: str = "objsurf",
                    limit: Optional[int] = None, overwrite: bool = False) -> str:
    """Encode one category's test split and cache every field / score."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{category}.npz")
    if os.path.exists(path) and not overwrite:
        print(f"[cache] {category}: {path}")
        return path
    device = DEV
    dt, cfg = DTYPES[dtype], BasisConfig()
    vn, va = STATE_VOCABULARIES[states]
    t_n, t_a = text_anchors(backbone, category, normal_states=vn, anomaly_states=va)
    _, t_a_dv = text_anchors(backbone, category, normal_states=vn,
                             anomaly_states=list(va) + DEFECT_STATES)
    t_dirs = torch.stack([t_a - t_n, t_a_dv - t_n])       # k=0 paper, k=1 C2
    t_fg, t_bg = fgbg_anchors(backbone, category, vocab=gate_vocab)
    t_gate = t_fg - t_bg

    ds = TwoScaleDataset(root, category, base=base, hi=base * n_tiles, limit=limit)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=_collate, pin_memory=device.startswith("cuda"))
    rec: Dict[str, list] = {k: [] for k in
                            ("m_base", "im_base", "gate", "m_tile", "im_tile", "m_hr", "im_hr")}
    toks = []
    timing = {"base": 0.0, "tile": 0.0, "hr": 0.0, "xc": 0.0, "n_timed": 0}
    labels, defect_types, paths, idx = [], [], [], []
    grid_b = grid_t = None
    for k, batch in enumerate(tqdm(loader, desc=category, leave=False)):
        b = batch["image"].shape[0]
        t0 = _sync(device)
        m, s, gt, grid_b, tok = radiology_pass(backbone, batch["image"], t_dirs, t_gate,
                                               cfg, dt, device, want_tokens=True)
        t1 = _sync(device)
        mt, st, _, grid_t, _ = radiology_pass(backbone, tiles_from(batch["image_hi"], n_tiles),
                                              t_dirs, t_gate, cfg, dt, device)
        t2 = _sync(device)
        toks.append(tok)
        rec["m_base"].append(m.cpu().numpy())
        rec["im_base"].append(s.cpu().numpy())
        rec["gate"].append(gt.cpu().numpy())
        rec["m_tile"].append(stitch(mt, b, n_tiles, *grid_t).cpu().numpy())
        rec["im_tile"].append(st.reshape(b, n_tiles * n_tiles, -1).cpu().numpy())
        t3 = t2
        if do_hr:
            mh, sh, _, _, _ = radiology_pass(backbone, batch["image_hi"], t_dirs, t_gate,
                                             cfg, dt, device)
            t3 = _sync(device)
            rec["m_hr"].append(mh.cpu().numpy())
            rec["im_hr"].append(sh.cpu().numpy())
        if k > 0:                                    # skip first batch (CUDA warm-up)
            timing["base"] += t1 - t0
            timing["tile"] += t2 - t1
            timing["hr"] += t3 - t2
            timing["n_timed"] += b
        labels += [int(x) for x in batch["label"]]
        defect_types += list(batch["defect_type"])
        paths += list(batch["path"])
        idx += list(batch["ds_index"])

    t0 = _sync(device)
    cons = cross_image_consensus(torch.cat(toks, 0)).cpu().numpy()
    timing["xc"] = _sync(device) - t0
    timing["n_all"] = len(labels)
    del toks
    torch.cuda.empty_cache()

    grid_h = (grid_t[0] * n_tiles, grid_t[1] * n_tiles)
    fg_base = np.stack([_colour_fg(p, grid_b)[0] for p in paths])
    fg_hi = np.stack([_colour_fg(p, grid_h)[0] for p in paths])
    arrays = {k: np.concatenate(v, 0).astype(np.float32) for k, v in rec.items() if v}
    np.savez(path, labels=np.asarray(labels), defect_types=np.asarray(defect_types),
             paths=np.asarray(paths), idx=np.asarray(idx), grid_base=np.asarray(grid_b),
             grid_hi=np.asarray(grid_h), fg_base=fg_base, fg_hi=fg_hi, cons=cons.astype(np.float32),
             timing=np.asarray(json.dumps(timing)), states=np.asarray(states), **arrays)
    n = max(timing["n_timed"], 1)
    print(f"[{category}] {len(labels)} imgs | ms/img base {1e3 * timing['base'] / n:.0f}"
          f" tile {1e3 * timing['tile'] / n:.0f}"
          + (f" hr {1e3 * timing['hr'] / n:.0f}" if do_hr else "")
          + f" xc {1e3 * timing['xc'] / len(labels):.0f}")
    return path


# --------------------------------------------------------------------------
# Offline scoring of any configuration, from the cache only (GPU, batched)
# --------------------------------------------------------------------------
def _fill(m: np.ndarray, fg: np.ndarray, exempt: np.ndarray) -> np.ndarray:
    """Paper rule: background patches take the image's own minimum value."""
    keep = fg.astype(bool) | exempt[:, None]
    return np.where(keep, m, m.min(1, keepdims=True))


def _up(fields: np.ndarray, grid: Tuple[int, int], size: int) -> torch.Tensor:
    """Reshape patch fields (N, H*W) and bilinearly upsample to (N, size, size) on DEV."""
    x = torch.from_numpy(np.ascontiguousarray(fields, dtype=np.float32)).to(DEV)
    x = x.reshape(-1, 1, int(grid[0]), int(grid[1]))
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)[:, 0]


def _z(x: torch.Tensor) -> torch.Tensor:
    """Z-score normalize a tensor across all elements (for cue fusion)."""
    return (x - x.mean()) / x.std().clamp_min(1e-8)


def _zi(x: np.ndarray) -> np.ndarray:
    """Z-score normalize a 1D numpy score array across the category."""
    return (x - x.mean()) / max(x.std(), 1e-8)


def _top(maps: torch.Tensor, frac: float = TOP_FRAC) -> np.ndarray:
    """Mean of the top `frac` pixels per map as a numpy array of shape (N,)."""
    k = max(1, int(frac * maps[0].numel()))
    return maps.flatten(1).topk(k, dim=1).values.mean(1).cpu().numpy()


def category_maps(d: dict, cfg: dict, size: int = 518, sigma: float = 4.0,
                  gate_thr: float = 0.016) -> Tuple[torch.Tensor, np.ndarray]:
    """Return (maps (N,size,size) torch on DEV, image scores (N,) numpy) for one config.

    cfg keys: ms (C1), dv (C2), xc (C3), ec (C4), hi ('tile'|'hr'), fuse ('mean'|'max'),
              w (C1 weight), fg (use foreground prior, default True).
    """
    v = 1 if cfg.get("dv") else 0
    use_fg = cfg.get("fg", True)
    exempt = d["gate"] < gate_thr
    fill = (lambda m, fg: _fill(m, fg, exempt)) if use_fg else (lambda m, fg: m)
    gb, gh = tuple(d["grid_base"]), tuple(d["grid_hi"])

    L = _up(fill(d["m_base"][..., v], d["fg_base"]), gb, size)
    s_glob = d["im_base"][:, v].copy()
    if cfg.get("ms"):
        hi, w = cfg.get("hi", "tile"), cfg.get("w", W_MS)
        H = _up(fill(d[f"m_{hi}"][..., v], d["fg_hi"]), gh, size)
        L = torch.maximum(L, H) if cfg.get("fuse") == "max" else (1 - w) * L + w * H
        del H
        s_hi = d["im_tile"][:, :, v].max(1) if hi == "tile" else d["im_hr"][:, v]
        s_glob = 0.5 * (s_glob + s_hi)
    L = blur(L, sigma)
    s_lang = 0.5 * (s_glob + _top(L)) if cfg.get("ec") else s_glob

    if not cfg.get("xc"):
        return L, s_lang
    C = blur(_up(fill(d["cons"], d["fg_base"]), gb, size), sigma)
    s_vis = _top(C) if cfg.get("ec") else d["cons"].max(1)
    # Z-score language and visual cues before combining because their scales differ.
    A = (1 - W_XC) * _z(L) + W_XC * _z(C)
    del L, C
    return A, (1 - W_XC) * _zi(s_lang) + W_XC * _zi(s_vis)


def load_masks(root: str, category: str, idx: Sequence[int], size: int = 518) -> list:
    """Load ground-truth binary masks resized to `size` for cached sample indices."""
    ds = MVTecAD(root, category, train=False)
    return [ds.load_mask(int(i), size=size) for i in idx]


def _pixel_metrics(maps: torch.Tensor, masks, sel=None) -> dict:
    """Compute pixel-level metrics (AUROC, F1, AUPRO) over `sel` or all images."""
    acc = PixelAccumulator()
    for i in (range(len(masks)) if sel is None else sel):
        acc.add(maps[i].cpu().numpy(), masks[i])
    return acc.compute()


def evaluate(npz_path: str, root: str, category: str, configs: Dict[str, dict],
             size: int = 518, masks=None) -> Dict[str, dict]:
    """Evaluate all requested variant configs on a cached category .npz file."""
    d = dict(np.load(npz_path, allow_pickle=True))
    gate_thr = TEXT_GATE.get(str(d.get("states", "industrial")), 0.016)
    masks = masks if masks is not None else load_masks(root, category, d["idx"], size)
    out = {}
    for name, c in configs.items():
        if c.get("hi") == "hr" and "m_hr" not in d:
            continue
        maps, scores = category_maps(d, c, size=size, gate_thr=gate_thr)
        im = compute_image_metrics(scores, d["labels"], list(d["defect_types"]))["overall"]
        out[name] = {**_pixel_metrics(maps, masks), "image_auroc": im["auroc"],
                     "image_f1": im["f1"], "image_ap": im["ap"]}
        del maps
    torch.cuda.empty_cache()
    return out


def evaluate_by_size(npz_path: str, root: str, category: str, configs: Dict[str, dict],
                     bins=(0.0, 0.005, 0.02, 1.01), size: int = 518) -> Dict[str, dict]:
    """Pixel metrics on all normal images + defective images with mask area in [lo, hi)."""
    d = dict(np.load(npz_path, allow_pickle=True))
    gate_thr = TEXT_GATE.get(str(d.get("states", "industrial")), 0.016)
    masks = load_masks(root, category, d["idx"], size)
    area = np.array([m.mean() for m in masks])
    lab = d["labels"]
    maps = {n: category_maps(d, c, size=size, gate_thr=gate_thr)[0] for n, c in configs.items()}
    res = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = np.nonzero((lab == 0) | ((area >= lo) & (area < hi) & (lab == 1)))[0]
        n_def = int(((lab == 1) & (area >= lo) & (area < hi)).sum())
        if n_def == 0:
            continue
        key = f"{100 * lo:.1f}-{100 * min(hi, 1):.0f}%"
        res[key] = {"n_defective": n_def}
        for n in configs:
            res[key][n] = _pixel_metrics(maps[n], masks, sel)
    del maps
    torch.cuda.empty_cache()
    return res


def latency(npz_paths: Sequence[str]) -> Dict[str, float]:
    """Aggregate per-image latency (ms) across multiple cached category .npz files."""
    tot = {"base": 0.0, "tile": 0.0, "hr": 0.0, "xc": 0.0, "n_timed": 0, "n_all": 0}
    for p in npz_paths:
        t = json.loads(str(np.load(p, allow_pickle=True)["timing"]))
        for k in tot:
            tot[k] += t.get(k, 0)
    n, na = max(tot["n_timed"], 1), max(tot["n_all"], 1)
    return {"ms_base": 1e3 * tot["base"] / n, "ms_tile": 1e3 * tot["tile"] / n,
            "ms_hr": 1e3 * tot["hr"] / n, "ms_xc": 1e3 * tot["xc"] / na, "n": n}
