# MC-RADIOlogy: training-free multi-cue zero-shot anomaly detection

UROP project, Department of Computer Science & Engineering, SRM University-AP (2026).

We reproduce **RADIOlogy** (Figueira, D'Amicantonio and Bondarau, arXiv:2610.40580, 2026), a training-free zero-shot anomaly detector built on the frozen C-RADIOv4-H vision foundation model, and extend it with four changes that need no training:

| Problem in the base method | Our change |
|---|---|
| P1: one 448 px view, so small defects are averaged away | **C1 Multi-scale tiles**: 2×2 tiles of an 896 px resize, each through the unchanged pipeline, stitched and averaged with the base map |
| P2: only four generic "defect" words in the prompts | **C2 Defect vocabulary**: 16 defect words taken from the MVTec AD defect-type names |
| P3: every image is judged alone, by text only | **C3 Cross-image consensus**: each patch is compared with the other unlabeled test images of the same product (idea from MuSc, ICLR 2024) |
| P4: the image score ignores the anomaly map | **C4 Evidence-coupled score**: global score averaged with the top 1% of the map |

All weights were fixed before any test result was seen. Nothing is trained.

**Kaggle notebook (with all outputs):** https://www.kaggle.com/code/karthikcherukuruprem/mr-radiology-reproduce-and-improve

## Results on VisA (12 categories, mean, %)

| Variant | Image AUROC | Image max-F1 | Pixel AUROC | Pixel max-F1 | AUPRO |
|---|---|---|---|---|---|
| RADIOlogy, paper | 85.4 | 83.1 | 93.7 | 20.4 | 83.1 |
| RADIOlogy, our reproduction | 85.4 | 83.1 | 93.7 | 20.5 | 83.1 |
| + C1 | 87.2 | 84.1 | 95.2 | 26.2 | 88.6 |
| Full (C1 + C2 + C3 + C4) | 87.5 | 84.9 | 97.3 | 43.8 | 85.5 |
| C1 + C4 (post-hoc, single image) | 88.1 | 84.7 | 95.2 | 26.2 | 88.6 |
| C1 + C3 + C4 (post-hoc) | 88.4 | 84.9 | 98.0 | 44.9 | 89.2 |

- Pixel max-F1 gain of the full method holds in 10 of 12 categories (Wilcoxon p = 0.007).
- C2 lowers accuracy; the two "post-hoc" rows were evaluated after seeing this and are reported separately.
- C3 fails on the two macaroni categories, where the pieces are not aligned between images.
- Time per image on one NVIDIA T4: 122 ms (base), 601 ms (C1 + C4), 624 ms (full).

Full tables (ablation, significance tests, defect-size breakdown, cost) are in [results/RESULTS.md](results/RESULTS.md).

## Repository contents

| File | What it is |
|---|---|
| `MC_RADIOlogy_reproduce_and_improve.ipynb` | The notebook we ran on Kaggle, in blocks: setup, data, official reproduction, encoding, scoring, statistics, figures, export |
| `mc_radiology.py` | Our module: two-scale loader, tiling and stitching, cross-image consensus, scoring of every variant from cached features |
| `results/RESULTS.md` | All numbers reported in the project report |
| `results/` (optional) | Figures and CSV files exported by the notebook |
| `requirements.txt` | Python packages |

## How to run

### Kaggle / Google Colab
1. Open the notebook on Kaggle (GPU T4, Internet on) or Google Colab (T4).
2. Run the blocks in order. Block 1 clones the official RADIOlogy code and writes `mc_radiology.py` into it; Block 2 downloads VisA from its official link.
3. Encoding all 2,162 VisA test images takes about 25 minutes on a T4 without the HR-896 control; scoring and statistics take about 15 minutes.

### Local setup
`mc_radiology.py` must sit in the root of a clone of https://github.com/jacomof/RADIOlogy, because it imports the authors' modules (`src.*` and `scripts/zs_combine.py`):

```bash
git clone https://github.com/jacomof/RADIOlogy.git
cd RADIOlogy
git checkout 7c36e32be4910f9b1bccf588ec14fb40f779f74e
pip install -r /path/to/mc-radiology/requirements.txt
cp /path/to/mc-radiology/mc_radiology.py .
```

## Key hyperparameters (`mc_radiology.py`)

| Constant | Value | Role |
|---|---|---|
| `W_MS` | `0.5` | C1 fusion weight between base (448 px) and tiled (896 px) maps |
| `W_XC` | `0.5` | C3 fusion weight between language map and visual consensus map |
| `XC_FRAC` | `0.3` | C3 fraction of closest other images averaged (MuSc default) |
| `XC_CTX` | `3` | C3 local neighborhood size (`3×3`) for trunk token aggregation |
| `TOP_FRAC` | `0.01` | C4 top pixel fraction (`1%`) averaged with global token margin |
| `TEXT_GATE` | `0.016` / `0.014` | Foreground gate threshold for `industrial` / `clinical` domains |

## Code versions

- RADIOlogy commit `7c36e32be4910f9b1bccf588ec14fb40f779f74e`
- NVlabs/RADIO commit `4ffaf15d0ff48197c194e306772bdb5fb92db230`
- Python 3.13, PyTorch 2.11.0 (CUDA 13.0), fp16 inference

## Data and model licences

- VisA: CC BY 4.0 (https://github.com/amazon-science/spot-diff)
- C-RADIOv4-H: NVIDIA Open Model License
- SigLIP2 (projection head weights): Apache-2.0
- RADIOlogy code: Apache-2.0

## References

1. J. Figueira, G. D'Amicantonio, E. Bondarau, "RADIOlogy: A single-pass approach to training-free zero-shot anomaly detection," arXiv:2610.40580, 2026.
2. X. Li, Z. Huang, F. Xue, Y. Zhou, "MuSc: Zero-shot industrial anomaly classification and segmentation with mutual scoring of the unlabeled images," ICLR, 2024.
3. Y. Zou, J. Jeong, L. Pemula, D. Zhang, O. Dabeer, "SPot-the-Difference self-supervised pre-training for anomaly detection and segmentation," ECCV, 2022.
4. P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD: A comprehensive real-world dataset for unsupervised anomaly detection," CVPR, 2019.
5. J. Jeong et al., "WinCLIP: Zero-/few-shot anomaly classification and segmentation," CVPR, 2023.
