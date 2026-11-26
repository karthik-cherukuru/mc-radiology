# Results on VisA

Kaggle, one NVIDIA T4, fp16. Means over the 12 VisA categories, in %. I = image level, P = pixel level.

## Reproduction of RADIOlogy

| Metric | Paper | Ours (official main.py) |
|---|---|---|
| Image AUROC | 85.4 | 85.4 |
| Image max-F1 | 83.1 | 83.1 |
| Pixel AUROC | 93.7 | 93.7 |
| Pixel max-F1 | 20.4 | 20.5 |
| AUPRO | 83.1 | 83.1 |

Our scoring code matches the official run within 0.03 points per category (image and pixel AUROC). Official script: 135.8 ms per image on the T4.

## All variants

| Variant | I-AUROC | I-F1 | P-AUROC | P-F1 | AUPRO |
|---|---|---|---|---|---|
| RADIOlogy (base) | 85.43 | 83.14 | 93.71 | 20.46 | 83.06 |
| + C1 | 87.18 | 84.11 | 95.21 | 26.21 | 88.64 |
| + C1 + C2 | 86.25 | 83.69 | 93.73 | 22.99 | 82.64 |
| Strict (C1 + C2 + C4) | 86.83 | 83.85 | 93.73 | 22.99 | 82.64 |
| Full (C1 + C2 + C3 + C4) | 87.50 | 84.93 | 97.27 | 43.80 | 85.48 |
| Full without C1 | 86.48 | 84.13 | 96.46 | 42.71 | 81.22 |
| Full without C2 (post-hoc) | 88.39 | 84.92 | 97.99 | 44.86 | 89.18 |
| Full without C4 | 86.48 | 84.21 | 97.27 | 43.80 | 85.48 |
| Base + C2 | 84.75 | 82.79 | 91.73 | 17.55 | 75.29 |
| Base + C4 | 86.02 | 83.39 | 93.71 | 20.46 | 83.06 |
| Base + C3 | 86.11 | 83.92 | 97.41 | 43.63 | 85.36 |
| C1 + C4 (post-hoc) | 88.06 | 84.66 | 95.21 | 26.21 | 88.64 |
| Strict with max fusion | 85.97 | 83.48 | 93.65 | 21.44 | 82.33 |
| Full without foreground mask | 86.86 | 84.43 | 95.56 | 39.91 | 75.76 |

The HR-896 control (whole image at 896 px in one pass) was run on the candle category only and is not comparable with the rows above.

## Wilcoxon signed-rank test against the base (12 categories)

| Variant | Metric | Mean change | Improved | p |
|---|---|---|---|---|
| + C1 | Pixel max-F1 | +5.75 | 11/12 | 0.0024 |
| + C1 | AUPRO | +5.57 | 11/12 | 0.0010 |
| + C1 | Pixel AUROC | +1.50 | 11/12 | 0.0015 |
| + C1 | Image AUROC | +1.75 | 7/12 | 0.1763 |
| Full | Pixel max-F1 | +23.34 | 10/12 | 0.0068 |
| Full | Pixel AUROC | +3.56 | 11/12 | 0.0210 |
| Full | AUPRO | +2.41 | 9/12 | 0.0771 |
| Full | Image AUROC | +2.07 | 6/12 | 0.4697 |
| C1 + C4 (post-hoc) | Image AUROC | +2.62 | 8/12 | 0.0342 |
| C1 + C3 + C4 (post-hoc) | Pixel max-F1 | +24.40 | 10/12 | 0.0034 |
| C1 + C3 + C4 (post-hoc) | AUPRO | +6.11 | 10/12 | 0.0269 |

## By defect size (share of the image covered by the defect)

Pixel max-F1:

| Defect area | Defective images | Base | + C1 | Full | C1 + C3 + C4 |
|---|---|---|---|---|---|
| < 0.5% | 920 | 13.40 | 20.78 | 23.49 | 24.46 |
| 0.5–2% | 188 | 31.85 | 36.24 | 48.51 | 50.63 |
| > 2% | 92 | 32.51 | 35.02 | 66.73 | 67.87 |

AUPRO:

| Defect area | Base | + C1 | Full | C1 + C3 + C4 |
|---|---|---|---|---|
| < 0.5% | 82.86 | 88.59 | 85.69 | 89.56 |
| 0.5–2% | 84.93 | 89.18 | 93.46 | 94.05 |
| > 2% | 76.27 | 83.75 | 95.62 | 95.67 |

## Pixel max-F1 per category

| Category | Base | Full | C1 + C3 + C4 |
|---|---|---|---|
| candle | 22.1 | 40.0 | 39.6 |
| capsules | 28.7 | 36.1 | 46.8 |
| cashew | 16.7 | 70.2 | 69.4 |
| chewinggum | 42.0 | 69.7 | 68.2 |
| fryum | 29.4 | 60.9 | 60.4 |
| macaroni1 | 18.3 | 5.7 | 7.0 |
| macaroni2 | 5.2 | 0.4 | 1.3 |
| pcb1 | 5.1 | 80.0 | 80.5 |
| pcb2 | 11.4 | 24.6 | 25.5 |
| pcb3 | 5.9 | 28.5 | 28.8 |
| pcb4 | 37.1 | 41.2 | 44.4 |
| pipe_fryum | 23.7 | 68.3 | 66.4 |

## Time per image (T4)

| Component | ms |
|---|---|
| Base RADIOlogy pass | 121.9 |
| C1: four tile passes | 479.5 |
| C3: consensus | 22.3 |
| Strict (C1 + C4) | 601.4 |
| Full | 623.7 |
