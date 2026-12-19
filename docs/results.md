# PACE-GS benchmark

[Table 1](../README.md#complete-systems-table-1) · [Table A.1](#quality-by-dataset-table-a1) · [Scene tables](#per-scene-results) · [CSV](per-scene.csv) · [Protocol](#evaluation-protocol) · [Encoder ablation](#encoder-only-comparison)

The [CSV](per-scene.csv) contains one row per system and scene: **9 systems × 15 scenes = 135 measurements**. To recompute the summaries and check all displayed values from the repository root, run `python docs/check_results.py` (standard library only). No training or GPU is required.

## Quality by dataset (Table A.1)

Each table averages the same seed-0 scene results as Table 1 within one dataset. Select a scene name to see its quality, storage and timing. Bold numbers mark the best reported mean in each column.

### ETH3D (2 scenes)

[office](#office) · [courtyard](#courtyard)

| System | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|
| SAD-GS | 20.37 | 0.7996 | 0.2368 |
| 3DGS | 19.42 | 0.7842 | 0.2502 |
| AmbiSuR | 19.05 | 0.7505 | 0.2823 |
| LiteGS | 20.46 | 0.8009 | 0.2344 |
| PPISP | **25.75** | **0.8985** | **0.0958** |
| 3DGS-MCMC | 21.74 | 0.8611 | 0.1503 |
| GS-W | 19.62 | 0.7717 | 0.2667 |
| FastGS | 20.90 | 0.8389 | 0.2045 |
| **PACE-GS** | 25.28 | 0.8880 | 0.1159 |

### PPISP-auto (4 scenes)

[Huerstholz](#huerstholz) · [Struktur28](#struktur28) · [Toro](#toro) · [Valiant](#valiant)

| System | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|
| SAD-GS | 22.98 | 0.7374 | 0.1520 |
| 3DGS | 22.97 | 0.7574 | 0.2024 |
| AmbiSuR | 21.87 | 0.7303 | 0.2117 |
| LiteGS | 24.19 | **0.7940** | **0.1308** |
| PPISP | **24.23** | 0.7870 | 0.1616 |
| 3DGS-MCMC | 23.77 | 0.7788 | 0.1669 |
| GS-W | 21.91 | 0.6854 | 0.3408 |
| FastGS | 23.40 | 0.7652 | 0.2285 |
| **PACE-GS** | 24.13 | 0.7723 | 0.2204 |

### Mip-NeRF 360 (9 scenes)

[bicycle](#bicycle) · [bonsai](#bonsai) · [counter](#counter) · [flowers](#flowers) · [garden](#garden) · [kitchen](#kitchen) · [room](#room) · [stump](#stump) · [treehill](#treehill)

| System | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|
| SAD-GS | 28.81 | 0.8569 | **0.0710** |
| 3DGS | 28.46 | 0.8563 | 0.1097 |
| AmbiSuR | 26.64 | 0.8366 | 0.1150 |
| LiteGS | **29.37** | **0.8709** | 0.0932 |
| PPISP | 28.73 | 0.8597 | 0.1159 |
| 3DGS-MCMC | 28.59 | 0.8614 | 0.1110 |
| GS-W | 26.20 | 0.7402 | 0.2572 |
| FastGS | 27.99 | 0.8300 | 0.1578 |
| **PACE-GS** | 27.83 | 0.8278 | 0.1548 |

## Evaluation protocol

- **Inputs.** One RTX 4090, 640-pixel long edge, 15,000 updates, seed 0. We use the supplied camera poses and sparse geometry. Initial colors come from training images. In natural image order, test indices are 0, 8, … and validation indices are 4, 12, … (zero-based); the remaining images are for training. Split each PPISP-auto sensor separately, and split ETH3D and Mip-NeRF 360 by scene. See [data preparation](setup.md#data-and-protocol).
- **Outputs.** The eight baselines retain their native formats. PACE-GS uses the released two-layout search (`shortlist2`). For each scene we select the median encoding time of three exports and use **that same artifact** for size and decoded image quality. We include the frozen camera model in storage. Test RGB is used for scoring only, not for fitting appearance, choosing codes or adjusting exposure.
- **Quality.** Average full-frame sRGB metrics over held-out views before rounding to PNG. PSNR uses a unit signal range, SSIM an 11 × 11 Gaussian window, and LPIPS AlexNet features. Table 1 weights all 15 scene means equally, not the three datasets equally. Table A.1 uses the 2, 4 and 9 scene means within their respective datasets.
- **Training.** Method-specific schedules use the common update budget. FastGS uses its Base preset. SAD-GS extends its original 3,000-step schedule to 15,000. PPISP uses MCMC with a one-million-primitive cap. PPISP and PACE-GS both use 12,857 joint updates and 2,143 controller updates. PACE-GS retains FastGS density control.
- **Time.** `fit_s` includes controller training where applicable and training-view depth priors for AmbiSuR. `encode_s` covers conversion, candidate generation, reference decodes, visibility estimation and writing the chosen file. It excludes environment loading, copying the frozen camera model, final decoding and evaluation. A blank CSV cell (— below) means no separate encoding stage. `total_s` adds the applicable stages before rounding. Training timers vary by implementation; some omit explicit GPU synchronization at stage boundaries. Original 3DGS on ETH3D uses synchronized repeats with the same configuration.
- **Storage.** `size_mb` is decimal MB (1 MB = 1,000,000 bytes), recorded to the byte. GS-W uses the nearest training view for appearance. Its size includes the Gaussians and learned appearance files but excludes the reference photos, so `size_lower_bound=true`. We round displayed lower bounds **down** to two decimals. Table 1 divides the unrounded mean size of each system by the unrounded PACE-GS mean. Use the CSV, not rounded table cells, to reproduce the means.

## Encoder-only comparison

**Released encoder (two layouts).** On the 15 frozen seed-0 PACE-GS reconstructions in [Table 1](../README.md#complete-systems-table-1), replacing official SPZ with `shortlist2` improved PSNR on every scene. Mean PSNR rose from 26.20 to 26.51 dB and mean storage fell from 5.08 to 5.01 MB, including the camera model.

**Wider search (14 layouts).** The separate three-seed study pairs the encoders on 45 frozen PACE-GS reconstructions (15 scenes × 3 seeds). The seed-0 office fit here comes from a separate run. Each comparison fixes the Gaussians, camera model and poses. The table shows the 1% byte allowance variant of `full14`; times are for encoding alone.

| Dataset | Models | Float PSNR | Official SPZ PSNR | PACE PSNR | SPZ → PACE (MB) | SPZ → PACE (s) |
|:--|--:|--:|--:|--:|--:|--:|
| ETH3D | 6 | 25.644 | 25.396 | 25.567 | 4.889 → 4.871 | 0.26 → 5.87 |
| PPISP-auto | 12 | 24.279 | 24.007 | 24.176 | 4.744 → 4.697 | 0.32 → 7.01 |
| Mip-NeRF 360 | 27 | 28.350 | 27.493 | 27.829 | 5.279 → 5.188 | 0.46 → 10.13 |

Across the 45 models, the wider search recovered **0.270 dB of the 0.620 dB** lost to official SPZ quantization (43.5%). Mean storage fell from 5.085 to 5.015 MB, while mean encoding time rose from 0.40 to 8.73 s. The [system CSV](per-scene.csv) covers the 135 seed-0 measurements in the system comparison.

**What the color corrections recover.** With the reordered model as the reference, correcting DC alone raised mean PSNR from 26.284 to 26.464 dB, accounting for **66.9%** of the gain from joint correction (26.553 dB). With the same visibility weights and file sizes matched within 0.1%, joint correction outperformed independent coefficient refinement by 0.129 dB on average.

## Per-scene results

[ETH3D](#office) · [PPISP-auto](#huerstholz) · [Mip-NeRF 360](#bicycle) · [Full-precision data](per-scene.csv)

### office

[ETH3D](#eth3d-2-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 99.09 | 132.58 | — | 132.58 | 18.60 | 0.8039 | 0.3329 |
| 3DGS | 94.12 | 171.50 | — | 171.50 | 17.23 | 0.7568 | 0.3504 |
| AmbiSuR | 96.09 | 978.29 | — | 978.29 | 18.24 | 0.7619 | 0.3628 |
| LiteGS | 247.60 | 86.24 | — | 86.24 | 17.21 | 0.7413 | 0.3641 |
| PPISP | 236.98 | 322.31 | — | 322.31 | 26.04 | 0.9328 | 0.0792 |
| 3DGS-MCMC | 236.00 | 289.05 | — | 289.05 | 20.34 | 0.8755 | 0.1748 |
| GS-W | ≥132.54 | 1245.85 | — | 1245.85 | 17.98 | 0.7783 | 0.3258 |
| FastGS | 12.01 | 52.35 | — | 52.35 | 19.20 | 0.8521 | 0.2430 |
| **PACE-GS** | 2.00 | 54.02 | 1.34 | 55.36 | 24.81 | 0.9237 | 0.0944 |

### courtyard

[ETH3D](#eth3d-2-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 624.00 | 154.23 | — | 154.23 | 22.15 | 0.7954 | 0.1406 |
| 3DGS | 391.60 | 298.08 | — | 298.08 | 21.62 | 0.8116 | 0.1501 |
| AmbiSuR | 261.12 | 1041.54 | — | 1041.54 | 19.87 | 0.7391 | 0.2018 |
| LiteGS | 246.27 | 63.10 | — | 63.10 | 23.71 | 0.8604 | 0.1047 |
| PPISP | 239.90 | 331.66 | — | 331.66 | 25.47 | 0.8643 | 0.1125 |
| 3DGS-MCMC | 236.00 | 292.89 | — | 292.89 | 23.14 | 0.8467 | 0.1257 |
| GS-W | ≥189.35 | 1413.48 | — | 1413.48 | 21.27 | 0.7651 | 0.2075 |
| FastGS | 32.68 | 56.82 | — | 56.82 | 22.60 | 0.8257 | 0.1659 |
| **PACE-GS** | 7.73 | 55.12 | 3.60 | 58.72 | 25.75 | 0.8523 | 0.1373 |

### Huerstholz

[PPISP-auto](#ppisp-auto-4-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 740.46 | 209.58 | — | 209.58 | 20.98 | 0.6605 | 0.1721 |
| 3DGS | 393.34 | 330.70 | — | 330.70 | 21.19 | 0.6675 | 0.2104 |
| AmbiSuR | 565.00 | 1651.43 | — | 1651.43 | 19.34 | 0.5985 | 0.2395 |
| LiteGS | 244.24 | 82.72 | — | 82.72 | 22.00 | 0.7135 | 0.1773 |
| PPISP | 237.95 | 491.47 | — | 491.47 | 21.62 | 0.6670 | 0.2529 |
| 3DGS-MCMC | 236.00 | 333.69 | — | 333.69 | 21.14 | 0.6587 | 0.2545 |
| GS-W | ≥103.78 | 1192.55 | — | 1192.55 | 19.59 | 0.5156 | 0.4701 |
| FastGS | 48.56 | 46.35 | — | 46.35 | 21.55 | 0.6716 | 0.2382 |
| **PACE-GS** | 6.39 | 54.67 | 4.49 | 59.16 | 21.97 | 0.6777 | 0.2338 |

### Struktur28

[PPISP-auto](#ppisp-auto-4-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 418.99 | 151.04 | — | 151.04 | 23.71 | 0.7079 | 0.1672 |
| 3DGS | 141.60 | 197.91 | — | 197.91 | 23.13 | 0.7542 | 0.2172 |
| AmbiSuR | 89.50 | 694.08 | — | 694.08 | 22.18 | 0.7373 | 0.2550 |
| LiteGS | 245.32 | 88.95 | — | 88.95 | 25.11 | 0.7684 | 0.1377 |
| PPISP | 237.95 | 441.17 | — | 441.17 | 25.21 | 0.7920 | 0.1564 |
| 3DGS-MCMC | 236.00 | 317.22 | — | 317.22 | 25.23 | 0.7849 | 0.1582 |
| GS-W | ≥122.20 | 1223.21 | — | 1223.21 | 22.87 | 0.7376 | 0.3271 |
| FastGS | 16.20 | 39.57 | — | 39.57 | 23.77 | 0.7743 | 0.2415 |
| **PACE-GS** | 3.54 | 51.44 | 1.56 | 53.00 | 24.79 | 0.7834 | 0.2270 |

### Toro

[PPISP-auto](#ppisp-auto-4-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 533.21 | 181.09 | — | 181.09 | 22.68 | 0.7804 | 0.1429 |
| 3DGS | 256.26 | 237.57 | — | 237.57 | 22.76 | 0.7926 | 0.1965 |
| AmbiSuR | 165.36 | 912.13 | — | 912.13 | 22.27 | 0.7835 | 0.1899 |
| LiteGS | 246.65 | 91.19 | — | 91.19 | 23.92 | 0.8409 | 0.1134 |
| PPISP | 237.95 | 346.61 | — | 346.61 | 23.95 | 0.8391 | 0.1301 |
| 3DGS-MCMC | 236.00 | 302.09 | — | 302.09 | 23.40 | 0.8290 | 0.1408 |
| GS-W | ≥161.86 | 1426.63 | — | 1426.63 | 21.93 | 0.7503 | 0.2581 |
| FastGS | 25.14 | 44.51 | — | 44.51 | 23.13 | 0.8050 | 0.2153 |
| **PACE-GS** | 4.17 | 40.48 | 2.35 | 42.84 | 24.13 | 0.8140 | 0.2062 |

### Valiant

[PPISP-auto](#ppisp-auto-4-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 523.69 | 188.66 | — | 188.66 | 24.55 | 0.8006 | 0.1258 |
| 3DGS | 216.08 | 224.11 | — | 224.11 | 24.81 | 0.8152 | 0.1857 |
| AmbiSuR | 184.34 | 927.37 | — | 927.37 | 23.69 | 0.8020 | 0.1623 |
| LiteGS | 244.40 | 99.89 | — | 99.89 | 25.73 | 0.8534 | 0.0947 |
| PPISP | 237.95 | 330.05 | — | 330.05 | 26.14 | 0.8500 | 0.1069 |
| 3DGS-MCMC | 236.00 | 290.94 | — | 290.94 | 25.30 | 0.8426 | 0.1141 |
| GS-W | ≥139.09 | 1374.43 | — | 1374.43 | 23.25 | 0.7380 | 0.3080 |
| FastGS | 29.46 | 42.95 | — | 42.95 | 25.15 | 0.8100 | 0.2188 |
| **PACE-GS** | 4.66 | 54.69 | 2.79 | 57.49 | 25.63 | 0.8139 | 0.2147 |

### bicycle

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 1073.62 | 233.56 | — | 233.56 | 26.53 | 0.8151 | 0.0811 |
| 3DGS | 862.83 | 468.51 | — | 468.51 | 26.67 | 0.8175 | 0.1198 |
| AmbiSuR | 1003.49 | 2695.40 | — | 2695.40 | 25.82 | 0.8027 | 0.1036 |
| LiteGS | 239.00 | 56.92 | — | 56.92 | 27.07 | 0.8271 | 0.1190 |
| PPISP | 236.98 | 401.20 | — | 401.20 | 26.83 | 0.8148 | 0.1388 |
| 3DGS-MCMC | 236.00 | 285.03 | — | 285.03 | 26.70 | 0.8216 | 0.1260 |
| GS-W | ≥181.04 | 1367.45 | — | 1367.45 | 23.32 | 0.5870 | 0.4216 |
| FastGS | 64.10 | 44.70 | — | 44.70 | 26.07 | 0.7665 | 0.2158 |
| **PACE-GS** | 6.72 | 54.84 | 4.86 | 59.70 | 26.30 | 0.7752 | 0.1925 |

### bonsai

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 439.05 | 137.19 | — | 137.19 | 33.40 | 0.9682 | 0.0264 |
| 3DGS | 303.95 | 280.13 | — | 280.13 | 32.78 | 0.9612 | 0.0406 |
| AmbiSuR | 253.79 | 992.50 | — | 992.50 | 29.89 | 0.9435 | 0.0582 |
| LiteGS | 240.65 | 77.56 | — | 77.56 | 33.48 | 0.9670 | 0.0295 |
| PPISP | 236.98 | 405.20 | — | 405.20 | 32.76 | 0.9624 | 0.0406 |
| 3DGS-MCMC | 236.00 | 296.55 | — | 296.55 | 32.85 | 0.9642 | 0.0391 |
| GS-W | ≥220.41 | 1494.49 | — | 1494.49 | 30.96 | 0.9394 | 0.0678 |
| FastGS | 39.25 | 54.06 | — | 54.06 | 31.43 | 0.9477 | 0.0659 |
| **PACE-GS** | 4.21 | 43.76 | 2.81 | 46.57 | 31.06 | 0.9403 | 0.0691 |

### counter

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 400.57 | 152.26 | — | 152.26 | 30.13 | 0.9358 | 0.0522 |
| 3DGS | 217.33 | 280.54 | — | 280.54 | 29.26 | 0.9259 | 0.0749 |
| AmbiSuR | 154.82 | 812.38 | — | 812.38 | 27.86 | 0.9035 | 0.0930 |
| LiteGS | 238.08 | 84.32 | — | 84.32 | 30.53 | 0.9385 | 0.0585 |
| PPISP | 236.98 | 406.16 | — | 406.16 | 29.58 | 0.9312 | 0.0740 |
| 3DGS-MCMC | 236.00 | 297.95 | — | 297.95 | 29.68 | 0.9332 | 0.0698 |
| GS-W | ≥152.39 | 1284.00 | — | 1284.00 | 27.68 | 0.8827 | 0.1194 |
| FastGS | 33.11 | 49.69 | — | 49.69 | 28.75 | 0.9106 | 0.0976 |
| **PACE-GS** | 3.63 | 54.40 | 2.34 | 56.75 | 28.20 | 0.8974 | 0.1080 |

### flowers

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 938.55 | 231.94 | — | 231.94 | 22.94 | 0.6950 | 0.1176 |
| 3DGS | 529.20 | 335.35 | — | 335.35 | 23.03 | 0.6856 | 0.2515 |
| AmbiSuR | 583.98 | 1647.10 | — | 1647.10 | 21.98 | 0.6544 | 0.2460 |
| LiteGS | 245.29 | 71.30 | — | 71.30 | 23.60 | 0.7144 | 0.1915 |
| PPISP | 236.98 | 397.31 | — | 397.31 | 23.27 | 0.6976 | 0.2430 |
| 3DGS-MCMC | 236.00 | 287.26 | — | 287.26 | 23.20 | 0.6986 | 0.2342 |
| GS-W | ≥148.56 | 1248.14 | — | 1248.14 | 20.11 | 0.4454 | 0.5276 |
| FastGS | 52.00 | 43.79 | — | 43.79 | 22.44 | 0.6368 | 0.3195 |
| **PACE-GS** | 6.29 | 54.54 | 4.68 | 59.22 | 22.45 | 0.6358 | 0.3139 |

### garden

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 622.72 | 167.40 | — | 167.40 | 29.56 | 0.9186 | 0.0299 |
| 3DGS | 471.05 | 332.50 | — | 332.50 | 29.23 | 0.9100 | 0.0382 |
| AmbiSuR | 420.98 | 1264.09 | — | 1264.09 | 27.75 | 0.8891 | 0.0495 |
| LiteGS | 242.84 | 56.57 | — | 56.57 | 29.63 | 0.9114 | 0.0399 |
| PPISP | 236.98 | 345.51 | — | 345.51 | 28.97 | 0.9043 | 0.0529 |
| 3DGS-MCMC | 236.00 | 274.77 | — | 274.77 | 28.91 | 0.9061 | 0.0512 |
| GS-W | ≥204.57 | 1334.26 | — | 1334.26 | 26.97 | 0.8151 | 0.1310 |
| FastGS | 50.05 | 45.36 | — | 45.36 | 28.32 | 0.8720 | 0.0746 |
| **PACE-GS** | 5.74 | 41.68 | 4.16 | 45.84 | 28.19 | 0.8715 | 0.0737 |

### kitchen

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 350.57 | 159.46 | — | 159.46 | 33.35 | 0.9622 | 0.0280 |
| 3DGS | 312.77 | 306.72 | — | 306.72 | 32.10 | 0.9553 | 0.0341 |
| AmbiSuR | 221.92 | 985.12 | — | 985.12 | 28.58 | 0.9287 | 0.0602 |
| LiteGS | 240.97 | 82.72 | — | 82.72 | 33.77 | 0.9605 | 0.0297 |
| PPISP | 236.98 | 341.17 | — | 341.17 | 31.79 | 0.9526 | 0.0402 |
| 3DGS-MCMC | 236.00 | 287.86 | — | 287.86 | 31.92 | 0.9545 | 0.0389 |
| GS-W | ≥182.53 | 1363.36 | — | 1363.36 | 30.79 | 0.9295 | 0.0537 |
| FastGS | 51.45 | 64.43 | — | 64.43 | 31.87 | 0.9472 | 0.0433 |
| **PACE-GS** | 5.01 | 57.34 | 3.94 | 61.28 | 30.81 | 0.9358 | 0.0525 |

### room

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 411.03 | 138.42 | — | 138.42 | 33.24 | 0.9610 | 0.0415 |
| 3DGS | 217.42 | 212.18 | — | 212.18 | 32.01 | 0.9471 | 0.0571 |
| AmbiSuR | 198.64 | 949.86 | — | 949.86 | 29.48 | 0.9312 | 0.0780 |
| LiteGS | 234.40 | 57.32 | — | 57.32 | 33.49 | 0.9600 | 0.0437 |
| PPISP | 236.99 | 303.83 | — | 303.83 | 33.78 | 0.9582 | 0.0477 |
| 3DGS-MCMC | 236.00 | 290.24 | — | 290.24 | 32.93 | 0.9581 | 0.0489 |
| GS-W | ≥157.03 | 1350.79 | — | 1350.79 | 29.95 | 0.9196 | 0.0970 |
| FastGS | 26.45 | 39.98 | — | 39.98 | 32.06 | 0.9411 | 0.0745 |
| **PACE-GS** | 3.08 | 53.61 | 1.46 | 55.06 | 31.98 | 0.9314 | 0.0806 |

### stump

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 994.84 | 227.02 | — | 227.02 | 26.14 | 0.7618 | 0.1148 |
| 3DGS | 1003.67 | 478.01 | — | 478.01 | 27.16 | 0.7949 | 0.1182 |
| AmbiSuR | 870.90 | 2423.26 | — | 2423.26 | 26.83 | 0.7882 | 0.1094 |
| LiteGS | 242.14 | 54.08 | — | 54.08 | 27.66 | 0.8163 | 0.1143 |
| PPISP | 236.98 | 312.94 | — | 312.94 | 26.95 | 0.7835 | 0.1525 |
| 3DGS-MCMC | 236.00 | 290.33 | — | 290.33 | 26.66 | 0.7846 | 0.1420 |
| GS-W | ≥210.62 | 1523.11 | — | 1523.11 | 23.17 | 0.5340 | 0.4321 |
| FastGS | 42.47 | 32.06 | — | 32.06 | 26.63 | 0.7581 | 0.1901 |
| **PACE-GS** | 5.97 | 53.67 | 4.41 | 58.08 | 26.80 | 0.7643 | 0.1815 |

### treehill

[Mip-NeRF 360](#mip-nerf-360-9-scenes) · [All datasets](#quality-by-dataset-table-a1)

| System | Size (MB) ↓ | Fit (s) | Encode (s) | Total (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAD-GS | 1066.82 | 232.41 | — | 232.41 | 24.01 | 0.6948 | 0.1472 |
| 3DGS | 680.05 | 364.26 | — | 364.26 | 23.88 | 0.7088 | 0.2531 |
| AmbiSuR | 685.20 | 1784.31 | — | 1784.31 | 21.58 | 0.6880 | 0.2371 |
| LiteGS | 241.51 | 55.17 | — | 55.17 | 25.14 | 0.7433 | 0.2123 |
| PPISP | 236.98 | 331.56 | — | 331.56 | 24.64 | 0.7330 | 0.2532 |
| 3DGS-MCMC | 236.00 | 297.28 | — | 297.28 | 24.46 | 0.7320 | 0.2493 |
| GS-W | ≥107.06 | 1178.71 | — | 1178.71 | 22.81 | 0.6088 | 0.4647 |
| FastGS | 58.08 | 39.76 | — | 39.76 | 24.35 | 0.6898 | 0.3391 |
| **PACE-GS** | 6.07 | 52.33 | 4.77 | 57.10 | 24.71 | 0.6988 | 0.3213 |
