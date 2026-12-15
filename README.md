# PACE-GS

**Efficient Gaussian Splatting with View-Aware Color Encoding**

[Method](#how-it-works) · [Results](#results) · [Getting started](#getting-started) · [Reproduction guide](docs/setup.md) · [Per-scene results](docs/results.md#per-scene-results)

PACE-GS reconstructs a scene from photographs with different exposures and color balances, then writes a compact Gaussian model for viewing. The camera response is learned during a short fit. At export, the encoder uses the directions from which each Gaussian was visible to decide how to round its color coefficients. It does not retrain the scene or change the SPZ decoder.

| Held-out photograph | Official SPZ | PACE-GS export |
|:--:|:--:|:--:|
| [![Struktur28 reference photograph](assets/struktur-reference.png)](assets/struktur-reference.png) | [![Held-out render from the official SPZ](assets/struktur-stock.png)](assets/struktur-stock.png) | [![Held-out render from the PACE SPZ](assets/struktur-pace.png)](assets/struktur-pace.png) |

*Struktur28, NVIDIA PPISP-auto.* The camera is the middle entry of the held-out list; it was not used to fit the scene or the encoder. Both renders use the same frozen reconstruction, sensor controller, and pose. Click a panel for its full 640 × 479 image. [Image credit and license](assets/CREDITS.md).

## How it works

![PACE-GS method overview](assets/overview.svg)

1. **Fit once.** FastGS supplies the fast Gaussian training and density control; PPISP models how camera and exposure change the observed RGB. The 15,000-step budget includes the camera-controller phase.
2. **Encode for the views that matter.** PACE estimates how ordinary SPZ rounding changes each Gaussian’s directional color, weighting the error by visibility in up to 16 training cameras. It corrects only the constant and first-order spherical-harmonic terms on the legal SPZ grid and meters the actual compressed bytes.
3. **Use a standard decoder.** `scene.spz` carries the canonical scene and needs no custom SPZ decoder. The separate frozen `isp.pth` is used for camera-matched renders and is included in our reported sizes. A generic SPZ viewer does **not** apply that controller.

## Results

**PACE-GS produced the smallest model in all 15 scenes** (2.00–7.73 MB, including the camera model). It ranked second in mean total time and third in mean PSNR. Compared with FastGS, it used 87.1% less storage and took 8.65 s longer per scene on average.

[Dataset means (Table A.1)](docs/results.md#quality-by-dataset-table-a1) · [All 135 measurements](docs/results.md#per-scene-results) · [Full-precision CSV](docs/per-scene.csv) · [Protocol](docs/results.md#evaluation-protocol)

### Complete systems (Table 1)

We evaluated nine systems on the same held-out views of 15 public scenes: ETH3D (2), PPISP-auto (4) and Mip-NeRF 360 (9). All runs used seed 0, a 640-pixel long edge, 15,000 updates and one RTX 4090. Each scene has equal weight. The eight baselines use their native outputs; PACE-GS is scored after decoding the two-layout SPZ export with its frozen camera model.

| System | Size (MB) ↓ | vs. PACE-GS | Time (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| SAD-GS [SIGGRAPH'26] | 615.81 | 122.81× | 179.79 | 26.13 | 0.8174 | **0.1147** |
| 3DGS [SIGGRAPH'23] | 406.09 | 80.99× | 301.20 | 25.79 | 0.8203 | 0.1532 |
| AmbiSuR [ICML'26] | 383.68 | 76.52× | 1317.26 | 24.36 | 0.7968 | 0.1631 |
| LiteGS [ECCV'26] | 242.63 | 48.39× | 73.87 | 26.80 | 0.8411 | 0.1220 |
| PPISP [CVPR'26] | 237.44 | 47.35× | 367.21 | **27.13** | **0.8455** | 0.1254 |
| 3DGS-MCMC [NeurIPS'24] | 236.00 | 47.07× | 295.54 | 26.39 | 0.8394 | 0.1312 |
| GS-W [ECCV'24] | ≥160.87 | ≥32.08× | 1334.70 | 24.18 | 0.7298 | 0.2808 |
| FastGS [CVPR'26] | 38.73 | 7.72× | **46.43** | 25.82 | 0.8139 | 0.1829 |
| **PACE-GS** [Ours] | **5.01** | 1.00× | 55.08 | 26.51 | 0.8210 | 0.1671 |

Time includes fitting and any encoding. Size ratios divide each system's mean size by the PACE-GS mean **before rounding**. GS-W storage is a lower bound (≥) because it excludes the reference photos needed at inference. Bold numbers mark the best reported means. The [encoder ablation](docs/results.md#encoder-only-comparison) uses the same frozen models for both encoders and is separate from this system comparison.

## Getting started

Install the [pinned CUDA backends and official SPZ tools](docs/setup.md). The commands below use a POSIX shell and run from the repository root. In PowerShell, use `$env:SPZ_TOOLS` instead of `"$SPZ_TOOLS"`. Each output directory must be new or empty.

```bash
# 1. Undistorted source images + calibrated COLMAP sparse model (ETH3D example).
python -m pace_gs prepare --images datasets/office/images --sparse datasets/office/sparse/0 --split-policy by-scene --out runs/office/input

# 2. Fit the scene using training RGB only.
python -m pace_gs train --data runs/office/input/train_input --cameras runs/office/input/train.json --seed 0 --out runs/office/fit

# 3. Export the existing model; no photographs or optimizer enter this command.
python -m pace_gs encode --model runs/office/fit/model.ply --isp runs/office/fit/isp.pth --train-cameras runs/office/fit/train.json --tools "$SPZ_TOOLS" --out runs/office/export

# 4. Decode the final SPZ and render the held-out cameras with the frozen sensor response.
python -m pace_gs render --spz runs/office/export/scene.spz --isp runs/office/export/isp.pth --train-cameras runs/office/fit/train.json --cameras runs/office/input/test.json --tools "$SPZ_TOOLS" --out runs/office/test
```

Already have a fitted degree-3 PLY, its frozen ISP and its ordered training poses? Start at **step 3**. For canonical renders, omit both `--isp` and `--train-cameras` from **render**. To score before PNG quantization, add `--reference-images runs/office/input/images` to **render** after installing the metric dependencies. For PPISP-auto preparation, use `--split-policy by-camera`.

## Repository map

| Path | Role |
|---|---|
| [prepare.py](pace_gs/prepare.py) · [training.py](pace_gs/training.py) · [preset.json](pace_gs/preset.json) | Train-only COLMAP preparation and the joint reconstruction schedule |
| [color.py](pace_gs/color.py) · [native.py](pace_gs/native.py) · [stream.py](pace_gs/stream.py) | Visibility-weighted color correction, byte budgeting, SPZ v4 streams |
| [export.py](pace_gs/export.py) · [render.py](pace_gs/render.py) · [metrics.py](pace_gs/metrics.py) | Frozen-model export, standard decoding, held-out rendering and metrics |
| [tests/](tests) · [setup](docs/setup.md) | Portable tests, official codec interoperability and pinned dependency instructions |

## Acknowledgments

PACE-GS builds on [FastGS](https://github.com/fastgs/FastGS), [NVIDIA PPISP](https://github.com/nv-tlabs/ppisp), [Niantic SPZ](https://github.com/nianticlabs/spz), and the original [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). Our contribution here is their integration under a short reconstruction budget and the view-aware, rate-limited color encoder. Upstream implementations, full datasets and model checkpoints are not redistributed; see [dependencies and credits](docs/third-party.md).
