<h1 align="center">PACE-GS: Efficient Gaussian Splatting<br>with View-Aware Color Encoding</h1>

<p align="center">
  <a href="#abstract">Abstract</a> &nbsp;·&nbsp;
  <a href="assets/graphical-abstract.png">Graphical abstract</a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#getting-started">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/setup.md">Reproduction guide</a> &nbsp;·&nbsp;
  <a href="docs/per-scene.csv">Benchmark CSV</a>
</p>

<p align="center">
  15-scene means &nbsp;·&nbsp; <strong>5.01 MB</strong> per scene &nbsp;·&nbsp;
  <strong>51.77 s</strong> training &nbsp;·&nbsp; <strong>3.30 s</strong> encoding &nbsp;·&nbsp;
  <strong>26.51 dB</strong> PSNR
</p>

[![A held-out courtyard photograph and five renderings of the marked window.](assets/fig01-courtyard.png)](assets/fig01-courtyard.png)

**[ETH3D · courtyard](docs/results.md#courtyard).** The top panel shows the held-out photograph and the marked window. Below, 3DGS, PPISP, FastGS, LiteGS and PACE-GS render that window at the evaluation resolution. PSNR, SSIM and LPIPS are means over five test views. Time includes fitting and encoding; size includes any camera model. [Figure credits](assets/CREDITS.md)

## Abstract

Fast reconstruction simplifies updates to virtual tours and 3D site archives. Compact models cost less to store and transmit. In 3D Gaussian splatting, fewer Gaussians and fewer bits can impair novel-view quality. When fitting multiview images, some methods may mistake exposure differences for view-dependent color changes. Quantizing spherical harmonic coefficients separately ignores their joint effect on rendered color.

We present PACE-GS for fast reconstruction and compact storage. We jointly fit the scene and camera response, then use the fitted scene colors to guide compression. The encoder adjusts the constant term to offset shared rounding errors, then refines it jointly with first-order coefficients under a byte budget. Standard SPZ decoders can read the result.

We compared the native outputs of PACE-GS and eight representative baselines, including recent state-of-the-art methods. PACE-GS produced the smallest models on all 15 scenes across three public datasets while maintaining highly competitive novel-view quality. Training took under a minute per scene on a single RTX 4090. At equal iteration counts, PACE-GS trained 5.82× as fast as the original 3D Gaussian splatting (3DGS), improved mean peak signal-to-noise ratio (PSNR) by 0.71 dB and used 1/81 as much storage on average.

Code is available at <https://github.com/SKLEC1/PACE-GS>.

## How it works

[![A scene and a camera model are fitted together. Visibility guides color encoding, and the camera model can be applied after decoding.](assets/fig02-framework.png)](assets/fig02-framework.png)

**Reconstruction.** A window reflection shifts with the viewpoint, while automatic exposure can darken the entire building. PACE-GS fits a camera model to account for exposure and color changes so the Gaussians can represent the reflection. The [15,000-step schedule](pace_gs/training.py) includes 12,857 joint updates and 2,143 camera-controller updates.

**Encoding.** A viewer sees the sum of the color terms, so errors from rounding them separately can reinforce one another. The [encoder](pace_gs/color.py) estimates that error from up to 16 training poses, giving more weight to directions where a Gaussian contributes more to the image. It adjusts the constant and first-order color codes, then [checks the compressed file size](pace_gs/export.py). No retraining or test photographs are needed.

<details>
<summary><strong>Why visibility changes the best color code</strong></summary>

[![At SH1 = 2, increasing the weight of one view shifts the best DC code from 1 to 2.](assets/fig03-directional-codes.png)](assets/fig03-directional-codes.png)

In this two-view example, independent rounding gives the pair (SH1, DC) = (2, 1). If the first view carries four times the weight of the second, the best continuous DC value at SH1 = 2 shifts to 1.60. Rounding to (2, 2) now gives lower visible color error.

</details>

**Viewing.** A standard SPZ v4 decoder reads `scene.spz`. For the camera-matched images in the benchmark, the [renderer](pace_gs/render.py) also applies the frozen `isp.pth` camera model. Both files count toward the reported size. The diagram shows *Valiant* from [NVIDIA PPISP-auto](assets/CREDITS.md).

## Results

Among the nine systems evaluated in their native formats, PACE-GS had the **smallest model on all 15 scenes**, the second-lowest mean total time and the third-highest mean PSNR. Its largest model (7.73 MB) was smaller than the smallest native baseline model (12.01 MB).

[![Mean held-out PSNR versus model size and total time. PACE-GS is the gold diamond in each panel.](assets/fig05-quality-cost.png)](assets/fig05-quality-cost.png)

[Dataset means](docs/results.md#quality-by-dataset-table-a1) · [All 135 measurements](docs/results.md#per-scene-results) · [Evaluation protocol](docs/results.md#evaluation-protocol) · [Encoder ablation](docs/results.md#encoder-only-comparison)

### Complete systems (Table 1)

We used one RTX 4090, a 640-pixel long edge, 15,000 steps and seed 0. Each scene has equal weight: ETH3D (2), PPISP-auto (4) and Mip-NeRF 360 (9). Each baseline uses its native output. PACE-GS uses the decoded two-layout export and the camera model.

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
| **PACE-GS** [Ours] | **5.01** | 1.00× | 55.08<br><sub>(enc. 3.30 s)</sub> | 26.51 | 0.8210 | 0.1671 |

Time includes encoding. The **5.82×** speedup compares training alone (301.20 s vs. 51.77 s). We calculate totals, differences and ratios before rounding. GS-W storage excludes reference photos (≥). The plot skips 440–1260 s, where there are no measurements.

<details>
<summary><strong>Compare held-out views and magnified details · office and courtyard</strong></summary>

[![Two ETH3D reference photographs and six reconstructions per scene, with matched close-ups of desk objects and windows.](assets/fig04-system-views.jpg)](assets/fig04-system-views.jpg)

White and yellow boxes mark the top and bottom crops. Image scores are scene means across four test views for [office](docs/results.md#office) and five for [courtyard](docs/results.md#courtyard). The [ETH3D photographs](https://www.eth3d.net/datasets) are resized and cropped under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

</details>

<details>
<summary><strong>Compare encoders on a single frozen model · Struktur28</strong></summary>

| Held-out photograph | Official SPZ | PACE-GS export |
|:--:|:--:|:--:|
| [![Struktur28 reference photograph](assets/struktur-reference.png)](assets/struktur-reference.png) | [![Held-out render from the official SPZ](assets/struktur-stock.png)](assets/struktur-stock.png) | [![Held-out render from the PACE SPZ](assets/struktur-pace.png)](assets/struktur-pace.png) |

*Struktur28, NVIDIA PPISP-auto.* The camera is the middle entry of the held-out list; it was not used to fit the scene or the encoder. Both renders use the same frozen reconstruction, sensor controller, and pose. Click a panel for its full 640 × 479 image. [Image credit and license](assets/CREDITS.md).

</details>

<details>
<summary><strong>Color coding on frozen models · bonsai, room and kitchen</strong></summary>

[![Floating-point, official SPZ and PACE renders with matching details and error maps.](assets/fig06-codec-errors.jpg)](assets/fig06-codec-errors.jpg)

For each scene, the model and camera pose stay fixed. The heat maps show the mean absolute RGB error against the floating-point rendering, clipped at 12 out of 255. This ablation uses the 14-candidate encoder and reports encoding time only. The system comparison above uses two candidates and reports total time.

</details>

## Getting started

To verify the reported system results **without a GPU**, run:

```bash
git clone https://github.com/SKLEC1/PACE-GS.git
cd PACE-GS
python docs/check_results.py
```

### Reconstruct and export a scene

Install the [pinned CUDA backends and SPZ utilities](docs/setup.md), then [prepare the data](docs/setup.md#data-and-protocol). The example uses ETH3D office in a POSIX shell. Run from the repository root with new or empty output directories. For PPISP-auto, switch to `--split-policy by-camera`.

```bash
# 1. Undistorted source images + calibrated COLMAP sparse model (ETH3D example).
python -m pace_gs prepare \
  --images datasets/office/images \
  --sparse datasets/office/sparse/0 \
  --split-policy by-scene \
  --out runs/office/input

# 2. Fit the scene using training RGB only.
python -m pace_gs train \
  --data runs/office/input/train_input \
  --cameras runs/office/input/train.json \
  --seed 0 \
  --out runs/office/fit

# 3. Export the existing model; no photographs or optimizer enter this command.
python -m pace_gs encode \
  --model runs/office/fit/model.ply \
  --isp runs/office/fit/isp.pth \
  --train-cameras runs/office/fit/train.json \
  --tools "$SPZ_TOOLS" \
  --out runs/office/export

# 4. Decode the final SPZ and render the held-out cameras with the frozen sensor response.
python -m pace_gs render \
  --spz runs/office/export/scene.spz \
  --isp runs/office/export/isp.pth \
  --train-cameras runs/office/fit/train.json \
  --cameras runs/office/input/test.json \
  --tools "$SPZ_TOOLS" \
  --out runs/office/test
```

If you have a fitted degree-3 PLY, its frozen camera model and ordered training poses, start at **step 3**. For canonical rendering, omit `--isp` and `--train-cameras` from **render**. To score the unrounded images, install the [metric dependencies](docs/setup.md) and add `--reference-images runs/office/input/images` to **render**.

<details>
<summary><strong>Code map</strong></summary>

| Path | Role |
|---|---|
| [prepare.py](pace_gs/prepare.py) · [training.py](pace_gs/training.py) · [preset.json](pace_gs/preset.json) | Train-only COLMAP preparation and the joint reconstruction schedule |
| [color.py](pace_gs/color.py) · [native.py](pace_gs/native.py) · [stream.py](pace_gs/stream.py) | Visibility-weighted color correction, byte budgeting, SPZ v4 streams |
| [export.py](pace_gs/export.py) · [render.py](pace_gs/render.py) · [metrics.py](pace_gs/metrics.py) | Frozen-model export, standard decoding, held-out rendering and metrics |
| [tests/](tests) · [setup](docs/setup.md) | Portable tests, official codec interoperability and pinned dependency instructions |

</details>

## Acknowledgments

We thank the authors and contributors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [FastGS](https://github.com/fastgs/FastGS), [PPISP](https://github.com/nv-tlabs/ppisp), [SPZ](https://github.com/nianticlabs/spz), and [COLMAP](https://github.com/colmap/colmap) for sharing their work with the research community.

[Figure credits](assets/CREDITS.md) · [Datasets and third-party terms](docs/third-party.md)
