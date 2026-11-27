# Benchmark notes

## Four-scene system comparison

The same held-out views, 640-pixel long edge and 15,000 total updates are used for each system. These rows are PACE-GS, seed 0. Training time includes the camera controller; encoding starts when the frozen PLY is handed to the official converter. It includes decoding the references, the two-candidate search, camera visibility, correction, and final SPZ compression. It excludes loading the reconstruction environment, evaluation, and copying the frozen sidecar. The artifact for the median of three encoding times per scene supplies its size and quality. A decimal MB is 1,000,000 bytes.

| Scene | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Train (s) | Encode (s) | Train + encode (s) | SPZ + ISP (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETH3D · office | 24.81 | 0.9237 | 0.0944 | 54.02 | 1.34 | 55.36 | 2.00 |
| ETH3D · courtyard | 25.75 | 0.8523 | 0.1373 | 55.12 | 3.60 | 58.72 | 7.73 |
| PPISP-auto · Toro | 24.13 | 0.8140 | 0.2062 | 40.48 | 2.35 | 42.84 | 4.17 |
| PPISP-auto · Valiant | 25.63 | 0.8139 | 0.2147 | 54.69 | 2.79 | 57.49 | 4.66 |
| **Scene mean** | **25.08** | **0.8510** | **0.1631** | **51.08** | **2.52** | **53.60** | **4.64** |

PSNR is computed per image in sRGB; SSIM uses an 11 × 11 Gaussian window; LPIPS uses AlexNet. The camera controller receives the rendering and the trained sensor ID, not a fitted held-out frame index. Metrics are computed on floating-point images before display PNG quantization. The table does not measure viewer frame rate or network latency.

## Encoder-only comparison

With the fitted model and camera controller held fixed, the archived wider (14-candidate) encoder raises mean held-out PSNR over the official SPZ writer by **0.336 dB** on the nine Mip-NeRF 360 scenes (three seeds each) and **0.169 dB** on the four PPISP-auto scenes (three seeds each). These are codec effects, not the 3.61 dB whole-system difference in the README. The four-scene system table above uses the released two-candidate encoder. Do not treat the 39 wider-search runs as measurements of the shorter search.

The rate limit for a scene is 101% of its selected native reference, including the frozen sidecar, not 101% of an arbitrary competing method. The exact cap, artifact hash, and byte split are written to the export report.
