# Dependencies, data and attribution

This repository contains PACE-GS integration, preparation, export, rendering and evaluation code. It does not vendor upstream CUDA kernels, release checkpoints, or redistribute full datasets.

| Project | Used here for | Original source and terms |
|---|---|---|
| FastGS | Fast Gaussian fitting, density control, rasterization | [fastgs/FastGS](https://github.com/fastgs/FastGS/tree/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f); see its LICENSE, original Graphdeco license and individual submodules |
| PPISP | Photometric response and novel-view controller | [nv-tlabs/ppisp](https://github.com/nv-tlabs/ppisp/tree/a247368047651db2e03e6f97a36e4f5bebbe5c5f); see its LICENSE and third-party notices |
| SPZ | File format, stock PLY encoder and reference decoder | [nianticlabs/spz](https://github.com/nianticlabs/spz/tree/5bf2945de1a003cee07133b1e495fe9c6ffdc7e7); see its license |
| 3D Gaussian Splatting | Original scene representation and system comparator | [Graphdeco / Inria](https://github.com/graphdeco-inria/gaussian-splatting) |
| ETH3D, Mip-NeRF 360, NVIDIA PPISP | Public evaluation scenes | [ETH3D](https://www.eth3d.net/datasets) · [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) · [NVIDIA dataset and license](https://huggingface.co/datasets/nvidia/PhysicalAI-NuRec-PPISP) |

See the [figure credits](../assets/CREDITS.md) for ETH3D and NVIDIA photographs, rendered comparisons and paper illustrations. Upstream licenses apply to their respective materials. This repository does not grant a new license to those materials. No blanket license for the original repository code is declared in this revision.
