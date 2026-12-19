# Figure credits

## Figures from the PACE-GS manuscript

- **[Figure 1](fig01-courtyard.png) and [Figure 4](fig04-system-views.jpg) — ETH3D.** The PACE-GS team rendered the *office* and *courtyard* reconstructions at held-out camera poses. Figure 1 shows the original courtyard photograph, a magnified window and five renders of that window. The [graphical abstract](graphical-abstract.png) uses the same five rendered details. Figures 1 and 4 include cropped and resized reference photographs from the [ETH3D dataset](https://www.eth3d.net/datasets). Source: Thomas Schöps et al., [A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos](https://doi.org/10.1109/CVPR.2017.272), CVPR 2017. The source imagery and these comparisons are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **[Figure 2](fig02-framework.png) — Valiant.** The training photographs on the left are resized from the *Valiant/auto* capture in NVIDIA’s [PhysicalAI-NuRec-PPISP](https://huggingface.co/datasets/nvidia/PhysicalAI-NuRec-PPISP) dataset ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The diagram and the canonical and camera-matched renders are by the PACE-GS team.
- **[Figure 3](fig03-directional-codes.png) and [Figure 5](fig05-quality-cost.png).** Original PACE-GS illustrations of the two-view quantization example and the [15-scene benchmark](../docs/results.md).

- **[Figure 6](fig06-codec-errors.jpg) — bonsai, room and kitchen.** Renderings and error maps produced by the PACE-GS team using frozen models of three [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes.

## Additional assets

- **overview.svg:** original PACE-GS method diagram.
- **struktur-reference.png:** held-out frame PA181489.jpg (OMS camera, Struktur28/auto) from NVIDIA’s [PhysicalAI-NuRec-PPISP](https://huggingface.co/datasets/nvidia/PhysicalAI-NuRec-PPISP) dataset, provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photo is shown at the experiment resolution (640 × 479), as PNG.
- **struktur-stock.png** and **struktur-pace.png:** PACE-GS team renders of that same held-out pose, using the same frozen scene and camera controller. The former was decoded from an official SPZ export; the latter from the two-candidate PACE export. The two PNGs are made available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with attribution to the PACE-GS team and the source dataset. Neither is a ground-truth photograph.
