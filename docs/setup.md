# Setup and reproduction

## Choose a starting point

| What you have | What you need |
|---|---|
| An existing degree-3 SPZ to inspect | Python package only; `python -m pace_gs inspect scene.spz` |
| Undistorted photos and a COLMAP sparse model | Preparation extra; CUDA, FastGS, and PPISP for training |
| A fitted PLY, a frozen ISP checkpoint and ordered training-camera metadata | CUDA, FastGS rasterizer, official SPZ tools; no RGB images needed for export |
| A PACE SPZ to render or score | Official decoder, FastGS, optional PPISP sidecar and metric dependencies |

Use a fresh Python environment. The recorded experiments used Python 3.10, PyTorch 2.7.1+cu128, torchvision 0.22.1, NumPy 1.26.3, and an NVIDIA RTX 4090 on Windows. The commands below are a source-build recipe, not a prebuilt environment. Build all CUDA extensions against **one** PyTorch/CUDA ABI. A compatible toolkit with `nvcc`, C++ compiler, Git and CMake are required for the full path.

```bash
git clone https://github.com/SKLEC1/PACE-GS.git
cd PACE-GS
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "numpy==1.26.3" ninja "setuptools>=64" wheel
python -m pip install -e ".[prepare,test]"
# Optional: use --reference-images to measure PSNR, SSIM and LPIPS.
python -m pip install -e ".[metrics]"
```

### CUDA backends

Clone the dependencies into an ignored directory. Follow [FastGS](https://github.com/fastgs/FastGS) and [PPISP](https://github.com/nv-tlabs/ppisp) for platform-specific compiler requirements. The reference setup uses a shared modern PyTorch environment, not FastGS’s older standalone Conda environment.

```bash
git clone https://github.com/fastgs/FastGS.git checkouts/FastGS
git -C checkouts/FastGS checkout 44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f
git -C checkouts/FastGS submodule update --init --recursive
git clone https://github.com/nv-tlabs/ppisp.git checkouts/ppisp
git -C checkouts/ppisp checkout a247368047651db2e03e6f97a36e4f5bebbe5c5f
git -C checkouts/ppisp submodule update --init --recursive
python -m pip install --no-build-isolation ./checkouts/FastGS/submodules/simple-knn ./checkouts/FastGS/submodules/fused-ssim ./checkouts/FastGS/submodules/diff-gaussian-rasterization_fastgs
python -m pip install --no-build-isolation ./checkouts/ppisp
export FASTGS_ROOT="$PWD/checkouts/FastGS"
```

Set `FASTGS_ROOT` to the checked-out source even if the three extensions are installed. Use `PPISP_ROOT` only if PPISP was built in place instead of installed. On Windows run the extension builds inside a Visual Studio x64 developer shell, then in PowerShell set e.g. `$env:FASTGS_ROOT=(Resolve-Path checkouts/FastGS).Path`.

### Official SPZ utilities

This release targets **SPZ format v4** from the pinned SPZ library revision (library tag v3.0.0). Older v2/v3 files or viewers without v4 support are not interchangeable. Build the two upstream command-line programs:

```bash
git clone https://github.com/nianticlabs/spz.git checkouts/spz
git -C checkouts/spz checkout 5bf2945de1a003cee07133b1e495fe9c6ffdc7e7
cmake -S checkouts/spz -B checkouts/spz/build -DSPZ_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build checkouts/spz/build --config Release --target ply_to_spz spz_to_ply
export SPZ_TOOLS="$PWD/checkouts/spz/build"
```

Point `SPZ_TOOLS` at the directory containing **both** executables. With a multi-configuration generator on Windows this is usually `checkouts/spz/build/Release`. Level-12 Zstandard compression uses the Python binding by default. For byte-level archival replay, pass `--zstd-lib /path/to/libzstd` with the original shared-library version; a different Zstandard build can produce a different valid bitstream and change choices near the byte cap.

## Data and protocol

- Download [ETH3D high-resolution multi-view](https://www.eth3d.net/datasets), [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) or [NVIDIA PPISP](https://huggingface.co/datasets/nvidia/PhysicalAI-NuRec-PPISP) from the authors. For ETH3D and Mip-NeRF 360 use undistorted images and the corresponding camera model. For NVIDIA use the COLMAP data for the **auto** capture, not a manual-exposure variant. Supply the actual image root and the directory containing `cameras`, `images`, and `points3D` in COLMAP text or binary format.
- `prepare` resizes the undistorted image (never upscales), scales its intrinsics and tracks, and uses uniquely named registered images in natural numeric order. Test views occupy indices 0, 8, …; validation views 4, 12, …; the rest are training views. Apply this rule **per scene** for ETH3D and Mip-NeRF 360 (`--split-policy by-scene`), and **per physical camera ID** for PPISP-auto (`--split-policy by-camera`). See the [15-scene benchmark](results.md#quality-by-dataset-table-a1) for the scene list. Use the original calibrated image resolution for input, not pre-downsampled photos with unscaled intrinsics.
- The sparse model retains points seen by at least two distinct training images and estimates their initial RGB from training pixels only. Camera poses and point positions come from the supplied calibration, which may use all registered views; this is not a fresh train-only triangulation. Held-out RGB is not used for appearance fitting. Source images and supplied COLMAP files are not modified.
- The trained sidecar indexes sensors by sorted training camera ID and frames by the supplied training order. Do not infer a new ordering for a previously trained model. For independent calibrated data `pace-gs cameras --sparse DIR --order train-names.txt --out train.json` exports camera metadata only: it **does not** construct a train-only SfM model. A manifest is `{"order":["view1"],"views":{"view1":{"intrinsics":[640,480,500,500,320,240],"qvec_tvec":[1,0,0,0,0,0,0],"camera_id":1}}}`. Quaternions are scalar-first; poses transform world to camera.
- For camera-matched novel views, inference uses the trained sensor ID and no fitted frame index. Use `render --reference-images` only after choosing and encoding the model; score full, unrounded floating-point outputs. LPIPS may need to fetch the official AlexNet weights on first use; the optional scorer requires those weights locally or a network connection.

## Outputs and validation

`train` emits `model.ply`, `isp.pth`, `train.json` and separate timing fields. `encode` emits `scene.spz`, an unmodified `isp.pth` and `encode.json` (SHA-256, actual bytes, cap, selected ordering, number of candidates, fitted training views and elapsed seconds). Intermediate SPZ files are temporary. `render` emits numbered PNGs and a camera index; `--reference-images` also emits per-view metrics and the scene mean.

```bash
python -m pytest -q
# With SPZ_TOOLS set, the suite also checks the official encoder/decoder.
python -m pace_gs inspect runs/office/export/scene.spz
```

The default `--search shortlist2` tries the official precision with the original and Morton row orders. `--search full14` restores the wider seven-precision-pair × two-order research search. Neither search uses validation/test RGB.

**Release checks.** The public encoder was replayed on the frozen office and Struktur28 seed-0 fits on an RTX 4090. Both default exports matched their archived SPZ files byte for byte (respectively 1,026,200 and 1,592,398 bytes). The two Struktur28 renders in the README were generated by the public entry point from decoded SPZ. These checks use existing fits; they are not a claim of deterministic retraining or validation on every CUDA platform.
