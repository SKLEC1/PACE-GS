import argparse
import json


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="pace-gs", description="Train, encode, and render PACE-GS models"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser(
        "prepare", help="Prepare R640 images, held-out poses, and a training-only sparse model"
    )
    for k in ("images", "sparse", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--split-policy", choices=("by-scene", "by-camera"), required=True)
    s = sub.add_parser("cameras", help="Export pinhole COLMAP poses into a manifest")
    for k in ("sparse", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--order", help="one COLMAP image name per line; defines order and subset")
    s = sub.add_parser("train", help="Fit a scene using the 15K paper preset")
    for k in ("data", "cameras", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("encode", help="Export a fitted degree-3 Gaussian PLY to standard SPZ v4")
    for k in ("model", "isp", "train-cameras", "tools", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--search", choices=("shortlist2", "full14"), default="shortlist2")
    s.add_argument("--zstd-lib", help="optional path to the native Zstandard shared library")
    s = sub.add_parser(
        "render", help="Render SPZ at calibrated views, with or without the camera response"
    )
    for k in ("spz", "cameras", "tools", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--isp")
    s.add_argument("--train-cameras")
    s.add_argument("--view", action="append")
    s.add_argument(
        "--reference-images", help="optional folder of prepared GT PNGs for post-render scoring"
    )
    s = sub.add_parser("inspect", help="Read a degree-3 SPZ v4 file; does not require a GPU")
    s.add_argument("file")
    s.add_argument("--zstd-lib")
    a = p.parse_args(argv)
    if a.cmd == "prepare":
        from .prepare import prepare

        print(json.dumps(prepare(a.images, a.sparse, a.out, a.split_policy), indent=2))
    elif a.cmd == "cameras":
        from .io import colmap_manifest

        colmap_manifest(a.sparse, a.out, a.order)
    elif a.cmd == "train":
        from .training import train

        train(a.data, a.cameras, a.out, a.seed)
    elif a.cmd == "encode":
        from .export import encode

        result = encode(a.model, a.isp, a.train_cameras, a.tools, a.out, a.search, a.zstd_lib)
        print(json.dumps(result, indent=2))
    elif a.cmd == "render":
        from .render import render

        render(a.spz, a.cameras, a.tools, a.out, a.isp, a.train_cameras, a.view, a.reference_images)
    elif a.cmd == "inspect":
        from .stream import Stream

        st = Stream(a.file, a.zstd_lib)
        print(
            json.dumps(
                {
                    "spz_version": 4,
                    "sh_degree": 3,
                    "gaussians": st.n,
                    "compressed_frame_bytes": list(map(len, st.frame)),
                }
            )
        )
