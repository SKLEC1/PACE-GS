"""Lightweight I/O and boundaries shared by training, export, and rendering."""

import json
import math
import os
import sys
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    with Path(path).open("x", encoding="utf-8") as dst:
        json.dump(obj, dst, indent=2, allow_nan=False)
        dst.write("\n")


def preset():
    return read(Path(__file__).with_name("preset.json"))


def fresh(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Output directory must be empty: {path}")
    return path


def backends():
    root = os.environ.get("FASTGS_ROOT")
    if not root or not (Path(root) / "gaussian_renderer" / "__init__.py").is_file():
        raise RuntimeError("Set FASTGS_ROOT to the pinned FastGS checkout; see docs/setup.md")
    sys.path.insert(0, str(Path(root).resolve()))
    if os.environ.get("PPISP_ROOT"):
        sys.path.insert(1, str(Path(os.environ["PPISP_ROOT"]).resolve()))
    for name in ("simple-knn", "fused-ssim", "diff-gaussian-rasterization_fastgs"):
        sub = Path(root) / "submodules" / name
        if sub.is_dir():
            sys.path.append(str(sub.resolve()))


def camera_list(filename):
    data = read(filename)
    ordered, views = data["order"], data["views"]
    if not ordered or len(set(ordered)) != len(ordered) or set(ordered) != set(views):
        raise ValueError("Expected an ordered list of unique camera names and matching views")
    for name in ordered:
        v = views[name]
        w, h, fx, fy, cx, cy = v["intrinsics"]
        pose = v["qvec_tvec"]
        if (
            not isinstance(name, str)
            or not name
            or len(pose) != 7
            or not all(map(math.isfinite, [w, h, fx, fy, cx, cy, *pose]))
            or min(w, h, fx, fy) <= 0
            or int(w) != w
            or int(h) != h
            or sum(t * t for t in pose[:4]) < 1e-12
            or not isinstance(v["camera_id"], int)
        ):
            raise ValueError(f"Invalid pinhole camera: {name}")
    return ordered, views
