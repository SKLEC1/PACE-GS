"""Pinned codec tools, train-camera preparation, and frozen Gaussian models."""

from pathlib import Path
from types import SimpleNamespace
import os
import subprocess

from .common import backends, camera_list, preset, write
from .geometry import ply, view_camera


def codec(bindir, tool, src, dst):
    exe = Path(bindir).resolve() / (tool + (".exe" if os.name == "nt" else ""))
    if not exe.is_file():
        raise FileNotFoundError(exe)
    if Path(dst).exists():
        raise FileExistsError(dst)
    subprocess.run(
        [str(exe), str(Path(src).resolve()), str(Path(dst).resolve())],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    if not Path(dst).is_file():
        raise RuntimeError(f"{tool} did not write {dst}")


def colmap_manifest(sparse, output, order=None):
    """Read PINHOLE/SIMPLE_PINHOLE camera metadata; no RGB is opened."""
    backends()
    from scene import colmap_loader as reader

    p = Path(sparse)
    if (p / "images.bin").is_file() and (p / "cameras.bin").is_file():
        read_c, read_i, ext = reader.read_intrinsics_binary, reader.read_extrinsics_binary, "bin"
    else:
        read_c, read_i, ext = reader.read_intrinsics_text, reader.read_extrinsics_text, "txt"
    intr = read_c(str(p / f"cameras.{ext}"))
    imgs = read_i(str(p / f"images.{ext}"))
    views = {}
    for im in imgs.values():
        cam = intr[im.camera_id]
        params = list(map(float, cam.params))
        if cam.model == "SIMPLE_PINHOLE":
            fx, cx, cy = params
            fy = fx
        elif cam.model == "PINHOLE":
            fx, fy, cx, cy = params
        else:
            raise ValueError(f"{cam.model}: undistort and rescale the input first")
        if im.name in views:
            raise ValueError("Repeated COLMAP image name")
        views[im.name] = {
            "intrinsics": [int(cam.width), int(cam.height), fx, fy, cx, cy],
            "qvec_tvec": list(map(float, [*im.qvec, *im.tvec])),
            "camera_id": int(im.camera_id),
        }
    names = (
        sorted(views) if order is None else Path(order).read_text(encoding="utf-8-sig").splitlines()
    )
    if not names or len(set(names)) != len(names) or set(names) - set(views):
        raise ValueError("Camera list must contain unique registered names")
    write(output, {"order": names, "views": {n: views[n] for n in names}})


def world(model, cameras):
    import torch

    backends()
    from scene import GaussianModel

    train, views = camera_list(cameras)
    g = GaussianModel(3, "default")
    g.load_ply(str(model))
    g.active_sh_degree = 3
    for attr in ("_xyz", "_opacity", "_scaling", "_rotation", "_features_dc", "_features_rest"):
        getattr(g, attr).requires_grad_(False)
    geom = torch.cat((g._xyz, g._opacity, g._scaling, g._rotation), 1).detach().cpu().numpy()

    def setsh(x, deg):
        g._features_dc = x[:, :1, :].contiguous()
        g._features_rest = x[:, 1:, :].contiguous()
        g.active_sh_degree = deg

    rec = preset()
    return SimpleNamespace(
        g=g,
        geom=geom,
        coeff=g.get_features.detach().contiguous(),
        setsh=setsh,
        groups={"train": train},
        vs=views,
        view_camera=view_camera,
        bg=torch.zeros(3, device="cuda"),
        pipe=SimpleNamespace(**rec["pipeline"]),
        mult=rec["optimization"]["mult"],
    )
