"""Encode a frozen model. The exporter has no access to image pixels."""

import hashlib
import shutil
import tempfile
from pathlib import Path
import numpy as np

from .color import estimates
from .common import fresh, write
from .geometry import ply, sync
from .io import codec, world
from .native import native, meter, PAIRS
from .stream import Stream


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def encode(model, isp, cameras, tools, output, search="shortlist2", zstd_lib=None):
    import torch

    if search not in ("shortlist2", "full14"):
        raise ValueError(search)
    f = world(model, cameras)
    isp = Path(isp)
    side = isp.stat().st_size
    out = fresh(output)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        wk = Path(temp)
        stock = wk / "official.spz"
        start = sync()
        codec(tools, "ply_to_spz", model, stock)

        def decode(path, name):
            dst = wk / (name + ".ply")
            codec(tools, "spz_to_ply", path, dst)
            return ply(dst)

        g, sh = decode(stock, "stock")
        st0 = Stream(stock, zstd_lib)
        base, _, order, _, info = native(
            st0,
            stock,
            side,
            f.coeff[:, 1:, :].cpu().numpy(),
            f.geom[:, :3],
            wk,
            pairs=((5, 4),) if search == "shortlist2" else PAIRS,
        )
        ng, ns = decode(base, "native")
        st = Stream(base, zstd_lib)
        if not (np.array_equal(ng, g[order]) and np.array_equal(ns[:, 0, :], sh[order, 0, :])):
            raise ValueError("Native reference changed decoded geometry or DC")
        props, fit = estimates(
            f,
            torch.as_tensor(ng, device="cuda"),
            torch.as_tensor(ns, device="cuda"),
            st,
            order,
            info["selected"]["sh1_bits"],
        )
        files, rate = meter(st, base, side, wk, props)
        elapsed = sync() - start
        artifact = files["round"]
        size = artifact.stat().st_size
        cap = int(1.01 * (base.stat().st_size + side))
        if size + side != rate["round"]["bytes_including_isp"] or size + side > cap:
            raise ValueError("Final file failed byte-budget check")
        if not set(fit["training_poses"]) <= set(f.groups["train"]):
            raise ValueError("Non-training pose")
        artifact.rename(out / "scene.spz")
    shutil.copyfile(isp, out / "isp.pth")
    # File-copy time for an already frozen sidecar is not an encoding operation.
    report = dict(
        search=search,
        encode_s=elapsed,
        spz_bytes=size,
        sidecar_bytes=side,
        total_bytes=size + side,
        native_budget_bytes=cap,
        sha256=digest(out / "scene.spz"),
        sidecar_sha256=digest(out / "isp.pth"),
        native_reference=info["selected"],
        candidates=len(info["alternatives"]),
        train_poses=fit["training_poses"],
        modified_splats=rate["round"]["modified_splats"],
    )
    write(out / "encode.json", report)
    return report
