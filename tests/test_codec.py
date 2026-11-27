import os
import struct
from pathlib import Path

import numpy as np
import pytest
import zstandard as zstd
from plyfile import PlyData, PlyElement

from pace_gs.common import camera_list, write
from pace_gs.geometry import ply, camera_w2c
from pace_gs.io import codec
from pace_gs.native import PAIRS, meter, morton, native
from pace_gs.stream import Stream


def fixture_spz(path, n=48):
    # Synthetic v4 container for frame editing, not a reconstruction benchmark.
    head = bytearray(32 + 6 * 16)
    struct.pack_into("<4sIIBBBBI", head, 0, b"NGSP", 4, n, 3, 12, 0, 6, 32)
    rng = np.random.default_rng(7)
    full = rng.uniform(-0.35, 0.35, (n, 15, 3)).astype("f4")
    q = np.empty_like(full, dtype="u1")
    q[:, :3] = Stream.quant(full[:, :3], 5)
    q[:, 3:] = Stream.quant(full[:, 3:], 4)
    frames = []
    for i, raw in enumerate(
        [bytes(n * 9), bytes(n), bytes([128]) * n * 3, bytes(n * 3), bytes(n * 4), q.tobytes()]
    ):
        b = zstd.ZstdCompressor(level=12).compress(raw)
        frames.append(b)
        struct.pack_into("<QQ", head, 32 + i * 16, len(b), len(raw))
    path.write_bytes(bytes(head) + b"".join(frames))
    return full, rng.uniform(-1, 1, (n, 3)).astype("f4")


def test_scalar_codes_and_permutation():
    assert Stream.quant(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), 5).tolist() == [0, 0, 128, 255, 255]
    x = np.array([[1, 2, 3], [0, 0, 0], [1, 2, 3]])
    assert morton(x).tolist() == [1, 0, 2]


@pytest.mark.parametrize("menu", [((5, 4),), PAIRS])
def test_rate_and_unchanged_frames(tmp_path, menu):
    file = tmp_path / "official.spz"
    full, xyz = fixture_spz(file)
    st = Stream(file)
    side = 500
    base, _, order, _, r = native(st, file, side, full, xyz, tmp_path, pairs=menu)
    assert len(r["alternatives"]) == 2 * len(menu)
    assert np.array_equal(np.sort(order), np.arange(st.n))
    assert base.stat().st_size <= file.stat().st_size
    st = Stream(base)
    dc = st.unpack(st.frame[2], st.lens[2]).reshape(-1, 3)
    ac = st.base[:, :3]
    props = {k: (dc, ac, np.zeros(st.n, "f4")) for k in ("dc", "round")}
    props["round"] = (np.full_like(dc, 129), ac.copy(), -np.ones(st.n, "f4"))
    paths, report = meter(st, base, side, tmp_path, props)
    final = Stream(paths["round"])
    assert report["round"]["bytes_including_isp"] == paths["round"].stat().st_size + side
    assert report["round"]["bytes_including_isp"] <= int(1.01 * (base.stat().st_size + side))
    assert all(st.frame[i] == final.frame[i] for i in (0, 1, 3, 4))


def test_camera_manifest(tmp_path):
    f = tmp_path / "train.json"
    v = {"intrinsics": [8, 6, 5, 5, 4, 3], "qvec_tvec": [1, 0, 0, 0, 1, 2, 3], "camera_id": 2}
    write(f, {"order": ["image"], "views": {"image": v}})
    names, views = camera_list(f)
    assert names == ["image"] and np.allclose(camera_w2c(views["image"])[:3, 3], [1, 2, 3])
    bad = tmp_path / "bad.json"
    write(bad, {"order": ["image", "image"], "views": views})
    with pytest.raises(ValueError):
        camera_list(bad)


def test_reject_truncated_stream(tmp_path):
    p = tmp_path / "stock.spz"
    fixture_spz(p)
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError):
        Stream(p)


@pytest.mark.skipif(
    not os.getenv("SPZ_TOOLS"), reason="set SPZ_TOOLS for the official interoperability test"
)
def test_official_spz_roundtrip(tmp_path):
    tools = Path(os.environ["SPZ_TOOLS"])
    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(45)]
    )
    names += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    a = np.zeros(80, dtype=[(k, "<f4") for k in names])
    rng = np.random.default_rng(41)
    for name in names:
        a[name] = rng.uniform(-0.3, 0.3, len(a))
    for k in range(3):
        a[f"scale_{k}"] = -3
    a["rot_0"] = 1
    src = tmp_path / "source.ply"
    PlyData([PlyElement.describe(a, "vertex")]).write(src)
    stock = tmp_path / "official.spz"
    codec(tools, "ply_to_spz", src, stock)
    input_g, full = ply(src)
    st = Stream(stock)
    base, _, order, _, _ = native(st, stock, 0, full[:, 1:], input_g[:, :3], tmp_path)
    st = Stream(base)
    dc = st.unpack(st.frame[2], st.lens[2]).reshape(-1, 3)
    ac = st.base[:, :3]
    bundle = {k: (dc, ac, np.zeros(st.n, "f4")) for k in ("dc", "round")}
    final, _ = meter(st, base, 0, tmp_path, bundle)
    s0, final_p = tmp_path / "stock.ply", tmp_path / "final.ply"
    codec(tools, "spz_to_ply", stock, s0)
    codec(tools, "spz_to_ply", final["round"], final_p)
    g, sh = ply(s0)
    ng, ns = ply(final_p)
    assert np.array_equal(g[order], ng) and np.array_equal(sh[order], ns)
