"""Prepare an undistorted COLMAP scene using the common 640-pixel protocol."""

from collections import defaultdict
from pathlib import Path
import os, re, shutil, struct
import numpy as np
from .common import fresh, write


def rd(f, fmt):
    s = struct.Struct("<" + fmt)
    return s.unpack(f.read(s.size))


def wr(f, fmt, *v):
    f.write(struct.pack("<" + fmt, *v))


def nat(x):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", x)]


def load_model(d):
    cams, views, xyz = {}, {}, {}
    if (d / "images.bin").is_file():
        with (d / "cameras.bin").open("rb") as f:
            for _ in range(rd(f, "Q")[0]):
                cid, kind, w, h = rd(f, "iiQQ")
                if kind not in (0, 1):
                    raise ValueError(f"Not undistorted: camera {cid}, mode {kind}")
                a = rd(f, "d" * (3 if kind == 0 else 4))
                cams[cid] = (w, h, *((a[0], *a) if kind == 0 else a))
        with (d / "images.bin").open("rb") as f:
            for _ in range(rd(f, "Q")[0]):
                iid, *pose, cid = rd(f, "i7di")
                name = bytearray()
                while True:
                    c = f.read(1)
                    if not c:
                        raise EOFError("images.bin")
                    if c == b"\0":
                        break
                    name += c
                n = rd(f, "Q")[0]
                obs = np.frombuffer(f.read(n * 24), dtype=[("xy", "<f8", (2,)), ("pt", "<i8")])
                views[iid] = (name.decode(), cid, pose, obs["xy"].copy(), obs["pt"].copy())
        with (d / "points3D.bin").open("rb") as f:
            for _ in range(rd(f, "Q")[0]):
                pid, x, y, z, *_ = rd(f, "Q3d3Bd")
                xyz[pid] = (x, y, z)
                f.seek(8 * rd(f, "Q")[0], 1)
    else:
        for line in (d / "cameras.txt").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            n, k, w, h, *p = line.split()
            a = list(map(float, p))
            if k not in ("PINHOLE", "SIMPLE_PINHOLE"):
                raise ValueError(k)
            cams[int(n)] = (int(w), int(h), *((a[0], *a) if k == "SIMPLE_PINHOLE" else a))
        with (d / "images.txt").open() as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                a = line.split(maxsplit=9)
                n = int(a[0])
                p = list(map(float, a[1:8]))
                cid = int(a[8])
                name = a[9].strip()
                b = np.fromstring(next(f).strip(), dtype=np.float64, sep=" ").reshape(-1, 3)
                views[n] = (name, cid, p, b[:, :2].copy(), b[:, 2].astype(np.int64))
        for line in (d / "points3D.txt").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split(maxsplit=4)
            xyz[int(p[0])] = tuple(map(float, p[1:4]))
    return cams, views, xyz


def prepare(image_root, sparse_model, output, policy):
    import cv2

    root = Path(image_root).resolve()
    model = Path(sparse_model).resolve()
    stage = Path(output).resolve()
    if not root.is_dir() or not model.is_dir():
        raise ValueError("Expected images and a COLMAP model")
    for p in (root, model):
        if p == stage or p in stage.parents or stage in p.parents:
            raise ValueError("Input and output directories must be separate")
    cams, views, xyz = load_model(model)
    keys = sorted([Path(v[0]).name for v in views.values()], key=nat)
    if len(set(keys)) != len(keys) or len({Path(k).stem.casefold() for k in keys}) != len(keys):
        raise ValueError("Registered image basenames/stems must be unique")
    files = {}
    wanted = set(keys)
    for p in root.rglob("*"):
        if p.name in wanted and p.is_file():
            if p.name in files:
                raise ValueError(f"Duplicate source image: {p.name}")
            files[p.name] = p
    if wanted != set(files):
        raise ValueError(f"Missing {len(wanted-set(files))} registered images")
    batches = defaultdict(list)
    if policy not in ("by-camera", "by-scene"):
        raise ValueError(policy)
    for name, cid, *_ in views.values():
        batches[cid if policy == "by-camera" else 0].append(Path(name).name)
    test = set()
    val = set()
    for batch in batches.values():
        ns = sorted(batch, key=nat)
        test.update(ns[::8])
        val.update(ns[4::8])
    groups = {
        "train": [n for n in keys if n not in test | val],
        "val": [n for n in keys if n in val],
        "test": [n for n in keys if n in test],
    }
    if not all(groups.values()):
        raise ValueError("Not enough views for train, validation and test")
    train_ids = {cid for name, cid, *_ in views.values() if Path(name).name in set(groups["train"])}
    if set(v[1] for v in views.values()) != train_ids:
        raise ValueError("A held-out camera has no training views")
    membership = {n: k for k, lst in groups.items() for n in lst}
    stage = fresh(stage)
    ti = stage / "train_input"
    sparse = ti / "sparse" / "0"
    for p in (sparse, ti / "images", stage / "images"):
        p.mkdir(parents=True)
    fits = set(groups["train"])
    newcams = {}
    tviews = {}
    infos = {}
    tracks = defaultdict(list)
    sums = defaultdict(lambda: np.zeros(3))
    for iid, (oldname, cid, pose, xy, pids) in views.items():
        name = Path(oldname).name
        out = Path(name).with_suffix(".png").name
        split = membership[name]
        w, h, fx, fy, cx, cy = cams[cid]
        im = cv2.imdecode(
            np.fromfile(files[name], np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if im is None or im.shape[:2] != (h, w):
            raise ValueError(
                f"Image/calibration mismatch for {name}; use original undistorted image size"
            )
        scale = min(1, 640 / max(w, h))
        W, H = round(w * scale), round(h * scale)
        sx, sy = W / w, H / h
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        fn = stage / "images" / out
        ok, buf = cv2.imencode(".png", im)
        if not ok:
            raise OSError(f"PNG encoding failed: {name}")
        buf.tofile(fn)
        cam = (W, H, fx * sx, fy * sy, cx * sx, cy * sy)
        newcams[cid] = cam
        infos[name] = {
            "camera_id": cid,
            "qvec_tvec": pose,
            "intrinsics": cam,
            "loader_name": out.split(".")[0],
            "rgb": out,
        }
        if name not in fits:
            continue
        try:
            os.link(fn, ti / "images" / out)
        except OSError:
            shutil.copyfile(fn, ti / "images" / out)
        xy = xy * np.array([sx, sy])
        tviews[iid] = (out, cid, pose, xy, pids)
        for j in np.flatnonzero(pids >= 0):
            pid = int(pids[j])
            u, v = np.floor(xy[j]).astype(int)
            if pid in xyz and 0 <= u < W and 0 <= v < H:
                tracks[pid].append((iid, int(j)))
                sums[pid] += im[v, u, ::-1]
    pts = {p: t for p, t in tracks.items() if len({x for x, _ in t}) >= 2}
    if not pts:
        raise ValueError("No points supported by two distinct training views")
    observations = {(i, j) for tr in pts.values() for i, j in tr}
    with (sparse / "cameras.bin").open("wb") as f:
        active = {x[1] for x in tviews.values()}
        wr(f, "Q", len(active))
        for cid in sorted(active):
            wr(f, "iiQQ4d", cid, 1, *newcams[cid])
    with (sparse / "images.bin").open("wb") as f:
        wr(f, "Q", len(tviews))
        for i, (name, c, p, xy, ids) in tviews.items():
            wr(f, "i7di", i, *p, c)
            f.write(name.encode() + b"\0")
            wr(f, "Q", len(ids))
            arr = np.empty(len(ids), dtype=[("xy", "<f8", (2,)), ("pt", "<i8")])
            arr["xy"] = xy
            arr["pt"] = -1
            for j in np.flatnonzero(ids >= 0):
                if (i, int(j)) in observations:
                    arr["pt"][j] = ids[j]
            f.write(arr.tobytes())
    with (sparse / "points3D.bin").open("wb") as f:
        wr(f, "Q", len(pts))
        for pid, tr in pts.items():
            rgb = np.clip(np.rint(sums[pid] / len(tr)), 0, 255).astype(int)
            wr(f, "Q3d3BdQ", pid, *xyz[pid], *rgb, 0.0, len(tr))
            for i, j in tr:
                wr(f, "ii", i, j)

    for key, names in groups.items():
        write(stage / (key + ".json"), {"order": names, "views": {n: infos[n] for n in names}})
    summary = {
        "policy": policy,
        "max_long_edge": 640,
        "counts": {k: len(v) for k, v in groups.items()},
        "train_points": len(pts),
    }
    write(stage / "preparation.json", summary)
    return summary
