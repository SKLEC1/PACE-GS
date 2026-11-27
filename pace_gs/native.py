"""A stronger SPZ-compatible reference: scalar precision + lossless spatial ordering.
All selection uses native source coefficients and exact on-disk bytes, never images.
"""

import struct, time
import numpy as np


PAIRS = ((5, 4), (6, 4), (7, 4), (5, 5), (6, 5), (7, 5), (7, 6))


def morton(x):
    z = np.asarray(x, "f8")
    low = z.min(0)
    span = z.max(0) - low
    xyz = (
        np.floor((z - low) / np.maximum(span, 1e-12) * 65535 + 0.5).clip(0, 65535).astype("uint64")
    )

    def spread(a):
        a = (a | (a << 32)) & np.uint64(0x1F00000000FFFF)
        a = (a | (a << 16)) & np.uint64(0x1F0000FF0000FF)
        a = (a | (a << 8)) & np.uint64(0x100F00F00F00F00F)
        a = (a | (a << 4)) & np.uint64(0x10C30C30C30C30C3)
        return (a | (a << 2)) & np.uint64(0x1249249249249249)

    return np.argsort(
        spread(xyz[:, 0]) | (spread(xyz[:, 1]) << 1) | (spread(xyz[:, 2]) << 2), kind="stable"
    )


def write(st, frames, path):
    head = bytearray(st.head)
    for i, c in enumerate(frames):
        struct.pack_into("<QQ", head, st.toc + 16 * i, len(c), st.lens[i])
    with path.open("xb") as dst:
        dst.write(head)
        for c in frames:
            dst.write(c)


def native(st, stock, isp, full, xyz, out, *, pairs=((5, 4),)):
    """Choose an SPZ-native reference under the stock byte budget."""
    if tuple(pairs) not in (((5, 4),), PAIRS):
        raise ValueError("unknown precision menu")
    t = time.perf_counter()
    n = st.n
    ids = np.arange(n)
    order = morton(xyz)
    if not np.array_equal(np.sort(order), ids):
        raise ArithmeticError("permutation")
    sorted_fixed = []
    for i in range(5):
        if st.lens[i] % n:
            raise ValueError("non-rowwise stream")
        raw = st.unpack(st.frame[i], st.lens[i]).reshape(n, -1)
        sorted_fixed.append(st.compress(raw[order]))
    base = {"original": st.frame[:5], "morton": sorted_fixed}
    cap = stock.stat().st_size + isp
    best = None
    rows = []
    sorted_default = None
    for lo, hi in pairs:
        q = np.empty_like(st.base)
        q[:, :3] = st.quant(full[:, :3], lo)
        q[:, 3:] = st.quant(full[:, 3:], hi)
        default = (lo, hi) == (5, 4)
        if default and not np.array_equal(q, st.base):
            raise ValueError("did not reproduce stock scalar codes")
        err = float(np.mean(np.square((q.astype("f4") - 128.0) / 128.0 - full), dtype="f8"))
        for key in ("original", "morton"):
            last = (
                (st.frame[5] if default else st.code(q, 5))
                if key == "original"
                else st.code(q[order], 5)
            )
            frames = base[key] + [last]
            size = len(st.head) + sum(map(len, frames)) + isp
            row = dict(order=key, sh1_bits=lo, rest_bits=hi, bytes_total=size, coeff_mse=err)
            rows.append(row)
            if key == "morton" and default:
                sorted_default = out / "sorted_default.spz"
                write(st, frames, sorted_default)
            criteria = (err, size, key != "original")
            if size <= cap and (best is None or criteria < best[0]):
                best = (criteria, frames, row)
    if best is None or sorted_default is None:
        raise ValueError("no native control")
    row = best[2]
    if (row["sh1_bits"], row["rest_bits"]) == (5, 4):
        p = stock if row["order"] == "original" else sorted_default
    else:
        p = out / "native_best.spz"
        write(st, best[1], p)
    if p.stat().st_size + isp != row["bytes_total"]:
        raise ValueError("native size")
    return (
        p,
        sorted_default,
        (ids if row["order"] == "original" else order),
        order,
        dict(selected=row, alternatives=rows, native_control_search_s=time.perf_counter() - t),
    )


def meter(st, base_path, isp, out, props):
    rawdc = st.unpack(st.frame[2], st.lens[2]).reshape(-1, 3)
    rawac = st.base[:, :3]
    cap = int(1.01 * (base_path.stat().st_size + isp))
    fixed = len(st.head) + sum(len(st.frame[i]) for i in (0, 1, 3, 4)) + isp
    paths = {}
    stats = {}
    chosen = None
    for arm in ("dc", "round"):
        t = time.perf_counter()
        d1, a1, l1 = props[arm]
        if arm == "dc":
            d0, a0, l0 = rawdc, rawac, np.zeros(st.n, "f4")
        else:
            d0, a0, l0 = chosen
        gain = l0 - l1
        idx = np.flatnonzero(((d1 != d0).any(1) | (a1 != a0).any((1, 2))) & (gain > 0))
        idx = idx[np.argsort(-gain[idx], kind="stable")]

        def prefix(k):
            sel = idx[:k]
            d = d0.copy()
            a = a0.copy()
            d[sel] = d1[sel]
            a[sel] = a1[sel]
            fd = st.frame[2] if np.array_equal(d, rawdc) else st.code(d, 2)
            if np.array_equal(a, rawac):
                fa = st.frame[5]
            else:
                a3 = st.base.copy()
                a3[:, :3] = a
                fa = st.code(a3, 5)
            return fixed + len(fd) + len(fa), fd, fa, d, a

        k = len(idx)
        v = prefix(k)
        probes = 1
        if v[0] > cap:
            hi = k
            lo = 0
            v = prefix(0)
            probes += 1
            if v[0] > cap:
                raise ValueError("fallback over rate")
            for _ in range(8):
                if hi - lo <= 1:
                    break
                mid = (hi + lo) // 2
                z = prefix(mid)
                probes += 1
                if z[0] <= cap:
                    v = z
                    lo = mid
                else:
                    hi = mid
            k = lo
        path = out / (arm + ".spz")
        st.save_many(path, {2: v[1], 5: v[2]})
        paths[arm] = path
        if path.stat().st_size + isp != v[0] or v[0] > cap:
            raise ValueError("delivery budget")
        if arm == "dc":
            lv = l0.copy()
            lv[idx[:k]] = l1[idx[:k]]
            chosen = (v[3], v[4], lv)
        stats[arm] = dict(
            bytes_including_isp=v[0],
            modified_splats=k,
            rate_probes=probes,
            rate_and_pack_s=time.perf_counter() - t,
        )
    return paths, stats
