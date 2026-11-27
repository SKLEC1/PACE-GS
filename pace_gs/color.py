"""Visibility-weighted low-order color correction on legal SPZ codes."""

import math
import numpy as np
from .geometry import attribute_image, sync


def setgeo(f, g):
    f.g._xyz = g[:, :3].contiguous()
    f.g._opacity = g[:, 3:4].contiguous()
    f.g._scaling = g[:, 4:7].contiguous()
    f.g._rotation = g[:, 7:11].contiguous()


def estimates(f, geo, sh, stream, order, bits):
    import torch
    from utils.sh_utils import eval_sh

    t = sync()
    ordt = torch.as_tensor(order.astype("int64"), device="cuda")
    orig = f.coeff[ordt]
    g0 = torch.as_tensor(f.geom, device="cuda")[ordt]
    n = len(orig)
    setgeo(f, geo)
    f.setsh(sh, 3)
    grp = f.groups["train"]
    names = [grp[i] for i in np.linspace(0, len(grp) - 1, min(16, len(grp)), dtype=int)]
    gram = torch.zeros((n, 3, 4, 4), device="cuda")
    rhs = torch.zeros((n, 3, 4), device="cuda")
    mass = torch.zeros((n, 3), device="cuda")
    for name in names:
        c = f.view_camera(f.vs[name])
        d0 = torch.nn.functional.normalize(g0[:, :3] - c.camera_center, dim=1)
        d1 = torch.nn.functional.normalize(geo[:, :3] - c.camera_center, dim=1)
        ref = (eval_sh(3, orig.transpose(1, 2), d0) + 0.5).clamp_min(0)
        y = eval_sh(3, sh.transpose(1, 2), d1) + 0.5
        colors = torch.full((n, 3), 0.5, device="cuda", requires_grad=True)
        im = attribute_image(c, f.g, f.bg, f.mult, colors)
        w = (
            torch.autograd.grad(im, colors, grad_outputs=torch.ones_like(im))[0]
            .detach()
            .mean(1)
            .clamp_min(0)
        )
        m = w[:, None] * (y > 0)
        Y = eval_sh(1, torch.eye(4, device="cuda")[None].expand(n, -1, -1), d1)
        gram += m[:, :, None, None] * (Y[:, :, None] * Y[:, None, :])[:, None]
        rhs += (m * (ref - y.clamp_min(0)))[:, :, None] * Y[:, None, :]
        mass += m
    cost = sync() - t
    t = sync()
    step = 1 << (8 - bits)
    grid = list(range(0, 256, step))
    grid += [255] if grid[-1] != 255 else []
    levels = torch.tensor(grid, device="cuda", dtype=torch.float32)
    rawdc = torch.tensor(
        stream.unpack(stream.frame[2], stream.lens[2]).reshape(-1, 3).copy(), device="cuda"
    )
    rawac = torch.tensor(stream.base[:, :3, :].transpose(0, 2, 1).copy(), device="cuda")
    chunks = {"dc": [], "round": []}
    for i in range(0, n, 32768):
        sl = slice(i, i + 32768)
        den = mass[sl]
        M = gram[sl] / den.clamp_min(1e-12)[..., None, None] + torch.eye(4, device="cuda") * (
            0.1 / (4 * math.pi)
        )
        v = rhs[sl] / den.clamp_min(1e-12)[..., None]
        opt = torch.linalg.solve(M, v.unsqueeze(-1)).squeeze(-1)
        bas = sh[sl, 1:4, :].transpose(1, 2)
        dcbase = sh[sl, 0, :]

        def candidate(a):
            da = (a.float() - 128.0) / 128.0 - bas
            d = (v[..., 0] - (M[..., 0, 1:] * da).sum(-1)) / M[..., 0, 0]
            q = torch.floor(((dcbase + d) * 0.15 + 0.5) * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
            z = torch.cat((((q.float() / 255.0 - 0.5) / 0.15 - dcbase).unsqueeze(-1), da), dim=-1)
            return ((z * (M @ z.unsqueeze(-1)).squeeze(-1)).sum(-1) - 2 * (v * z).sum(-1), q, a)

        def lower(p, q):
            take = q[0] < p[0]
            return (
                torch.where(take, q[0], p[0]),
                torch.where(take, q[1], p[1]),
                torch.where(take[..., None], q[2], p[2]),
            )

        dc = lower((torch.zeros_like(den), rawdc[sl], rawac[sl]), candidate(rawac[sl]))
        target = 128.0 * (bas + opt[..., 1:]) + 128.0
        idx = torch.searchsorted(levels, target.contiguous()).clamp(0, len(levels) - 1)
        hi = levels[idx]
        lo = levels[(idx - 1).clamp_min(0)]
        au = torch.where((target - lo).abs() <= (target - hi).abs(), lo, hi).to(torch.uint8)
        rd = lower(dc, candidate(au))
        for key, (loss, q, a) in [("dc", dc), ("round", rd)]:
            chunks[key].append(
                (
                    q.cpu().numpy(),
                    a.transpose(1, 2).contiguous().cpu().numpy(),
                    (loss * den).sum(-1).cpu().numpy(),
                )
            )
    out = {k: tuple(np.concatenate(z, axis=0) for z in zip(*rows)) for k, rows in chunks.items()}
    if not all(np.isfinite(z[2]).all() for z in out.values()):
        raise ValueError("nonfinite predicted loss")
    return out, dict(training_poses=names, visibility_and_moments_s=cost, dc_and_round_s=sync() - t)
