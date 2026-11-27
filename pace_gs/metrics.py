"""Full-frame per-view metrics. Inputs are full sRGB tensors, never display crops/PNGs."""

import math
import torch
import torch.nn.functional as F


class ImageMetrics:
    def __init__(self, device, lpips=None):
        if lpips is None:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

            lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(
                device
            )
        self.lpips = lpips.eval()
        axis = torch.arange(-5, 6, device=device, dtype=torch.float32)
        g = torch.exp(-axis.square() / (2 * 1.5**2))
        g = g / g.sum()
        self.window = (g[:, None] * g[None, :])[None, None].expand(3, 1, 11, 11).contiguous()

    @torch.inference_mode()
    def score(self, pred, gt):
        # BCHW, unclipped linear-sized sRGB prediction, GT converted from PNG bytes to [0,1].
        if (
            pred.shape != gt.shape
            or pred.ndim != 4
            or pred.shape[:2] != (1, 3)
            or min(pred.shape[2:]) < 11
        ):
            raise ValueError("Invalid/mismatched evaluation view")
        if (
            not torch.isfinite(pred).all()
            or not torch.isfinite(gt).all()
            or gt.min() < 0
            or gt.max() > 1
        ):
            raise ValueError("Non-finite prediction or invalid sRGB target")
        a = pred.float().clamp(0, 1)
        b = gt.float()
        mse = (a.double() - b.double()).square().mean().item()
        if mse == 0:
            raise ValueError(
                "Exact RGB identity: inspect camera/render file provenance before scoring"
            )

        def avg(x):
            return F.conv2d(x, self.window, groups=3)

        m, n = avg(a), avg(b)
        v1 = (avg(a * a) - m * m).clamp_min(0)
        v2 = (avg(b * b) - n * n).clamp_min(0)
        cov = avg(a * b) - m * n
        ssim = (
            (
                ((2 * m * n + 0.01**2) * (2 * cov + 0.03**2))
                / ((m * m + n * n + 0.01**2) * (v1 + v2 + 0.03**2))
            )
            .mean()
            .item()
        )
        self.lpips.reset()
        d = float(self.lpips(a, b).item())
        self.lpips.reset()
        result = dict(psnr=-10 * math.log10(mse), ssim=ssim, lpips=d)
        if not all(map(math.isfinite, result.values())):
            raise ValueError("Nonfinite view metric")
        return result


def scene_means(per_view, expected_names):
    if (
        not expected_names
        or len(expected_names) != len(set(expected_names))
        or set(expected_names) != set(per_view)
    ):
        raise ValueError("Scored view IDs do not match the frozen manifest")
    return {
        k: math.fsum(per_view[x][k] for x in expected_names) / len(expected_names)
        for k in ("psnr", "ssim", "lpips")
    }
