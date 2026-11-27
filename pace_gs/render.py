"""Render the exact exported SPZ, optionally applying the frozen camera controller."""

import tempfile
from pathlib import Path

from .common import backends, camera_list, fresh, preset, write
from .geometry import view_camera
from .io import codec


def render(spz, cameras, tools, output, isp=None, training=None, names=None, reference_images=None):
    import torch
    from PIL import Image
    from types import SimpleNamespace

    backends()
    from scene import GaussianModel
    from gaussian_renderer import render_fastgs

    order, views = camera_list(cameras)
    selected = order if names is None else names
    score = None
    if reference_images is not None:
        import numpy as np
        from .metrics import ImageMetrics, scene_means

        score = ImageMetrics("cuda")
        refroot = Path(reference_images).resolve()
        values = {}
    if len(set(selected)) != len(selected) or set(selected) - set(order):
        raise ValueError("Invalid view selection")
    if (isp is None) != (training is None):
        raise ValueError("Supply both --isp and --train-cameras, or neither")
    if isp is not None:
        from ppisp import PPISP, PPISPConfig

        t, tv = camera_list(training)
        sensors = {s: i for i, s in enumerate(sorted({tv[n]["camera_id"] for n in t}))}
        if any(views[n]["camera_id"] not in sensors for n in selected):
            raise ValueError("Unseen sensor ID")
        controller = PPISP(len(sensors), len(t), PPISPConfig())
        controller.load_state_dict(torch.load(isp, map_location="cuda", weights_only=True))
        controller.eval()
    rec = preset()
    pipe = SimpleNamespace(**rec["pipeline"])
    bg = torch.zeros(3, device="cuda")
    out = fresh(output)
    with tempfile.TemporaryDirectory(dir=out) as work:
        ply = Path(work) / "decoded.ply"
        codec(tools, "spz_to_ply", spz, ply)
        g = GaussianModel(3, "default")
        g.load_ply(str(ply))
        g.active_sh_degree = 3
    with torch.inference_mode():
        index = []
        for i, name in enumerate(selected):
            cam = view_camera(views[name])
            im = render_fastgs(cam, g, pipe, bg, rec["optimization"]["mult"])["render"]
            hwc = im.permute(1, 2, 0).contiguous()
            if isp is not None:
                hwc = controller(hwc, camera_idx=sensors[views[name]["camera_id"]], frame_idx=None)
            if score is not None:
                leaf = views[name].get("rgb", Path(name).with_suffix(".png").name)
                if Path(leaf).name != leaf:
                    raise ValueError("Reference RGB filenames must be flat")
                with Image.open(refroot / leaf) as reference:
                    gt = (
                        torch.from_numpy(np.asarray(reference.convert("RGB")).copy())
                        .cuda()
                        .permute(2, 0, 1)[None]
                        .float()
                        / 255
                    )
                values[name] = score.score(hwc.permute(2, 0, 1)[None], gt)
            pix = (hwc.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()
            filename = f"{i:04d}.png"
            Image.fromarray(pix).save(out / filename)
            index.append({"image": filename, "camera": name})
    write(out / "views.json", {"appearance": "controller" if isp else "canonical", "images": index})
    if score is not None:
        write(out / "metrics.json", {"per_view": values, "mean": scene_means(values, selected)})
