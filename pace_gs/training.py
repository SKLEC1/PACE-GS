"""Fit fast scene geometry and the camera-response model under one 15K budget."""

import random
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .common import backends, camera_list, fresh, preset, write
from .geometry import sync, view_camera


def train(data, cameras, output, seed):
    import torch

    backends()
    from scene import Scene, GaussianModel
    from gaussian_renderer import render_fastgs
    from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras
    from fused_ssim import fused_ssim
    from ppisp import PPISP, PPISPConfig

    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError("Input and output must be separate directories")
    if not (data / "sparse" / "0").is_dir() or not (data / "images").is_dir():
        raise ValueError("Expected a train-only COLMAP scene with images/ and sparse/0/")
    train_names, views = camera_list(cameras)
    if any(max(views[n]["intrinsics"][:2]) > 640 for n in train_names):
        raise ValueError("Prepare images and intrinsics at long edge <=640 before training")
    bystem = {views[n].get("loader_name", Path(n).name.split(".")[0]): n for n in train_names}
    if len(bystem) != len(train_names):
        raise ValueError("Use unique, flat input image names; set loader_name if needed")
    frame = {n: i for i, n in enumerate(train_names)}
    sensor = {s: i for i, s in enumerate(sorted({views[n]["camera_id"] for n in train_names}))}
    output = fresh(output)
    rec = preset()
    config = PPISPConfig(
        controller_activation_ratio=12857.0001 / 15000,
        scheduler_warmup_steps=214,
        scheduler_decay_max_steps=12857,
    )
    opt = SimpleNamespace(**rec["optimization"])
    pipe = SimpleNamespace(**rec["pipeline"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Upstream writes a cached PLY next to the sparse model. Only the working copy is writable.
    with tempfile.TemporaryDirectory(dir=output) as work:
        loader = Path(work) / "input"
        shutil.copytree(data, loader)
        aux = Path(work) / "scene"
        aux.mkdir()
        ds = dict(rec["model"], source_path=str(loader), model_path=str(aux))
        start = sync()
        g = GaussianModel(ds["sh_degree"], opt.optimizer_type)
        scene = Scene(SimpleNamespace(**ds), g)
        g.training_setup(opt)
        cams = scene.getTrainCameras()
        if (
            scene.getTestCameras()
            or len(cams) != len(train_names)
            or {c.image_name for c in cams} != set(bystem)
        ):
            raise ValueError("Train camera set does not match the manifest")
        for c in cams:
            v = views[bystem[c.image_name]]
            fixed = view_camera(v)
            if (c.image_width, c.image_height) != (
                fixed.image_width,
                fixed.image_height,
            ) or not torch.allclose(
                c.world_view_transform, fixed.world_view_transform, rtol=1e-5, atol=1e-5
            ):
                raise ValueError(f"Camera calibration does not match: {c.image_name}")
            c.projection_matrix = fixed.projection_matrix
            c.full_proj_transform = c.world_view_transform @ c.projection_matrix
        isp = PPISP(len(sensor), len(train_names), config)
        optim = isp.create_optimizers()
        schedulers = isp.create_schedulers(optim, 15000)
        if isp._controller_activation_step != 12857:
            raise RuntimeError("Incompatible controller schedule; use the pinned PPISP revision")
    bg = torch.zeros(3, device="cuda")
    stack = []
    joint_start = time.perf_counter()
    controller_start = None
    for i in range(1, 15001):
        if i == 12858:
            torch.cuda.synchronize()
            controller_start = time.perf_counter()
            g.optimizer.zero_grad(set_to_none=True)
            g.shoptimizer.zero_grad(set_to_none=True)
        if not stack:
            stack = cams.copy()
            random.shuffle(stack)
        cam = stack.pop()
        name = bystem[cam.image_name]
        sid = sensor[views[name]["camera_id"]]
        if i <= 12857:
            g.update_learning_rate(i)
            if i in (429, 857, 1286):
                g.oneupSHdegree()
        pkg = render_fastgs(cam, g, pipe, bg, opt.mult)
        raw = pkg["render"]
        target = cam.original_image.cuda()
        corrected = (
            isp(raw.permute(1, 2, 0).contiguous(), camera_idx=sid, frame_idx=frame[name])
            .permute(2, 0, 1)
            .contiguous()
        )
        loss = (1 - opt.lambda_dssim) * torch.abs(corrected - target).mean() + opt.lambda_dssim * (
            1 - fused_ssim(corrected[None], target[None])
        )
        if i <= 12857:
            loss = loss + isp.get_regularization_loss()
        loss.backward()
        with torch.no_grad():
            if i <= 12857:
                radii = pkg["radii"]
                visibility = pkg["visibility_filter"]
                vpts = pkg["viewspace_points"]
                if i < opt.densify_until_iter:
                    g.max_radii2D[visibility] = torch.max(
                        g.max_radii2D[visibility], radii[visibility]
                    )
                    g.add_densification_stats(vpts, visibility)
                    if i > opt.densify_from_iter and i % opt.densification_interval == 0:
                        sampled = sampling_cameras(cams.copy())
                        importance, pruning = compute_gaussian_score_fastgs(
                            sampled, g, pipe, bg, opt, DENSIFY=True
                        )
                        g.densify_and_prune_fastgs(
                            max_screen_size=20 if i > opt.opacity_reset_interval else None,
                            min_opacity=0.005,
                            extent=scene.cameras_extent,
                            radii=radii,
                            args=opt,
                            importance_score=importance,
                            pruning_score=pruning,
                        )
                    if i % opt.opacity_reset_interval == 0:
                        g.reset_opacity()
                if i in (7714, 9000, 10286, 11571):
                    sampled = sampling_cameras(cams.copy())
                    _, pruning = compute_gaussian_score_fastgs(sampled, g, pipe, bg, opt)
                    g.final_prune_fastgs(min_opacity=0.1, pruning_score=pruning)
                if i < 12857:
                    main, sh = (1, 16) if i <= 6429 else (32, 32) if i <= 8571 else (64, 64)
                    if i % main == 0:
                        g.optimizer.step()
                        g.optimizer.zero_grad(set_to_none=True)
                    if i % sh == 0:
                        g.shoptimizer.step()
                        g.shoptimizer.zero_grad(set_to_none=True)
                optim[0].step()
                optim[0].zero_grad(set_to_none=True)
            else:
                optim[1].step()
                optim[1].zero_grad(set_to_none=True)
            schedulers[0].step()

        if i == 1 or i % 500 == 0:
            print(f"{'joint' if i<=12857 else 'controller'}: {i}/15000", flush=True)
    stop = sync()
    g.save_ply(str(output / "model.ply"))
    torch.save(isp.state_dict(), output / "isp.pth")
    end = sync()
    write(output / "train.json", {"order": train_names, "views": views})
    write(
        output / "timing.json",
        {
            "seed": seed,
            "steps": 15000,
            "joint_s": controller_start - joint_start,
            "controller_s": stop - controller_start,
            "fit_loop_s": stop - joint_start,
            "setup_s": joint_start - start,
            "final_save_s": end - stop,
        },
    )
