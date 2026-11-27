"""Degree-three PLY and calibrated cameras; no image pixels are needed for export."""

import math
import time
import numpy as np


def ply(path):
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"].data
    n = len(v)

    def cols(keys):
        return np.stack([v[k] for k in keys], axis=1).astype("<f4", copy=False)

    geo = cols(
        ["x", "y", "z", "opacity"]
        + ["scale_" + str(i) for i in range(3)]
        + ["rot_" + str(i) for i in range(4)]
    )
    sh = np.concatenate(
        (
            cols(["f_dc_" + str(i) for i in range(3)]).reshape(n, 1, 3),
            cols(["f_rest_" + str(i) for i in range(45)]).reshape(n, 3, 15).transpose(0, 2, 1),
        ),
        axis=1,
    ).copy()
    if (
        not np.isfinite(geo[:, [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]]).all()
        or np.isnan(geo[:, 3]).any()
        or not np.isfinite(sh).all()
    ):
        raise RuntimeError("invalid decoded values")
    return geo, sh


def camera_w2c(v):
    q = np.asarray(v["qvec_tvec"], dtype="f8")
    w, x, y, z = q[:4] / np.linalg.norm(q[:4])
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = q[4:]
    return m


def view_camera(v):
    import torch
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix

    W, H, fx, fy, cx, cy = v["intrinsics"]
    fovx = 2 * math.atan(W / (2 * fx))
    fovy = 2 * math.atan(H / (2 * fy))
    P = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy)
    P[0, 2] = 2 * cx / W - 1
    P[1, 2] = 2 * cy / H - 1
    # Check the upstream half-pixel NDC mapping against the actual COLMAP K (even dimensions/offset principal points).
    K = P.numpy().astype("f8")
    rays = np.asarray([[0.0, 0.0, 1.0, 1.0], [0.1, -0.2, 1.1, 1.0], [-0.4, 0.21, 2.3, 1.0]])
    clip = rays @ K.T
    px = (clip[:, :2] / clip[:, 3:4] + 1) * np.asarray([W, H]) / 2
    target = rays[:, :2] / rays[:, 2:3] * np.asarray([fx, fy]) + [cx, cy]
    if np.max(abs(px - target)) > 2e-4:
        raise ValueError("FastGS K does not match common camera")
    w2c = torch.as_tensor(camera_w2c(v).T.copy(), dtype=torch.float32, device="cuda")
    proj = P.T.contiguous().cuda()
    cam = MiniCam(W, H, fovy, fovx, 0.01, 100.0, w2c, w2c @ proj)
    cam.projection_matrix = proj
    return cam


def sync():
    import torch

    torch.cuda.synchronize()
    return time.perf_counter()


def attribute_image(cam, g, bg, mult, colors):
    """Derivative wrt independent splat colors gives their visible pixel mass."""
    import torch
    from diff_gaussian_rasterization_fastgs import GaussianRasterizationSettings, GaussianRasterizer

    height, width = int(cam.image_height), int(cam.image_width)
    settings = GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=math.tan(cam.FoVx / 2),
        tanfovy=math.tan(cam.FoVy / 2),
        bg=bg,
        scale_modifier=1.0,
        viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,
        sh_degree=3,
        campos=cam.camera_center,
        mult=mult,
        prefiltered=False,
        debug=False,
        get_flag=False,
        metric_map=torch.zeros(height * width, dtype=torch.int, device=bg.device),
    )
    image, _, _ = GaussianRasterizer(raster_settings=settings)(
        means3D=g.get_xyz,
        means2D=torch.zeros((g.get_xyz.shape[0], 4), device=bg.device),
        dc=None,
        shs=None,
        colors_precomp=colors,
        opacities=g.get_opacity,
        scales=g.get_scaling,
        rotations=g.get_rotation,
        cov3D_precomp=None,
    )
    return image
