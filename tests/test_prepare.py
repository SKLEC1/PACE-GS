import numpy as np
import pytest
from PIL import Image
from pace_gs.prepare import prepare, load_model
from pace_gs.common import camera_list


def test_train_only_model_excludes_held_out_colors(tmp_path):
    pytest.importorskip("cv2")
    images = tmp_path / "raw"
    images.mkdir()
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    (sparse / "cameras.txt").write_text("1 PINHOLE 16 12 8 8 8 6\n", encoding="ascii")
    rows = []
    for i in range(9):
        # Two held-out red channels should never enter the training point color.
        color = (255, 2, 1) if i in (0, 4, 8) else (13, 25, 37)
        Image.new("RGB", (16, 12), color).save(images / f"frame{i}.png")
        rows.extend([f"{i+1} 1 0 0 0 0 0 0 1 frame{i}.png", "1 1 101"])
    (sparse / "images.txt").write_text("\n".join(rows) + "\n", encoding="ascii")
    (sparse / "points3D.txt").write_text("101 0 0 1 255 0 0 0\n", encoding="ascii")
    out = tmp_path / "prepared"
    result = prepare(images, sparse, out, "by-scene")
    assert result["counts"] == {"train": 6, "val": 1, "test": 2}
    names, _ = camera_list(out / "train.json")
    assert "frame0.png" not in names and "frame4.png" not in names
    tr = out / "train_input" / "sparse" / "0"
    _, view, xyz = load_model(tr)
    assert len(view) == 6 and len(xyz) == 1
    with (tr / "points3D.bin").open("rb") as f:
        import struct

        n, p, x, y, z, r, g, b, err, nt = struct.unpack(
            "<QQ3d3BdQ", f.read(struct.calcsize("<QQ3d3BdQ"))
        )
        assert (r, g, b, nt) == (13, 25, 37, 6)
    assert not (sparse / "points3D.ply").exists()
    assert sorted(p.name for p in (out / "train_input" / "images").iterdir()) == sorted(names)


def test_metrics_use_unrounded_pixels_and_scene_means():
    torch = pytest.importorskip("torch")
    from pace_gs.metrics import ImageMetrics, scene_means

    class Stub(torch.nn.Module):
        def forward(self, a, b):
            return (a - b).abs().mean()

        def reset(self):
            pass

    scorer = ImageMetrics("cpu", Stub())
    b = torch.full((1, 3, 12, 12), 0.4)
    result = scorer.score(b + 0.01, b)
    assert abs(result["psnr"] - 40) < 0.001
    assert np.isclose(scene_means({"v": result}, ["v"])["ssim"], result["ssim"])
    with pytest.raises(ValueError):
        scene_means({"v": result}, ["other"])
