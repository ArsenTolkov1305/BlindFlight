from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from uahybrid.vision.calib import (  # noqa: E402
    CameraCalibration,
    calibrate_from_points,
    chessboard_object_points,
)


def test_synthetic_chessboard_recovers_k_under_1pct(tmp_path: Path):
    rng = np.random.default_rng(42)
    image_size = (640, 480)
    k_true = np.array(
        [[520.0, 0.0, 320.0], [0.0, 515.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_true = np.array([-0.12, 0.04, 0.001, -0.001, 0.0], dtype=np.float64)

    pattern_size = (9, 6)
    obj = chessboard_object_points(pattern_size, square_size_m=0.05)

    obj_pts, img_pts = [], []
    for _ in range(12):
        rvec = rng.uniform(-0.4, 0.4, size=(3, 1))
        tvec = np.array(
            [[rng.uniform(-0.15, 0.15)], [rng.uniform(-0.10, 0.10)], [rng.uniform(0.6, 1.0)]]
        )
        proj, _ = cv2.projectPoints(obj, rvec, tvec, k_true, dist_true)
        proj = proj.reshape(-1, 2) + rng.normal(0.0, 0.15, size=(obj.shape[0], 2))
        obj_pts.append(obj)
        img_pts.append(proj.astype(np.float32))

    calib = calibrate_from_points(obj_pts, img_pts, image_size)

    assert calib.fx == pytest.approx(k_true[0, 0], rel=0.01)
    assert calib.fy == pytest.approx(k_true[1, 1], rel=0.01)
    assert calib.cx == pytest.approx(k_true[0, 2], rel=0.01)
    assert calib.cy == pytest.approx(k_true[1, 2], rel=0.01)
    assert calib.reproj_error_px < 1.0

    out_yaml = tmp_path / "camera.yaml"
    calib.save_yaml(out_yaml)
    loaded = CameraCalibration.load_yaml(out_yaml)
    assert loaded.image_size == image_size
    assert loaded.hfov_deg == pytest.approx(calib.hfov_deg)
    assert np.allclose(loaded.camera_matrix, calib.camera_matrix)