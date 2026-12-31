"""Camera calibration from chessboard images -> K, distortion, FOV, YAML I/O."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole camera intrinsics and radial-tangential distortion."""

    image_size: tuple[int, int]  # (width, height)
    camera_matrix: np.ndarray    # 3x3 float64
    dist_coeffs: np.ndarray      # (k1, k2, p1, p2, k3, ...)
    reproj_error_px: float

    @property
    def fx(self) -> float:
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.camera_matrix[1, 2])

    @property
    def hfov_deg(self) -> float:
        w, _ = self.image_size
        return math.degrees(2.0 * math.atan(w / (2.0 * self.fx)))

    @property
    def vfov_deg(self) -> float:
        _, h = self.image_size
        return math.degrees(2.0 * math.atan(h / (2.0 * self.fy)))

    def save_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "camera_matrix": self.camera_matrix.astype(float).tolist(),
            "dist_coeffs": self.dist_coeffs.astype(float).ravel().tolist(),
            "reproj_error_px": float(self.reproj_error_px),
            "hfov_deg": float(self.hfov_deg),
            "vfov_deg": float(self.vfov_deg),
        }
        p.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    @classmethod
    def load_yaml(cls, path: str | Path) -> CameraCalibration:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        w, h = int(raw["image_size"][0]), int(raw["image_size"][1])
        k = np.asarray(raw["camera_matrix"], dtype=np.float64)
        d = np.asarray(raw["dist_coeffs"], dtype=np.float64)
        if k.shape != (3, 3):
            raise ValueError(f"camera_matrix must be 3x3, got {k.shape}")
        return cls(
            image_size=(w, h),
            camera_matrix=k,
            dist_coeffs=d,
            reproj_error_px=float(raw["reproj_error_px"]),
        )


def chessboard_object_points(
    pattern_size: tuple[int, int],
    square_size_m: float,
) -> np.ndarray:
    """3-D planar corners (z=0) for a ``(cols, rows)`` inner-corner chessboard."""
    cols, rows = pattern_size
    if cols < 2 or rows < 2:
        raise ValueError(f"pattern_size must be >= (2, 2), got {pattern_size}")
    if not math.isfinite(square_size_m) or square_size_m <= 0.0:
        raise ValueError(f"square_size_m must be finite and > 0, got {square_size_m!r}")
    obj = np.zeros((rows * cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] = grid * float(square_size_m)
    return obj


def calibrate_from_points(
    obj_points: list[np.ndarray],
    img_points: list[np.ndarray],
    image_size: tuple[int, int],
) -> CameraCalibration:
    """Calibrate pinhole intrinsics ``K`` and distortion from matched 3D-2D correspondences."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python is required for camera calibration: pip install opencv-python"
        ) from exc

    if len(obj_points) < 3 or len(obj_points) != len(img_points):
        raise ValueError("need at least 3 matched views of obj_points and img_points")

    rms, k, dist, _, _ = cv2.calibrateCamera(
        [np.asarray(o, dtype=np.float32) for o in obj_points],
        [np.asarray(i, dtype=np.float32) for i in img_points],
        image_size,
        None,
        None,
    )
    return CameraCalibration(
        image_size=image_size,
        camera_matrix=np.asarray(k, dtype=np.float64),
        dist_coeffs=np.asarray(dist, dtype=np.float64).ravel(),
        reproj_error_px=float(rms),
    )


def calibrate_from_images(
    images: list[np.ndarray],
    pattern_size: tuple[int, int],
    square_size_m: float,
) -> CameraCalibration:
    """Detect chessboard corners in grayscale/BGR images and calibrate the camera."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python is required for camera calibration: pip install opencv-python"
        ) from exc

    if not images:
        raise ValueError("images list must be non-empty")

    obj_template = chessboard_object_points(pattern_size, square_size_m)
    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    image_size: tuple[int, int] | None = None

    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        h, w = gray.shape[:2]
        image_size = (w, h)
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found and corners is not None:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(obj_template)
            img_points.append(refined)

    if image_size is None or len(obj_points) < 3:
        raise ValueError(
            f"chessboard detected in only {len(obj_points)} image(s); need at least 3"
        )

    return calibrate_from_points(obj_points, img_points, image_size)