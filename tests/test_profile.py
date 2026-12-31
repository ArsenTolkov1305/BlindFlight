import math
from pathlib import Path

import pytest

from uahybrid.profile import CameraSpec, load_profile

ROOT = Path(__file__).resolve().parents[1]


def test_load_builtin_profiles():
    plane = load_profile(ROOT / "configs" / "profiles" / "plane_1kg.yaml")
    quad = load_profile(ROOT / "configs" / "profiles" / "quad_generic.yaml")
    assert plane.kind == "fixed_wing"
    assert plane.has_airspeed_sensor is True
    assert quad.kind == "multirotor"
    assert quad.has_airspeed_sensor is False


def test_capture_m_from_agl_and_fov():
    cam = CameraSpec(hfov_deg=90.0, vfov_deg=60.0)
    # min fov = 60 deg -> tan(30 deg) * 100 m
    assert cam.half_swath_m(100.0) == pytest.approx(100.0 * math.tan(math.radians(30.0)))
    # hfov = 90 deg -> tan(45 deg) * 100 m = 100 m
    assert cam.half_swath_m(100.0, use_min_fov=False) == pytest.approx(100.0)


def test_invalid_camera_and_agl():
    with pytest.raises(ValueError, match="hfov_deg"):
        CameraSpec(hfov_deg=180.0, vfov_deg=60.0)
    with pytest.raises(ValueError, match="agl_m"):
        CameraSpec(hfov_deg=90.0, vfov_deg=60.0).half_swath_m(0.0)