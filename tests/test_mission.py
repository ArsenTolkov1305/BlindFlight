import json
import math
from pathlib import Path

import pytest

from uahybrid.mission import load_mission
from uahybrid.profile import load_profile

ROOT = Path(__file__).resolve().parents[1]


def _base_mission() -> dict:
    return {
        "name": "test_flight",
        "profile": "plane_1kg",
        "origin": {"lat": 48.68, "lon": 26.58, "alt_msl_m": 200.0},
        "waypoints": [
            {"lat": 48.680, "lon": 26.580, "alt_agl_m": 100.0, "expected_radius_m": 10.0},
            {"lat": 48.685, "lon": 26.585, "alt_agl_m": 100.0, "expected_radius_m": 80.0},
        ],
        "landmarks": [
            {"id": "lm1", "lat": 48.682, "lon": 26.582, "sigma_xy_m": 8.0, "ref_image": "refs/lm1.png"},
        ],
    }


def _write(tmp_path: Path, data: dict | str) -> Path:
    p = tmp_path / "mission.json"
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return p


def test_valid_mission_and_capture_conversion(tmp_path: Path):
    p = _write(tmp_path, _base_mission())
    m = load_mission(p, map_bounds_xy=(-500.0, 2000.0, -500.0, 2000.0))
    plane = load_profile(ROOT / "configs" / "profiles" / "plane_1kg.yaml")
    lms = m.to_ua3d_landmarks(plane)
    assert len(lms) == 1
    expected_cap = 100.0 * math.tan(math.radians(35.0))  # vfov=70 deg
    assert lms[0].capture_m == pytest.approx(0.7 * expected_cap)  # default margin_factor 0.7
    assert m.to_ua3d_landmarks(plane, margin_factor=1.0)[0].capture_m == pytest.approx(expected_cap)
    assert lms[0].sigma_xy_m == pytest.approx(8.0)


def test_reject_nan(tmp_path: Path):
    text = json.dumps(_base_mission()).replace("26.582", "NaN")
    with pytest.raises(ValueError, match="non-finite"):
        load_mission(_write(tmp_path, text))


def test_reject_negative_sigma(tmp_path: Path):
    data = _base_mission()
    data["landmarks"][0]["sigma_xy_m"] = -1.5
    with pytest.raises(ValueError, match="sigma_xy_m"):
        load_mission(_write(tmp_path, data))


def test_reject_landmark_outside_map(tmp_path: Path):
    data = _base_mission()
    data["landmarks"][0]["lat"] = 48.75  # far north (~7.8 km)
    with pytest.raises(ValueError, match="outside map bounds"):
        load_mission(_write(tmp_path, data), map_bounds_xy=(-500.0, 2000.0, -500.0, 2000.0))


def test_reject_too_few_waypoints(tmp_path: Path):
    data = _base_mission()
    data["waypoints"] = data["waypoints"][:1]
    with pytest.raises(ValueError, match="at least 2 waypoints"):
        load_mission(_write(tmp_path, data))

def test_missing_keys_give_value_error(tmp_path: Path):
    for mutate, key in [
        (lambda d: d["waypoints"][0].pop("lat"), "lat"),
        (lambda d: d["landmarks"][0].pop("sigma_xy_m"), "sigma_xy_m"),
        (lambda d: d["origin"].pop("lon"), "lon"),
    ]:
        data = _base_mission()
        mutate(data)
        with pytest.raises(ValueError, match=key):
            load_mission(_write(tmp_path, data))
