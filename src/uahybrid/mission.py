"""Mission schema (mission.json), strict validation, and conversion to ua3d.Landmark."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uahybrid.geo import GeoOrigin, lla_to_enu
from uahybrid.planners.ua3d import Landmark
from uahybrid.profile import VehicleProfile


def _check_finite(name: str, val: Any) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ValueError(f"{name} must be a number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return f


def _req(d: dict, key: str, where: str) -> Any:
    if key not in d:
        raise ValueError(f"{where}: missing required key {key!r}")
    return d[key]


def _check_lat_lon(prefix: str, lat: Any, lon: Any) -> tuple[float, float]:
    la = _check_finite(f"{prefix}.lat", lat)
    lo = _check_finite(f"{prefix}.lon", lon)
    if not (-90.0 <= la <= 90.0):
        raise ValueError(f"{prefix}.lat must be in [-90, 90], got {la}")
    if not (-180.0 <= lo <= 180.0):
        raise ValueError(f"{prefix}.lon must be in [-180, 180], got {lo}")
    return la, lo


@dataclass(frozen=True)
class Waypoint:
    lat: float
    lon: float
    alt_agl_m: float
    expected_radius_m: float = 0.0

    def __post_init__(self) -> None:
        _check_lat_lon("waypoint", self.lat, self.lon)
        alt = _check_finite("waypoint.alt_agl_m", self.alt_agl_m)
        if alt <= 0.0:
            raise ValueError(f"waypoint.alt_agl_m must be > 0, got {alt}")
        r = _check_finite("waypoint.expected_radius_m", self.expected_radius_m)
        if r < 0.0:
            raise ValueError(f"waypoint.expected_radius_m must be >= 0, got {r}")


@dataclass(frozen=True)
class MissionLandmark:
    id: str
    lat: float
    lon: float
    sigma_xy_m: float
    ref_image: str | None = None
    capture_m: float | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("landmark.id must be non-empty")
        _check_lat_lon(f"landmark[{self.id}]", self.lat, self.lon)
        sig = _check_finite(f"landmark[{self.id}].sigma_xy_m", self.sigma_xy_m)
        if sig < 0.0:
            raise ValueError(f"landmark[{self.id}].sigma_xy_m must be >= 0, got {sig}")
        if self.capture_m is not None:
            cap = _check_finite(f"landmark[{self.id}].capture_m", self.capture_m)
            if cap <= 0.0:
                raise ValueError(f"landmark[{self.id}].capture_m must be > 0, got {cap}")


@dataclass(frozen=True)
class Mission:
    name: str
    origin: GeoOrigin
    waypoints: tuple[Waypoint, ...]
    landmarks: tuple[MissionLandmark, ...]
    profile_name: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("mission.name must be non-empty")
        _check_lat_lon("mission.origin", self.origin.lat_deg, self.origin.lon_deg)
        _check_finite("mission.origin.alt_msl_m", self.origin.alt_msl_m)
        if len(self.waypoints) < 2:
            raise ValueError(f"mission must have at least 2 waypoints, got {len(self.waypoints)}")
        seen: set[str] = set()
        for lm in self.landmarks:
            if lm.id in seen:
                raise ValueError(f"duplicate landmark id: {lm.id!r}")
            seen.add(lm.id)

    def to_ua3d_landmarks(
        self,
        profile: VehicleProfile,
        agl_m: float | None = None,
        margin_factor: float = 0.7,
    ) -> tuple[Landmark, ...]:
        """Convert mission landmarks to ENU ``ua3d.Landmark`` objects.

        If a landmark does not specify ``capture_m``, it is computed from ``agl_m``
        (default: mean waypoint AGL) and the vehicle's downward camera FOV.
        """
        default_agl = agl_m if agl_m is not None else sum(w.alt_agl_m for w in self.waypoints) / len(self.waypoints)
        out: list[Landmark] = []
        for lm in self.landmarks:
            e, n, _ = lla_to_enu(lm.lat, lm.lon, self.origin.alt_msl_m, self.origin)
            cap = lm.capture_m if lm.capture_m is not None else profile.capture_m(default_agl, margin_factor)
            out.append(Landmark(x=e, y=n, capture_m=cap, sigma_xy_m=lm.sigma_xy_m))
        return tuple(out)


def validate_mission_on_map(
    mission: Mission,
    map_bounds_xy: tuple[float, float, float, float],
) -> None:
    """Ensure all waypoints and landmarks lie inside ``(x_min, x_max, y_min, y_max)`` ENU."""
    x_min, x_max, y_min, y_max = map_bounds_xy
    for idx, wp in enumerate(mission.waypoints):
        e, n, _ = lla_to_enu(wp.lat, wp.lon, mission.origin.alt_msl_m, mission.origin)
        if not (x_min <= e <= x_max and y_min <= n <= y_max):
            raise ValueError(
                f"waypoint[{idx}] ({e:.1f}, {n:.1f}) is outside map bounds "
                f"x=[{x_min:.1f}, {x_max:.1f}], y=[{y_min:.1f}, {y_max:.1f}]"
            )
    for lm in mission.landmarks:
        e, n, _ = lla_to_enu(lm.lat, lm.lon, mission.origin.alt_msl_m, mission.origin)
        if not (x_min <= e <= x_max and y_min <= n <= y_max):
            raise ValueError(
                f"landmark[{lm.id}] ({e:.1f}, {n:.1f}) is outside map bounds "
                f"x=[{x_min:.1f}, {x_max:.1f}], y=[{y_min:.1f}, {y_max:.1f}]"
            )


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


def load_mission(
    path: str | Path,
    map_bounds_xy: tuple[float, float, float, float] | None = None,
) -> Mission:
    """Load and validate ``mission.json``. Rejects NaN/Inf, negative sigma, out-of-map landmarks."""
    text = Path(path).read_text(encoding="utf-8")
    raw = json.loads(text, parse_constant=_reject_non_finite_constant)
    if not isinstance(raw, dict):
        raise ValueError(f"mission JSON must be an object, got {type(raw).__name__}")

    orig_raw = raw.get("origin")
    if not isinstance(orig_raw, dict):
        raise ValueError("mission must contain an 'origin' object with lat/lon")
    origin = GeoOrigin(
        lat_deg=_check_finite("origin.lat", _req(orig_raw, "lat", "origin")),
        lon_deg=_check_finite("origin.lon", _req(orig_raw, "lon", "origin")),
        alt_msl_m=_check_finite("origin.alt_msl_m", orig_raw.get("alt_msl_m", 0.0)),
    )

    wps_raw = raw.get("waypoints")
    if not isinstance(wps_raw, list):
        raise ValueError("mission.waypoints must be a list")
    for i, w in enumerate(wps_raw):
        if not isinstance(w, dict):
            raise ValueError(f"waypoints[{i}] must be an object")
    waypoints = tuple(
        Waypoint(
            lat=_req(w, "lat", f"waypoints[{i}]"),
            lon=_req(w, "lon", f"waypoints[{i}]"),
            alt_agl_m=_req(w, "alt_agl_m", f"waypoints[{i}]"),
            expected_radius_m=w.get("expected_radius_m", 0.0),
        )
        for i, w in enumerate(wps_raw)
    )

    lms_raw = raw.get("landmarks", [])
    if not isinstance(lms_raw, list):
        raise ValueError("mission.landmarks must be a list")
    for i, lm in enumerate(lms_raw):
        if not isinstance(lm, dict):
            raise ValueError(f"landmarks[{i}] must be an object")
    landmarks = tuple(
        MissionLandmark(
            id=str(_req(lm, "id", f"landmarks[{i}]")),
            lat=_req(lm, "lat", f"landmarks[{i}]"),
            lon=_req(lm, "lon", f"landmarks[{i}]"),
            sigma_xy_m=_req(lm, "sigma_xy_m", f"landmarks[{i}]"),
            ref_image=lm.get("ref_image"),
            capture_m=lm.get("capture_m"),
        )
        for i, lm in enumerate(lms_raw)
    )

    mission = Mission(
        name=str(raw.get("name", "")),
        origin=origin,
        waypoints=waypoints,
        landmarks=landmarks,
        profile_name=raw.get("profile"),
    )
    if map_bounds_xy is not None:
        validate_mission_on_map(mission, map_bounds_xy)
    return mission