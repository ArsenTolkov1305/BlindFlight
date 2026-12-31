"""Vehicle profiles (airframe, camera, error budget) loaded from YAML."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from uahybrid.drift3d import ErrorBudget


def _is_finite(x: float) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


@dataclass(frozen=True)
class CameraSpec:
    """Downward-looking camera specification."""

    hfov_deg: float
    vfov_deg: float
    mount_pitch_deg: float = -90.0  # -90 = straight down (nadir)
    latency_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("hfov_deg", "vfov_deg"):
            v = getattr(self, name)
            if not _is_finite(v) or not (0.0 < v < 180.0):
                raise ValueError(f"{name} must be finite and in (0, 180) deg, got {v!r}")
        if not _is_finite(self.latency_s) or self.latency_s < 0.0:
            raise ValueError(f"latency_s must be finite and >= 0, got {self.latency_s!r}")

    def half_swath_m(self, agl_m: float, use_min_fov: bool = True) -> float:
        """Half-width of the ground footprint at a given AGL altitude (nadir model).

        ``capture_m = agl * tan(fov / 2)``. By default uses ``min(hfov, vfov)`` so the
        landmark is guaranteed to fit inside the camera frame regardless of heading.
        """
        if not _is_finite(agl_m) or agl_m <= 0.0:
            raise ValueError(f"agl_m must be finite and > 0, got {agl_m!r}")
        fov_deg = min(self.hfov_deg, self.vfov_deg) if use_min_fov else self.hfov_deg
        return agl_m * math.tan(math.radians(fov_deg * 0.5))


@dataclass(frozen=True)
class VehicleProfile:
    """Airframe-independent parameters fed into the planner and runtime."""

    name: str
    kind: str  # "fixed_wing" | "multirotor"
    cruise_airspeed_mps: float
    min_ground_speed_mps: float = 3.0
    max_climb_deg: float = 8.0
    max_descent_deg: float = 8.0
    min_clearance_m: float = 30.0
    layers_agl_m: tuple[float, ...] = (60.0, 100.0, 150.0)
    r_max_m: float = 400.0
    bucket_r_m: float = 20.0
    has_airspeed_sensor: bool = True
    camera: CameraSpec = field(default_factory=lambda: CameraSpec(hfov_deg=70.0, vfov_deg=55.0))
    error_budget: ErrorBudget = field(default_factory=ErrorBudget)

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("profile name must be non-empty")
        if self.kind not in ("fixed_wing", "multirotor"):
            raise ValueError(f"kind must be 'fixed_wing' or 'multirotor', got {self.kind!r}")
        for name in ("cruise_airspeed_mps", "min_ground_speed_mps", "r_max_m", "bucket_r_m"):
            v = getattr(self, name)
            if not _is_finite(v) or v <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {v!r}")
        for name in ("max_climb_deg", "max_descent_deg"):
            v = getattr(self, name)
            if not _is_finite(v) or not (0.0 < v < 90.0):
                raise ValueError(f"{name} must be finite and in (0, 90) deg, got {v!r}")
        if not _is_finite(self.min_clearance_m) or self.min_clearance_m < 0.0:
            raise ValueError(f"min_clearance_m must be finite and >= 0, got {self.min_clearance_m!r}")
        if not self.layers_agl_m or any(not _is_finite(z) or z <= 0.0 for z in self.layers_agl_m):
            raise ValueError("layers_agl_m must be a non-empty sequence of positive finite numbers")

    def capture_m(self, agl_m: float, margin_factor: float = 0.7, use_min_fov: bool = True) -> float:
        """Landmark capture half-width ``capture_m`` from AGL and camera FOV.

        ``margin_factor`` (default 0.7) keeps the landmark away from the frame edge, where it
        cannot be matched and where roll shifts the footprint. 1.0 = the whole nadir footprint.
        """
        if not _is_finite(margin_factor) or not (0.0 < margin_factor <= 1.0):
            raise ValueError(f"margin_factor must be in (0, 1], got {margin_factor!r}")
        return self.camera.half_swath_m(agl_m, use_min_fov=use_min_fov) * margin_factor


def load_profile(path: str | Path) -> VehicleProfile:
    """Load and validate a ``VehicleProfile`` from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"profile YAML must be a mapping, got {type(raw).__name__}")

    cam_raw = raw.get("camera", {})
    if not isinstance(cam_raw, dict):
        raise ValueError("'camera' section must be a mapping")
    camera = CameraSpec(**cam_raw)

    eb_raw = raw.get("error_budget", {})
    if not isinstance(eb_raw, dict):
        raise ValueError("'error_budget' section must be a mapping")
    budget = ErrorBudget(**eb_raw)

    layers = raw.get("layers_agl_m", (60.0, 100.0, 150.0))
    if not isinstance(layers, (list, tuple)):
        raise ValueError("'layers_agl_m' must be a list of numbers")

    return VehicleProfile(
        name=raw["name"],
        kind=raw["kind"],
        cruise_airspeed_mps=raw["cruise_airspeed_mps"],
        min_ground_speed_mps=raw.get("min_ground_speed_mps", 3.0),
        max_climb_deg=raw.get("max_climb_deg", 8.0),
        max_descent_deg=raw.get("max_descent_deg", 8.0),
        min_clearance_m=raw.get("min_clearance_m", 30.0),
        layers_agl_m=tuple(float(z) for z in layers),
        r_max_m=raw.get("r_max_m", 400.0),
        bucket_r_m=raw.get("bucket_r_m", 20.0),
        has_airspeed_sensor=bool(raw.get("has_airspeed_sensor", True)),
        camera=camera,
        error_budget=budget,
    )
