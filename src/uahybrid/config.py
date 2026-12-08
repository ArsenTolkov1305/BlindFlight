from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Grid3DConfig:
    res_xy_m: float = 30.0
    res_z_m: float = 15.0
    z_min_agl_m: float = 25.0
    z_max_agl_m: float = 400.0


@dataclass(frozen=True)
class VehicleConfig:
    cruise_airspeed_mps: float = 18.0
    min_airspeed_mps: float = 12.0
    max_airspeed_mps: float = 25.0
    max_climb_mps: float = 4.0
    max_descent_mps: float = 5.0
    max_climb_angle_deg: float = 25.0
    max_descent_angle_deg: float = 30.0
    min_clearance_m: float = 15.0


@dataclass(frozen=True)
class WindConfig:
    base_north_mps: float = 4.0
    base_east_mps: float = 2.0
    base_up_mps: float = 0.0
    altitude_shear_per_100m: float = 1.5
    gust_sigma_mps: float = 1.5
    gust_tau_s: float = 8.0


@dataclass(frozen=True)
class Drift3DConfig:
    sigma_gps_xy_m: float = 1.5
    sigma_gps_z_m: float = 2.5
    sigma_beacon_xy_m: float = 3.0
    sigma_beacon_z_m: float = 2.0
    imu_drift_rate_mps: float = 0.25
    distance_drift_rate: float = 0.02
    walk_sigma_xy: float = 0.15
    baro_drift_rate_mps: float = 0.03
    k_sigma: float = 3.0
    r_max_xy_m: float = 120.0
    r_max_z_m: float = 40.0


@dataclass(frozen=True)
class Planner3DConfig:
    lam_uncertainty: float = 0.6
    climb_penalty: float = 1.5
    bucket_r_m: float = 10.0
    margin_m: float = 10.0
    beacon_pass_radius_m: float = 30.0
    replan_trigger_dist_m: float = 150.0


@dataclass(frozen=True)
class Shield3DConfig:
    d_safe_m: float = 25.0
    max_push_m: float = 5.0
    prefer_climb_weight: float = 1.5
    local_window_m: float = 300.0


@dataclass(frozen=True)
class SensorsConfig:
    profile: str = "standard_imu_baro_gnss"
    has_optical_flow: bool = False
    has_lidar_agl: bool = False
    has_airspeed: bool = False


@dataclass(frozen=True)
class EWDetectorConfig:
    window_s: float = 2.0
    sample_hz: float = 5.0
    jam_cn0_threshold_dbhz: float = 28.0
    spoof_innov_chi2_threshold: float = 13.82
    hysteresis_count: int = 3
    model_path: str = "models/ew_detector.joblib"


@dataclass(frozen=True)
class MavlinkConfig:
    connection: str = "udp:127.0.0.1:14550"
    system_id: int = 1
    component_id: int = 191
    rate_hz: float = 5.0
    failsafe_timeout_s: float = 3.0
    mode: str = "GUIDED"


@dataclass(frozen=True)
class AppConfig:
    grid_3d: Grid3DConfig = field(default_factory=Grid3DConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    drift_3d: Drift3DConfig = field(default_factory=Drift3DConfig)
    planner_3d: Planner3DConfig = field(default_factory=Planner3DConfig)
    shield_3d: Shield3DConfig = field(default_factory=Shield3DConfig)
    sensors: SensorsConfig = field(default_factory=SensorsConfig)
    ew_detector: EWDetectorConfig = field(default_factory=EWDetectorConfig)
    mavlink: MavlinkConfig = field(default_factory=MavlinkConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    if not data:
        return cls()
    valid = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - valid
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load AppConfig from a YAML file; defaults to configs/default.yaml if present."""
    if path is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        if not default_path.exists():
            return AppConfig()
        path = default_path
    else:
        path = Path(path)

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")

    section_map = {
        "grid_3d": Grid3DConfig,
        "vehicle": VehicleConfig,
        "wind": WindConfig,
        "drift_3d": Drift3DConfig,
        "planner_3d": Planner3DConfig,
        "shield_3d": Shield3DConfig,
        "sensors": SensorsConfig,
        "ew_detector": EWDetectorConfig,
        "mavlink": MavlinkConfig,
    }
    unknown_sections = set(raw.keys()) - set(section_map.keys())
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {sorted(unknown_sections)}")

    kwargs = {
        name: _merge_dataclass(cls, raw.get(name))
        for name, cls in section_map.items()
    }
    return AppConfig(**kwargs)


def save_config(cfg: AppConfig, path: str | Path) -> None:
    """Serialize AppConfig to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(asdict(cfg), fh, sort_keys=False, allow_unicode=True)
