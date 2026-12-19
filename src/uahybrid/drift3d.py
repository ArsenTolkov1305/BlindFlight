"""Position-uncertainty budget for dead reckoning without GNSS (airspeed + heading + wind).

Instead of one ``drift_rate`` coefficient, the horizontal error is a sum of physical,
independent components, each growing with the DISTANCE ``s`` or TIME ``t`` flown since
the last absolute fix (all in metres / seconds / m/s, ENU):

    heading bias        sigma_psi * s                (cross-track; 1 deg ~ 1.7 % of s)
    airspeed scale      eps_v * s                    (along-track)
    wind-estimate bias  sigma_wb * t                 (frozen wind estimate goes stale)
    gusts (OU process)  sqrt(sigma_g^2 * (2*tau*t - 2*tau^2*(1 - exp(-t/tau))))
    random walk         walk_sigma * sqrt(s)         (per-sqrt-metre, sensor noise)
    fix noise           sigma_fix                    (floor right after a fix)

Components are independent, so the variances add (RSS). Radius = k_sigma * sigma.
A "fix" (GNSS, landmark, beacon) resets the growth: error is measured from the last fix.
Vertical: baro bias + baro drift * t.

Defaults are PLAUSIBLE PRIORS for a CALIBRATED airframe (compass calibrated and away from
wires, ARSPD_RATIO calibrated, wind estimated recently), not measured values. Calibrate them from logs
(virtual GNSS outages on normal flights) before trusting any number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from uahybrid.wind import Vec3, WindField, ground_speed_along


@dataclass(frozen=True)
class ErrorBudget:
    sigma_heading_deg: float = 1.0
    airspeed_scale_err: float = 0.01
    wind_bias_mps: float = 0.3
    gust_sigma_mps: float = 1.0
    gust_tau_s: float = 8.0
    walk_sigma: float = 0.15
    baro_bias_m: float = 2.0
    baro_drift_mps: float = 0.03
    k_sigma: float = 3.0

    def __post_init__(self) -> None:
        if self.gust_tau_s <= 0:
            raise ValueError("gust_tau_s must be > 0")
        for name in ("sigma_heading_deg", "airspeed_scale_err", "wind_bias_mps", "gust_sigma_mps",
                     "walk_sigma", "baro_bias_m", "baro_drift_mps", "k_sigma"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class Fix:
    """An absolute position measurement. ``kind``: 'gnss' | 'landmark' | 'beacon' | ..."""

    sigma_xy_m: float
    sigma_z_m: float
    kind: str = "gnss"


def gust_position_var(sigma_g: float, tau: float, t: float) -> float:
    """Variance of the integral of an OU process (stationary start) over ``t`` seconds."""
    if t <= 0:
        return 0.0
    return sigma_g**2 * (2.0 * tau * t - 2.0 * tau**2 * (1.0 - math.exp(-t / tau)))


def sigma_xy(b: ErrorBudget, s_m: float, t_s: float, sigma_fix_m: float = 0.0) -> float:
    """1-sigma horizontal error after ``s_m`` metres / ``t_s`` seconds since the last fix."""
    s, t = max(0.0, s_m), max(0.0, t_s)
    var = (
        sigma_fix_m**2
        + (math.radians(b.sigma_heading_deg) * s) ** 2
        + (b.airspeed_scale_err * s) ** 2
        + (b.wind_bias_mps * t) ** 2
        + gust_position_var(b.gust_sigma_mps, b.gust_tau_s, t)
        + b.walk_sigma**2 * s
    )
    return math.sqrt(var)


def sigma_z(b: ErrorBudget, t_s: float, sigma_fix_m: float = 0.0) -> float:
    t = max(0.0, t_s)
    return math.sqrt(sigma_fix_m**2 + b.baro_bias_m**2 + (b.baro_drift_mps * t) ** 2)


def radius_xy(b: ErrorBudget, s_m: float, t_s: float, sigma_fix_m: float = 0.0) -> float:
    return b.k_sigma * sigma_xy(b, s_m, t_s, sigma_fix_m)


def radius_z(b: ErrorBudget, t_s: float, sigma_fix_m: float = 0.0) -> float:
    return b.k_sigma * sigma_z(b, t_s, sigma_fix_m)


def equivalent_drift_rate(b: ErrorBudget, s_m: float, v_ground_mps: float) -> float:
    """Old-style ``drift_rate`` (metres of radius per metre flown) equal to this budget at ``s_m``.

    Lets you compare with ``DriftParams.drift_rate`` used by the 2D planner.
    """
    if s_m <= 0 or v_ground_mps <= 0:
        raise ValueError("s_m and v_ground_mps must be > 0")
    return radius_xy(b, s_m, s_m / v_ground_mps) / s_m


@dataclass
class DriftTracker:
    """Running uncertainty since the last fix. Feed it distance/time; hand it fixes."""

    budget: ErrorBudget = field(default_factory=ErrorBudget)
    sigma_fix_xy: float = 1.5
    sigma_fix_z: float = 2.5
    s_m: float = 0.0
    t_s: float = 0.0
    fixes_applied: int = 0
    fixes_rejected: int = 0

    def advance(self, distance_m: float, dt_s: float) -> None:
        if distance_m < 0 or dt_s < 0:
            raise ValueError("distance_m and dt_s must be >= 0")
        self.s_m += distance_m
        self.t_s += dt_s

    @property
    def radius_xy(self) -> float:
        return radius_xy(self.budget, self.s_m, self.t_s, self.sigma_fix_xy)

    @property
    def radius_z(self) -> float:
        return radius_z(self.budget, self.t_s, self.sigma_fix_z)

    def consistent(self, offset_xy_m: float, fix: Fix) -> bool:
        """Is a fix this far from our dead-reckoned position plausible?

        A fix farther than ``radius + k*sigma_fix`` is not explained by drift: treat it
        as suspect (spoofing, bad landmark match) instead of resetting onto it.
        """
        limit = self.radius_xy + self.budget.k_sigma * fix.sigma_xy_m
        return abs(offset_xy_m) <= limit

    def apply_fix(self, fix: Fix, offset_xy_m: float | None = None) -> bool:
        """Reset growth at a fix. If ``offset_xy_m`` is given, gate on consistency first."""
        if offset_xy_m is not None and not self.consistent(offset_xy_m, fix):
            self.fixes_rejected += 1
            return False
        self.sigma_fix_xy, self.sigma_fix_z = fix.sigma_xy_m, fix.sigma_z_m
        self.s_m = self.t_s = 0.0
        self.fixes_applied += 1
        return True


def trace_polyline(
    points_enu: list[Vec3],
    airspeed_mps: float,
    wind: WindField,
    budget: ErrorBudget = ErrorBudget(),
    fixes: dict[int, Fix] | None = None,
    start_fix: Fix = Fix(1.5, 2.5),
    min_ground_speed_mps: float = 1.0,
) -> list[tuple[float, float]]:
    """(radius_xy, radius_z) at every vertex of a path flown at constant airspeed.

    ``fixes`` maps a vertex index to the absolute fix obtained there (e.g. a landmark).
    Ground speed per leg comes from the wind triangle at the leg's mean AGL (z is AGL here).
    Raises ``ValueError`` if a leg cannot be flown against the wind.
    """
    if len(points_enu) < 1:
        raise ValueError("need at least one point")
    fixes = fixes or {}
    tr = DriftTracker(budget, start_fix.sigma_xy_m, start_fix.sigma_z_m)
    out = [(tr.radius_xy, tr.radius_z)]
    for i in range(1, len(points_enu)):
        a, c = points_enu[i - 1], points_enu[i]
        d = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        length = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        if length > 0:
            dirn = (d[0] / length, d[1] / length, d[2] / length)
            vg = ground_speed_along(dirn, airspeed_mps, wind.mean_at(0.5 * (a[2] + c[2])),
                                    min_ground_speed_mps)
            if vg is None:
                raise ValueError(f"leg {i - 1}->{i} not flyable against the wind")
            tr.advance(length, length / vg)
        if i in fixes:
            tr.apply_fix(fixes[i])
        out.append((tr.radius_xy, tr.radius_z))
    return out