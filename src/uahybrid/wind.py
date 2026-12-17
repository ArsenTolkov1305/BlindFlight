"""Wind model for 3D planning and simulation.

Conventions (same as ``geo.py``): ENU, metres, metres per second.
``wind`` is the velocity of the *air mass* relative to the ground, i.e. the
direction the air moves TO (not the meteorological "from" direction).

Config mapping (``WindConfig``):
    base_north_mps, base_east_mps, base_up_mps  -> mean wind at ``ref_agl_m``
    altitude_shear_per_100m                     -> change of horizontal wind SPEED
                                                   per 100 m of AGL (m/s per 100 m),
                                                   direction is kept
    gust_sigma_mps, gust_tau_s                  -> stationary Gauss-Markov (AR(1)) gusts
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from uahybrid.config import WindConfig

Vec3 = tuple[float, float, float]


def ground_speed_along(
    direction_enu: Vec3,
    airspeed_mps: float,
    wind_enu: Vec3,
    min_ground_speed_mps: float = 1.0,
) -> float | None:
    """Ground speed achievable along ``direction_enu`` at a fixed airspeed (wind triangle).

    Solves ``v_g * d = v_air + W`` with ``|v_air| = V``:

        v_g = W.d + sqrt((W.d)^2 - |W|^2 + V^2)

    Of the two roots the larger one is taken. Returns ``None`` when the edge is
    not flyable: the radicand is negative (crosswind component beats the
    airspeed) or the resulting ground speed is below ``min_ground_speed_mps``
    (headwind eats the whole airspeed).
    """
    dx, dy, dz = direction_enu
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm < 1e-12:
        raise ValueError("direction must be non-zero")
    dx, dy, dz = dx / norm, dy / norm, dz / norm
    wx, wy, wz = wind_enu

    w_dot_d = wx * dx + wy * dy + wz * dz
    w2 = wx * wx + wy * wy + wz * wz
    radicand = w_dot_d * w_dot_d - w2 + airspeed_mps * airspeed_mps
    if radicand < 0.0:
        return None
    v_g = w_dot_d + math.sqrt(radicand)
    if v_g < min_ground_speed_mps:
        return None
    return v_g


def edge_time_s(
    length_m: float,
    direction_enu: Vec3,
    airspeed_mps: float,
    wind_enu: Vec3,
    min_ground_speed_mps: float = 1.0,
) -> float | None:
    """Flight time of an edge of ``length_m`` metres, or ``None`` if not flyable."""
    v_g = ground_speed_along(direction_enu, airspeed_mps, wind_enu, min_ground_speed_mps)
    if v_g is None:
        return None
    return length_m / v_g


def air_velocity_for_track(direction_enu: Vec3, airspeed_mps: float, wind_enu: Vec3) -> Vec3 | None:
    """Air-relative velocity vector needed to track ``direction_enu`` over the ground."""
    v_g = ground_speed_along(direction_enu, airspeed_mps, wind_enu, min_ground_speed_mps=0.0)
    if v_g is None:
        return None
    dx, dy, dz = direction_enu
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    return (v_g * dx / n - wind_enu[0], v_g * dy / n - wind_enu[1], v_g * dz / n - wind_enu[2])


@dataclass(frozen=True)
class WindField:
    """Mean wind with altitude shear (no gusts; see ``GustProcess`` for turbulence)."""

    base_enu: Vec3 = (2.0, 4.0, 0.0)
    shear_mps_per_100m: float = 1.5
    ref_agl_m: float = 10.0

    @classmethod
    def from_config(cls, cfg: WindConfig, ref_agl_m: float = 10.0) -> "WindField":
        return cls(
            base_enu=(cfg.base_east_mps, cfg.base_north_mps, cfg.base_up_mps),
            shear_mps_per_100m=cfg.altitude_shear_per_100m,
            ref_agl_m=ref_agl_m,
        )

    def mean_at(self, agl_m: float) -> Vec3:
        """Mean wind vector at height ``agl_m`` above ground."""
        e, n, u = self.base_enu
        speed = math.hypot(e, n)
        if speed < 1e-9:
            return (e, n, u)
        new_speed = max(0.0, speed + self.shear_mps_per_100m * (agl_m - self.ref_agl_m) / 100.0)
        k = new_speed / speed
        return (e * k, n * k, u)


class GustProcess:
    """Stationary Gauss-Markov gusts: ``x[k+1] = phi*x[k] + sqrt(1-phi^2)*sigma*w``.

    Marginal std of each horizontal component is ``sigma``; the vertical
    component uses ``sigma * vertical_ratio``. Deterministic for a given seed.
    """

    def __init__(
        self,
        sigma_mps: float,
        tau_s: float,
        seed: int | None = 0,
        vertical_ratio: float = 0.5,
    ) -> None:
        if sigma_mps < 0 or tau_s <= 0:
            raise ValueError("sigma_mps must be >= 0 and tau_s > 0")
        self.sigma = sigma_mps
        self.tau = tau_s
        self.scale = np.array([1.0, 1.0, vertical_ratio]) * sigma_mps
        self._rng = np.random.default_rng(seed)
        self._x = self._rng.normal(size=3) * self.scale  # start in the stationary distribution

    @classmethod
    def from_config(cls, cfg: WindConfig, seed: int | None = 0) -> "GustProcess":
        return cls(cfg.gust_sigma_mps, cfg.gust_tau_s, seed=seed)

    def step(self, dt_s: float) -> Vec3:
        if dt_s < 0:
            raise ValueError("dt_s must be >= 0")
        phi = math.exp(-dt_s / self.tau)
        noise = self._rng.normal(size=3) * self.scale
        self._x = phi * self._x + math.sqrt(max(0.0, 1.0 - phi * phi)) * noise
        return (float(self._x[0]), float(self._x[1]), float(self._x[2]))

    @property
    def current(self) -> Vec3:
        return (float(self._x[0]), float(self._x[1]), float(self._x[2]))


def total_wind(field: WindField, agl_m: float, gust: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
    """Mean wind at ``agl_m`` plus a gust sample."""
    mx, my, mz = field.mean_at(agl_m)
    return (mx + gust[0], my + gust[1], mz + gust[2])