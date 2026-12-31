"""Position-uncertainty models with a common interface: circle | ellipse | adaptive.

Conventions: ENU, metres, seconds. ALL sigmas are PER AXIS (one-dimensional 1-sigma of one
Cartesian component), never DRMS/CEP/R95. ``k`` is a Mahalanobis radius: k = 3.44 contains 99.73 %
of a 2-D Gaussian (``K_P9973``); the old "3 sigma" (k = 3.0) contains only 98.9 %.

Error model since the last fix (``A`` = displacement relative to the AIR, ``s`` = ground path length,
``T`` = time, ``J`` = rotation by +90 deg)::

    e = (eps*I + psi(theta)*J) A  -  dw*T  +  gust integral  +  random walk  +  fix noise

    P = eps^2 A A^T                                  airspeed scale error (along-track)
      + sum_k v_k F_k F_k^T                          compass error, heading dependent (cross-track)
      + (sigma_wb^2 T^2 + G(T) + walk^2 s + sigma_fix^2) I     isotropic parts

The compass error is psi(theta) = a0 + a1 cos(th) + b1 sin(th) + a2 cos(2 th) + b2 sin(2 th) with
independent zero-mean coefficients (variance shares ``heading_weights`` = w0, w1, w2, summing to 1;
marginal variance of psi(theta) is ``sigma_heading^2`` at every heading). F_k = integral of
basis_k(theta) * J * dA, accumulated step by step, so the result is INVARIANT to how a path is
split into steps (a straight leg gives sigma_heading * s cross-track however finely it is cut),
a constant offset (w0 = 1) cancels on a closed loop, and a first-harmonic term adds up on a U-turn.

The planner keeps the circle (a scalar state (s, t) is what its dominance rules need).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from uahybrid.drift3d import ErrorBudget, gust_position_var, sigma_xy

P_CONTAIN = 0.9973
K_P9973 = math.sqrt(-2.0 * math.log(1.0 - P_CONTAIN))   # 3.4399 (2-D chi-square quantile)


def nis_target_after_gate(k: float) -> float:
    """E[X | X <= k^2/2] for X ~ Exp(1): expected NIS of a fix that PASSED a Mahalanobis gate k."""
    a = 0.5 * k * k
    return (1.0 - math.exp(-a) * (1.0 + a)) / (1.0 - math.exp(-a))


class UncertaintyModel(Protocol):
    def reset(self, sigma_fix_xy_m: float) -> None: ...
    def advance(self, dx_m: float, dy_m: float, dt_s: float,
                wind_xy_mps: tuple[float, float] = (0.0, 0.0)) -> None: ...
    def cov(self) -> np.ndarray: ...
    def radius_xy(self, k: float = K_P9973) -> float: ...
    def mahalanobis2(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float = 0.0) -> float: ...
    def consistent(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float,
                   k_gate: float = K_P9973) -> bool: ...


def _maha2(p: np.ndarray, e: tuple[float, float], fix_sigma: float) -> float:
    s = p + (fix_sigma**2 + 1e-12) * np.eye(2)
    v = np.array(e, dtype=float)
    return float(v @ np.linalg.solve(s, v))


@dataclass
class CircleModel:
    """Isotropic bound: sigma = ``drift3d.sigma_xy`` (the planner's formula), P = sigma^2 I.

    ``air_distance=False`` reproduces the legacy formula bit for bit (ground path length ``s`` in the
    heading and scale terms). ``True`` uses the air distance, ``|A| path`` (see module notes: with a
    headwind the aircraft covers more air than ground, and the compass error acts on the air path).
    """

    budget: ErrorBudget = field(default_factory=ErrorBudget)
    sigma_fix_xy: float = 1.5
    air_distance: bool = False
    s_m: float = 0.0
    s_air_m: float = 0.0
    t_s: float = 0.0

    def reset(self, sigma_fix_xy_m: float) -> None:
        self.sigma_fix_xy, self.s_m, self.s_air_m, self.t_s = sigma_fix_xy_m, 0.0, 0.0, 0.0

    def advance(self, dx_m: float, dy_m: float, dt_s: float,
                wind_xy_mps: tuple[float, float] = (0.0, 0.0)) -> None:
        self.s_m += math.hypot(dx_m, dy_m)
        self.s_air_m += math.hypot(dx_m - wind_xy_mps[0] * dt_s, dy_m - wind_xy_mps[1] * dt_s)
        self.t_s += dt_s

    @property
    def sigma(self) -> float:
        b = self.budget
        if not self.air_distance:
            return sigma_xy(b, self.s_m, self.t_s, self.sigma_fix_xy)
        # same formula, but heading/scale terms on the air path and walk on the ground path
        var = (self.sigma_fix_xy**2 + (math.radians(b.sigma_heading_deg) * self.s_air_m) ** 2
               + (b.airspeed_scale_err * self.s_air_m) ** 2 + (b.wind_bias_mps * self.t_s) ** 2
               + gust_position_var(b.gust_sigma_mps, b.gust_tau_s, self.t_s) + b.walk_sigma**2 * self.s_m)
        return math.sqrt(var)

    def cov(self) -> np.ndarray:
        return self.sigma**2 * np.eye(2)

    def radius_xy(self, k: float = K_P9973) -> float:
        return k * self.sigma

    def mahalanobis2(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float = 0.0) -> float:
        return _maha2(self.cov(), offset_xy_m, fix_sigma_xy_m)

    def consistent(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float,
                   k_gate: float = K_P9973) -> bool:
        return self.mahalanobis2(offset_xy_m, fix_sigma_xy_m) <= k_gate**2


@dataclass
class EllipseModel:
    """Full 2x2 covariance, see module docstring. Constant-size state: ``A``, five ``F_k``, ``s``, ``T``."""

    budget: ErrorBudget = field(default_factory=ErrorBudget)
    sigma_fix_xy: float = 1.5
    heading_weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    a: np.ndarray = field(default_factory=lambda: np.zeros(2))
    f: np.ndarray = field(default_factory=lambda: np.zeros((5, 2)))
    s_m: float = 0.0
    t_s: float = 0.0

    def __post_init__(self) -> None:
        w = self.heading_weights
        if any(x < 0 for x in w) or abs(sum(w) - 1.0) > 1e-9:
            raise ValueError("heading_weights must be >= 0 and sum to 1")

    def reset(self, sigma_fix_xy_m: float) -> None:
        self.sigma_fix_xy = sigma_fix_xy_m
        self.a = np.zeros(2)
        self.f = np.zeros((5, 2))
        self.s_m = self.t_s = 0.0

    def advance(self, dx_m: float, dy_m: float, dt_s: float,
                wind_xy_mps: tuple[float, float] = (0.0, 0.0)) -> None:
        ax, ay = dx_m - wind_xy_mps[0] * dt_s, dy_m - wind_xy_mps[1] * dt_s   # air displacement
        self.s_m += math.hypot(dx_m, dy_m)
        self.t_s += dt_s
        n = math.hypot(ax, ay)
        if n > 0.0:
            th = math.atan2(ay, ax)
            ja = np.array([-ay, ax])
            basis = (1.0, math.cos(th), math.sin(th), math.cos(2 * th), math.sin(2 * th))
            for k, bk in enumerate(basis):
                self.f[k] += bk * ja
            self.a += (ax, ay)

    def cov(self) -> np.ndarray:
        b = self.budget
        psi2 = math.radians(b.sigma_heading_deg) ** 2
        w0, w1, w2 = self.heading_weights
        va = np.outer(self.a, self.a) * b.airspeed_scale_err**2
        f = self.f
        vh = psi2 * (w0 * np.outer(f[0], f[0]) + w1 * (np.outer(f[1], f[1]) + np.outer(f[2], f[2]))
                     + w2 * (np.outer(f[3], f[3]) + np.outer(f[4], f[4])))
        iso = (self.sigma_fix_xy**2 + (b.wind_bias_mps * self.t_s) ** 2
               + gust_position_var(b.gust_sigma_mps, b.gust_tau_s, self.t_s) + b.walk_sigma**2 * self.s_m)
        return va + vh + iso * np.eye(2)

    def radius_xy(self, k: float = K_P9973) -> float:
        return k * math.sqrt(float(np.linalg.eigvalsh(self.cov())[-1]))

    def mahalanobis2(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float = 0.0) -> float:
        return _maha2(self.cov(), offset_xy_m, fix_sigma_xy_m)

    def consistent(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float,
                   k_gate: float = K_P9973) -> bool:
        return self.mahalanobis2(offset_xy_m, fix_sigma_xy_m) <= k_gate**2

    def area_ratio_to_circle(self, k: float = K_P9973) -> float:
        """Ellipse area / area of the circle with radius ``radius_xy(k)`` (<= 1)."""
        ev = np.linalg.eigvalsh(self.cov())
        return float(math.sqrt(max(ev[0], 0.0) / ev[-1])) if ev[-1] > 0 else 1.0


@dataclass
class AdaptiveModel:
    """Scales an inner model's covariance by ``c^2`` using the residuals of ACCEPTED fixes.

    Update (stochastic approximation, linear in NIS so there is no log-bias):
        NIS = e^T (c^2 P + R)^-1 e / 2,   c^2 <- c^2 * (1 + alpha * (NIS / target - 1))
    ``target`` = E[NIS | passed the gate] (0.984 for k = 3.44), so the gate's own truncation is not
    read as over-estimation. Per fix: at most +10 % up, 3x slower down; c in [c_min, c_max].
    Default c_min = 1.0: only inflates. (c_min < 1 is for ablations: a short calm streak narrows the
    gate and the next gust is rejected.)  Rejected fixes never change c.

    Lock-out guard: ``note_rejected`` / ``note_missed`` count consecutive failures; past
    ``lockout_after`` the SEARCH window (``search_radius_xy``) widens up to ``search_max`` times, while
    the acceptance gate is NOT loosened (otherwise a spoofer could drag the gate open).
    """

    inner: CircleModel | EllipseModel
    alpha: float = 0.1
    c_min: float = 1.0
    c_max: float = 3.0
    up_cap: float = 0.10
    down_div: float = 3.0
    k_gate: float = K_P9973
    lockout_after: int = 3
    search_step: float = 1.25
    search_max: float = 3.0
    c2: float = 1.0
    fails: int = 0
    n_accepted: int = 0

    def reset(self, sigma_fix_xy_m: float) -> None:
        self.inner.reset(sigma_fix_xy_m)

    def advance(self, dx_m: float, dy_m: float, dt_s: float,
                wind_xy_mps: tuple[float, float] = (0.0, 0.0)) -> None:
        self.inner.advance(dx_m, dy_m, dt_s, wind_xy_mps)

    def cov(self) -> np.ndarray:
        return self.c2 * self.inner.cov()

    def radius_xy(self, k: float = K_P9973) -> float:
        return math.sqrt(self.c2) * self.inner.radius_xy(k)

    def mahalanobis2(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float = 0.0) -> float:
        return _maha2(self.cov(), offset_xy_m, fix_sigma_xy_m)

    def consistent(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float,
                   k_gate: float | None = None) -> bool:
        return self.mahalanobis2(offset_xy_m, fix_sigma_xy_m) <= (k_gate or self.k_gate) ** 2

    def search_scale(self) -> float:
        extra = max(0, self.fails - self.lockout_after + 1)
        return min(self.search_max, self.search_step**extra)

    def search_radius_xy(self, k: float = K_P9973) -> float:
        return self.radius_xy(k) * self.search_scale()

    def note_rejected(self) -> None:
        self.fails += 1

    note_missed = note_rejected

    @property
    def degraded_suggested(self) -> bool:
        """True once the search window is saturated: stop auto-widening, hand over to the supervisor."""
        return self.search_scale() >= self.search_max

    def accept(self, offset_xy_m: tuple[float, float], fix_sigma_xy_m: float) -> bool:
        """Call for a fix that the caller's gate accepted. Updates c and starts a new leg."""
        nis = 0.5 * self.mahalanobis2(offset_xy_m, fix_sigma_xy_m)
        target = nis_target_after_gate(self.k_gate)
        step = self.alpha * (nis / target - 1.0)
        step = min(step, self.up_cap) if step > 0 else max(step / self.down_div, -self.up_cap / self.down_div)
        c2 = self.c2 * (1.0 + step)
        self.c2 = min(self.c_max**2, max(self.c_min**2, c2))
        self.fails = 0
        self.n_accepted += 1
        self.inner.reset(fix_sigma_xy_m)
        return True