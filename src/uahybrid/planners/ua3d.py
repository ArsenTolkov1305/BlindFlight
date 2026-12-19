"""3D uncertainty-aware planner on a 2.5D terrain (goal "B": most certain route, bounded length).

Pieces it combines:
    wind.py     ground speed on every edge (wind triangle); edges that cannot be flown are skipped
    drift3d.py  position-uncertainty radius that grows with distance/time since the last fix
    terrain.py  AGL clearance against the highest ground within that radius (dilated map)
    landmarks   a visible landmark resets the growth if it is certainly inside the camera swath

Search space: horizontal grid cell (i, j) x AGL layer k x "fix state" x radius bucket.
Altitude is flown in AGL layers (z_msl = ground + layer); climb/descent gradient is limited.

Two phases:
    1. shortest feasible route (lam = 0)           -> length L0
    2. most certain route with length <= (1+slack) * L0

Phase 2 is a heuristic, not a proof of optimality: the length bound prunes states by a
single scalar (path length) while states are merged by cost.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from uahybrid.drift3d import ErrorBudget, Fix, radius_xy
from uahybrid.terrain import HeightMap
from uahybrid.wind import Vec3, WindField, ground_speed_along

_STEPS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


@dataclass(frozen=True)
class Landmark:
    """A recognisable ground feature. ``capture_m``: half-width of the camera swath there."""

    x: float
    y: float
    capture_m: float
    sigma_xy_m: float = 10.0


@dataclass(frozen=True)
class Plan3DParams:
    airspeed_mps: float = 18.0
    layers_agl_m: tuple[float, ...] = (60.0, 100.0, 150.0)
    min_clearance_m: float = 30.0
    max_climb_deg: float = 8.0
    max_descent_deg: float = 8.0
    bucket_r_m: float = 20.0
    r_max_m: float = 400.0
    lam: float = 0.5
    slack: float = 0.3
    min_ground_speed_mps: float = 3.0
    start_fix: Fix = Fix(1.5, 2.5, "gnss")


@dataclass
class Plan3D:
    points: list[Vec3]                 # (x, y, z_msl)
    radii_m: list[float]               # xy uncertainty radius at each point
    fix_indices: list[int]             # points where a landmark fix was taken
    length_m: float
    time_s: float
    shortest_length_m: float
    stats: dict = field(default_factory=dict)


class _Ctx:
    def __init__(self, terrain: HeightMap, wind: WindField, budget: ErrorBudget,
                 prm: Plan3DParams, landmarks: tuple[Landmark, ...]):
        self.t, self.wind, self.b, self.p = terrain, wind, budget, prm
        ny, nx = terrain.shape
        self.nx, self.ny = nx, ny
        self.margin = np.full((ny, nx), -math.inf)   # capture - distance to landmark (best over all)
        self.lm_sigma = np.full((ny, nx), 10.0)
        xs = terrain.x0 + np.arange(nx) * terrain.res_m
        ys = terrain.y0 + np.arange(ny) * terrain.res_m
        for lm in landmarks:
            d = np.hypot(xs[None, :] - lm.x, ys[:, None] - lm.y)
            m = lm.capture_m - d
            better = m > self.margin
            self.margin = np.where(better, m, self.margin)
            self.lm_sigma = np.where(better, lm.sigma_xy_m, self.lm_sigma)
        self._dil: dict[int, HeightMap] = {}

    def dilated(self, level: int) -> HeightMap:
        if level not in self._dil:
            self._dil[level] = self.t.dilated((level + 1) * self.p.bucket_r_m)
        return self._dil[level]

    def xy(self, i: int, j: int) -> tuple[float, float]:
        return self.t.x0 + i * self.t.res_m, self.t.y0 + j * self.t.res_m


def _search(c: _Ctx, start: tuple[int, int], goal: tuple[int, int], k0: int,
            lam: float, length_cap: float | None, stats: dict):
    p, b, T = c.p, c.b, c.t
    res = T.res_m
    layers = p.layers_agl_m
    tan_up, tan_dn = math.tan(math.radians(p.max_climb_deg)), math.tan(math.radians(p.max_descent_deg))

    def level_of(r: float) -> int:
        return int(r / p.bucket_r_m)

    def ground_ok(dil: HeightMap, i: int, j: int, z: float) -> bool:
        return z - dil.z[j, i] >= p.min_clearance_m

    r0 = radius_xy(b, 0.0, 0.0, p.start_fix.sigma_xy_m)
    if r0 > p.r_max_m:
        return None
    z0 = T.z[start[1], start[0]] + layers[k0]
    if not ground_ok(c.dilated(level_of(r0)), start[0], start[1], z0):
        return None

    key0 = (start[0], start[1], k0, 0, level_of(r0))
    g_best = {key0: 0.0}
    parent: dict[tuple, tuple | None] = {key0: None}
    info = {key0: (start[0], start[1], k0, r0, False, 0.0, 0.0)}
    closed: set = set()

    def h(i: int, j: int) -> float:
        return math.hypot(i - goal[0], j - goal[1]) * res

    # heap: (f, g, i, j, k, f_state, s, t, length, time)
    heap = [(h(*start), 0.0, start[0], start[1], k0, 0, 0.0, 0.0, 0.0, 0.0)]
    while heap:
        _, g, i, j, k, fs, s, t, length, time_s = heapq.heappop(heap)
        r_here = radius_xy(b, s, t, _fix_sigma(c, fs))
        key = (i, j, k, fs, level_of(r_here))
        if key in closed or g > g_best.get(key, math.inf) + 1e-9:
            continue
        if (i, j) == goal:
            return key, parent, info
        closed.add(key)
        stats["expanded"] = len(closed)
        zi = T.z[j, i] + layers[k]
        for dx, dy in _STEPS:
            ni, nj = i + dx, j + dy
            if not (0 <= ni < c.nx and 0 <= nj < c.ny):
                continue
            ds = math.hypot(dx, dy) * res
            for dk in (-1, 0, 1):
                nk = k + dk
                if not (0 <= nk < len(layers)):
                    continue
                zn = T.z[nj, ni] + layers[nk]
                dz = zn - zi
                if dz > tan_up * ds or -dz > tan_dn * ds:
                    continue
                L = math.sqrt(ds * ds + dz * dz)
                dirn = (dx * res / L, dy * res / L, dz / L)
                w = c.wind.mean_at(0.5 * (layers[k] + layers[nk]))
                vg = ground_speed_along(dirn, p.airspeed_mps, w, p.min_ground_speed_mps)
                if vg is None:
                    continue
                s_pre, t_pre = s + L, t + L / vg
                sf = _fix_sigma(c, fs)
                r_pre = radius_xy(b, s_pre, t_pre, sf)
                if r_pre > p.r_max_m:
                    continue
                new_len = length + L
                if length_cap is not None and new_len + math.hypot(ni - goal[0], nj - goal[1]) * res > length_cap + 1e-6:
                    continue
                dil = c.dilated(level_of(r_pre))
                if not (ground_ok(dil, ni, nj, zn) and ground_ok(dil, i, j, zi)):
                    continue
                xm = T.x0 + 0.5 * (i + ni) * res
                ym = T.y0 + 0.5 * (j + nj) * res
                if (dil.height_at(xm, ym) > 0.5 * (zi + zn) - p.min_clearance_m):
                    continue
                fixed = c.margin[nj, ni] >= r_pre and c.margin[nj, ni] > 0
                if fixed:
                    n_fs = 1 + int(math.ceil(c.lm_sigma[nj, ni]))   # sigma (rounded up, m) kept in the state
                    n_s, n_t, r_new = 0.0, 0.0, radius_xy(b, 0.0, 0.0, _fix_sigma(c, n_fs))
                else:
                    n_s, n_t, n_fs, r_new = s_pre, t_pre, fs, r_pre
                nkey = (ni, nj, nk, n_fs, level_of(r_new))
                if nkey in closed:
                    continue
                ng = g + L * (1.0 + lam * r_pre / p.r_max_m)
                if ng < g_best.get(nkey, math.inf):
                    g_best[nkey] = ng
                    parent[nkey] = key
                    info[nkey] = (ni, nj, nk, r_new, bool(fixed), new_len, time_s + L / vg)
                    heapq.heappush(heap, (ng + h(ni, nj), ng, ni, nj, nk, n_fs, n_s, n_t, new_len,
                                          time_s + L / vg))
    return None


def _fix_sigma(c: _Ctx, fs: int) -> float:
    """fs == 0: the start fix; otherwise a landmark fix with sigma = fs - 1 metres."""
    return c.p.start_fix.sigma_xy_m if fs == 0 else float(fs - 1)


def plan_3d(terrain: HeightMap, start_xy: tuple[float, float], goal_xy: tuple[float, float],
            wind: WindField, budget: ErrorBudget = ErrorBudget(),
            params: Plan3DParams = Plan3DParams(), landmarks: tuple[Landmark, ...] = (),
            start_layer: int = 1) -> Plan3D | None:
    """Plan start->goal. Returns ``None`` when no route satisfies clearance, wind and r_max."""
    if not 0 <= start_layer < len(params.layers_agl_m):
        raise ValueError("start_layer out of range")
    for name, (x, y) in (("start", start_xy), ("goal", goal_xy)):
        if not terrain.contains(x, y):
            raise ValueError(f"{name} is outside the terrain map")
    cell = lambda xy: (int(round((xy[0] - terrain.x0) / terrain.res_m)),  # noqa: E731
                       int(round((xy[1] - terrain.y0) / terrain.res_m)))
    s_c, g_c = cell(start_xy), cell(goal_xy)
    ctx = _Ctx(terrain, wind, budget, params, landmarks)

    st_a: dict = {}
    short = _search(ctx, s_c, g_c, start_layer, 0.0, None, st_a)
    if short is None:
        return None
    L0 = short[2][short[0]][5]
    res = short
    st_b: dict = {}
    if params.lam > 0:
        cap = (1.0 + params.slack) * L0
        better = _search(ctx, s_c, g_c, start_layer, params.lam, cap, st_b)
        if better is not None:
            res = better
    key, parent, info = res
    chain = []
    cur: tuple | None = key
    while cur is not None:
        chain.append(info[cur])
        cur = parent[cur]
    chain.reverse()
    pts = [(terrain.x0 + i * terrain.res_m, terrain.y0 + j * terrain.res_m,
            float(terrain.z[j, i] + params.layers_agl_m[k])) for i, j, k, *_ in chain]
    return Plan3D(
        points=pts,
        radii_m=[float(r) for _, _, _, r, *_ in chain],
        fix_indices=[n for n, e in enumerate(chain) if e[4]],
        length_m=float(chain[-1][5]),
        time_s=float(chain[-1][6]),
        shortest_length_m=float(L0),
        stats={"expanded_phase1": st_a.get("expanded", 0), "expanded_phase2": st_b.get("expanded", 0)},
    )