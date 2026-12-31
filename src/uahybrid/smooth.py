"""Path smoothing for a fixed-wing: simplify a grid path and round its corners with arcs.

Turn radius in the AIR frame: R = V^2 / (g * tan(bank)).  With wind the ground track of that
turn is a trochoid, so a symmetric arc can cut the clearance on the downwind side. Instead of
solving the trochoid we add a conservative margin: during an arc of duration ``t = R*theta/V``
the air mass moves the aircraft ``|w| * t`` metres, so that is added to the position-uncertainty
radius on the arc samples. Clearance is then re-checked against the dilated terrain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uahybrid.terrain import HeightMap
from uahybrid.wind import Vec3

G = 9.80665


def turn_radius(airspeed_mps: float, bank_deg: float) -> float:
    if airspeed_mps <= 0 or not 0 < bank_deg < 90:
        raise ValueError("airspeed must be > 0 and bank in (0, 90) degrees")
    return airspeed_mps**2 / (G * math.tan(math.radians(bank_deg)))


def simplify(points: list[Vec3], radii: list[float], tol_m: float) -> tuple[list[Vec3], list[float]]:
    """Douglas-Peucker in the horizontal plane (z of kept points is unchanged)."""
    if len(points) != len(radii):
        raise ValueError("one radius per point required")
    n = len(points)
    if n <= 2:
        return list(points), list(radii)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        ax, ay = points[a][0], points[a][1]
        dx, dy = points[b][0] - ax, points[b][1] - ay
        seg = math.hypot(dx, dy)
        far, far_d = -1, tol_m
        for i in range(a + 1, b):
            px, py = points[i][0] - ax, points[i][1] - ay
            d = math.hypot(px, py) if seg == 0 else abs(px * dy - py * dx) / seg
            if d > far_d:
                far, far_d = i, d
        if far >= 0:
            keep[far] = True
            stack += [(a, far), (far, b)]
    idx = [i for i in range(n) if keep[i]]
    return [points[i] for i in idx], [radii[i] for i in idx]


@dataclass
class SmoothPath:
    points: list[Vec3]
    radii_m: list[float]          # uncertainty radius incl. the wind margin on arcs
    ok: bool                      # clearance satisfied everywhere
    clearance_m: float | None
    max_wind_margin_m: float
    reason: str = ""


def smooth_path(points: list[Vec3], radii: list[float], airspeed_mps: float, bank_deg: float,
                wind_xy: tuple[float, float] = (0.0, 0.0), terrain: HeightMap | None = None,
                min_clearance_m: float = 0.0, step_m: float = 10.0,
                simplify_tol_m: float = 10.0, max_simplify_tol_m: float = 100.0) -> SmoothPath:
    """Round every corner with a tangent arc of radius R(V, bank).

    A grid path zig-zags, so legs between corners are often shorter than the two tangent
    lengths. In that case the simplification tolerance is doubled (up to ``max_simplify_tol_m``)
    and the smoothing retried; the clearance is always re-checked on the final path.
    ``ok`` is False if no tolerance works, or (with ``terrain``) the clearance is violated.
    """
    tol = simplify_tol_m
    while True:
        sp = _smooth_once(points, radii, airspeed_mps, bank_deg, wind_xy, terrain,
                          min_clearance_m, step_m, tol)
        if sp.ok or "too short" not in sp.reason or tol >= max_simplify_tol_m:
            return sp
        tol = min(2.0 * tol, max_simplify_tol_m)


def _smooth_once(points: list[Vec3], radii: list[float], airspeed_mps: float, bank_deg: float,
                 wind_xy: tuple[float, float], terrain: HeightMap | None,
                 min_clearance_m: float, step_m: float, simplify_tol_m: float) -> SmoothPath:
    if len(points) < 2 or len(points) != len(radii):
        raise ValueError("need >= 2 points and one radius per point")
    R = turn_radius(airspeed_mps, bank_deg)
    pts, rad = simplify(points, radii, simplify_tol_m)
    n = len(pts)
    wmag = math.hypot(*wind_xy)

    # unit directions and turn data
    legs = []
    for i in range(n - 1):
        dx, dy = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
        L = math.hypot(dx, dy)
        if L == 0:
            raise ValueError("zero-length leg")
        legs.append((dx / L, dy / L, L))
    T = [0.0] * n                    # tangent length at each vertex
    theta = [0.0] * n
    for i in range(1, n - 1):
        u, v = legs[i - 1], legs[i]
        c = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))
        theta[i] = math.acos(c)
        if theta[i] > 1e-3:
            if theta[i] > math.pi - 1e-3:
                return SmoothPath(list(pts), list(rad), False, None, 0.0, "reversal (180 deg turn)")
            T[i] = R * math.tan(theta[i] / 2)
    for i in range(n - 1):
        if T[i] + T[i + 1] > legs[i][2] + 1e-9:
            return SmoothPath(list(pts), list(rad), False, None, 0.0,
                              f"leg {i} ({legs[i][2]:.0f} m) too short for turn radius {R:.0f} m")

    out: list[Vec3] = [pts[0]]
    out_r: list[float] = [rad[0]]
    max_margin = 0.0

    def lerp3(a: Vec3, b: Vec3, t: float) -> Vec3:
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))

    for i in range(1, n):
        ux, uy, Lu = legs[i - 1]
        start_t = T[i - 1]                       # straight part of leg i-1 runs start_t .. Lu - T[i]
        end_t = Lu - T[i]
        k = max(1, int(math.ceil((end_t - start_t) / step_m)))
        for m in range(1, k + 1):
            s = start_t + (end_t - start_t) * m / k
            if m == k and T[i] == 0.0 and i == n - 1:
                s = Lu
            t = s / Lu
            out.append(lerp3(pts[i - 1], pts[i], t))
            out_r.append(rad[i - 1] + t * (rad[i] - rad[i - 1]))
        if 0 < i < n - 1 and T[i] > 0.0:
            vx, vy, _ = legs[i]
            cross = ux * vy - uy * vx
            sgn = 1.0 if cross > 0 else -1.0     # +1 = left turn
            ax, ay = pts[i][0] - ux * T[i], pts[i][1] - uy * T[i]
            cx, cy = ax - sgn * uy * R, ay + sgn * ux * R
            a0 = math.atan2(ay - cy, ax - cx)
            arc_len = R * theta[i]
            margin = wmag * arc_len / airspeed_mps
            max_margin = max(max_margin, margin)
            ka = max(2, int(math.ceil(arc_len / step_m)))
            for m in range(1, ka + 1):
                f = m / ka
                ang = a0 + sgn * theta[i] * f
                z = pts[i][2]
                out.append((cx + R * math.cos(ang), cy + R * math.sin(ang), z))
                out_r.append(rad[i] + margin)
    if len(out) >= 2 and out[-1][:2] != pts[-1][:2]:
        out.append(pts[-1])
        out_r.append(rad[-1])

    clearance = None
    ok, reason = True, ""
    if terrain is not None:
        try:
            clearance = terrain.path_min_clearance(out, out_r)
        except ValueError as e:
            return SmoothPath(out, out_r, False, None, max_margin, f"outside terrain: {e}")
        if clearance < min_clearance_m:
            ok, reason = False, f"clearance {clearance:.1f} m < {min_clearance_m:.1f} m after smoothing"
    return SmoothPath(out, out_r, ok, clearance, max_margin, reason)