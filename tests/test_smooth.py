import math

import numpy as np
import pytest

from uahybrid.smooth import simplify, smooth_path, turn_radius
from uahybrid.terrain import HeightMap


def test_turn_radius_values():
    assert turn_radius(18.0, 30.0) == pytest.approx(57.2, abs=0.2)
    assert turn_radius(18.0, 45.0) == pytest.approx(33.0, abs=0.2)
    with pytest.raises(ValueError):
        turn_radius(18.0, 0.0)
    with pytest.raises(ValueError):
        turn_radius(0.0, 30.0)


def test_simplify_removes_collinear():
    pts = [(float(i) * 25, 0.0, 100.0) for i in range(10)] + [(225.0, 25.0 * j, 100.0) for j in range(1, 6)]
    s, r = simplify(pts, [1.0] * len(pts), 1.0)
    assert len(s) == 3 and len(r) == 3
    assert s[0] == pts[0] and s[-1] == pts[-1]


def test_straight_path_unchanged():
    pts = [(0.0, 0.0, 100.0), (500.0, 0.0, 100.0)]
    sp = smooth_path(pts, [5.0, 20.0], 18.0, 30.0)
    assert sp.ok and sp.points[0] == pts[0] and sp.points[-1][:2] == (500.0, 0.0)
    assert sp.max_wind_margin_m == 0.0


def test_corner_is_rounded_with_right_radius_and_tangent():
    R = turn_radius(18.0, 30.0)
    pts = [(0.0, 0.0, 100.0), (500.0, 0.0, 100.0), (500.0, 500.0, 100.0)]
    sp = smooth_path(pts, [5.0] * 3, 18.0, 30.0, step_m=5.0)
    assert sp.ok
    # 90 deg corner: farthest approach to the sharp corner = R*(sqrt2 - 1) from the vertex... check distance
    dmin = min(math.hypot(p[0] - 500.0, p[1] - 0.0) for p in sp.points)
    assert dmin == pytest.approx(R * (math.sqrt(2) - 1), rel=0.03)
    # all arc points lie on a circle of radius R around one centre
    arc = [p for p in sp.points if p[0] > 500 - R - 1 and p[1] < R + 1 and not (p[1] < 1e-6 or p[0] > 500 - 1e-6)]
    assert len(arc) > 5
    cx, cy = 500.0 - R, R
    assert all(abs(math.hypot(p[0] - cx, p[1] - cy) - R) < 0.5 for p in arc)


def test_short_leg_is_reported():
    pts = [(0.0, 0.0, 100.0), (100.0, 0.0, 100.0), (100.0, 100.0, 100.0)]  # legs 100 m, R~57 -> T=57
    sp = smooth_path(pts, [5.0] * 3, 18.0, 30.0)
    assert sp.ok                         # 57 <= 100
    sp2 = smooth_path(pts, [5.0] * 3, 18.0, 15.0, max_simplify_tol_m=10.0)   # larger R (~121 m) -> T=121 > 100
    assert not sp2.ok and "too short" in sp2.reason


def test_wind_adds_margin_only_on_arcs():
    pts = [(0.0, 0.0, 100.0), (500.0, 0.0, 100.0), (500.0, 500.0, 100.0)]
    calm = smooth_path(pts, [5.0] * 3, 18.0, 30.0)
    windy = smooth_path(pts, [5.0] * 3, 18.0, 30.0, wind_xy=(8.0, 0.0))
    assert calm.max_wind_margin_m == 0.0 and windy.max_wind_margin_m > 0
    R = turn_radius(18.0, 30.0)
    assert windy.max_wind_margin_m == pytest.approx(8.0 * R * (math.pi / 2) / 18.0, rel=1e-6)
    assert max(windy.radii_m) > max(calm.radii_m)
    assert min(windy.radii_m) == pytest.approx(min(calm.radii_m))


def test_clearance_recheck_catches_corner_cutting():
    z = np.full((60, 60), 100.0)
    z[5, 39] = 170.0             # one-cell hill at (975, 125), just inside the corner at (1000, 100)
    hm = HeightMap(z, 25.0)
    pts = [(100.0, 100.0, 140.0), (1000.0, 100.0, 140.0), (1000.0, 1000.0, 140.0)]
    assert hm.path_min_clearance(pts, 5.0) >= 30.0          # the sharp polyline is fine ...
    sp = smooth_path(pts, [5.0] * 3, 18.0, 30.0, terrain=hm, min_clearance_m=30.0)
    assert not sp.ok and "clearance" in sp.reason           # ... the arc cuts the corner into the hill
    flat = HeightMap(np.full((60, 60), 100.0), 25.0)
    ok = smooth_path(pts, [5.0] * 3, 18.0, 30.0, terrain=flat, min_clearance_m=30.0)
    assert ok.ok and ok.clearance_m == pytest.approx(40.0)


def test_reversal_and_bad_input():
    back = [(0.0, 0.0, 100.0), (500.0, 0.0, 100.0), (0.0, 0.0, 100.0)]
    assert not smooth_path(back, [1.0] * 3, 18.0, 30.0).ok
    with pytest.raises(ValueError):
        smooth_path([(0.0, 0.0, 100.0)], [1.0], 18.0, 30.0)
    with pytest.raises(ValueError):
        simplify([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], [1.0], 1.0)

def test_grid_zigzag_is_simplified_until_it_fits():
    # staircase like a grid path: 25 m steps, far shorter than two tangent lengths (R~57 m)
    pts = [(25.0 * k, 25.0 * (k // 2), 100.0) for k in range(40)]
    sp = smooth_path(pts, [5.0] * len(pts), 18.0, 30.0)
    assert sp.ok, sp.reason
    assert sp.points[0][:2] == (0.0, 0.0)


def test_unfixable_leg_still_reported_when_tolerance_capped():
    pts = [(0.0, 0.0, 100.0), (30.0, 0.0, 100.0), (30.0, 30.0, 100.0), (60.0, 30.0, 100.0),
           (60.0, 60.0, 100.0)]
    sp = smooth_path(pts, [5.0] * 5, 18.0, 30.0, simplify_tol_m=1.0, max_simplify_tol_m=1.0)
    assert not sp.ok and "too short" in sp.reason
