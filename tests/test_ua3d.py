import math

import numpy as np
import pytest

from uahybrid.drift3d import ErrorBudget
from uahybrid.planners.ua3d import Landmark, Plan3DParams, plan_3d
from uahybrid.terrain import HeightMap, synthetic_terrain
from uahybrid.wind import WindField

CALM = WindField(base_enu=(0.0, 0.0, 0.0), shear_mps_per_100m=0.0)


def flat(n=60, res=25.0, h=100.0):
    return HeightMap(np.full((n, n), h), res)


def test_flat_calm_is_near_straight():
    hm = flat()
    plan = plan_3d(hm, (100.0, 100.0), (1300.0, 100.0), CALM, ErrorBudget(), Plan3DParams(lam=0.0))
    assert plan is not None
    assert plan.points[0][:2] == (100.0, 100.0) and plan.points[-1][:2] == (1300.0, 100.0)
    assert plan.length_m == pytest.approx(1200.0, rel=0.02)
    assert plan.time_s == pytest.approx(plan.length_m / 18.0, rel=0.05)
    assert plan.radii_m[-1] > plan.radii_m[0]


def test_clearance_respected_with_uncertainty():
    prm = Plan3DParams()
    for seed in range(3):
        hm = synthetic_terrain(60, 25.0, seed=seed, relief_m=120.0, smooth_cells=6.0)
        plan = plan_3d(hm, (100.0, 100.0), (1300.0, 1300.0), CALM, ErrorBudget(), prm)
        assert plan is not None
        c = hm.path_min_clearance(plan.points, plan.radii_m)
        assert c >= prm.min_clearance_m - 1e-6


def test_ridge_forces_detour_through_gap():
    z = np.full((60, 60), 100.0)
    z[:, 28:32] = 600.0            # wall higher than any layer
    z[30:56, 28:32] = 100.0        # gap, 650 m wide (a narrow gap is correctly refused: r_err > gap)
    hm = HeightMap(z, 25.0)
    plan = plan_3d(hm, (100.0, 100.0), (1300.0, 100.0), CALM, ErrorBudget(), Plan3DParams(lam=0.0))
    assert plan is not None
    assert plan.length_m > 1500.0
    cross = [p for p in plan.points if 28 * 25 - 1 <= p[0] <= 31 * 25 + 1]
    assert cross and all(30 * 25 <= p[1] <= 56 * 25 for p in cross)


def test_wall_without_gap_returns_none():
    z = np.full((60, 60), 100.0)
    z[:, 28:32] = 600.0
    assert plan_3d(HeightMap(z, 25.0), (100.0, 100.0), (1300.0, 100.0), CALM) is None


def test_unflyable_wind_returns_none():
    gale = WindField(base_enu=(-40.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    assert plan_3d(flat(), (100.0, 100.0), (1300.0, 100.0), gale) is None


def test_headwind_slower_than_tailwind():
    head = WindField(base_enu=(-8.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    tail = WindField(base_enu=(8.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    a = plan_3d(flat(), (100.0, 100.0), (1300.0, 100.0), head, params=Plan3DParams(lam=0.0))
    b = plan_3d(flat(), (100.0, 100.0), (1300.0, 100.0), tail, params=Plan3DParams(lam=0.0))
    assert a and b and a.time_s > b.time_s


def test_landmark_gives_fix_and_lowers_final_radius_within_slack():
    hm = flat(n=80)
    s, g = (100.0, 600.0), (1800.0, 600.0)
    prm = Plan3DParams(lam=1.0, slack=0.3, r_max_m=600.0)
    base = plan_3d(hm, s, g, CALM, ErrorBudget(), prm)
    lm = (Landmark(x=1000.0, y=650.0, capture_m=300.0, sigma_xy_m=8.0),)
    with_lm = plan_3d(hm, s, g, CALM, ErrorBudget(), prm, landmarks=lm)
    assert base and with_lm
    assert with_lm.fix_indices, "landmark should be used"
    assert max(with_lm.radii_m) < max(base.radii_m)
    assert with_lm.length_m <= (1 + prm.slack) * with_lm.shortest_length_m + 1e-6


def test_landmark_unreachable_when_radius_exceeds_capture():
    hm = flat(n=80)
    far = (Landmark(x=1000.0, y=650.0, capture_m=5.0),)   # tiny swath: r_pre is always larger
    plan = plan_3d(hm, (100.0, 600.0), (1800.0, 600.0), CALM, landmarks=far)
    assert plan is not None and not plan.fix_indices


def test_slack_zero_equals_shortest():
    plan = plan_3d(flat(), (100.0, 100.0), (1300.0, 700.0), CALM, params=Plan3DParams(slack=0.0))
    assert plan is not None
    assert plan.length_m == pytest.approx(plan.shortest_length_m, rel=1e-6)


def test_rmax_too_small_returns_none():
    assert plan_3d(flat(), (100.0, 100.0), (1300.0, 100.0), CALM, params=Plan3DParams(r_max_m=10.0)) is None


def test_bad_inputs():
    with pytest.raises(ValueError):
        plan_3d(flat(), (-100.0, 0.0), (500.0, 500.0), CALM)
    with pytest.raises(ValueError):
        plan_3d(flat(), (100.0, 100.0), (500.0, 500.0), CALM, start_layer=9)


def test_climb_gradient_limit():
    z = np.full((60, 60), 100.0)
    z[:, 30:] = 220.0              # 120 m step up
    hm = HeightMap(z, 25.0)
    prm = Plan3DParams(layers_agl_m=(60.0,), max_climb_deg=8.0, max_descent_deg=8.0, lam=0.0)
    plan = plan_3d(hm, (100.0, 100.0), (1300.0, 100.0), CALM, start_layer=0, params=prm)
    # single layer follows terrain: a 120 m step in one 25 m cell exceeds 8 deg -> no route
    assert plan is None or all(
        abs(b[2] - a[2]) <= math.tan(math.radians(8.0)) * math.hypot(b[0] - a[0], b[1] - a[1]) + 1e-6
        for a, b in zip(plan.points, plan.points[1:]))