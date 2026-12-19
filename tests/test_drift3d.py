import math

import pytest

from uahybrid.drift3d import (
    DriftTracker, ErrorBudget, Fix, equivalent_drift_rate, gust_position_var,
    radius_xy, radius_z, sigma_xy, trace_polyline,
)
from uahybrid.wind import WindField


def test_zero_flight_equals_fix_noise():
    assert sigma_xy(ErrorBudget(), 0, 0, 1.5) == pytest.approx(1.5)


def test_monotonic_in_distance_and_time():
    b = ErrorBudget()
    vals = [sigma_xy(b, s, s / 18) for s in (0, 100, 1000, 5000, 20000)]
    assert vals == sorted(vals) and vals[-1] > vals[0]


def test_heading_error_only_is_1p7_percent_per_degree():
    b = ErrorBudget(sigma_heading_deg=1.0, airspeed_scale_err=0, wind_bias_mps=0,
                    gust_sigma_mps=0, walk_sigma=0)
    assert sigma_xy(b, 10_000, 600) == pytest.approx(10_000 * math.radians(1.0), rel=1e-9)
    assert sigma_xy(b, 10_000, 600) == pytest.approx(174.5, abs=0.5)


def test_components_add_in_quadrature():
    only = dict(sigma_heading_deg=0, airspeed_scale_err=0, wind_bias_mps=0, gust_sigma_mps=0, walk_sigma=0)
    a = ErrorBudget(**{**only, "sigma_heading_deg": 1.0})
    c = ErrorBudget(**{**only, "airspeed_scale_err": 0.02})
    both = ErrorBudget(**{**only, "sigma_heading_deg": 1.0, "airspeed_scale_err": 0.02})
    s, t = 5000, 300
    assert sigma_xy(both, s, t) ** 2 == pytest.approx(sigma_xy(a, s, t) ** 2 + sigma_xy(c, s, t) ** 2)


def test_gust_variance_limits():
    # short time: ~ sigma^2 t^2 ; long time: ~ 2 sigma^2 tau t
    assert gust_position_var(1.0, 10.0, 0.1) == pytest.approx(0.01, rel=0.05)
    assert gust_position_var(1.0, 10.0, 1e4) == pytest.approx(2 * 10 * 1e4, rel=0.01)
    assert gust_position_var(1.0, 10.0, 0) == 0.0


def test_realistic_prior_in_field_range():
    # with defaults, 5 km at 18 m/s lands in the 1-3 % band seen in field reports
    r = equivalent_drift_rate(ErrorBudget(k_sigma=1.0), 5000, 18.0)
    assert 0.005 < r < 0.06


def test_vertical_budget():
    b = ErrorBudget()
    assert radius_z(b, 600) > radius_z(b, 0)


def test_tracker_fix_resets_growth():
    tr = DriftTracker()
    tr.advance(5000, 300)
    big = tr.radius_xy
    assert tr.apply_fix(Fix(3.0, 2.0, "landmark"))
    assert tr.radius_xy < big / 10
    assert tr.fixes_applied == 1


def test_inconsistent_fix_rejected_and_state_kept():
    tr = DriftTracker()
    tr.advance(1000, 60)
    before = (tr.s_m, tr.t_s, tr.radius_xy)
    assert not tr.apply_fix(Fix(1.5, 2.5), offset_xy_m=5000.0)  # spoof-like jump
    assert (tr.s_m, tr.t_s, tr.radius_xy) == before
    assert tr.fixes_rejected == 1
    assert tr.apply_fix(Fix(1.5, 2.5), offset_xy_m=0.5 * tr.radius_xy)


def test_negative_inputs_rejected():
    with pytest.raises(ValueError):
        DriftTracker().advance(-1, 0)
    with pytest.raises(ValueError):
        ErrorBudget(gust_tau_s=0)
    with pytest.raises(ValueError):
        ErrorBudget(wind_bias_mps=-1)


def test_trace_polyline_grows_then_landmark_resets():
    wind = WindField(base_enu=(0.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    pts = [(0.0, 0.0, 100.0), (2000.0, 0.0, 100.0), (4000.0, 0.0, 100.0), (6000.0, 0.0, 100.0)]
    plain = trace_polyline(pts, 18.0, wind)
    with_fix = trace_polyline(pts, 18.0, wind, fixes={2: Fix(3.0, 2.0, "landmark")})
    assert plain[1][0] > plain[0][0] and plain[3][0] > plain[2][0]
    assert with_fix[2][0] < plain[2][0] / 5
    assert with_fix[3][0] < plain[3][0]


def test_headwind_takes_longer_so_more_wind_error():
    calm = WindField(base_enu=(0.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    head = WindField(base_enu=(-10.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    pts = [(0.0, 0.0, 100.0), (3000.0, 0.0, 100.0)]
    assert trace_polyline(pts, 18.0, head)[1][0] > trace_polyline(pts, 18.0, calm)[1][0]


def test_unflyable_leg_raises():
    gale = WindField(base_enu=(-30.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    with pytest.raises(ValueError):
        trace_polyline([(0.0, 0.0, 50.0), (1000.0, 0.0, 50.0)], 18.0, gale)


def test_radius_scales_with_k():
    b1, b3 = ErrorBudget(k_sigma=1.0), ErrorBudget(k_sigma=3.0)
    assert radius_xy(b3, 1000, 60) == pytest.approx(3 * radius_xy(b1, 1000, 60))