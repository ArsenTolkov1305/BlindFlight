import math

import numpy as np
import pytest

from uahybrid.config import WindConfig, load_config
from uahybrid.wind import (
    GustProcess,
    WindField,
    air_velocity_for_track,
    edge_time_s,
    ground_speed_along,
    total_wind,
)

V = 18.0


def test_no_wind_ground_speed_equals_airspeed():
    for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]:
        assert ground_speed_along(d, V, (0, 0, 0)) == pytest.approx(V)


def test_pure_tailwind_and_headwind():
    assert ground_speed_along((1, 0, 0), V, (5, 0, 0)) == pytest.approx(V + 5)
    assert ground_speed_along((1, 0, 0), V, (-5, 0, 0)) == pytest.approx(V - 5)


def test_pure_crosswind_matches_pythagoras():
    w = 6.0
    assert ground_speed_along((1, 0, 0), V, (0, w, 0)) == pytest.approx(math.sqrt(V * V - w * w))


def test_crosswind_stronger_than_airspeed_is_not_flyable():
    assert ground_speed_along((1, 0, 0), V, (0, V + 1.0, 0)) is None


def test_headwind_equal_or_above_airspeed_is_not_flyable():
    assert ground_speed_along((1, 0, 0), V, (-V, 0, 0)) is None
    assert ground_speed_along((1, 0, 0), V, (-V - 3.0, 0, 0)) is None


def test_slow_headwind_respects_min_ground_speed():
    # V - 17.5 = 0.5 m/s, below the default 1.0 m/s floor
    assert ground_speed_along((1, 0, 0), V, (-17.5, 0, 0)) is None
    assert ground_speed_along((1, 0, 0), V, (-17.5, 0, 0), min_ground_speed_mps=0.1) == pytest.approx(0.5)


def test_triangle_identity_random_cases():
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(500):
        d = rng.normal(size=3)
        w = rng.normal(size=3) * 5.0
        v_g = ground_speed_along(tuple(d), V, tuple(w))
        if v_g is None:
            continue
        va = air_velocity_for_track(tuple(d), V, tuple(w))
        assert np.linalg.norm(va) == pytest.approx(V, rel=1e-9)
        # ground velocity = air velocity + wind must be parallel to d with magnitude v_g
        gv = np.array(va) + w
        assert np.linalg.norm(gv) == pytest.approx(v_g, rel=1e-9)
        assert np.dot(gv, d) / (np.linalg.norm(gv) * np.linalg.norm(d)) == pytest.approx(1.0, abs=1e-9)
        checked += 1
    assert checked > 400


def test_direction_is_normalised_and_zero_direction_rejected():
    a = ground_speed_along((3, 0, 0), V, (2, 0, 0))
    b = ground_speed_along((1, 0, 0), V, (2, 0, 0))
    assert a == pytest.approx(b)
    with pytest.raises(ValueError):
        ground_speed_along((0, 0, 0), V, (1, 0, 0))


def test_edge_time_prefers_tailwind_leg():
    wind = (5.0, 0.0, 0.0)
    t_tail = edge_time_s(1000.0, (1, 0, 0), V, wind)
    t_head = edge_time_s(1000.0, (-1, 0, 0), V, wind)
    assert t_tail == pytest.approx(1000.0 / (V + 5.0))
    assert t_head == pytest.approx(1000.0 / (V - 5.0))
    assert t_tail < t_head
    # wind blowing west at full airspeed: flying east is impossible, flying west is a double-speed tailwind
    assert edge_time_s(1000.0, (1, 0, 0), V, (-V, 0, 0)) is None
    assert edge_time_s(1000.0, (-1, 0, 0), V, (-V, 0, 0)) == pytest.approx(1000.0 / (2 * V))


def test_wind_field_shear_keeps_direction_and_clamps_at_zero():
    f = WindField(base_enu=(3.0, 4.0, 0.5), shear_mps_per_100m=2.0, ref_agl_m=10.0)
    assert f.mean_at(10.0) == pytest.approx((3.0, 4.0, 0.5))
    e, n, u = f.mean_at(110.0)  # speed 5 -> 7
    assert math.hypot(e, n) == pytest.approx(7.0)
    assert e / n == pytest.approx(3.0 / 4.0)
    assert u == pytest.approx(0.5)
    assert f.mean_at(-10_000.0)[:2] == pytest.approx((0.0, 0.0))


def test_wind_field_zero_base_stays_zero():
    f = WindField(base_enu=(0.0, 0.0, 0.0), shear_mps_per_100m=5.0)
    assert f.mean_at(300.0) == (0.0, 0.0, 0.0)


def test_from_config_maps_axes_east_north_up():
    cfg = WindConfig(base_north_mps=4.0, base_east_mps=2.0, base_up_mps=0.3)
    f = WindField.from_config(cfg)
    assert f.base_enu == (2.0, 4.0, 0.3)  # (east, north, up)
    assert WindField.from_config(load_config().wind).base_enu == (2.0, 4.0, 0.0)


def test_gusts_are_deterministic_per_seed():
    a = GustProcess(1.5, 8.0, seed=3)
    b = GustProcess(1.5, 8.0, seed=3)
    assert [a.step(0.2) for _ in range(50)] == [b.step(0.2) for _ in range(50)]
    c = GustProcess(1.5, 8.0, seed=4)
    assert [c.step(0.2) for _ in range(5)] != [GustProcess(1.5, 8.0, seed=3).step(0.2) for _ in range(5)]


def test_gust_statistics_stationary_std_and_correlation_time():
    sigma, tau, dt = 1.5, 8.0, 0.5
    g = GustProcess(sigma, tau, seed=11)
    xs = np.array([g.step(dt) for _ in range(60_000)])
    assert xs[:, 0].std() == pytest.approx(sigma, rel=0.1)
    assert xs[:, 1].std() == pytest.approx(sigma, rel=0.1)
    assert xs[:, 2].std() == pytest.approx(0.5 * sigma, rel=0.1)
    lag = int(round(tau / dt))
    x = xs[:, 0] - xs[:, 0].mean()
    corr = float(np.dot(x[:-lag], x[lag:]) / np.dot(x, x))
    assert corr == pytest.approx(math.exp(-1.0), abs=0.08)


def test_zero_sigma_gives_no_gusts_and_bad_args_rejected():
    g = GustProcess(0.0, 5.0, seed=1)
    assert g.step(1.0) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        GustProcess(1.0, 0.0)
    with pytest.raises(ValueError):
        GustProcess(-1.0, 5.0)
    with pytest.raises(ValueError):
        g.step(-0.1)


def test_total_wind_adds_gust_to_mean():
    f = WindField(base_enu=(2.0, 4.0, 0.0), shear_mps_per_100m=0.0)
    assert total_wind(f, 100.0, (1.0, -1.0, 0.5)) == pytest.approx((3.0, 3.0, 0.5))