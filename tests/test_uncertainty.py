import math

import numpy as np
import pytest

from uahybrid.drift3d import ErrorBudget, gust_position_var, radius_xy
from uahybrid.uncertainty import (
    K_P9973, AdaptiveModel, CircleModel, EllipseModel, nis_target_after_gate,
)

B = ErrorBudget()
ISO_OFF = ErrorBudget(sigma_heading_deg=B.sigma_heading_deg, airspeed_scale_err=B.airspeed_scale_err,
                      wind_bias_mps=0.0, gust_sigma_mps=0.0, walk_sigma=0.0)


def fly(model, legs, dt=1.0, v=18.0, wind=(0.0, 0.0)):
    """legs: [(heading_rad, seconds)] at air speed v; ground displacement includes the wind."""
    for th, secs in legs:
        for _ in range(int(secs / dt)):
            model.advance((v * math.cos(th) + wind[0]) * dt, (v * math.sin(th) + wind[1]) * dt, dt, wind)


def test_constants():
    assert K_P9973 == pytest.approx(3.4399, abs=1e-3)
    assert 1 - math.exp(-9 / 2) == pytest.approx(0.9889, abs=1e-4)           # old k = 3
    assert nis_target_after_gate(K_P9973) == pytest.approx(0.984, abs=1e-3)


def test_circle_reproduces_legacy_radius_exactly():
    c = CircleModel(B, 1.5)
    c.advance(1200.0, 500.0, 70.0)
    legacy = radius_xy(B, math.hypot(1200.0, 500.0), 70.0, 1.5)
    assert c.radius_xy(k=B.k_sigma) == pytest.approx(legacy, rel=1e-12)


def test_ellipse_straight_leg_closed_form():
    e = EllipseModel(B, 1.5)
    fly(e, [(0.0, 600)])                                  # east, 600 s, calm: A = s = 10800 m
    s, t = 18.0 * 600, 600.0
    iso = 1.5**2 + (B.wind_bias_mps * t) ** 2 + gust_position_var(B.gust_sigma_mps, B.gust_tau_s, t) \
        + B.walk_sigma**2 * s
    p = e.cov()
    assert p[0, 0] == pytest.approx((B.airspeed_scale_err * s) ** 2 + iso, rel=1e-9)             # along
    assert p[1, 1] == pytest.approx((math.radians(B.sigma_heading_deg) * s) ** 2 + iso, rel=1e-9)  # cross
    assert abs(p[0, 1]) < 1e-9


def test_partition_invariance():
    a, b = EllipseModel(B), EllipseModel(B)
    fly(a, [(0.3, 400), (2.0, 300)], dt=1.0)
    fly(b, [(0.3, 400), (2.0, 300)], dt=20.0)
    assert np.allclose(a.cov(), b.cov(), rtol=1e-6)
    c, d = CircleModel(B), CircleModel(B)
    fly(c, [(0.3, 400)], dt=1.0)
    fly(d, [(0.3, 400)], dt=50.0)
    assert c.sigma == pytest.approx(d.sigma, rel=1e-9)


def test_constant_compass_offset_cancels_on_a_loop_but_first_harmonic_adds_on_uturn():
    def hdg_only(w):
        return ErrorBudget(sigma_heading_deg=1.0, airspeed_scale_err=0.0, wind_bias_mps=0.0,
                           gust_sigma_mps=0.0, walk_sigma=0.0), w
    bud, w = hdg_only((1.0, 0.0, 0.0))
    loop = EllipseModel(bud, 0.0, heading_weights=w)
    fly(loop, [(0.0, 100), (math.pi, 100)])                   # out and back
    assert np.trace(loop.cov()) < 1e-6                        # constant offset cancels
    bud, w = hdg_only((0.0, 1.0, 0.0))
    u = EllipseModel(bud, 0.0, heading_weights=w)
    fly(u, [(0.0, 100), (math.pi, 100)])
    one_way = (math.radians(1.0) * 1800.0) ** 2
    assert np.trace(u.cov()) == pytest.approx((2 * math.sqrt(one_way)) ** 2, rel=1e-6)   # 2L, not sqrt2 L
    bud, w = hdg_only((0.0, 0.0, 1.0))
    h2 = EllipseModel(bud, 0.0, heading_weights=w)
    fly(h2, [(0.0, 100), (math.pi, 100)])
    assert np.trace(h2.cov()) < 1e-6                          # 2nd harmonic cancels on a U-turn too


def test_heading_weights_validation():
    with pytest.raises(ValueError):
        EllipseModel(B, heading_weights=(0.5, 0.5, 0.5))


def test_circle_bounds_ellipse_when_no_wind():
    rng = np.random.default_rng(0)
    for _ in range(30):
        e, c = EllipseModel(B, 1.5), CircleModel(B, 1.5)
        for _ in range(4):
            leg = [(rng.uniform(0, 2 * math.pi), rng.uniform(30, 300))]
            fly(e, leg)
            fly(c, leg)
        assert c.radius_xy() >= e.radius_xy() - 1e-9
        assert 0.0 < e.area_ratio_to_circle() <= 1.0


def test_air_distance_circle_exceeds_legacy_in_headwind_and_equals_it_in_calm():
    wind = (-9.0, 0.0)
    legacy, air = CircleModel(B), CircleModel(B, air_distance=True)
    for m in (legacy, air):
        fly(m, [(0.0, 500)], wind=wind)
    assert air.sigma > legacy.sigma
    l2, a2 = CircleModel(B), CircleModel(B, air_distance=True)
    for m in (l2, a2):
        fly(m, [(0.0, 500)])
    assert a2.sigma == pytest.approx(l2.sigma, rel=1e-12)


def test_consistency_gate_uses_fix_noise():
    e = EllipseModel(B, 1.5)
    fly(e, [(0.0, 200)])
    far = 3.0 * e.radius_xy()
    assert not e.consistent((far, 0.0), 5.0)
    assert e.consistent((0.2 * e.radius_xy(), 0.0), 5.0)


# ---------------------------------------------------------------- Monte Carlo coverage
def _truth(rng, b, scale=1.0, T=1800, dt=2.0):
    psi_s = math.radians(b.sigma_heading_deg) * scale
    c = [rng.normal(0, psi_s / math.sqrt(3)) for _ in range(5)]
    eps = rng.normal(0, b.airspeed_scale_err * scale)
    dw = rng.normal(0, b.wind_bias_mps * scale, 2)
    sg, phi = b.gust_sigma_mps * scale, math.exp(-dt / b.gust_tau_s)
    g = rng.normal(0, sg, 2)
    return c, eps, dw, sg, phi, g


def _step(rng, b, st, th, e, scale, dt):
    c, eps, dw, sg, phi, g = st
    u = np.array([18.0 * math.cos(th), 18.0 * math.sin(th)])
    j = np.array([-u[1], u[0]])
    ps = c[0] + c[1] * math.cos(th) + c[2] * math.sin(th) + c[3] * math.cos(2 * th) + c[4] * math.sin(2 * th)
    g[:] = phi * g + math.sqrt(1 - phi * phi) * rng.normal(0, sg, 2)
    e += (eps * u + ps * j + dw + g) * dt + rng.normal(0, b.walk_sigma * scale * math.sqrt(18.0 * dt), 2)
    return u


def test_monte_carlo_coverage_of_ellipse_and_circle():
    rng = np.random.default_rng(11)
    hit_e = hit_c = n = 0
    areas = []
    for _ in range(120):
        st = _truth(rng, B)
        e = np.zeros(2)
        ell, cir = EllipseModel(B, 0.0), CircleModel(B, 0.0)
        th, nxt = rng.uniform(0, 6.28), rng.uniform(60, 300)
        for k in range(900):
            if k * 2.0 >= nxt:
                th += rng.uniform(-math.pi, math.pi)
                nxt += rng.uniform(60, 300)
            u = _step(rng, B, st, th, e, 1.0, 2.0)
            ell.advance(u[0] * 2, u[1] * 2, 2.0)
            cir.advance(u[0] * 2, u[1] * 2, 2.0)
            if (k + 1) % 100 == 0:
                n += 1
                hit_e += ell.mahalanobis2(tuple(e)) <= K_P9973**2
                hit_c += float(np.linalg.norm(e)) <= cir.radius_xy()
                areas.append(ell.area_ratio_to_circle())
    assert hit_e / n >= 0.98 and hit_c / n >= 0.98
    assert float(np.mean(areas)) < 0.97          # tighter than the circle (only modestly for random headings)


def _with_fixes(adaptive, scale, seed, runs=25):
    rng = np.random.default_rng(seed)
    cover = []
    c2s = []
    for _ in range(runs):
        st = _truth(rng, B, scale)
        e = rng.normal(0, 5.0, 2)
        m = EllipseModel(B, 5.0)
        m = AdaptiveModel(m) if adaptive else m
        th, nxt, since = rng.uniform(0, 6.28), rng.uniform(60, 300), 0.0
        for k in range(1500):
            t = k * 4.0
            if t >= nxt:
                th += rng.uniform(-math.pi, math.pi)
                nxt += rng.uniform(60, 300)
            u = _step(rng, B, st, th, e, scale, 4.0)
            m.advance(u[0] * 4, u[1] * 4, 4.0)
            since += 4.0
            if t > 3600 and (k + 1) % 10 == 0:
                cover.append(m.mahalanobis2(tuple(e)) <= K_P9973**2)
            if since >= 400.0:
                since = 0.0
                meas = e + rng.normal(0, 5.0, 2)
                if m.consistent(tuple(meas), 5.0):
                    if adaptive:
                        m.accept(tuple(meas), 5.0)
                    else:
                        m.reset(5.0)
                    e = rng.normal(0, 5.0, 2)
                elif adaptive:
                    m.note_rejected()
        if adaptive:
            c2s.append(m.c2)
    return float(np.mean(cover)), (float(np.mean(c2s)) if c2s else 1.0)


def test_adaptive_restores_coverage_when_prior_is_mildly_optimistic():
    static, _ = _with_fixes(False, 1.3, seed=4)
    adaptive, c2 = _with_fixes(True, 1.3, seed=4)
    assert static < 0.97                      # the optimistic prior really does under-cover
    assert adaptive > static + 0.005
    assert c2 > 1.0


def test_adaptive_correct_prior_does_not_inflate_much():
    _, c2 = _with_fixes(True, 1.0, seed=6)
    assert 1.0 <= c2 < 1.6


# ---------------------------------------------------------------- adaptive unit behaviour
def _aged_model():
    m = AdaptiveModel(EllipseModel(B, 1.5))
    fly(m, [(0.0, 300)])
    return m


def test_adaptive_never_below_floor_and_grows_on_big_residuals():
    m = _aged_model()
    for _ in range(50):
        m.accept((0.0, 0.0), 1.5)                  # zero residual: wants to shrink
        fly(m, [(0.0, 300)])
    assert m.c2 == pytest.approx(1.0)              # c_min = 1.0
    c0 = m.c2
    for _ in range(5):
        r = 0.9 * m.radius_xy() / math.sqrt(m.c2)  # large but gate-passing residual (cross-track)
        m.accept((0.0, r), 1.5)
        fly(m, [(0.0, 300)])
    assert m.c2 > c0


def test_adaptive_step_is_rate_limited():
    m = _aged_model()
    m.accept((0.0, 0.99 * m.radius_xy()), 1.5)
    assert m.c2 <= 1.0 + 0.10 + 1e-12


def test_rejected_fix_does_not_change_scale_and_lockout_widens_search_not_gate():
    m = _aged_model()
    c2, r_gate = m.c2, m.radius_xy()
    gate_before = m.consistent((0.0, 2.0 * r_gate), 1.5)
    for i in range(10):
        m.note_rejected()
    assert m.c2 == c2
    assert m.search_scale() == pytest.approx(m.search_max)
    assert m.search_radius_xy() == pytest.approx(m.search_max * r_gate)
    assert m.consistent((0.0, 2.0 * r_gate), 1.5) == gate_before == False  # noqa: E712
    assert m.degraded_suggested
    m.accept((0.0, 0.0), 1.5)
    assert m.fails == 0 and m.search_scale() == 1.0