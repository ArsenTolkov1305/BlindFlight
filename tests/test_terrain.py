import numpy as np
import pytest

from uahybrid.drift3d import ErrorBudget, trace_polyline
from uahybrid.terrain import HeightMap, synthetic_terrain
from uahybrid.wind import WindField


def ramp():
    # ground rises 1 m per cell along x: z = x / res
    z = np.tile(np.arange(20, dtype=float), (10, 1))
    return HeightMap(z, res_m=10.0)


def test_bilinear_exact_on_ramp():
    hm = ramp()
    assert hm.height_at(0, 0) == pytest.approx(0.0)
    assert hm.height_at(55.0, 33.0) == pytest.approx(5.5)
    assert hm.height_at(190.0, 90.0) == pytest.approx(19.0)  # far corner (edge case)


def test_outside_raises():
    hm = ramp()
    assert not hm.contains(-1, 0)
    with pytest.raises(ValueError):
        hm.height_at(1000, 0)


def test_agl():
    assert ramp().agl((100.0, 20.0, 60.0)) == pytest.approx(50.0)


def test_min_clearance_hits_peak_between_vertices():
    z = np.zeros((40, 40))
    z[20, 20] = 100.0  # a spike at (200, 200)
    hm = HeightMap(z, 10.0)
    flat = (0.0, 200.0, 90.0), (390.0, 200.0, 90.0)
    assert hm.min_clearance(*flat) == pytest.approx(-10.0, abs=1e-6)  # flies INTO the spike
    assert hm.min_clearance((0.0, 100.0, 90.0), (390.0, 100.0, 90.0)) == pytest.approx(90.0)


def test_dilation_covers_position_error():
    z = np.zeros((40, 40))
    z[20, 20] = 100.0
    hm = HeightMap(z, 10.0)
    p = ((0.0, 230.0, 80.0), (390.0, 230.0, 80.0))   # passes 30 m beside the spike
    assert hm.min_clearance(*p) == pytest.approx(80.0)
    assert hm.dilated(40.0).min_clearance(*p) < 0        # 40 m error could put us over it
    assert hm.dilated(20.0).min_clearance(*p) == pytest.approx(80.0)
    assert hm.dilated(0.0) is hm


def test_dilation_never_lowers_ground():
    hm = synthetic_terrain(60, seed=3)
    assert (hm.dilated(60.0).z >= hm.z - 1e-9).all()


def test_synthetic_reproducible_and_scaled():
    a, b = synthetic_terrain(80, seed=1), synthetic_terrain(80, seed=1)
    assert np.array_equal(a.z, b.z)
    assert a.z.max() - a.z.min() == pytest.approx(150.0)
    assert not np.array_equal(a.z, synthetic_terrain(80, seed=2).z)


def test_bad_inputs():
    with pytest.raises(ValueError):
        HeightMap(np.zeros((1, 5)), 1.0)
    with pytest.raises(ValueError):
        HeightMap(np.zeros((5, 5)), 0.0)
    with pytest.raises(ValueError):
        synthetic_terrain(2)


def test_path_clearance_shrinks_with_growing_uncertainty():
    hm = synthetic_terrain(200, 25.0, seed=5)
    z0 = float(hm.z.max()) + 30.0
    pts = [(200.0, 200.0, z0), (2500.0, 200.0, z0), (4800.0, 200.0, z0)]
    wind = WindField(base_enu=(0.0, 0.0, 0.0), shear_mps_per_100m=0.0)
    radii = [r for r, _ in trace_polyline([(x, y, 100.0) for x, y, _ in pts], 18.0, wind,
                                          ErrorBudget())]
    c0 = hm.path_min_clearance(pts, 0.0)
    c1 = hm.path_min_clearance(pts, radii)
    assert c1 <= c0 + 1e-9 and c0 >= 30.0 - 1e-6


def test_path_clearance_validation():
    hm = ramp()
    with pytest.raises(ValueError):
        hm.path_min_clearance([(0.0, 0.0, 10.0)])
    with pytest.raises(ValueError):
        hm.path_min_clearance([(0.0, 0.0, 10.0), (50.0, 0.0, 10.0)], [1.0])


def test_max_slope():
    assert ramp().max_slope_deg() == pytest.approx(np.degrees(np.arctan(0.1)), abs=0.1)