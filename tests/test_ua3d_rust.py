import math

import pytest

from uahybrid.drift3d import ErrorBudget
from uahybrid.planners import ua3d
from uahybrid.planners.ua3d import Landmark, Plan3DParams, plan_3d
from uahybrid.terrain import synthetic_terrain
from uahybrid.wind import WindField

pytestmark = pytest.mark.skipif(not ua3d.HAVE_RUST, reason="ua_core (Rust) is not built")

WINDS = [WindField(base_enu=(0.0, 0.0, 0.0), shear_mps_per_100m=0.0),
         WindField(base_enu=(3.0, -2.0, 0.0), shear_mps_per_100m=1.5),
         WindField(base_enu=(-7.0, 4.0, 0.0), shear_mps_per_100m=0.5)]


def _same(a, b):
    assert (a is None) == (b is None)
    if a is None:
        return
    assert len(a.points) == len(b.points)
    for p, q in zip(a.points, b.points):
        assert p == pytest.approx(q, abs=1e-6)
    assert a.radii_m == pytest.approx(b.radii_m, abs=1e-6)
    assert a.fix_indices == b.fix_indices
    assert a.length_m == pytest.approx(b.length_m, abs=1e-6)
    assert a.time_s == pytest.approx(b.time_s, abs=1e-6)
    assert a.shortest_length_m == pytest.approx(b.shortest_length_m, abs=1e-6)


@pytest.mark.parametrize("seed", range(36))
def test_rust_matches_python(seed):
    n = 50
    hm = synthetic_terrain(n, 25.0, seed=seed, relief_m=100.0 + 5 * (seed % 5), smooth_cells=6.0)
    wind = WINDS[seed % 3]
    slack = 0.0 if seed % 4 == 0 else 0.3
    lms = ()
    if seed % 2 == 0:
        lms = (Landmark(x=600.0, y=650.0, capture_m=250.0, sigma_xy_m=8.0),
               Landmark(x=1000.0, y=900.0, capture_m=200.0, sigma_xy_m=12.0))
    prm = Plan3DParams(slack=slack, r_max_m=700.0)
    s, g = (100.0, 100.0), ((n - 4) * 25.0, (n - 5) * 25.0)
    a = plan_3d(hm, s, g, wind, ErrorBudget(), prm, lms, backend="python")
    b = plan_3d(hm, s, g, wind, ErrorBudget(), prm, lms, backend="rust")
    _same(a, b)
    if a is not None:
        assert not math.isnan(b.length_m)
        assert b.stats["backend"] == "rust" and a.stats["backend"] == "python"


def test_backend_validation():
    hm = synthetic_terrain(30, 25.0, seed=0)
    with pytest.raises(ValueError):
        plan_3d(hm, (100.0, 100.0), (500.0, 500.0), WINDS[0], backend="gpu")