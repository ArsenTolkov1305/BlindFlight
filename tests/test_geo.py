import math

import pytest

from uahybrid.geo import (
    GeoOrigin,
    VoxelGridSpec,
    ecef_to_lla,
    enu_to_lla,
    enu_to_ned,
    lla_to_ecef,
    lla_to_enu,
    ned_to_enu,
)


@pytest.mark.parametrize(
    "offset_e,offset_n,offset_u",
    [
        (0.0, 0.0, 0.0),
        (500.0, -300.0, 120.0),
        (12000.0, 8500.0, 350.0),
        (-25000.0, 40000.0, 1200.0),
    ],
)
def test_enu_lla_roundtrip_long_range(offset_e, offset_n, offset_u):
    origin = GeoOrigin(lat_deg=50.4501, lon_deg=30.5234, alt_msl_m=180.0)
    lat, lon, alt = enu_to_lla(offset_e, offset_n, offset_u, origin)
    e2, n2, u2 = lla_to_enu(lat, lon, alt, origin)
    assert math.isclose(e2, offset_e, abs_tol=1e-4)
    assert math.isclose(n2, offset_n, abs_tol=1e-4)
    assert math.isclose(u2, offset_u, abs_tol=1e-4)


def test_lla_ecef_roundtrip():
    x, y, z = lla_to_ecef(49.8397, 24.0297, 310.5)
    lat, lon, alt = ecef_to_lla(x, y, z)
    assert math.isclose(lat, 49.8397, abs_tol=1e-9)
    assert math.isclose(lon, 24.0297, abs_tol=1e-9)
    assert math.isclose(alt, 310.5, abs_tol=1e-4)


def test_enu_ned_roundtrip():
    ned = enu_to_ned(120.0, 450.0, 80.0)
    assert ned == (450.0, 120.0, -80.0)
    assert ned_to_enu(*ned) == (120.0, 450.0, 80.0)


def test_voxel_grid_spec_conversions():
    spec = VoxelGridSpec(
        origin_enu=(0.0, 0.0, 100.0),
        res_xy_m=30.0,
        res_z_m=15.0,
        shape_zyx=(20, 100, 100),
    )
    ix, iy, iz = spec.enu_to_voxel(45.0, 75.0, 137.0)
    assert (ix, iy, iz) == (1, 2, 2)
    assert spec.in_bounds(ix, iy, iz)
    e, n, u = spec.voxel_to_enu(ix, iy, iz)
    assert (e, n, u) == (45.0, 75.0, 137.5)
    assert spec.clamp_voxel(-5, 200, 30) == (0, 99, 19)
