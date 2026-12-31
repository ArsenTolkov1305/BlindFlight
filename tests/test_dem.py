import numpy as np
import pytest

from uahybrid.dem import height_map_from_array


def test_height_map_from_valid_array():
    z = np.array([[100.0, 105.0], [110.0, 115.0]])
    hm = height_map_from_array(z, res_m=25.0, x0=10.0, y0=20.0)
    assert hm.shape == (2, 2)
    assert hm.extent == (10.0, 20.0, 35.0, 45.0)
    assert hm.height_at(10.0, 20.0) == pytest.approx(100.0)


def test_reject_nan_and_nodata():
    z = np.array([[100.0, np.nan], [110.0, 115.0]])
    with pytest.raises(ValueError, match="missing/non-finite"):
        height_map_from_array(z, res_m=25.0)

    z2 = np.array([[100.0, -9999.0], [110.0, 115.0]])
    with pytest.raises(ValueError, match="missing/non-finite"):
        height_map_from_array(z2, res_m=25.0, nodata=-9999.0)


def test_allow_gaps_fills_missing():
    z = np.array([[100.0, -9999.0], [100.0, 100.0]])
    hm = height_map_from_array(z, res_m=25.0, nodata=-9999.0, allow_gaps=True)
    assert hm.height_at(25.0, 0.0) == pytest.approx(100.0)


def test_reject_bad_resolution_and_shape():
    with pytest.raises(ValueError, match="res_m"):
        height_map_from_array(np.zeros((4, 4)), res_m=0.0)
    with pytest.raises(ValueError, match="2x2"):
        height_map_from_array(np.zeros((1, 4)), res_m=10.0)

def test_gap_fill_never_lower_than_neighbours():
    z = np.full((6, 6), 100.0)
    z[2, 2] = 900.0          # a peak next to the hole
    z[2, 3] = -9999.0
    hm = height_map_from_array(z, res_m=10.0, nodata=-9999.0, allow_gaps=True)
    assert hm.z[2, 3] >= 900.0 - 1e-9          # local max, not the (low) median
    assert np.isfinite(hm.z).all()


def test_gap_fill_large_hole_and_all_missing():
    z = np.full((8, 8), 50.0)
    z[2:7, 2:7] = np.nan
    hm = height_map_from_array(z, res_m=10.0, allow_gaps=True)
    assert np.isfinite(hm.z).all() and hm.z.min() == 50.0
    with pytest.raises(ValueError, match="only missing"):
        height_map_from_array(np.full((4, 4), np.nan), res_m=10.0, allow_gaps=True)


rasterio = pytest.importorskip("rasterio")


def _write_tif(path, crs, res, z, origin=(500000.0, 5000000.0)):
    from rasterio.transform import from_origin

    h, w = z.shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
                       crs=crs, transform=from_origin(origin[0], origin[1], res, res), nodata=-9999.0) as dst:
        dst.write(z.astype("float32"), 1)


def test_geotiff_projected_ok_and_north_up_flip(tmp_path):
    from uahybrid.dem import load_geotiff

    z = np.arange(20, dtype=float).reshape(4, 5)       # row 0 = NORTH edge in a GeoTIFF
    p = tmp_path / "dem.tif"
    _write_tif(p, "EPSG:32635", 30.0, z)
    hm = load_geotiff(p, origin_xy=(500000.0, 4999880.0))
    assert hm.res_m == pytest.approx(30.0) and hm.shape == (4, 5)
    assert hm.extent[:2] == pytest.approx((0.0, 0.0))
    assert hm.height_at(0.0, 0.0) == pytest.approx(15.0)       # south-west corner = last file row
    assert hm.height_at(0.0, 90.0) == pytest.approx(0.0)       # north-west corner = first file row


def test_geotiff_geographic_crs_rejected(tmp_path):
    from uahybrid.dem import load_geotiff

    p = tmp_path / "srtm.tif"
    _write_tif(p, "EPSG:4326", 0.0003, np.ones((4, 4)), origin=(26.0, 48.0))
    with pytest.raises(ValueError, match="geographic"):
        load_geotiff(p)


def test_geotiff_no_crs_rejected_unless_allowed(tmp_path):
    from uahybrid.dem import load_geotiff

    p = tmp_path / "nocrs.tif"
    _write_tif(p, None, 30.0, np.ones((4, 4)))
    with pytest.raises(ValueError, match="no CRS"):
        load_geotiff(p)
    assert load_geotiff(p, allow_unknown_crs=True).res_m == pytest.approx(30.0)


def test_geotiff_bounds_and_nodata(tmp_path):
    from uahybrid.dem import load_geotiff

    z = np.full((4, 4), 100.0)
    z[1, 1] = -9999.0
    p = tmp_path / "gap.tif"
    _write_tif(p, "EPSG:32635", 30.0, z)
    with pytest.raises(ValueError, match="missing"):
        load_geotiff(p)
    assert np.isfinite(load_geotiff(p, allow_gaps=True).z).all()
    with pytest.raises(ValueError, match="does not cover"):
        load_geotiff(p, allow_gaps=True, bounds_xy=(0.0, 0.0, 1e7, 1e7))
