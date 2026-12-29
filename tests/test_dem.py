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