"""DEM loader (GeoTIFF via optional rasterio) -> uahybrid.terrain.HeightMap."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from uahybrid.terrain import HeightMap


def _fill_gaps_conservative(arr: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Fill missing cells with the LOCAL MAXIMUM of valid neighbours (window grows until filled).

    Conservative on purpose: a hole must never look lower than its surroundings, otherwise a
    clearance check could pass over an unseen mountain.
    """
    out = np.where(bad, -np.inf, arr)
    todo = bad.copy()
    size = 3
    while todo.any():
        local = ndimage.maximum_filter(out, size=size, mode="nearest")
        fill = todo & np.isfinite(local)
        out = np.where(fill, local, out)
        todo &= ~fill
        size += 2
        if size > 2 * max(arr.shape) + 1:
            break
    return out


def height_map_from_array(
    z: np.ndarray,
    res_m: float,
    x0: float = 0.0,
    y0: float = 0.0,
    *,
    nodata: float | None = None,
    allow_gaps: bool = False,
) -> HeightMap:
    """Validate a 2-D elevation array and build a ``HeightMap``.

    Raises ``ValueError`` if dimensions are invalid, resolution is non-positive,
    or if NaN/Inf/nodata cells are present when ``allow_gaps=False``.
    """
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) < 2:
        raise ValueError(f"DEM array must be 2-D with at least 2x2 cells, got shape {arr.shape}")
    if not math.isfinite(res_m) or res_m <= 0.0:
        raise ValueError(f"res_m must be finite and > 0, got {res_m!r}")
    if not (math.isfinite(x0) and math.isfinite(y0)):
        raise ValueError(f"origin (x0, y0) must be finite, got ({x0!r}, {y0!r})")

    bad = ~np.isfinite(arr)
    if nodata is not None and math.isfinite(nodata):
        bad |= arr == nodata

    if np.any(bad):
        n_bad = int(np.sum(bad))
        if not allow_gaps:
            raise ValueError(f"DEM contains {n_bad} missing/non-finite cells (nodata/NaN/Inf)")
        if n_bad == arr.size:
            raise ValueError("DEM contains only missing/non-finite cells")
        arr = _fill_gaps_conservative(arr, bad)

    return HeightMap(z=arr, res_m=float(res_m), x0=float(x0), y0=float(y0))


def load_geotiff(
    path: str | Path,
    *,
    band: int = 1,
    bounds_xy: tuple[float, float, float, float] | None = None,
    allow_gaps: bool = False,
    origin_xy: tuple[float, float] = (0.0, 0.0),
    allow_unknown_crs: bool = False,
) -> HeightMap:
    """Load a GeoTIFF DEM into ``HeightMap`` using optional ``rasterio``.

    The file must use a PROJECTED CRS in metres (e.g. UTM). Geographic CRS (degrees, e.g. raw SRTM)
    is rejected: its pixel size would silently be read as metres. Reproject first
    (``gdalwarp -t_srs EPSG:326xx``). ``origin_xy`` is the (easting, northing) of the mission ENU
    origin in the file's CRS; it is subtracted so the map is in the same ENU frame as the mission
    (UTM vs true ENU differs by grid scale ~0.04% and convergence; fine for planning at this scale).

    Note: GeoTIFF row 0 is usually the north (top) edge, while ``HeightMap`` has
    ``z[j, i]`` increasing with ``y`` (north), so rows are flipped when pixel height is negative.
    """
    try:
        import rasterio
    except ImportError as exc:
        raise RuntimeError(
            "rasterio is required to read GeoTIFF files: pip install rasterio"
        ) from exc

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"DEM file not found: {p}")

    with rasterio.open(p) as src:
        if not (1 <= band <= src.count):
            raise ValueError(f"band {band} out of range [1, {src.count}]")
        data = src.read(band).astype(np.float64)
        nodata = src.nodata
        t = src.transform
        if src.crs is None:
            if not allow_unknown_crs:
                raise ValueError("DEM has no CRS; pass allow_unknown_crs=True only if it is in metres")
        elif src.crs.is_geographic:
            raise ValueError(
                f"DEM CRS {src.crs} is geographic (degrees). Reproject to a metric CRS, e.g. UTM."
            )
        elif src.crs.linear_units_factor[1] != 1.0:
            raise ValueError(f"DEM CRS linear unit is not metres: {src.crs.linear_units}")

        res_x = abs(float(t.a))
        res_y = abs(float(t.e))
        if not math.isclose(res_x, res_y, rel_tol=1e-2):
            raise ValueError(f"non-square DEM pixels not supported: dx={res_x}, dy={res_y}")
        res_m = 0.5 * (res_x + res_y)

        # Flip vertically so row 0 is south (smallest y)
        if t.e < 0:
            data = np.flipud(data)
            y0 = float(t.f + src.height * t.e)
        else:
            y0 = float(t.f)
        x0 = float(t.c)

    hm = height_map_from_array(data, res_m=res_m, x0=x0 - origin_xy[0], y0=y0 - origin_xy[1],
                               nodata=nodata, allow_gaps=allow_gaps)

    if bounds_xy is not None:
        xa, ya, xb, yb = bounds_xy
        h_xa, h_ya, h_xb, h_yb = hm.extent
        if xa < h_xa or ya < h_ya or xb > h_xb or yb > h_yb:
            raise ValueError(
                f"DEM extent ({h_xa:.1f}, {h_ya:.1f}, {h_xb:.1f}, {h_yb:.1f}) "
                f"does not cover required bounds ({xa:.1f}, {ya:.1f}, {xb:.1f}, {yb:.1f})"
            )

    return hm