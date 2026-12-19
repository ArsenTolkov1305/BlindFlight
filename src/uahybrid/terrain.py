"""2.5D terrain: a height map (DEM) and altitude-above-ground (AGL) clearance checks.

Frame: ENU, metres. ``z`` of a path point is height above MEAN SEA LEVEL (MSL);
terrain height comes from the DEM, so AGL = z_path - ground(x, y).

The planner must not trust its own position exactly: use ``dilated(r)`` (the highest
ground within ``r`` metres) with ``r`` = the position-uncertainty radius from
``drift3d``, so clearance holds anywhere inside the uncertainty disc.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from uahybrid.wind import Vec3


@dataclass(frozen=True)
class HeightMap:
    """Ground height [m MSL] on a regular grid. ``z[j, i]`` is at (x0 + i*res, y0 + j*res)."""

    z: np.ndarray
    res_m: float
    x0: float = 0.0
    y0: float = 0.0

    def __post_init__(self) -> None:
        if self.z.ndim != 2 or min(self.z.shape) < 2:
            raise ValueError("z must be 2-D with at least 2x2 cells")
        if self.res_m <= 0:
            raise ValueError("res_m must be > 0")

    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape  # (ny, nx)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        ny, nx = self.z.shape
        return (self.x0, self.y0, self.x0 + (nx - 1) * self.res_m, self.y0 + (ny - 1) * self.res_m)

    def contains(self, x: float, y: float) -> bool:
        xa, ya, xb, yb = self.extent
        return xa <= x <= xb and ya <= y <= yb

    def height_at(self, x: float, y: float) -> float:
        """Bilinear ground height. Raises ``ValueError`` outside the map."""
        if not self.contains(x, y):
            raise ValueError(f"({x:.1f}, {y:.1f}) is outside the height map")
        fx = (x - self.x0) / self.res_m
        fy = (y - self.y0) / self.res_m
        ny, nx = self.z.shape
        i0 = min(int(fx), nx - 2)
        j0 = min(int(fy), ny - 2)
        tx, ty = fx - i0, fy - j0
        z = self.z
        return float(
            z[j0, i0] * (1 - tx) * (1 - ty) + z[j0, i0 + 1] * tx * (1 - ty)
            + z[j0 + 1, i0] * (1 - tx) * ty + z[j0 + 1, i0 + 1] * tx * ty
        )

    def agl(self, p: Vec3) -> float:
        return p[2] - self.height_at(p[0], p[1])

    def dilated(self, radius_m: float) -> HeightMap:
        """Highest ground within ``radius_m`` of every cell (worst case over position error)."""
        if radius_m <= 0:
            return self
        r = int(math.ceil(radius_m / self.res_m))
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        footprint = (xx**2 + yy**2) * self.res_m**2 <= radius_m**2
        z = ndimage.maximum_filter(self.z, footprint=footprint, mode="nearest")
        return HeightMap(z, self.res_m, self.x0, self.y0)

    def min_clearance(self, a: Vec3, b: Vec3) -> float:
        """Minimum AGL along the straight segment a->b (sampled at <= res/2 spacing)."""
        length = math.dist(a, b)
        n = max(2, int(math.ceil(length / (0.5 * self.res_m))) + 1)
        best = math.inf
        for k in range(n):
            t = k / (n - 1)
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
            best = min(best, self.agl(p))
        return best

    def path_min_clearance(self, pts: list[Vec3], radius_m: float | list[float] = 0.0) -> float:
        """Minimum AGL of a polyline. ``radius_m`` may be one number or one per vertex.

        With per-vertex radii (from ``drift3d.trace_polyline``) each leg is checked against
        the dilated map for the LARGER of its end radii.
        """
        if len(pts) < 2:
            raise ValueError("need at least two points")
        radii = [radius_m] * len(pts) if isinstance(radius_m, (int, float)) else list(radius_m)
        if len(radii) != len(pts):
            raise ValueError("one radius per vertex required")
        best = math.inf
        cache: dict[float, HeightMap] = {}
        for i in range(1, len(pts)):
            r = round(max(radii[i - 1], radii[i]), 1)
            hm = cache.setdefault(r, self.dilated(r))
            best = min(best, hm.min_clearance(pts[i - 1], pts[i]))
        return best

    def max_slope_deg(self) -> float:
        gy, gx = np.gradient(self.z, self.res_m)
        return float(np.degrees(np.arctan(np.hypot(gx, gy).max())))


def synthetic_terrain(size: int = 200, res_m: float = 25.0, seed: int = 0,
                      relief_m: float = 150.0, smooth_cells: float = 8.0,
                      base_m: float = 100.0) -> HeightMap:
    """Smooth random hills: Gaussian-filtered noise rescaled to ``relief_m`` peak-to-peak."""
    if size < 4:
        raise ValueError("size must be >= 4")
    rng = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(rng.normal(size=(size, size)), smooth_cells, mode="reflect")
    span = float(n.max() - n.min())
    n = (n - n.min()) / span if span > 0 else np.zeros_like(n)
    return HeightMap(base_m + relief_m * n, res_m)