import math
from dataclasses import dataclass

# WGS-84 ellipsoid constants
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_WGS84_B = _WGS84_A * (1.0 - _WGS84_F)
_WGS84_EP2 = (_WGS84_A ** 2 - _WGS84_B ** 2) / (_WGS84_B ** 2)


@dataclass(frozen=True)
class GeoOrigin:
    """Reference WGS-84 origin for a local ENU tangent plane."""

    lat_deg: float
    lon_deg: float
    alt_msl_m: float = 0.0


def lla_to_ecef(lat_deg: float, lon_deg: float, alt_msl_m: float) -> tuple[float, float, float]:
    """Convert geodetic (lat, lon, alt_msl) to ECEF (X, Y, Z) in meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n_rad = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = (n_rad + alt_msl_m) * cos_lat * math.cos(lon)
    y = (n_rad + alt_msl_m) * cos_lat * math.sin(lon)
    z = (n_rad * (1.0 - _WGS84_E2) + alt_msl_m) * sin_lat
    return x, y, z


def ecef_to_lla(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert ECEF (X, Y, Z) in meters to geodetic (lat_deg, lon_deg, alt_msl_m)."""
    p = math.hypot(x, y)
    if p < 1e-12:
        lat = math.copysign(math.pi / 2.0, z)
        alt = abs(z) - _WGS84_B
        return math.degrees(lat), 0.0, alt

    theta = math.atan2(z * _WGS84_A, p * _WGS84_B)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    lat = math.atan2(
        z + _WGS84_EP2 * _WGS84_B * sin_t ** 3,
        p - _WGS84_E2 * _WGS84_A * cos_t ** 3,
    )
    lon = math.atan2(y, x)
    sin_lat = math.sin(lat)
    n_rad = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    alt = p / math.cos(lat) - n_rad
    return math.degrees(lat), math.degrees(lon), alt


def lla_to_enu(
    lat_deg: float, lon_deg: float, alt_msl_m: float, origin: GeoOrigin
) -> tuple[float, float, float]:
    """Convert geodetic LLA to local East-North-Up (meters) relative to origin."""
    x0, y0, z0 = lla_to_ecef(origin.lat_deg, origin.lon_deg, origin.alt_msl_m)
    x, y, z = lla_to_ecef(lat_deg, lon_deg, alt_msl_m)
    dx, dy, dz = x - x0, y - y0, z - z0

    lat0 = math.radians(origin.lat_deg)
    lon0 = math.radians(origin.lon_deg)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
    return east, north, up


def enu_to_lla(
    east_m: float, north_m: float, up_m: float, origin: GeoOrigin
) -> tuple[float, float, float]:
    """Convert local East-North-Up (meters) relative to origin back to geodetic LLA."""
    x0, y0, z0 = lla_to_ecef(origin.lat_deg, origin.lon_deg, origin.alt_msl_m)
    lat0 = math.radians(origin.lat_deg)
    lon0 = math.radians(origin.lon_deg)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)

    dx = -sin_lon * east_m - sin_lat * cos_lon * north_m + cos_lat * cos_lon * up_m
    dy = cos_lon * east_m - sin_lat * sin_lon * north_m + cos_lat * sin_lon * up_m
    dz = cos_lat * north_m + sin_lat * up_m
    return ecef_to_lla(x0 + dx, y0 + dy, z0 + dz)


def enu_to_ned(east_m: float, north_m: float, up_m: float) -> tuple[float, float, float]:
    """Convert ENU (east, north, up) to ArduPilot NED (north, east, down)."""
    return north_m, east_m, -up_m


def ned_to_enu(north_m: float, east_m: float, down_m: float) -> tuple[float, float, float]:
    """Convert ArduPilot NED (north, east, down) to ENU (east, north, up)."""
    return east_m, north_m, -down_m


@dataclass(frozen=True)
class VoxelGridSpec:
    """Mapping between continuous ENU coordinates (meters) and discrete 3D voxel indices (ix, iy, iz)."""

    origin_enu: tuple[float, float, float]
    res_xy_m: float
    res_z_m: float
    shape_zyx: tuple[int, int, int]

    def __post_init__(self) -> None:
        if self.res_xy_m <= 0 or self.res_z_m <= 0:
            raise ValueError("Voxel resolutions must be positive")
        nz, ny, nx = self.shape_zyx
        if nz <= 0 or ny <= 0 or nx <= 0:
            raise ValueError("Voxel shape dimensions must be positive")

    @property
    def nz(self) -> int:
        return self.shape_zyx[0]

    @property
    def ny(self) -> int:
        return self.shape_zyx[1]

    @property
    def nx(self) -> int:
        return self.shape_zyx[2]

    def enu_to_voxel_float(self, east_m: float, north_m: float, up_m: float) -> tuple[float, float, float]:
        e0, n0, u0 = self.origin_enu
        return (
            (east_m - e0) / self.res_xy_m,
            (north_m - n0) / self.res_xy_m,
            (up_m - u0) / self.res_z_m,
        )

    def enu_to_voxel(self, east_m: float, north_m: float, up_m: float) -> tuple[int, int, int]:
        fx, fy, fz = self.enu_to_voxel_float(east_m, north_m, up_m)
        return int(math.floor(fx)), int(math.floor(fy)), int(math.floor(fz))

    def voxel_to_enu(self, ix: float, iy: float, iz: float) -> tuple[float, float, float]:
        """Return center of voxel (ix, iy, iz) in ENU meters."""
        e0, n0, u0 = self.origin_enu
        return (
            e0 + (ix + 0.5) * self.res_xy_m,
            n0 + (iy + 0.5) * self.res_xy_m,
            u0 + (iz + 0.5) * self.res_z_m,
        )

    def in_bounds(self, ix: int, iy: int, iz: int) -> bool:
        nz, ny, nx = self.shape_zyx
        return 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz

    def clamp_voxel(self, ix: int, iy: int, iz: int) -> tuple[int, int, int]:
        nz, ny, nx = self.shape_zyx
        return (
            min(max(ix, 0), nx - 1),
            min(max(iy, 0), ny - 1),
            min(max(iz, 0), nz - 1),
        )

    def lla_to_voxel(
        self, lat_deg: float, lon_deg: float, alt_msl_m: float, geo_origin: GeoOrigin
    ) -> tuple[int, int, int]:
        e, n, u = lla_to_enu(lat_deg, lon_deg, alt_msl_m, geo_origin)
        return self.enu_to_voxel(e, n, u)

    def voxel_to_lla(
        self, ix: float, iy: float, iz: float, geo_origin: GeoOrigin
    ) -> tuple[float, float, float]:
        e, n, u = self.voxel_to_enu(ix, iy, iz)
        return enu_to_lla(e, n, u, geo_origin)
