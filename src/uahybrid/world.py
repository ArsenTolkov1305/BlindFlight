import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from uahybrid.geo import GeoOrigin, VoxelGridSpec


@dataclass(frozen=True)
class BoxObstacle3D:
    """Axis-aligned 3D box obstacle or no-fly zone in ENU meters."""

    min_enu: tuple[float, float, float]
    max_enu: tuple[float, float, float]
    label: str = "box"

    def contains(self, east_m: float, north_m: float, up_m: float, margin_m: float = 0.0) -> bool:
        e0, n0, u0 = self.min_enu
        e1, n1, u1 = self.max_enu
        return (
            (e0 - margin_m) <= east_m <= (e1 + margin_m)
            and (n0 - margin_m) <= north_m <= (n1 + margin_m)
            and (u0 - margin_m) <= up_m <= (u1 + margin_m)
        )

    def rasterize(self, occ_zyx: np.ndarray, spec: VoxelGridSpec) -> None:
        e0, n0, u0 = self.min_enu
        e1, n1, u1 = self.max_enu
        ix0, iy0, iz0 = spec.enu_to_voxel(e0, n0, u0)
        ix1, iy1, iz1 = spec.enu_to_voxel(e1, n1, u1)
        ix0, ix1 = max(0, ix0), min(spec.nx - 1, ix1)
        iy0, iy1 = max(0, iy0), min(spec.ny - 1, iy1)
        iz0, iz1 = max(0, iz0), min(spec.nz - 1, iz1)
        if ix0 <= ix1 and iy0 <= iy1 and iz0 <= iz1:
            occ_zyx[iz0 : iz1 + 1, iy0 : iy1 + 1, ix0 : ix1 + 1] = True


@dataclass(frozen=True)
class CylinderObstacle3D:
    """Vertical cylindrical obstacle / tower / NFZ in ENU meters."""

    center_xy: tuple[float, float]
    radius_m: float
    z_min_m: float
    z_max_m: float
    label: str = "cylinder"

    def contains(self, east_m: float, north_m: float, up_m: float, margin_m: float = 0.0) -> bool:
        if not (self.z_min_m - margin_m <= up_m <= self.z_max_m + margin_m):
            return False
        cx, cy = self.center_xy
        r = self.radius_m + margin_m
        return (east_m - cx) ** 2 + (north_m - cy) ** 2 <= r * r

    def rasterize(self, occ_zyx: np.ndarray, spec: VoxelGridSpec) -> None:
        cx, cy = self.center_xy
        ix0, iy0, iz0 = spec.enu_to_voxel(cx - self.radius_m, cy - self.radius_m, self.z_min_m)
        ix1, iy1, iz1 = spec.enu_to_voxel(cx + self.radius_m, cy + self.radius_m, self.z_max_m)
        ix0, ix1 = max(0, ix0), min(spec.nx - 1, ix1)
        iy0, iy1 = max(0, iy0), min(spec.ny - 1, iy1)
        iz0, iz1 = max(0, iz0), min(spec.nz - 1, iz1)
        if ix0 > ix1 or iy0 > iy1 or iz0 > iz1:
            return
        e0, n0, _ = spec.origin_enu
        xs = e0 + (np.arange(ix0, ix1 + 1) + 0.5) * spec.res_xy_m
        ys = n0 + (np.arange(iy0, iy1 + 1) + 0.5) * spec.res_xy_m
        mask_xy = (xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2 <= self.radius_m ** 2
        occ_zyx[iz0 : iz1 + 1, iy0 : iy1 + 1, ix0 : ix1 + 1] |= mask_xy[None, :, :]


Obstacle3D = BoxObstacle3D | CylinderObstacle3D


@dataclass
class TerrainLayer:
    """Digital Elevation Model (DEM) + 3D static obstacles in local ENU meters."""

    elevation_m: np.ndarray
    res_xy_m: float
    origin_xy_m: tuple[float, float] = (0.0, 0.0)
    obstacles: list[Obstacle3D] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.elevation_m = np.asarray(self.elevation_m, dtype=np.float32)
        if self.elevation_m.ndim != 2:
            raise ValueError("elevation_m must be a 2D (ny, nx) array")
        if self.res_xy_m <= 0:
            raise ValueError("res_xy_m must be positive")

    @property
    def ny(self) -> int:
        return int(self.elevation_m.shape[0])

    @property
    def nx(self) -> int:
        return int(self.elevation_m.shape[1])

    @property
    def extent_enu(self) -> tuple[float, float, float, float]:
        x0, y0 = self.origin_xy_m
        return x0, x0 + self.nx * self.res_xy_m, y0, y0 + self.ny * self.res_xy_m

    def ground_height_at(self, east_m: float, north_m: float) -> float:
        """Bilinear interpolation of terrain elevation at (east_m, north_m)."""
        x0, y0 = self.origin_xy_m
        gx = (east_m - x0) / self.res_xy_m - 0.5
        gy = (north_m - y0) / self.res_xy_m - 0.5
        gx = min(max(gx, 0.0), self.nx - 1.0)
        gy = min(max(gy, 0.0), self.ny - 1.0)

        ix0 = int(math.floor(gx))
        iy0 = int(math.floor(gy))
        ix1 = min(ix0 + 1, self.nx - 1)
        iy1 = min(iy0 + 1, self.ny - 1)
        fx = gx - ix0
        fy = gy - iy0

        h00 = float(self.elevation_m[iy0, ix0])
        h10 = float(self.elevation_m[iy0, ix1])
        h01 = float(self.elevation_m[iy1, ix0])
        h11 = float(self.elevation_m[iy1, ix1])
        return (
            h00 * (1.0 - fx) * (1.0 - fy)
            + h10 * fx * (1.0 - fy)
            + h01 * (1.0 - fx) * fy
            + h11 * fx * fy
        )

    def agl_at(self, east_m: float, north_m: float, up_m: float) -> float:
        return up_m - self.ground_height_at(east_m, north_m)

    def is_occupied(
        self, east_m: float, north_m: float, up_m: float, clearance_m: float = 0.0
    ) -> bool:
        if up_m <= self.ground_height_at(east_m, north_m) + clearance_m:
            return True
        return any(obs.contains(east_m, north_m, up_m, margin_m=clearance_m) for obs in self.obstacles)

    def has_line_of_sight(
        self,
        p1_enu: tuple[float, float, float],
        p2_enu: tuple[float, float, float],
        step_m: float | None = None,
    ) -> bool:
        """Check unobstructed 3D line of sight between p1 and p2 (terrain + obstacles)."""
        dx = p2_enu[0] - p1_enu[0]
        dy = p2_enu[1] - p1_enu[1]
        dz = p2_enu[2] - p1_enu[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-6:
            return not self.is_occupied(*p1_enu)
        step = step_m if step_m is not None else max(10.0, self.res_xy_m * 0.5)
        n_steps = max(2, int(math.ceil(dist / step)))
        for i in range(1, n_steps):
            t = i / n_steps
            px = p1_enu[0] + t * dx
            py = p1_enu[1] + t * dy
            pz = p1_enu[2] + t * dz
            if self.is_occupied(px, py, pz):
                return False
        return True

    def _elevation_resampled(
        self, x_centers: np.ndarray, y_centers: np.ndarray
    ) -> np.ndarray:
        x0, y0 = self.origin_xy_m
        gx = np.clip((x_centers - x0) / self.res_xy_m - 0.5, 0.0, self.nx - 1.0)
        gy = np.clip((y_centers - y0) / self.res_xy_m - 0.5, 0.0, self.ny - 1.0)
        ix0 = np.floor(gx).astype(np.int32)
        iy0 = np.floor(gy).astype(np.int32)
        ix1 = np.minimum(ix0 + 1, self.nx - 1)
        iy1 = np.minimum(iy0 + 1, self.ny - 1)
        fx = (gx - ix0)[None, :]
        fy = (gy - iy0)[:, None]

        h00 = self.elevation_m[np.ix_(iy0, ix0)]
        h10 = self.elevation_m[np.ix_(iy0, ix1)]
        h01 = self.elevation_m[np.ix_(iy1, ix0)]
        h11 = self.elevation_m[np.ix_(iy1, ix1)]
        return (
            h00 * (1.0 - fx) * (1.0 - fy)
            + h10 * fx * (1.0 - fy)
            + h01 * (1.0 - fx) * fy
            + h11 * fx * fy
        )

    def build_voxel_occ(
        self,
        res_xy_m: float | None = None,
        res_z_m: float = 15.0,
        z_min_m: float | None = None,
        z_max_m: float | None = None,
        z_min_agl_m: float = 0.0,
        z_max_agl_m: float | None = None,
    ) -> tuple[np.ndarray, VoxelGridSpec]:
        """Rasterize terrain and 3D obstacles into a compact bool (nz, ny, nx) voxel grid."""
        rxy = self.res_xy_m if res_xy_m is None else res_xy_m
        x0, x1, y0, y1 = self.extent_enu
        nx = max(1, int(math.ceil((x1 - x0) / rxy)))
        ny = max(1, int(math.ceil((y1 - y0) / rxy)))

        min_ground = float(self.elevation_m.min())
        max_ground = float(self.elevation_m.max())
        z0 = min_ground if z_min_m is None else z_min_m
        if z_max_m is not None:
            z1 = z_max_m
        elif z_max_agl_m is not None:
            z1 = max_ground + z_max_agl_m + res_z_m
        else:
            z1 = max_ground + 450.0
        nz = max(1, int(math.ceil((z1 - z0) / res_z_m)))

        spec = VoxelGridSpec(
            origin_enu=(x0, y0, z0),
            res_xy_m=rxy,
            res_z_m=res_z_m,
            shape_zyx=(nz, ny, nx),
        )
        xs = x0 + (np.arange(nx) + 0.5) * rxy
        ys = y0 + (np.arange(ny) + 0.5) * rxy
        zs = z0 + (np.arange(nz) + 0.5) * res_z_m

        ground = self._elevation_resampled(xs, ys)
        occ = zs[:, None, None] <= (ground[None, :, :] + z_min_agl_m)
        if z_max_agl_m is not None:
            occ |= zs[:, None, None] > (ground[None, :, :] + z_max_agl_m)

        for obs in self.obstacles:
            obs.rasterize(occ, spec)
        return occ, spec

    def local_voxel_occ(
        self,
        center_enu: tuple[float, float, float],
        half_extents_m: tuple[float, float, float] = (150.0, 150.0, 100.0),
        res_xy_m: float = 10.0,
        res_z_m: float = 5.0,
        z_min_agl_m: float = 0.0,
    ) -> tuple[np.ndarray, VoxelGridSpec]:
        """Build a small high-resolution local 3D grid around the drone for low-RAM reactive defense."""
        cx, cy, cz = center_enu
        hx, hy, hz = half_extents_m
        nx = max(3, int(math.ceil((2.0 * hx) / res_xy_m)))
        ny = max(3, int(math.ceil((2.0 * hy) / res_xy_m)))
        nz = max(3, int(math.ceil((2.0 * hz) / res_z_m)))
        x0, y0, z0 = cx - hx, cy - hy, cz - hz

        spec = VoxelGridSpec(
            origin_enu=(x0, y0, z0),
            res_xy_m=res_xy_m,
            res_z_m=res_z_m,
            shape_zyx=(nz, ny, nx),
        )
        xs = x0 + (np.arange(nx) + 0.5) * res_xy_m
        ys = y0 + (np.arange(ny) + 0.5) * res_xy_m
        zs = z0 + (np.arange(nz) + 0.5) * res_z_m

        ground = self._elevation_resampled(xs, ys)
        occ = zs[:, None, None] <= (ground[None, :, :] + z_min_agl_m)
        for obs in self.obstacles:
            obs.rasterize(occ, spec)
        return occ, spec


def make_synthetic_terrain(
    width_m: float = 12000.0,
    height_m: float = 12000.0,
    res_xy_m: float = 50.0,
    n_hills: int = 12,
    n_obstacles: int = 20,
    seed: int = 0,
) -> TerrainLayer:
    """Create a realistic synthetic 3D terrain (hills + towers/NFZs) for 10+ km testing."""
    rng = np.random.default_rng(seed)
    nx = max(10, int(math.ceil(width_m / res_xy_m)))
    ny = max(10, int(math.ceil(height_m / res_xy_m)))
    xs = (np.arange(nx) + 0.5) * res_xy_m
    ys = (np.arange(ny) + 0.5) * res_xy_m
    gx, gy = np.meshgrid(xs, ys)

    elev = np.zeros((ny, nx), dtype=np.float32)
    for _ in range(n_hills):
        hx = rng.uniform(0.1 * width_m, 0.9 * width_m)
        hy = rng.uniform(0.1 * height_m, 0.9 * height_m)
        sigma = rng.uniform(400.0, 1800.0)
        amp = rng.uniform(40.0, 220.0)
        elev += (amp * np.exp(-(((gx - hx) ** 2 + (gy - hy) ** 2) / (2.0 * sigma * sigma)))).astype(
            np.float32
        )

    obstacles: list[Obstacle3D] = []
    for idx in range(n_obstacles):
        ox = float(rng.uniform(0.1 * width_m, 0.9 * width_m))
        oy = float(rng.uniform(0.1 * height_m, 0.9 * height_m))
        ix = min(nx - 1, max(0, int(ox / res_xy_m)))
        iy = min(ny - 1, max(0, int(oy / res_xy_m)))
        base_z = float(elev[iy, ix])
        if idx % 2 == 0:
            radius = float(rng.uniform(40.0, 180.0))
            top_z = base_z + float(rng.uniform(80.0, 260.0))
            obstacles.append(
                CylinderObstacle3D((ox, oy), radius, base_z - 5.0, top_z, label=f"nfz_{idx}")
            )
        else:
            half_w = float(rng.uniform(40.0, 140.0))
            half_h = float(rng.uniform(40.0, 140.0))
            top_z = base_z + float(rng.uniform(60.0, 200.0))
            obstacles.append(
                BoxObstacle3D(
                    (ox - half_w, oy - half_h, base_z - 5.0),
                    (ox + half_w, oy + half_h, top_z),
                    label=f"struct_{idx}",
                )
            )

    return TerrainLayer(elevation_m=elev, res_xy_m=res_xy_m, obstacles=obstacles)


@dataclass
class EWEmitter:
    """Dynamic Electronic Warfare emitter (jammer or spoofer), decoupled from static grid maps."""

    emitter_id: str
    position_enu: tuple[float, float, float]
    mode: Literal["jam", "spoof"]
    effective_range_m: float
    power_dbm: float = 43.0
    velocity_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    active: bool = True
    require_los: bool = True
    spoof_offset_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    spoof_drift_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def position_at(self, t: float = 0.0) -> tuple[float, float, float]:
        px, py, pz = self.position_enu
        vx, vy, vz = self.velocity_enu
        return px + vx * t, py + vy * t, pz + vz * t

    def intensity_at(
        self,
        pos_enu: tuple[float, float, float],
        t: float = 0.0,
        terrain: TerrainLayer | None = None,
    ) -> float:
        """Return normalized EW signal effect in [0, 1] at pos_enu and time t."""
        if not self.active or self.effective_range_m <= 0:
            return 0.0
        epos = self.position_at(t)
        dist = math.sqrt(
            (pos_enu[0] - epos[0]) ** 2
            + (pos_enu[1] - epos[1]) ** 2
            + (pos_enu[2] - epos[2]) ** 2
        )
        if dist >= self.effective_range_m:
            return 0.0
        if self.require_los and terrain is not None and not terrain.has_line_of_sight(epos, pos_enu):
            # Terrain blocks direct LOS; allow only minor diffraction very close to ridge
            return 0.0
        norm = 1.0 - (dist / self.effective_range_m)
        return max(0.0, min(1.0, norm * norm))

    def spoof_bias_at(self, t: float = 0.0) -> tuple[float, float, float]:
        ox, oy, oz = self.spoof_offset_enu
        dx, dy, dz = self.spoof_drift_mps
        return ox + dx * t, oy + dy * t, oz + dz * t


@dataclass
class WorldLandmark:
    """Simulated-world landmark (kind, AGL window, detection radius).

    Not the planner's ``planners.ua3d.Landmark``; convert with ``to_planner_landmark``."""

    landmark_id: str
    position_enu: tuple[float, float, float]
    kind: Literal["visual", "vio", "rf", "terrain_match"] = "visual"
    sigma_xy_m: float = 3.0
    sigma_z_m: float = 2.0
    capture_radius_m: float = 40.0
    min_agl_m: float = 10.0
    max_agl_m: float = 300.0
    discovered: bool = True

    def to_planner_landmark(self, capture_m: float):
        """Planner-side ``ua3d.Landmark`` (x, y in ENU). ``capture_m`` is the camera half-swath
        at the planned AGL, NOT ``capture_radius_m`` (that is the simulator's detection radius)."""
        from uahybrid.planners.ua3d import Landmark

        return Landmark(x=self.position_enu[0], y=self.position_enu[1], capture_m=capture_m,
                        sigma_xy_m=self.sigma_xy_m)


@dataclass(frozen=True)
class GNSSFieldState:
    """Instantaneous true RF/GNSS conditions experienced by the UAV."""

    jammed: bool
    spoofed: bool
    jamming_intensity: float
    spoof_bias_enu: tuple[float, float, float]
    active_emitter_ids: tuple[str, ...]

    @property
    def trusted(self) -> bool:
        return not self.jammed and not self.spoofed


@dataclass
class WorldTruth:
    """Ground-truth physical world (used by simulator / SITL, never leaked directly to planner)."""

    origin: GeoOrigin
    terrain: TerrainLayer
    emitters: list[EWEmitter] = field(default_factory=list)
    landmarks: list[WorldLandmark] = field(default_factory=list)

    def gnss_status_at(
        self, pos_enu: tuple[float, float, float], t: float = 0.0, jam_threshold: float = 0.05
    ) -> GNSSFieldState:
        jam_level = 0.0
        spoofed = False
        sbx = sby = sbz = 0.0
        active_ids: list[str] = []

        for em in self.emitters:
            eff = em.intensity_at(pos_enu, t=t, terrain=self.terrain)
            if eff < jam_threshold:
                continue
            active_ids.append(em.emitter_id)
            if em.mode == "jam":
                jam_level = max(jam_level, eff)
            elif em.mode == "spoof":
                spoofed = True
                bx, by, bz = em.spoof_bias_at(t)
                sbx += bx * eff
                sby += by * eff
                sbz += bz * eff

        return GNSSFieldState(
            jammed=jam_level >= jam_threshold,
            spoofed=spoofed,
            jamming_intensity=jam_level,
            spoof_bias_enu=(sbx, sby, sbz),
            active_emitter_ids=tuple(active_ids),
        )

    def available_landmarks_at(self, pos_enu: tuple[float, float, float]) -> list[WorldLandmark]:
        agl = self.terrain.agl_at(*pos_enu)
        hits: list[WorldLandmark] = []
        for lm in self.landmarks:
            if not (lm.min_agl_m <= agl <= lm.max_agl_m):
                continue
            dxy = math.hypot(pos_enu[0] - lm.position_enu[0], pos_enu[1] - lm.position_enu[1])
            if dxy <= lm.capture_radius_m:
                hits.append(lm)
        return hits


@dataclass
class ObservedThreat:
    """Onboard-discovered EW threat bubble."""

    center_enu: tuple[float, float, float]
    radius_m: float
    mode: Literal["jam", "spoof", "unknown"]
    observed_at_t: float
    confidence: float = 1.0


@dataclass
class BeliefMap:
    """Onboard world representation known to the UAV (starts without hidden EW emitters)."""

    origin: GeoOrigin
    terrain: TerrainLayer
    known_landmarks: list[WorldLandmark] = field(default_factory=list)
    threat_zones: list[ObservedThreat] = field(default_factory=list)

    def report_ew_detection(
        self,
        pos_enu: tuple[float, float, float],
        radius_m: float,
        mode: Literal["jam", "spoof", "unknown"],
        now_t: float,
        confidence: float = 1.0,
        merge_dist_m: float = 120.0,
    ) -> None:
        for idx, tz in enumerate(self.threat_zones):
            dist = math.hypot(
                pos_enu[0] - tz.center_enu[0], pos_enu[1] - tz.center_enu[1]
            )
            if dist <= merge_dist_m:
                self.threat_zones[idx] = ObservedThreat(
                    center_enu=pos_enu,
                    radius_m=max(tz.radius_m, radius_m),
                    mode=mode,
                    observed_at_t=now_t,
                    confidence=max(tz.confidence, confidence),
                )
                return
        self.threat_zones.append(
            ObservedThreat(
                center_enu=pos_enu,
                radius_m=radius_m,
                mode=mode,
                observed_at_t=now_t,
                confidence=confidence,
            )
        )

    def decay_threats(self, now_t: float, ttl_s: float = 300.0) -> None:
        self.threat_zones = [
            tz for tz in self.threat_zones if (now_t - tz.observed_at_t) <= ttl_s
        ]

    def is_gnss_trusted(
        self, pos_enu: tuple[float, float, float], now_t: float = 0.0, ttl_s: float = 300.0
    ) -> bool:
        for tz in self.threat_zones:
            if (now_t - tz.observed_at_t) > ttl_s:
                continue
            d = math.sqrt(
                (pos_enu[0] - tz.center_enu[0]) ** 2
                + (pos_enu[1] - tz.center_enu[1]) ** 2
                + (pos_enu[2] - tz.center_enu[2]) ** 2
            )
            if d <= tz.radius_m:
                return False
        return True

    def add_landmark(self, landmark: WorldLandmark) -> None:
        for existing in self.known_landmarks:
            if existing.landmark_id == landmark.landmark_id:
                return
        self.known_landmarks.append(landmark)
