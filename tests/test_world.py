import numpy as np

from uahybrid.geo import GeoOrigin
from uahybrid.world import (
    BeliefMap,
    BoxObstacle3D,
    CylinderObstacle3D,
    EWEmitter,
    WorldLandmark,
    TerrainLayer,
    WorldTruth,
    make_synthetic_terrain,
)


def test_terrain_height_and_obstacles():
    elev = np.array([[0.0, 10.0], [20.0, 30.0]], dtype=np.float32)
    box = BoxObstacle3D((100.0, 100.0, 0.0), (150.0, 150.0, 80.0))
    cyl = CylinderObstacle3D((300.0, 300.0), radius_m=30.0, z_min_m=0.0, z_max_m=90.0)
    terrain = TerrainLayer(elevation_m=elev, res_xy_m=200.0, obstacles=[box, cyl])

    assert terrain.ground_height_at(200.0, 200.0) == 15.0
    assert terrain.is_occupied(120.0, 120.0, 50.0)
    assert not terrain.is_occupied(120.0, 120.0, 90.0)
    assert terrain.is_occupied(310.0, 310.0, 40.0)
    assert not terrain.is_occupied(350.0, 350.0, 40.0)


def test_line_of_sight_blocked_by_ridge():
    elev = np.zeros((10, 10), dtype=np.float32)
    elev[:, 5] = 200.0  # Tall ridge across x = 500..600m
    terrain = TerrainLayer(elevation_m=elev, res_xy_m=100.0)

    assert not terrain.has_line_of_sight((150.0, 500.0, 50.0), (850.0, 500.0, 50.0))
    assert terrain.has_line_of_sight((150.0, 500.0, 250.0), (850.0, 500.0, 250.0))


def test_long_range_voxel_memory_footprint_and_local_window():
    terrain = make_synthetic_terrain(width_m=12000.0, height_m=12000.0, res_xy_m=50.0, seed=7)
    occ, spec = terrain.build_voxel_occ(res_xy_m=50.0, res_z_m=20.0, z_min_agl_m=20.0, z_max_agl_m=400.0)
    assert occ.dtype == np.bool_
    assert occ.nbytes < 25 * 1024 * 1024  # Fits comfortably in Orange Pi Zero 3 RAM
    assert spec.nx == 240 and spec.ny == 240

    local_occ, local_spec = terrain.local_voxel_occ((6000.0, 6000.0, 200.0))
    assert local_occ.ndim == 3
    assert local_spec.res_xy_m == 10.0


def test_ew_emitter_los_motion_and_belief_decoupling():
    origin = GeoOrigin(50.45, 30.52, 150.0)
    elev = np.zeros((20, 20), dtype=np.float32)
    elev[:, 10] = 180.0  # Ridge separating emitter and valley
    terrain = TerrainLayer(elevation_m=elev, res_xy_m=100.0)

    jammer = EWEmitter(
        emitter_id="jam_1",
        position_enu=(400.0, 500.0, 20.0),
        mode="jam",
        effective_range_m=1000.0,
        velocity_enu=(10.0, 0.0, 0.0),
    )
    spoofer = EWEmitter(
        emitter_id="spoof_1",
        position_enu=(1500.0, 500.0, 50.0),
        mode="spoof",
        effective_range_m=600.0,
        spoof_offset_enu=(80.0, -40.0, 0.0),
        require_los=False,
    )
    lm = WorldLandmark("lm_1", (1600.0, 500.0, 100.0), kind="visual", capture_radius_m=80.0)
    truth = WorldTruth(origin=origin, terrain=terrain, emitters=[jammer, spoofer], landmarks=[lm])

    # Valley behind ridge is shielded from jammer at t=0
    behind_ridge = truth.gnss_status_at((1250.0, 500.0, 40.0), t=0.0)
    assert not behind_ridge.jammed
    assert behind_ridge.spoofed  # Affected by spoofer
    assert behind_ridge.spoof_bias_enu[0] > 0.0

    # Moving jammer gets closer by t=40s (400 + 400 = 800m)
    assert jammer.position_at(40.0)[0] == 800.0
    in_front = truth.gnss_status_at((850.0, 500.0, 100.0), t=40.0)
    assert in_front.jammed

    # Landmarks respect AGL & radius
    assert len(truth.available_landmarks_at((1620.0, 520.0, 100.0))) == 1
    assert len(truth.available_landmarks_at((1620.0, 520.0, 500.0))) == 0

    # BeliefMap has zero oracle knowledge initially
    belief = BeliefMap(origin=origin, terrain=terrain, known_landmarks=[lm])
    assert belief.is_gnss_trusted((850.0, 500.0, 100.0), now_t=40.0)

    belief.report_ew_detection((850.0, 500.0, 100.0), radius_m=300.0, mode="jam", now_t=40.0)
    assert not belief.is_gnss_trusted((900.0, 500.0, 100.0), now_t=45.0)
    belief.decay_threats(now_t=400.0, ttl_s=300.0)
    assert belief.is_gnss_trusted((900.0, 500.0, 100.0), now_t=400.0)


def test_world_landmark_converts_to_planner_landmark():
    lm = WorldLandmark("lm_1", (1600.0, 500.0, 100.0), sigma_xy_m=6.0, capture_radius_m=80.0)
    pl = lm.to_planner_landmark(capture_m=120.0)
    assert (pl.x, pl.y, pl.capture_m, pl.sigma_xy_m) == (1600.0, 500.0, 120.0, 6.0)
