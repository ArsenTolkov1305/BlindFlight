"""Day-1 demo: 12x12 km 3D terrain, WGS-84 LLA/ENU roundtrip, LOS-aware dynamic EW, and BeliefMap."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from uahybrid.config import load_config
from uahybrid.geo import GeoOrigin, enu_to_lla, lla_to_enu
from uahybrid.world import (
    BeliefMap,
    EWEmitter,
    WorldLandmark,
    WorldTruth,
    make_synthetic_terrain,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="BlindFlight 3D World & Dynamic EW Demo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true", help="Run checks without opening a plot window")
    parser.add_argument("--save", type=str, default=None, help="Save visualization PNG to path")
    args = parser.parse_args()

    cfg = load_config()
    origin = GeoOrigin(lat_deg=50.4501, lon_deg=30.5234, alt_msl_m=180.0)
    terrain = make_synthetic_terrain(
        width_m=12000.0,
        height_m=12000.0,
        res_xy_m=50.0,
        n_hills=12,
        n_obstacles=18,
        seed=args.seed,
    )

    occ, spec = terrain.build_voxel_occ(
        res_xy_m=cfg.grid_3d.res_xy_m,
        res_z_m=cfg.grid_3d.res_z_m,
        z_min_agl_m=cfg.grid_3d.z_min_agl_m,
        z_max_agl_m=cfg.grid_3d.z_max_agl_m,
    )
    local_occ, local_spec = terrain.local_voxel_occ(
        center_enu=(6000.0, 6000.0, 220.0),
        half_extents_m=(cfg.shield_3d.local_window_m,) * 2 + (100.0,),
    )
    print(f"[Grid3D] Global shape (Z,Y,X)={occ.shape}, RAM={occ.nbytes / (1024 * 1024):.2f} MB")
    print(f"[Shield3D] Local shape (Z,Y,X)={local_occ.shape}, RAM={local_occ.nbytes / 1024:.1f} KB")

    # Verify WGS-84 precision over 12+ km
    target_enu = (11250.0, 9800.0, 240.0)
    lat, lon, alt = enu_to_lla(*target_enu, origin)
    back_enu = lla_to_enu(lat, lon, alt, origin)
    err_mm = np.linalg.norm(np.array(target_enu) - np.array(back_enu)) * 1000.0
    print(f"[Geo] 15 km LLA<->ENU roundtrip error: {err_mm:.4f} mm")

    # Dynamic EW emitters + landmarks (decoupled from terrain grid)
    jammer = EWEmitter(
        emitter_id="ew_jam_north",
        position_enu=(4500.0, 6200.0, terrain.ground_height_at(4500.0, 6200.0) + 15.0),
        mode="jam",
        effective_range_m=3200.0,
        velocity_enu=(12.0, -4.0, 0.0),
    )
    spoofer = EWEmitter(
        emitter_id="ew_spoof_east",
        position_enu=(8500.0, 5800.0, terrain.ground_height_at(8500.0, 5800.0) + 25.0),
        mode="spoof",
        effective_range_m=2600.0,
        spoof_offset_enu=(120.0, -80.0, 0.0),
        require_los=False,
    )
    landmarks = [
        WorldLandmark("lm_bridge", (3000.0, 4200.0, terrain.ground_height_at(3000.0, 4200.0) + 120.0), kind="visual"),
        WorldLandmark("lm_substation", (7200.0, 7400.0, terrain.ground_height_at(7200.0, 7400.0) + 120.0), kind="vio"),
        WorldLandmark("lm_tower", (10200.0, 8800.0, terrain.ground_height_at(10200.0, 8800.0) + 120.0), kind="rf"),
    ]
    truth = WorldTruth(origin=origin, terrain=terrain, emitters=[jammer, spoofer], landmarks=landmarks)
    belief = BeliefMap(origin=origin, terrain=terrain, known_landmarks=landmarks)

    # Sample EW intensity along an evaluation grid at cruise height (120 m AGL)
    probe_pts = [(2500.0, 5000.0), (5000.0, 6000.0), (8500.0, 5800.0)]
    for t in (0.0, 120.0):
        print(f"\n[Sim t={t:.0f}s] Jammer pos={tuple(round(v, 1) for v in jammer.position_at(t))}")
        for px, py in probe_pts:
            pz = terrain.ground_height_at(px, py) + 120.0
            st = truth.gnss_status_at((px, py, pz), t=t)
            if not st.trusted:
                belief.report_ew_detection((px, py, pz), radius_m=500.0, mode="spoof" if st.spoofed else "jam", now_t=t)
            print(
                f"  pos=({px:.0f},{py:.0f},{pz:.0f}) -> jammed={st.jammed} "
                f"(I={st.jamming_intensity:.2f}), spoofed={st.spoofed}, "
                f"belief_trusted={belief.is_gnss_trusted((px, py, pz), now_t=t)}"
            )

    if args.no_plot and not args.save:
        return

    fig, ax = plt.subplots(figsize=(9, 8))
    x0, x1, y0, y1 = terrain.extent_enu
    im = ax.imshow(
        terrain.elevation_m,
        origin="lower",
        extent=(x0, x1, y0, y1),
        cmap="terrain",
    )
    fig.colorbar(im, ax=ax, label="Elevation (m)")

    # Overlay true jammer intensity at t=0 (120m AGL)
    xs = np.linspace(x0 + 100, x1 - 100, 80)
    ys = np.linspace(y0 + 100, y1 - 100, 80)
    ew_grid = np.zeros((len(ys), len(xs)), dtype=np.float32)
    for iy, py in enumerate(ys):
        for ix, px in enumerate(xs):
            pz = terrain.ground_height_at(px, py) + 120.0
            st = truth.gnss_status_at((px, py, pz), t=0.0)
            ew_grid[iy, ix] = max(st.jamming_intensity, 0.6 if st.spoofed else 0.0)
    ax.contourf(xs, ys, np.ma.masked_less(ew_grid, 0.05), levels=8, cmap="Reds", alpha=0.45)

    for lm in landmarks:
        ax.scatter(lm.position_enu[0], lm.position_enu[1], c="gold", s=90, edgecolors="black", zorder=5)
    for em in (jammer, spoofer):
        ax.scatter(em.position_enu[0], em.position_enu[1], c="crimson", marker="^", s=130, edgecolors="black", zorder=6)
    for tz in belief.threat_zones:
        ax.add_patch(plt.Circle(tz.center_enu[:2], tz.radius_m, fill=False, ec="cyan", ls="--", lw=1.5))

    ax.set_title("BlindFlight 3D World (12x12 km): Terrain + LOS EW + Landmarks + Belief Threats")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {args.save}")
    if not args.no_plot:
        plt.show()


if __name__ == "__main__":
    main()
