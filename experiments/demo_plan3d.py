"""Plan a 3D route with wind and landmarks on synthetic terrain; draw route + uncertainty radius.

    python experiments/demo_plan3d.py --no-plot            # numbers only
    python experiments/demo_plan3d.py --save results/plan3d.png
"""

from __future__ import annotations

import argparse

from uahybrid.drift3d import ErrorBudget
from uahybrid.planners.ua3d import HAVE_RUST, Landmark, Plan3DParams, plan_3d
from uahybrid.smooth import smooth_path
from uahybrid.terrain import synthetic_terrain
from uahybrid.wind import WindField


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--size", type=int, default=80)
    ap.add_argument("--wind", type=float, nargs=2, default=(3.0, -2.0), metavar=("E", "N"))
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--save", help="save PNG")
    a = ap.parse_args(argv)

    n, res = a.size, 25.0
    hm = synthetic_terrain(n, res, seed=a.seed, relief_m=120.0, smooth_cells=7.0)
    span = n * res
    wind = WindField(base_enu=(a.wind[0], a.wind[1], 0.0), shear_mps_per_100m=1.0)
    lms = (Landmark(0.35 * span, 0.40 * span, 250.0, 8.0), Landmark(0.70 * span, 0.65 * span, 250.0, 10.0))
    prm = Plan3DParams(r_max_m=700.0)
    start, goal = (100.0, 100.0), (span - 100.0, span - 125.0)
    plan = plan_3d(hm, start, goal, wind, ErrorBudget(), prm, lms)
    print(f"backend: {'rust' if HAVE_RUST else 'python'}")
    if plan is None:
        print("no feasible plan")
        return 1
    print(f"length {plan.length_m:.0f} m (shortest {plan.shortest_length_m:.0f}), time {plan.time_s:.0f} s, "
          f"fixes at points {plan.fix_indices}, max radius {max(plan.radii_m):.0f} m")
    sp = smooth_path(plan.points, plan.radii_m, prm.airspeed_mps, 30.0, wind_xy=wind.base_enu[:2],
                     terrain=hm, min_clearance_m=prm.min_clearance_m)
    print(f"smoothed: ok={sp.ok} clearance={sp.clearance_m} {sp.reason}")
    if a.no_plot and not a.save:
        return 0

    import matplotlib

    if a.no_plot or a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(hm.z, origin="lower", extent=(0, span, 0, span), cmap="terrain", alpha=0.6)
    xs, ys = zip(*[(p[0], p[1]) for p in plan.points])
    ax.plot(xs, ys, "b-", lw=1.5, label="plan")
    for p, r in list(zip(plan.points, plan.radii_m))[::6]:
        ax.add_patch(plt.Circle((p[0], p[1]), r, fill=False, ec="purple", alpha=0.4))
    sx, sy = zip(*[(p[0], p[1]) for p in sp.points])
    ax.plot(sx, sy, "r--", lw=1, label="smoothed")
    for lm in lms:
        ax.add_patch(plt.Circle((lm.x, lm.y), lm.capture_m, fill=False, ec="gold", lw=2))
        ax.plot(lm.x, lm.y, "*", c="gold", ms=14, mec="k")
    ax.plot(*start, "go", ms=9)
    ax.plot(*goal, "rX", ms=11)
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title("UA 3D plan: route, uncertainty radius (purple), landmark swath (gold)")
    if a.save:
        fig.savefig(a.save, dpi=130, bbox_inches="tight")
        print("saved", a.save)
    if not a.no_plot and not a.save:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
