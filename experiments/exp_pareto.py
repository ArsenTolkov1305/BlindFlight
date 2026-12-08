import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib
import numpy as np
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from exp_ablation import SCENARIOS, make_scenario  # noqa: E402
from uahybrid.drift import DriftParams  # noqa: E402
from uahybrid.inflate import distance_map, inflate  # noqa: E402
from uahybrid.metrics import path_length  # noqa: E402
from uahybrid.planners.astar import astar  # noqa: E402
from uahybrid.planners.ua_astar import UAParams  # noqa: E402
from uahybrid.planners.ua_astar_rs import HAVE_RUST, ua_astar_fast  # noqa: E402
from uahybrid.sim import simulate_flight  # noqa: E402

STATIC_R = [0, 2, 4, 6, 8, 10, 12]
UA_RMAX = [10, 15, 25]
PAIRS = [(0.04, 0.04), (0.08, 0.08), (0.04, 0.08)]      # (вважає планувальник, насправді)
N_FLIGHTS = 20


def run_job(args):
    scenario, seed = args
    m = make_scenario(scenario, seed)
    dist = distance_map(m.occ)
    base = astar(m.occ, m.start, m.goal)
    base_len = path_length(base)
    touches = any(not m.gps[y, x] for x, y in base)
    static = {f"static r={r}": astar(inflate(m.occ, r, dist), m.start, m.goal) for r in STATIC_R}
    ua_cache, rows = {}, []
    for assumed, real in PAIRS:
        p_real = replace(DriftParams(), drift_rate=real)
        paths = dict(static)
        for rmax in UA_RMAX:
            if (assumed, rmax) not in ua_cache:
                p_plan = replace(DriftParams(), drift_rate=assumed)
                ua_cache[(assumed, rmax)] = ua_astar_fast(m, p_plan, UAParams(r_max=float(rmax)), dist)
            paths[f"UA r_max={rmax}"] = ua_cache[(assumed, rmax)]
        for name, path in paths.items():
            row = {"scenario": scenario, "seed": seed, "assumed": assumed, "real": real,
                   "method": name, "touches_zone": touches, "planned": path is not None,
                   "mission_ok": 0.0}
            if path is not None:
                crashes = sum(simulate_flight(m, path, p_real, np.random.default_rng(seed * 1000 + j)).collided
                              for j in range(N_FLIGHTS))
                row.update(length_ratio=path_length(path) / base_len,
                           crash_rate=crashes / N_FLIGHTS, mission_ok=1 - crashes / N_FLIGHTS)
            rows.append(row)
    return rows


def boot_ci(values, n=1000, seed=0):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values)).mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def summarize(df):
    rows = []
    for (sc, a, r, meth), g in df.groupby(["scenario", "assumed", "real", "method"]):
        lo, hi = boot_ci(g.mission_ok)
        rows.append({"scenario": sc, "assumed": a, "real": r, "method": meth, "maps": len(g),
                     "planned": g.planned.mean(), "mission_ok": g.mission_ok.mean(),
                     "ci_lo": lo, "ci_hi": hi, "length_ratio": g.length_ratio.mean()})
    s = pd.DataFrame(rows)
    s.to_csv("results/pareto_summary.csv", index=False)
    for (sc, a, r), g in s.groupby(["scenario", "assumed", "real"], sort=False):
        static = g[g.method.str.startswith("static")]
        best = static.sort_values(["mission_ok", "length_ratio"], ascending=[False, True]).iloc[0]
        show = pd.concat([best.to_frame().T, g[g.method.str.startswith("UA")]])
        print(f"\n=== {sc}: планувальник вважає дрейф {a}, насправді {r}; карт: {int(g.maps.iloc[0])} ===")
        print(show[["method", "planned", "mission_ok", "ci_lo", "ci_hi", "length_ratio"]]
              .round(2).to_string(index=False))
    return s


def plot(s):
    scenarios = [sc for sc in SCENARIOS if sc in set(s.scenario)]
    fig, axes = plt.subplots(len(scenarios), len(PAIRS), figsize=(13, 3.6 * len(scenarios)), squeeze=False)
    for i, sc in enumerate(scenarios):
        for j, (a, r) in enumerate(PAIRS):
            ax = axes[i][j]
            g = s[(s.scenario == sc) & (s.assumed == a) & (s.real == r)]
            st = g[g.method.str.startswith("static")].copy()
            st["r"] = st.method.str.extract(r"=(\d+)").astype(int)
            st = st.sort_values("r")
            ax.plot(st.length_ratio, 1 - st.mission_ok, "o-", c="gray", label="статичне r")
            for _, row in st.iterrows():
                ax.annotate(str(int(row.r)), (row.length_ratio, 1 - row.mission_ok), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
            ua = g[g.method.str.startswith("UA")]
            ax.scatter(ua.length_ratio, 1 - ua.mission_ok, c="royalblue", marker="D", s=50, label="UA-A*", zorder=5)
            for _, row in ua.iterrows():
                ax.annotate(row.method.split("=")[1], (row.length_ratio, 1 - row.mission_ok), fontsize=7,
                            xytext=(3, -9), textcoords="offset points", color="royalblue")
            ax.set_title(f"{sc}: вважає {a}, насправді {r}", fontsize=9)
            ax.set_xlabel("довжина відносно A*")
            ax.set_ylabel("частка невдач")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/pareto.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=100)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    jobs = [(sc, s) for sc in SCENARIOS for s in range(args.first_seed, args.first_seed + args.maps)]
    print("UA-A* backend:", "Rust" if HAVE_RUST else "Python")
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(tqdm(pool.map(run_job, jobs), total=len(jobs)))
    else:
        results = [run_job(j) for j in tqdm(jobs)]
    df = pd.DataFrame([row for rows in results for row in rows])
    df = df[(df.scenario != "random") | df.touches_zone]          # звичайні карти: лише де A* заходить у зону
    df.to_csv("results/pareto.csv", index=False)
    plot(summarize(df))
    print("\nГрафік: results/pareto.png, таблиця: results/pareto_summary.csv")


if __name__ == "__main__":
    main()