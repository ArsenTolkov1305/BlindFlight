"""3D UA-Hybrid planner benchmark: Rust (ua_core.search3d) vs Python on any board.

Examples:
    python tools/bench_3d.py                                   # compare rust vs python
    python tools/bench_3d.py --size 80 --soak 60               # + thermal soak on Rust
    python tools/bench_3d.py --backend rust --size 100         # rust only
    python tools/bench_3d.py --out ~/test_results/bench3d.json # save json + md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

from uahybrid.drift3d import ErrorBudget
from uahybrid.planners import ua3d
from uahybrid.planners.ua3d import Landmark, Plan3DParams, plan_3d
from uahybrid.terrain import synthetic_terrain
from uahybrid.wind import WindField


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def system_info() -> dict:
    info: dict = {
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "board": _read("/proc/device-tree/model"),
        "mem_gb": None,
        "freq_mhz_max": None,
    }
    meminfo = _read("/proc/meminfo")
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith("MemTotal"):
                info["mem_gb"] = round(int(line.split()[1]) / 1024 / 1024, 2)
                break
    fmax = _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
    if fmax and fmax.isdigit():
        info["freq_mhz_max"] = int(fmax) // 1000
    return info


def peak_rss_mb() -> float | None:
    status = _read("/proc/self/status")
    if status:
        for line in status.splitlines():
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024.0
    return None


def cpu_temp_c() -> float | None:
    for i in range(10):
        v = _read(f"/sys/class/thermal/thermal_zone{i}/temp")
        if v and v.lstrip("-").isdigit():
            return int(v) / 1000.0
    return None


def cpu_freq_mhz() -> int | None:
    v = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return int(v) // 1000 if v and v.isdigit() else None


def make_scenarios(size: int, res_m: float, n_maps: int):
    winds = [
        WindField(base_enu=(0.0, 0.0, 0.0), shear_mps_per_100m=0.0),
        WindField(base_enu=(3.0, -2.0, 0.0), shear_mps_per_100m=1.5),
        WindField(base_enu=(-7.0, 4.0, 0.0), shear_mps_per_100m=0.5),
    ]
    scenarios = []
    span = size * res_m
    start_xy = (100.0, 100.0)
    goal_xy = ((size - 4) * res_m, (size - 5) * res_m)
    lms = (
        Landmark(x=span * 0.45, y=span * 0.52, capture_m=250.0, sigma_xy_m=8.0),
        Landmark(x=span * 0.78, y=span * 0.72, capture_m=220.0, sigma_xy_m=12.0),
    )
    budget = ErrorBudget()
    prm = Plan3DParams(slack=0.3, r_max_m=700.0)

    for seed in range(n_maps):
        hm = synthetic_terrain(size, res_m, seed=seed, relief_m=100.0 + 5 * (seed % 5), smooth_cells=6.0)
        wind = winds[seed % len(winds)]
        scenarios.append((hm, start_xy, goal_xy, wind, budget, prm, lms))
    return scenarios


def bench_backend(scenarios: list, backend: str, repeats: int) -> dict:
    # warm-up
    plan_3d(*scenarios[0], backend=backend)

    times_per_map: list[float] = []
    exp_p1, exp_p2 = 0, 0
    found = 0

    for _ in range(repeats):
        for sc in scenarios:
            t0 = time.perf_counter()
            res = plan_3d(*sc, backend=backend)
            dt = time.perf_counter() - t0
            times_per_map.append(dt)
            if res is not None:
                found += 1
                exp_p1 += res.stats.get("expanded_phase1", 0)
                exp_p2 += res.stats.get("expanded_phase2", 0)

    times_per_map.sort()
    n = len(times_per_map)
    med = statistics.median(times_per_map)
    p95 = times_per_map[min(n - 1, math.ceil(0.95 * n) - 1)]
    total_exp = exp_p1 + exp_p2
    total_t = sum(times_per_map)
    return {
        "backend": backend,
        "runs": n,
        "found": found,
        "median_ms": med * 1000.0,
        "p95_ms": p95 * 1000.0,
        "max_ms": times_per_map[-1] * 1000.0,
        "expansions_per_s": (total_exp / total_t) if total_t > 0 else 0.0,
    }


def soak(sc: tuple, backend: str, seconds: float) -> dict:
    t_start = time.perf_counter()
    t_end = t_start + seconds
    samples: list[float] = []
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        plan_3d(*sc, backend=backend)
        samples.append(time.perf_counter() - t0)
    if not samples:
        return {"seconds": seconds, "runs": 0}
    q = max(1, len(samples) // 5)
    first = statistics.median(samples[:q])
    last = statistics.median(samples[-q:])
    return {
        "seconds": seconds,
        "backend": backend,
        "runs": len(samples),
        "median_ms": statistics.median(samples) * 1000.0,
        "slowdown_pct": (last / first - 1.0) * 100.0,
        "temp_end_c": cpu_temp_c(),
        "freq_end_mhz": cpu_freq_mhz(),
    }


def verdict(p95_ms: float, budget_s: float) -> dict:
    ratio = (p95_ms / 1000.0) / budget_s
    if ratio <= 0.2:
        level, text = "GREEN", "large margin: 3D replanning is comfortably real-time"
    elif ratio <= 0.5:
        level, text = "YELLOW", "works, but budget for worst-case maps"
    else:
        level, text = "RED", "too slow for in-flight 3D replanning at this grid size"
    return {"budget_s": budget_s, "p95_s": p95_ms / 1000.0, "ratio": ratio, "level": level, "text": text}


def to_markdown(res: dict) -> str:
    si = res["system"]
    L = [
        f"# 3D Planner benchmark - {si.get('board') or si['machine']}",
        "",
        f"- CPU: x{si['cpus']} ({si['machine']}), max {si['freq_mhz_max']} MHz | RAM: {si['mem_gb']} GB | Python {si['python']}",
        f"- Grid: {res['size']}x{res['size']} (res={res['res_m']} m), {res['n_maps']} maps x {res['repeats']} repeats, HAVE_RUST={res['have_rust']}",
        "",
        "| backend | median / map | p95 / map | max / map | expansions/s | found |",
        "|---|---|---|---|---|---|",
    ]
    for b in res["results"]:
        L.append(
            f"| {b['backend']} | {b['median_ms']:.1f} ms | {b['p95_ms']:.1f} ms | {b['max_ms']:.1f} ms | "
            f"{b['expansions_per_s']:.0f} | {b['found']}/{b['runs']} |"
        )
    if len(res["results"]) == 2:
        py_r = next(x for x in res["results"] if x["backend"] == "python")
        rs_r = next(x for x in res["results"] if x["backend"] == "rust")
        if rs_r["median_ms"] > 0:
            L.append(f"\n**Speedup (Rust vs Python): {py_r['median_ms'] / rs_r['median_ms']:.1f}x**")
    if res.get("peak_rss_mb"):
        L.append(f"Peak RAM: {res['peak_rss_mb']:.0f} MB (of {si['mem_gb']} GB)")
    if res.get("soak") and res["soak"].get("runs"):
        s = res["soak"]
        L.append(
            f"Soak {s['seconds']:.0f}s ({s['backend']}): {s['runs']} runs, med {s['median_ms']:.1f} ms, "
            f"slowdown {s['slowdown_pct']:+.1f}%, temp {s['temp_end_c']} C, freq {s['freq_end_mhz']} MHz"
        )
    v = res["verdict"]
    L += ["", f"**Verdict: {v['level']}** - p95 {v['p95_s']:.2f}s vs budget {v['budget_s']:.1f}s (ratio {v['ratio']:.2f}). {v['text']}"]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=60, help="terrain grid size (NxN)")
    ap.add_argument("--res", type=float, default=25.0, help="meters per cell")
    ap.add_argument("--maps", type=int, default=4, help="number of synthetic maps")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--backend", choices=("both", "rust", "python"), default="both")
    ap.add_argument("--soak", type=float, default=0.0, help="seconds of sustained load on fastest backend")
    ap.add_argument("--airspeed", type=float, default=18.0)
    ap.add_argument("--max-travel", type=float, default=100.0)
    ap.add_argument("--out", help="save JSON + .md report")
    a = ap.parse_args(argv)

    backends = []
    if a.backend in ("both", "python"):
        backends.append("python")
    if a.backend in ("both", "rust"):
        if ua3d.HAVE_RUST:
            backends.append("rust")
        elif a.backend == "rust":
            print("ua_core (Rust) is not built!", file=sys.stderr)
            return 1

    scenarios = make_scenarios(a.size, a.res, a.maps)
    results = [bench_backend(scenarios, b, a.repeats) for b in backends]

    soak_res = None
    if a.soak > 0:
        soak_backend = "rust" if "rust" in backends else "python"
        soak_res = soak(scenarios[0], soak_backend, a.soak)

    primary = next((r for r in results if r["backend"] == "rust"), results[0])
    res = {
        "system": system_info(),
        "size": a.size,
        "res_m": a.res,
        "n_maps": a.maps,
        "repeats": a.repeats,
        "have_rust": ua3d.HAVE_RUST,
        "results": results,
        "soak": soak_res,
        "peak_rss_mb": peak_rss_mb(),
        "verdict": verdict(primary["p95_ms"], a.max_travel / a.airspeed),
    }

    md = to_markdown(res)
    print(md)
    if a.out:
        out = Path(a.out)
        out.write_text(json.dumps(res, indent=2))
        out.with_suffix(".md").write_text(md + "\n")
        print(f"\nsaved: {out} , {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
