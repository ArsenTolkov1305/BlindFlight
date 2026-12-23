"""Board-agnostic benchmark: can THIS computer run UA-Hybrid planning in real time?

Runs on any Linux/Windows/macOS machine with Python>=3.10 (stdlib + numpy + scipy + uahybrid).
Run it on your laptop first (baseline), then on any candidate companion board and compare.

    python tools/bench_board.py                       # full run (~1 min on a laptop)
    python tools/bench_board.py --quick               # smoke test (~seconds)
    python tools/bench_board.py --soak 120            # + 120 s thermal-throttling test
    python tools/bench_board.py --out laptop.json
    python tools/bench_board.py --compare laptop.json radxa.json

Verdict is derived from physics, not taste: while the planner thinks, the aircraft keeps flying.
    budget_s = max_travel_m / airspeed_mps        (default 100 m / 18 m/s ~= 5.6 s)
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

import numpy as np

from uahybrid.drift import DriftParams
from uahybrid.inflate import distance_map, inflate
from uahybrid.maps import make_map
from uahybrid.planners.astar import astar
from uahybrid.planners.ua_astar import UAParams, ua_astar
from uahybrid.wind import ground_speed_along


# ---------------------------------------------------------------- system info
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
        "numpy": np.__version__,
        "cpus": os.cpu_count(),
        "cpu_model": platform.processor() or None,
        "mem_gb": None,
        "board": _read("/proc/device-tree/model"),
        "freq_mhz_max": None,
    }
    cpuinfo = _read("/proc/cpuinfo")
    if cpuinfo:
        for line in cpuinfo.splitlines():
            if line.lower().startswith(("model name", "hardware")):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    meminfo = _read("/proc/meminfo")
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith("MemTotal"):
                info["mem_gb"] = round(int(line.split()[1]) / 1024 / 1024, 2)
                break
    fmax = _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
    if fmax:
        info["freq_mhz_max"] = int(fmax) // 1000
    return info


def peak_rss_mb() -> float | None:
    """Peak resident memory of THIS process in MB (Linux: VmHWM; else resource; None if unknown)."""
    status = _read("/proc/self/status")
    if status:
        for line in status.splitlines():
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024.0
    try:
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / (1024.0 * 1024.0) if sys.platform == "darwin" else v / 1024.0
    except (ImportError, ValueError):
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


# ---------------------------------------------------------------- timing util
def timeit(fn, repeats: int) -> dict:
    fn()  # warm-up (imports, caches)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return {
        "n": repeats,
        "median_s": statistics.median(ts),
        "p95_s": ts[min(len(ts) - 1, math.ceil(0.95 * len(ts)) - 1)],
        "max_s": ts[-1],
    }


# ---------------------------------------------------------------- workloads
def bench_python_loop(n: int) -> dict:
    def f():
        s = 0
        for i in range(n):
            s += i * i % 7
        return s

    r = timeit(f, 3)
    r["mops_per_s"] = n / r["median_s"] / 1e6
    return r


def bench_wind_edges(n: int) -> dict:
    d = (math.sqrt(0.5), math.sqrt(0.5), 0.0)

    def f():
        w = (3.0, -2.0, 0.0)
        for _ in range(n):
            ground_speed_along(d, 18.0, w)

    r = timeit(f, 3)
    r["edges_per_s"] = n / r["median_s"]
    return r


def bench_planners(size: int, n_obstacles: int, seeds: list[int], repeats: int) -> dict:
    p, ua = DriftParams(), UAParams()
    maps = [make_map(size=size, n_obstacles=n_obstacles, seed=s) for s in seeds]
    out: dict = {}

    out["distance_map"] = timeit(lambda: [distance_map(m.occ) for m in maps], repeats)
    dists = [distance_map(m.occ) for m in maps]
    out["inflate"] = timeit(lambda: [inflate(m.occ, 4.0, d) for m, d in zip(maps, dists)], repeats)
    infl = [inflate(m.occ, 4.0, d) for m, d in zip(maps, dists)]
    out["astar"] = timeit(lambda: [astar(b, m.start, m.goal) for b, m in zip(infl, maps)], repeats)

    stats_list: list[dict] = []

    def run_ua():
        stats_list.clear()
        for m, d in zip(maps, dists):
            st: dict = {}
            ua_astar(m, p, ua, d, stats=st)
            stats_list.append(st)

    out["ua_astar"] = timeit(run_ua, repeats)
    expanded = sum(s.get("expanded", 0) for s in stats_list)
    out["ua_astar"]["expanded_total"] = expanded
    out["ua_astar"]["expansions_per_s"] = expanded / out["ua_astar"]["median_s"] if expanded else None
    # per-plan numbers (the maps list is a batch)
    k = len(maps)
    for name in ("distance_map", "inflate", "astar", "ua_astar"):
        out[name]["per_map_median_s"] = out[name]["median_s"] / k
        out[name]["per_map_p95_s"] = out[name]["p95_s"] / k
    out["maps_per_batch"] = k
    out["grid"] = f"{size}x{size}"
    return out


def soak(seconds: float, size: int, n_obstacles: int) -> dict:
    """Sustained UA-A* load; reports slowdown (thermal throttling) and temperature."""
    m = make_map(size=size, n_obstacles=n_obstacles, seed=0)
    d = distance_map(m.occ)
    p, ua = DriftParams(), UAParams()
    t_end = time.perf_counter() + seconds
    samples: list[tuple[float, float]] = []
    t_start = time.perf_counter()
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        ua_astar(m, p, ua, d)
        samples.append((t0 - t_start, time.perf_counter() - t0))
    if not samples:
        return {"seconds": seconds, "runs": 0}
    q = max(1, len(samples) // 5)
    first = statistics.median(s[1] for s in samples[:q])
    last = statistics.median(s[1] for s in samples[-q:])
    return {
        "seconds": seconds,
        "runs": len(samples),
        "first_fifth_median_s": first,
        "last_fifth_median_s": last,
        "slowdown_pct": (last / first - 1.0) * 100.0,
        "temp_end_c": cpu_temp_c(),
        "freq_end_mhz": cpu_freq_mhz(),
    }


# ---------------------------------------------------------------- verdict
def verdict(res: dict, budget_s: float) -> dict:
    t = res["planners"]["ua_astar"]["per_map_p95_s"]
    ratio = t / budget_s
    if ratio <= 0.2:
        level, text = "GREEN", "large margin: replanning on this machine is comfortably real-time"
    elif ratio <= 0.5:
        level, text = "YELLOW", "works, but budget for the worst case and avoid bigger grids"
    else:
        level, text = "RED", "too slow for in-flight replanning at this grid size (precompute, coarser grid, or faster board)"
    out = {"budget_s": budget_s, "ua_astar_p95_s": t, "ratio": ratio, "level": level, "text": text}
    sk = res.get("soak")
    if sk and sk.get("runs") and sk["slowdown_pct"] > 15:
        out["warning"] = f"sustained load slowed planning by {sk['slowdown_pct']:.0f}% - cooling/throttling problem"
    return out


# ---------------------------------------------------------------- report
def to_markdown(res: dict) -> str:
    si, pl, v = res["system"], res["planners"], res["verdict"]
    L = [f"# Board benchmark - {si.get('board') or si.get('cpu_model') or si['machine']}", ""]
    L += [f"- CPU: {si.get('cpu_model')} x{si['cpus']} ({si['machine']}), max {si.get('freq_mhz_max')} MHz",
          f"- RAM: {si.get('mem_gb')} GB | Python {si['python']} | numpy {si['numpy']}",
          f"- Grid {pl['grid']}, batch of {pl['maps_per_batch']} maps, quick={res['quick']}", ""]
    L += ["| workload | median / map | p95 / map |", "|---|---|---|"]
    for k in ("distance_map", "inflate", "astar", "ua_astar"):
        L.append(f"| {k} | {pl[k]['per_map_median_s'] * 1000:.1f} ms | {pl[k]['per_map_p95_s'] * 1000:.1f} ms |")
    ua = pl["ua_astar"]
    if ua.get("expansions_per_s"):
        L.append(f"\nUA-A* expansions/s: {ua['expansions_per_s']:.0f}")
    if res.get("peak_rss_mb"):
        L.append(f"Peak memory of this benchmark: {res['peak_rss_mb']:.0f} MB (of {si.get('mem_gb')} GB RAM)")
    L.append(f"Wind edges/s: {res['wind_edges']['edges_per_s']:.0f} | Python loop: {res['python_loop']['mops_per_s']:.1f} Mops/s")
    if res.get("soak"):
        s = res["soak"]
        if s.get("runs"):
            L.append(f"Soak {s['seconds']:.0f}s: {s['runs']} runs, slowdown {s['slowdown_pct']:+.1f}%, temp {s['temp_end_c']}, freq {s['freq_end_mhz']} MHz")
    L += ["", f"**Verdict: {v['level']}** - UA-A* p95 {v['ua_astar_p95_s']:.2f}s vs budget {v['budget_s']:.1f}s "
          f"(ratio {v['ratio']:.2f}). {v['text']}"]
    if v.get("warning"):
        L.append(f"**WARNING:** {v['warning']}")
    return "\n".join(L)


def compare(paths: list[str]) -> str:
    rs = [json.loads(Path(p).read_text()) for p in paths]
    names = [Path(p).stem for p in paths]
    base = rs[0]["planners"]["ua_astar"]["per_map_median_s"]
    L = ["| run | CPU | RAM GB | peak MB | UA-A* median | p95 | vs first | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for n, r in zip(names, rs):
        u = r["planners"]["ua_astar"]
        L.append(f"| {n} | {r['system'].get('cpu_model')} x{r['system']['cpus']} | {r['system'].get('mem_gb')} | "
                 f"{(r.get('peak_rss_mb') or 0):.0f} | {u['per_map_median_s'] * 1000:.0f} ms | {u['per_map_p95_s'] * 1000:.0f} ms | "
                 f"{u['per_map_median_s'] / base:.2f}x | {r['verdict']['level']} |")
    return "\n".join(L)


def run(quick: bool = False, soak_s: float = 0.0, size: int = 200, n_obstacles: int = 25,
        airspeed: float = 18.0, max_travel_m: float = 100.0) -> dict:
    seeds = [0, 1] if quick else [0, 1, 2, 3, 4]
    res = {
        "quick": quick,
        "system": system_info(),
        "python_loop": bench_python_loop(200_000 if quick else 2_000_000),
        "wind_edges": bench_wind_edges(5_000 if quick else 100_000),
        "planners": bench_planners(size if not quick else 100, n_obstacles if not quick else 10,
                                   seeds, 2 if quick else 5),
    }
    if soak_s > 0:
        res["soak"] = soak(soak_s, size if not quick else 100, n_obstacles if not quick else 10)
    res["peak_rss_mb"] = peak_rss_mb()
    res["verdict"] = verdict(res, max_travel_m / airspeed)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--soak", type=float, default=0.0, help="seconds of sustained load (throttling test)")
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--obstacles", type=int, default=25)
    ap.add_argument("--airspeed", type=float, default=18.0, help="m/s, for the time budget")
    ap.add_argument("--max-travel", type=float, default=100.0, help="m the aircraft may fly while replanning")
    ap.add_argument("--out", help="write JSON here (+ .md next to it)")
    ap.add_argument("--compare", nargs="+", help="JSON files to compare; no benchmark is run")
    a = ap.parse_args(argv)

    if a.compare:
        print(compare(a.compare))
        return 0
    res = run(a.quick, a.soak, a.size, a.obstacles, a.airspeed, a.max_travel)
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