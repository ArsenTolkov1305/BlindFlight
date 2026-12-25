<div align="center">

<img src="assets/banner.svg" alt="BlindFlight Banner" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![ArduPilot](https://img.shields.io/badge/ArduPlane-4.5.7-007ACC?style=flat-square)](https://ardupilot.org/plane/)
[![License](https://img.shields.io/badge/License-MIT-2EA043?style=flat-square)](LICENSE)
[![CI](https://img.shields.io/badge/CI-pytest%20%7C%20ruff%20%7C%20mypy-brightgreen?style=flat-square)](.github/workflows/ci.yml)

<br/>

[Overview](#overview) ·
[Philosophy](#navigation-philosophy) ·
[Architecture](#architecture) ·
[Benchmarks](#benchmarks) ·
[Quickstart](#quickstart) ·
[Structure](#project-structure)

</div>

---

## Overview

When GNSS signals are unavailable or degraded, dead-reckoning navigation inevitably accumulates position drift.

- **Classical A\*** minimizes path length tightly around terrain and obstacles, leading to high collision rates under drift.
- **Static obstacle inflation** applies a fixed safety margin everywhere—choking narrow corridors while still failing on long-range segments.
- **BlindFlight (`UA-Hybrid`)** tracks an analytical position-uncertainty radius $r_{\text{err}}(s)$ along the trajectory, dynamically expanding terrain clearance as uncertainty grows and routing through known visual landmarks to reset accumulated drift.

Designed with strict edge-compute discipline: no heavy neural networks or bloated middleware required.

---

## Navigation Philosophy

Long-range autonomy without GNSS relies on **bounded uncertainty between absolute fixes**, not on assuming zero-drift sensors:

1. **Landmark-to-Landmark Routing (`ua3d.py`):** Instead of flying a blind straight line, the planner bends trajectories through recognizable ground landmarks within a configurable length overhead (default `≤ +30%`), ensuring the uncertainty radius stays inside the camera capture swath.
2. **Continuous Drift Tracking (`drift3d.py`):** Models cumulative error from heading, airspeed scale, wind uncertainty, and random walk.
3. **Graceful Degradation (VO → Fallback):**
   - Between landmarks, a lightweight optical-flow pipeline (`320×240 grayscale`) provides visual odometry on low-power ARM boards.
   - Over low-texture regions (water, fog, dusk), the system automatically falls back to dead reckoning (compass + airspeed + frozen wind estimate).
4. **Honest State Integration (`ArduPlane 4.5.7`):** The autopilot's `EKF3` remains the primary state owner. The companion computer acts as an observer/advisor (`SHADOW` / `ADVISORY`), sending `ODOMETRY` with explicit covariance and `reset_counter` increments only when a validated fix is accepted.

**Target Companion Hardware:** `Radxa Zero 3W (2 GB RAM)` running headless Debian/Armbian CLI, paired with `Matek H743-Wing V3` and an analog `Caddx Ratel Pro` camera via USB UVC capture.

---

## Architecture

```mermaid
flowchart LR
    subgraph Planning ["Global Planning (2D / 3D)"]
        DEM["Terrain & Wind\n(terrain.py, wind.py)"] --> Planner["UA-3D A* Planner\n(planners/ua3d.py)"]
        Drift["Error Budget\n(drift3d.py)"] --> Planner
        Planner --> Smooth["Path Smoothing\n(smooth.py)"]
    end

    subgraph Runtime ["Onboard / Replay Loop"]
        FC["ArduPlane 4.5.7\n(MAVLink2 / EKF3)"] <--> Bridge["pymavlink Bridge\n(runtime/mav_in.py)"]
        VO["Lightweight VO\n(Optical Flow / Fallback)"] --> Drift
        LM["Landmark Matcher\n(ORB / AKAZE)"] --> Drift
        Bridge --> Integrity["Integrity Monitor\n(L0 Rules / L1 Stats)"]
    end
```

---

## Benchmarks

Monte Carlo evaluation across **100 randomized 2D maps** (`200×200` grids, dense obstacle clusters, intermittent GNSS coverage):

| Planner | Planned (%) | Crash Rate ($\alpha=0.02$) | Crash Rate ($\alpha=0.04$) | Crash Rate ($\alpha=0.08$) | Path Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard A\*** ($r=0$) | 100% | 64.0% | 65.0% | 68.0% | 1.00× |
| **Static Inflation** ($r=4$) | 100% | 4.0% | 5.0% | 12.0% | 1.03× |
| **Static Inflation** ($r=8$) | 96% | 2.0% | 2.0% | 3.0% | 1.11× |
| **UA-A\* (BlindFlight)** | **100%** | **3.0%** | **3.0%** | **5.0%** | **1.04–1.06×** |

---

## Quickstart

```bash
# Clone & install
git clone [https://github.com/ArsenTolkov1305/BlindFlight.git](https://github.com/ArsenTolkov1305/BlindFlight.git)
cd BlindFlight
pip install -e .

# Run test suite (16 modules)
pytest -v

# Run 2D uncertainty-aware demo
python experiments/demo_ua.py 42

# Run 3D wind + terrain + landmark demo
python experiments/demo_world_3d.py

# Benchmark target hardware budget
python tools/bench_board.py
```

---

## Project Structure

```text
BlindFlight/
├── assets/               # Animated SVG banner
├── configs/              # Default YAML parameters
├── src/uahybrid/
│   ├── planners/         # astar.py, ua_astar.py, ua_astar_rs.py, ua3d.py
│   ├── drift.py          # 2D drift model
│   ├── drift3d.py        # 3D error budget, DriftTracker & fix gating
│   ├── terrain.py        # HeightMap, AGL clearance & dilation
│   ├── wind.py           # Wind triangle & AR(1) gusts
│   ├── smooth.py         # Curvature-constrained path smoothing
│   ├── shield.py         # Distance-transform reactive clearance shield
│   ├── geo.py            # Coordinate transforms
│   ├── world.py          # World & belief map utilities
│   ├── sim.py            # Monte Carlo flight simulator
│   └── metrics.py        # Evaluation metrics
├── experiments/          # Reproducible demos & comparison scripts
├── results/              # Benchmark CSVs, plots & hardware logs
├── tools/                # Board benchmarking (bench_board.py)
├── tests/                # Pytest verification suite
├── PLAN.md               # Engineering roadmap to v1.0.0
└── PROMTS.md             # Staged implementation prompt guide
```

> **Note:** Rust acceleration bindings (`ua_astar_rs.py`) gracefully fall back to Python when the optional native extension is not built.

---

## Roadmap

See [`PLAN.md`](PLAN.md) for the full milestone checklist (`integrity/`, `runtime/` with `pymavlink`, `vision/` lightweight VO + landmark matching, SITL verification, and `Radxa Zero 3W` bench testing).

---

## License

MIT License — see [`LICENSE`](LICENSE).  
**Author:** Arsen Tolkov · [@ArsenTolkov1305](https://github.com/ArsenTolkov1305)
