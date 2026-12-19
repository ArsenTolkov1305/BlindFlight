# Board benchmark - AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD

- CPU: AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD x12 (AMD64), max None MHz
- RAM: None GB | Python 3.11.18 | numpy 2.4.6
- Grid 200x200, batch of 5 maps, quick=False

| workload | median / map | p95 / map |
|---|---|---|
| distance_map | 1.0 ms | 1.1 ms |
| inflate | 0.0 ms | 0.0 ms |
| astar | 16.3 ms | 19.8 ms |
| ua_astar | 143.4 ms | 144.6 ms |

UA-A* expansions/s: 90019
Wind edges/s: 2897106 | Python loop: 18.8 Mops/s
Soak 60s: 258 runs, slowdown -0.6%, temp None, freq None MHz

**Verdict: GREEN** - UA-A* p95 0.14s vs budget 5.6s (ratio 0.03). large margin: replanning on this machine is comfortably real-time
