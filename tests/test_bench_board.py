import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bench_board  # noqa: E402


def test_quick_run_and_report(tmp_path):
    res = bench_board.run(quick=True)
    assert res["verdict"]["level"] in {"GREEN", "YELLOW", "RED"}
    assert res["planners"]["ua_astar"]["per_map_median_s"] > 0
    md = bench_board.to_markdown(res)
    assert "Verdict" in md
    assert res["peak_rss_mb"] is None or res["peak_rss_mb"] > 10
    p = tmp_path / "r.json"
    p.write_text(json.dumps(res))
    assert "| run |" in bench_board.compare([str(p), str(p)])


def test_verdict_thresholds():
    base = {"planners": {"ua_astar": {"per_map_p95_s": 0.1}}}
    assert bench_board.verdict(base, 5.0)["level"] == "GREEN"
    base["planners"]["ua_astar"]["per_map_p95_s"] = 4.0
    assert bench_board.verdict(base, 5.0)["level"] == "RED"