import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_inference_benchmark_quick():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/benchmark.py"), "--quick"], cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    import json
    res = json.load(open(ROOT / "outputs/benchmark/benchmark_quick.json"))
    for k in ["A_no_depth", "D_precomputed_depth_cache", "D_live_depth_estimation"]:
        assert res["end_to_end"][k]["mean_ms"] > 0
    assert res["end_to_end"]["D_live_depth_estimation"]["mean_ms"] > res["end_to_end"]["D_precomputed_depth_cache"]["mean_ms"]
    assert abs(res["flops"]["A_pose_model"]["GMACs"] * 2 - res["flops"]["A_pose_model"]["GFLOPs"]) < 1e-6
