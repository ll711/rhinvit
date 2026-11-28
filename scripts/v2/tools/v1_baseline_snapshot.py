"""Record (or verify) the RhinoViT V1 baseline: SHA-256 of V1 source, configs, tests,
checkpoints and result files. Usage: --mode record | verify"""
import argparse, hashlib, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
V1_GLOBS = ["src/models/*.py", "src/data/ap10k_*.py", "src/data/transforms.py", "src/losses/*.py", "src/metrics/*.py",
            "src/engine.py", "src/utils/*.py", "configs/*.yaml", "scripts/*.py", "tests/test_data.py", "tests/test_model.py",
            "tests/test_metrics.py", "tests/test_env.py", "tests/test_benchmark.py", "checkpoints/*/seed*/best.pth",
            "checkpoints/*/seed*/summary.json", "checkpoints/*/seed*/log.csv", "outputs/eval/**/*.csv", "outputs/eval/**/*.json",
            "outputs/report/*", "outputs/EXPERIMENT_CONFIG_FROZEN.json", "reports/RHINOVIT_V1_TECHNICAL_REPORT.md", "depth_cache/da2_small/meta.json"]
OUT = ROOT / "results/v2/v1_baseline_snapshot.json"


def snap():
    files = {}
    for g in V1_GLOBS:
        for p in sorted(ROOT.glob(g)):
            if p.is_file():
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for b in iter(lambda: f.read(1 << 20), b""):
                        h.update(b)
                files[str(p.relative_to(ROOT))] = h.hexdigest()
    return files


ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="record"); a = ap.parse_args()
cur = snap()
if a.mode == "record":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_files": len(cur), "files": cur}, open(OUT, "w"), indent=1)
    print("recorded", len(cur), "files")
else:
    ref = json.load(open(OUT))["files"]
    changed = [k for k in ref if cur.get(k) != ref[k]]; missing = [k for k in ref if k not in cur]
    rep = {"verified": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_ref": len(ref), "changed": changed, "missing": missing,
           "unchanged": len(ref) - len(changed) - len(missing)}
    json.dump(rep, open(OUT.parent / "v1_regression_hash_check.json", "w"), indent=1); print(rep)
