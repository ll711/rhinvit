"""Run a set of (config, seed, overrides) trainings sequentially.

  python scripts/run_ablation.py --stage hparam     # validation-only HP search on Model A
  python scripts/run_ablation.py --stage alpha_c    # choose Model C's fixed alpha on VAL
  python scripts/run_ablation.py --stage main       # A/B/C/D + controls, 3 seeds each
"""
import _bootstrap  # noqa: F401
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = _bootstrap.ROOT
SEEDS = [42, 123, 2026]


def run(config, seed, out, opts, no_ckpt):
    if (Path(out) / "summary.json").exists():
        print("skip (done)", out, flush=True)
        return
    cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--config", config, "--seed", str(seed), "--out", str(out)]
    if (Path(out) / "last.pth").exists():
        cmd.append("--resume")
    if opts:
        cmd += ["--opts"] + opts
    if no_ckpt:
        cmd.append("--no-ckpt")
    print("RUN", " ".join(cmd), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "stdout.log", "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"FAILED {out}")
    print("done", json.load(open(Path(out) / "summary.json"))["best_val_AP"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    if args.stage == "hparam":
        grid = {"model.backbone": ["vit_small_patch16_224.augreg_in21k_ft_in1k", "vit_small_patch16_224.dino"],
                "train.lr_backbone": [1e-5, 5e-5], "train.lr_new": [1e-4, 5e-4]}
        for vals in itertools.product(*grid.values()):
            opts = [f"{k}={v}" for k, v in zip(grid, vals)] + args.extra
            tag = "_".join(str(v).split(".")[-1] for v in vals)
            for s in SEEDS:
                run("configs/baseline.yaml", s, ROOT / "outputs/hparam_search" / tag / f"seed{s}", opts, True)
    elif args.stage == "hparam2":   # extension: best point of the first grid was on its corner
        for lb, ln in [(1e-4, 5e-4), (5e-5, 1e-3), (1e-4, 1e-3)]:
            opts = ["model.backbone=vit_small_patch16_224.dino", f"train.lr_backbone={lb}", f"train.lr_new={ln}"] + args.extra
            tag = f"dino_{lb:g}_{ln:g}"
            for s in SEEDS:
                run("configs/baseline.yaml", s, ROOT / "outputs/hparam_search" / tag / f"seed{s}", opts, True)
    elif args.stage == "alpha_c":
        for a in [0.1, 0.5, 1.0]:
            for s in SEEDS:
                run("configs/fixed_depth.yaml", s, ROOT / "outputs/alpha_c_search" / f"alpha{a}" / f"seed{s}",
                    [f"model.alpha_init={a}"] + args.extra, True)
    elif args.stage == "main":
        for cfg in args.only or ["baseline", "rhinovit", "fixed_depth", "depth_only", "ctrl_const_depth", "ctrl_shuffle_depth"]:
            for s in SEEDS:
                run(f"configs/{cfg}.yaml", s, ROOT / "checkpoints" / cfg / f"seed{s}", args.extra, False)
    else:
        raise SystemExit("unknown stage")


if __name__ == "__main__":
    main()
