"""Collect raw results into tables (CSV/JSON/Markdown) for the technical report."""
import _bootstrap  # noqa: F401
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = _bootstrap.ROOT
OUT = ROOT / "outputs/report"
ORDER = ["baseline", "depth_only", "fixed_depth", "rhinovit", "ctrl_const_depth", "ctrl_shuffle_depth"]
NAMES = {"baseline": "A  2D PE (baseline)", "depth_only": "B  depth-only PE", "fixed_depth": "C  2D + fixed-α depth",
         "rhinovit": "D  RhinoViT (learnable α)", "ctrl_const_depth": "D-ctrl constant depth",
         "ctrl_shuffle_depth": "D-ctrl shuffled depth"}


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out_md = []
    # hyper-parameter searches (val only)
    for name in ["hparam_search", "alpha_c_search"]:
        rows = []
        for d in sorted(glob.glob(str(ROOT / "outputs" / name) + "/*/")):   # keep trailing '/'
            v = [json.load(open(f)) for f in sorted(glob.glob(d + "seed*/summary.json"))]
            if v:
                rows.append({"setting": Path(d.rstrip("/")).name, "val_AP (mean ± sd, 3 seeds)": ms([x["best_val_AP"] for x in v]),
                             "seeds": len(v), "best_epochs": [x["best_epoch"] for x in v]})
        if rows:
            df = pd.DataFrame(rows); df.to_csv(OUT / f"{name}.csv", index=False)
            out_md += [f"### {name}", md(df), ""]
    # main runs: validation (from training) + test (from evaluate.py)
    runs = []
    for m in ORDER:
        for f in sorted((ROOT / "checkpoints" / m).glob("seed*/summary.json")):
            s = json.load(open(f))
            runs.append({"model": m, "seed": f.parent.name, "best_epoch": s["best_epoch"], "epochs_run": s["epochs_run"],
                         "train_time_s": s["train_time_s"], "final_alpha": s["final_alpha"],
                         **{f"val_{k}": v for k, v in s["best_val"].items()}})
    R = pd.DataFrame(runs)
    if len(R):
        R.to_csv(OUT / "main_runs_val.csv", index=False)
        test = ROOT / "outputs/eval/test/metrics_per_run.csv"
        T = pd.read_csv(test) if test.exists() else None
        rows = []
        for m in ORDER:
            g = R[R.model == m]
            if g.empty:
                continue
            row = {"model": NAMES[m], "val AP": ms(g.val_AP), "val AP50": ms(g.val_AP50), "val AP75": ms(g.val_AP75)}
            if T is not None:
                t = T[T.model == m]
                row.update({"test AP": ms(t.AP), "test AP50": ms(t.AP50), "test AP75": ms(t.AP75), "test AR": ms(t.AR)})
            if T is not None and m in ("rhinovit", "ctrl_const_depth", "ctrl_shuffle_depth"):
                row["α at best ckpt (per seed)"] = [round(float(x), 4) for x in T[T.model == m].sort_values("seed").alpha]
            elif m == "fixed_depth":
                row["α at best ckpt (per seed)"] = "1.0 (fixed)"
            else:
                row["α at best ckpt (per seed)"] = "-"
            row.update({
                        "best epoch": list(g.best_epoch), "train time / run (s)": f"{g.train_time_s.mean():.0f}"})
            rows.append(row)
        df = pd.DataFrame(rows); df.to_csv(OUT / "ablation_table.csv", index=False)
        out_md += ["### Ablation (mean ± sd over seeds 42/123/2026)", md(df), ""]
        if T is not None:
            # paired per-seed differences vs baseline on TEST
            diffs = []
            for m in ORDER[1:]:
                for met in ["AP", "AP50", "AP75", "AR"]:
                    a = T[T.model == "baseline"].set_index("seed")[met]; b = T[T.model == m].set_index("seed")[met]
                    d = (b - a).dropna()
                    diffs.append({"model": NAMES[m], "metric": met, "per-seed diff vs A": [round(float(x), 4) for x in d.values],
                                  "mean diff": round(float(d.mean()), 4), "seeds better than A": f"{int((d > 0).sum())}/{len(d)}"})
            dd = pd.DataFrame(diffs); dd.to_csv(OUT / "paired_diff_vs_A_test.csv", index=False)
            out_md += ["### Paired per-seed differences vs Model A (test)", md(dd), ""]
            # instance-level bootstrap of mean-OKS difference (seed-averaged OKS per instance)
            I = pd.read_csv(ROOT / "outputs/eval/test/per_instance_oks.csv").dropna(subset=["oks"])
            piv = I.groupby(["model", "ann_id"]).oks.mean().unstack(0)
            rng = np.random.default_rng(0); boot = []
            for m in ORDER[1:]:
                if m not in piv:
                    continue
                d = (piv[m] - piv["baseline"]).dropna().values
                bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
                boot.append({"model": NAMES[m], "mean OKS diff vs A": round(d.mean(), 4),
                             "95% bootstrap CI": f"[{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]",
                             "instances": len(d), "instances better / worse": f"{int((d > 0).sum())} / {int((d < 0).sum())}"})
            bd = pd.DataFrame(boot); bd.to_csv(OUT / "bootstrap_oks_vs_A_test.csv", index=False)
            out_md += ["### Instance-level bootstrap of mean OKS difference vs A (test, 5000 resamples)", md(bd), ""]
            for f in ["keypoint_group_errors.csv", "subgroup_oks.csv"]:
                p = ROOT / "outputs/eval/test" / f
                if p.exists():
                    x = pd.read_csv(p).round(4)
                    out_md += [f"### {f}", md(x), ""]
            pk = pd.read_csv(ROOT / "outputs/eval/test/per_keypoint.csv")
            pkt = pk.groupby(["keypoint", "model"])["pck@0.1"].mean().unstack().reindex(columns=[m for m in ORDER if m in set(pk.model)]).round(3)
            order_kp = list(dict.fromkeys(pk.keypoint))
            pkt = pkt.reindex(order_kp).reset_index()
            pkt.to_csv(OUT / "per_keypoint_pck_test.csv", index=False)
            out_md += ["### Per-keypoint PCK@0.1 (test, mean over seeds)", md(pkt), ""]
            pke = pk.groupby(["keypoint", "model"])["norm_err"].mean().unstack().reindex(columns=[m for m in ORDER if m in set(pk.model)]).reindex(order_kp).round(4).reset_index()
            pke.to_csv(OUT / "per_keypoint_normerr_test.csv", index=False)
            out_md += ["### Per-keypoint mean error / sqrt(area) (test)", md(pke), ""]
    b = ROOT / "outputs/benchmark/benchmark.json"
    if b.exists():
        B = json.load(open(b))
        out_md += ["### Benchmark", "GPU: " + B["gpu"], "```json", json.dumps({k: B[k] for k in ["params", "flops", "end_to_end", "model_only", "stage_latency", "storage", "depth_estimator_input_hw", "example_image_hw"]}, indent=1), "```"]
    (OUT / "report_tables.md").write_text("\n".join(out_md))
    print("\n".join(out_md)[:6000])


if __name__ == "__main__":
    main()
