"""--freeze : lock the experiment list + main-model choice BEFORE any test / drone evaluation.
               Main model rule (pre-registered): highest mean close-range VALIDATION fine macro-F1 over
               seeds; its representative run = best validation seed. Drone results are never used.
   --tables : aggregate raw results into CSV/JSON/Markdown for the report."""
import argparse, glob, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from src.crossview.rounds import FROZEN, PREFIX, ROUND, SHARED

RES = ROOT / "results/crossview"
LETTERS = ["A", "B", "C", "D", "E"]; SEEDS = [42, 123, 2026]


def runs():
    out = {}
    for L in LETTERS:
        for s in SEEDS:
            e = f"{PREFIX}{L}_s{s}"
            if (RES / e / "metrics_val.json").exists():
                out[e] = json.load(open(RES / e / "metrics_val.json"))
    return out


def freeze():
    R = runs()
    mean = {L: np.mean([R[f"{PREFIX}{L}_s{s}"]["best_val_fine_macroF1"] for s in SEEDS if f"{PREFIX}{L}_s{s}" in R]) for L in LETTERS if any(f"{PREFIX}{L}_s{s}" in R for s in SEEDS)}
    main = max(mean, key=mean.get)
    reps = {L: max([f"{PREFIX}{L}_s{s}" for s in SEEDS if f"{PREFIX}{L}_s{s}" in R], key=lambda e: R[e]["best_val_fine_macroF1"]) for L in mean}
    h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    rec = {"round": ROUND or "r1", "frozen_at": time.strftime("%FT%T"), "experiments": sorted(R), "val_fine_macroF1_mean": mean, "main_model": main,
           "main_model_run": reps[main], "representatives": reps, "rule": "main = argmax mean VAL fine macro-F1; representative = best VAL seed",
           "kselect": {p.split("_K")[-1]: json.load(open(p + "/metrics_val.json"))["best_val_fine_macroF1"] for p in sorted(glob.glob(str(RES / f"{PREFIX}kselect_A_K*")))},
           "code_sha256": {str(p.relative_to(ROOT)): h(p) for p in sorted(list((ROOT / "src/crossview").glob("*.py")) + list((ROOT / "scripts/crossview").glob("*.py")))},
           "manifest_sha256": h(ROOT / "datasets/manifests_crossview/MANIFEST_SHA256.json"),
           "checkpoints": {e: h(ROOT / "checkpoints/crossview" / e / "best.pth") for e in R}}
    FROZEN.parent.mkdir(parents=True, exist_ok=True); json.dump(rec, open(FROZEN, "w"), indent=1); print(json.dumps({k: v for k, v in rec.items() if k not in ("code_sha256", "checkpoints")}, indent=1))


def md_table(df):
    """Markdown table without the optional 'tabulate' dependency."""
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def ms(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else (f"{v[0]:.3f}" if v else "-")


def tables():
    R = runs(); out = SHARED / "tables"; out.mkdir(parents=True, exist_ok=True)
    rows = []
    for L in LETTERS:
        es = [f"{PREFIX}{L}_s{s}" for s in SEEDS if f"{PREFIX}{L}_s{s}" in R]
        if es:
            rows.append({"model": L, "seeds": len(es), "val_fine_macroF1": ms([R[e]["best_val_fine_macroF1"] for e in es]),
                         "val_coarse_bal_acc": ms([R[e]["coarse_balanced_acc"] for e in es]), "val_rhino_recall": ms([R[e]["rhino_recall"] for e in es]),
                         "val_rhino_precision": ms([R[e]["rhino_precision"] for e in es]), "unknown_threshold": ms([R[e]["unknown_threshold"] for e in es])})
    pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
    md = ["## Validation (close-range)", md_table(pd.DataFrame(rows))]
    for split in ("close_test", "drone_test"):
        p = SHARED / f"eval_{split}/metrics.json"
        if not p.exists():
            continue
        M = json.load(open(p)); rows = []
        keys = ["coarse_accuracy", "coarse_balanced_accuracy", "coarse_macroF1", "rhino_recall", "rhino_precision", "false_positive_rate_rhino",
                "other_animal_as_rhino_rate", "other_animal_as_background_rate", "background_as_rhino_rate", "unknown_rejection_rate",
                "rhino_recall_with_unknown_as_miss", "fine_accuracy", "fine_macroF1_present_classes"]
        for L in LETTERS:
            es = [f"{PREFIX}{L}_s{s}" for s in SEEDS if f"{PREFIX}{L}_s{s}" in M]
            if es:
                rows.append({"model": L, **{k: ms([M[e][k] for e in es]) for k in keys}})
        df = pd.DataFrame(rows); df.to_csv(out / f"{split}.csv", index=False); md += [f"## {split}", md_table(df)]
        sl = []
        for e, m in M.items():
            for k, v in m.get("by_box_px", {}).items():
                sl.append({"exp": e, "slice": k, **v})
            for k, v in m.get("by_species_raw", {}).items():
                sl.append({"exp": e, "slice": f"species:{k}", "n": v["n"], "pred_rhino_rate": v["pred_coarse"]["Rhinoceros"], "pred_background_rate": v["pred_coarse"]["Background"],
                           "fine_correct": v["fine_correct"]})
        pd.DataFrame(sl).to_csv(out / f"{split}_slices.csv", index=False)
    (out / "tables.md").write_text("\n\n".join(md)); print("\n\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--freeze", action="store_true"); ap.add_argument("--tables", action="store_true"); a = ap.parse_args()
    if a.freeze:
        freeze()
    if a.tables:
        tables()
