"""Experiment rounds of the cross-view study.

CV_ROUND unset or ''  -> round 1 (original paths, unchanged behaviour)
CV_ROUND=r2           -> round 2 (re-training with the protocol fixes of train_species.py --protocol r2):
                         run ids 'r2_<M>_s<seed>', freeze file outputs/crossview/CONFIG_FROZEN_r2.json,
                         shared results in results/crossview/r2/, figures in outputs/crossview/figures/r2/.
Per-run folders (runs/, checkpoints/, results/crossview/<run id>/) are separated by the run-id prefix."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = os.environ.get("CV_ROUND", "").strip()
PREFIX = f"{ROUND}_" if ROUND else ""
FROZEN = ROOT / "outputs/crossview" / (f"CONFIG_FROZEN_{ROUND}.json" if ROUND else "CONFIG_FROZEN.json")
SHARED = (ROOT / "results/crossview" / ROUND) if ROUND else (ROOT / "results/crossview")
FIG = (ROOT / "outputs/crossview/figures" / ROUND) if ROUND else (ROOT / "outputs/crossview/figures")


def letter(run_id):
    """Model letter (A-E) of a run id such as 'B_s123' or 'r2_B_s123'."""
    return run_id[len(PREFIX):].split("_")[0] if run_id.startswith(PREFIX) else run_id.split("_")[-2]
