"""Shared helpers for V2 scripts."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def best_ckpt():
    """V1 Standard-ViT (2D PE) baseline checkpoint with the highest AP-10K VALIDATION AP."""
    best = max(sorted((ROOT / "checkpoints/baseline").glob("seed*/summary.json")), key=lambda p: json.load(open(p))["best_val_AP"])
    return best.parent / "best.pth"
