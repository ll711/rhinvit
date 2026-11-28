"""Frozen RhinoViT release - paths, frozen configuration and integrity checks (read-only, no training code).

All paths are relative to the release root (the folder that contains SHA256SUMS.txt). Hugging Face access is
forced offline: OWLv2 and Depth Anything V2 are loaded ONLY from weights/third_party/ inside the release.
"""
import hashlib, json, os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
CONFIGS = ROOT / "configs"
WEIGHTS = ROOT / "weights"
GOLDEN = ROOT / "golden"
RESULTS = ROOT / "results"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_config(name):
    return json.load(open(CONFIGS / name, encoding="utf-8"))


def inference_config():
    return load_config("inference_config.json")


def models_config():
    return load_config("models.json")


def verify_checksums(sums_file=None, only=None):
    """Recompute SHA-256 of every file listed in SHA256SUMS.txt (or the subset `only`)."""
    sums_file = Path(sums_file or ROOT / "SHA256SUMS.txt")
    bad, n = [], 0
    for line in open(sums_file, encoding="utf-8").read().splitlines():
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        if only is not None and rel not in only:
            continue
        n += 1
        p = ROOT / rel
        if not p.exists():
            bad.append({"file": rel, "problem": "missing"})
        elif sha256(p) != h:
            bad.append({"file": rel, "problem": "sha256 mismatch"})
    return {"checked": n, "failed": bad, "ok": not bad}


def gpu_info():
    import platform, subprocess
    import torch
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "platform": platform.platform()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu": p.name, "gpu_total_vram_MB": round(p.total_memory / 2 ** 20), "compute_capability": f"{p.major}.{p.minor}",
                     "bf16_supported": torch.cuda.is_bf16_supported()})
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm",
                                             "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:                                   # noqa: BLE001 - informational only
        info["nvidia_smi"] = f"unavailable: {e}"
    try:
        import transformers, cv2, numpy
        info.update({"transformers": transformers.__version__, "opencv": cv2.__version__, "numpy": numpy.__version__})
    except Exception:                                        # noqa: BLE001
        pass
    return info


def gpu_tag():
    import re
    import torch
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
