#!/usr/bin/env python
"""RhinoViT - mixed-precision training, validation, test, benchmark and deployment export (single entry point).

Run inside the project's Docker Compose service `vit` (container working dir /workspace = D:\\Github\\rhinvit):
    docker compose exec vit python run_mixed_precision.py                     # --mode all (resumable; finished stages are skipped)
    docker compose exec vit python run_mixed_precision.py --mode train --model E --precision amp_fp16 --seed 123
    docker compose exec vit python run_mixed_precision.py --mode benchmark --model E --precision amp_fp16
Modes: smoke | train | validate | test | benchmark | pipeline | export | freeze | confusion | report | package | hw | infer | all
    docker compose exec vit python run_mixed_precision.py --mode infer --input <drone video or frame folder>   # deployment video inference
On a GPU other than the reference (RTX 5080) the default --mode all runs the hardware comparison (--mode hw) from the package.

Precision modes
  fp32        FP32 weights and FP32 compute (TF32 disabled for matmul and cuDNN in every mode, recorded)
  amp_fp16    FP32 master weights + torch.autocast(float16); training uses torch.amp.GradScaler:
              scale(loss).backward -> unscale_ -> clip_grad_norm_(1.0) -> scaler.step -> scaler.update
  amp_bf16    FP32 master weights + torch.autocast(bfloat16), no scaler (the Round-2 training setting)
  fp16_deploy inference only: FP16 copy of the FP32 weights (model.half()), FP16 image input; the depth map stays FP32
              (model.py pools it in FP32). Never used for training.
Numerically sensitive steps are left to AMP's default policy (LayerNorm / softmax / losses autocast to FP32) and the
places where model.py / the project already force FP32 are kept: depth pooling + normalisation (RelativeDepthEncoding),
species attention-pool softmax (.float()), species logits -> CE loss (.float()), heatmaps -> masked MSE (.float()),
probability aggregation fine -> coarse (FP32 softmax, summed in NumPy). Gradients live on FP32 master weights, so the
gradient-norm reduction for clipping is FP32. The model code (model.py, src/crossview/model.py) is NOT modified.

Training protocol = Round 2 (scripts/crossview/train_species.py --protocol r2), re-implemented here only to add the
precision switch and monitoring: same splits, V1 initialisation, cross-view augmentation (E), AdamW + LRs, batch 64,
8000 samples/epoch, 2 frozen + 10 unfrozen epochs (K=4), patience 4, label smoothing 0.1, pose weight 100, model
selection on VALIDATION fine macro-F1, Unknown threshold = 5th percentile of correct max-probability on VALIDATION.
Every training precision starts from the same V1 weights (nothing inherits a finished classifier). WildBox (drone) data
is never used for training, selection or thresholds. Existing code, checkpoints and results are only read; new outputs
go to checkpoints/ runs/ results/mixed_precision/, deployments/rhinovit_amp/ and reports/RHINOVIT_MIXED_PRECISION_REPORT.md.
The test sets were already used in earlier rounds: this is a precision / deployment re-test, not a new generalisation test.
"""
from __future__ import annotations

import argparse, contextlib, copy, csv, gc, hashlib, importlib.util, io, json, math, os, pickle, platform, re, shutil, subprocess, sys, threading, time, zipfile
from collections import defaultdict
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_LOG = ROOT / "runs/mixed_precision/run_mixed_precision.log"
_LOG.parent.mkdir(parents=True, exist_ok=True)
with open(_LOG, "a") as _f:
    _f.write(f"[{time.strftime('%H:%M:%S')}] process start pid={os.getpid()} argv={sys.argv[1:]} python={sys.version.split()[0]} cwd={os.getcwd()}\n")


def _excepthook(t, v, tb):                     # uncaught errors also land in the log file (the console may not be visible)
    import traceback
    with open(_LOG, "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] UNCAUGHT EXCEPTION\n" + "".join(traceback.format_exception(t, v, tb)))
    sys.__excepthook__(t, v, tb)


sys.excepthook = _excepthook
if (ROOT / "hf_cache" / "hub").is_dir():         # portable package: pinned OWLv2 / Depth Anything V2 snapshots, offline
    os.environ["HF_HUB_CACHE"] = str(ROOT / "hf_cache" / "hub"); os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
for _p in (ROOT / "scripts/crossview", ROOT / "scripts", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import warnings

import numpy as np
import torch
import torch.nn.functional as F

# expected when GradScaler skips an early FP16 step (the scheduler still advances to keep the LR schedule identical)
warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)` before `optimizer.step\(\)`")
from torch.utils.data import DataLoader, WeightedRandomSampler

from scripts_v2_helpers import best_ckpt                       # V1 Standard-ViT checkpoint (initialisation source)
from src.crossview.data import S, CropDataset                  # crop dataset / preprocessing (unchanged)
from src.crossview.labels import COARSE, FINE, FINE_TO_COARSE
from src.crossview.model import RhinoViTRecognizer, build_species_model, user_model
from src.metrics.decode import decode_heatmaps, heatmap_to_input
from src.utils.seed import set_seed, worker_init_fn


def _load_cv(name):
    """Load scripts/crossview/<name>.py under its own module name. scripts/evaluate.py (V1) has the same name as the
    cross-view scripts/crossview/evaluate.py, so the cross-view modules are loaded by file path and registered first."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/crossview" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


_cv_evaluate = _load_cv("evaluate")            # cross-view evaluate.py: summarise(), load_model(), FROZEN
_cv_train = _load_cv("train_species")          # Round-2 model variants + validation metrics (unchanged)
_cv_pose = _load_cv("pose_eval")               # PCK protocol (unchanged)
summarise = _cv_evaluate.summarise


def _cv(name):
    m = sys.modules.get(name)
    return m if m is not None and Path(getattr(m, "__file__", "")).parent == ROOT / "scripts/crossview" else _load_cv(name)
MODELS, val_metrics = _cv_train.MODELS, _cv_train.val_metrics
L_BOX, pose_gt, pck = _cv_pose.L_BOX, _cv_pose.gt, _cv_pose.pck

CK, RUNS, RES = ROOT / "checkpoints/mixed_precision", ROOT / "runs/mixed_precision", ROOT / "results/mixed_precision"
DEP, REPORT, CACHE = ROOT / "deployments/rhinovit_amp", ROOT / "reports/RHINOVIT_MIXED_PRECISION_REPORT.md", ROOT / "cache/crossview"
WB = ROOT / "datasets/wildbox"
PRECISIONS = ["fp32", "amp_fp16", "amp_bf16", "fp16_deploy"]
TRAIN_PRECISIONS = PRECISIONS[:3]
EXPERIMENTS = {"P0": ("E", "fp32"), "P1": ("E", "amp_fp16"), "P2": ("E", "amp_bf16"),
               "P3": ("D", "fp32"), "P4": ("D", "amp_fp16"), "P5": ("D", "amp_bf16")}
SEEDS = [123, 42, 2026]
R2 = dict(k_blocks=4, epochs_frozen=2, epochs=10, samples_per_epoch=8000, batch_size=64, lambda_pose=100.0, patience=4,
          label_smoothing=0.1, lr_head_frozen=1e-3, lr_head_unfrozen=5e-4, lr_backbone=5e-5, weight_decay=0.05, clip_grad_norm=1.0)
FROZEN_REF = {"D": "r2_D_s123", "E": "r2_E_s123"}            # Round-2 representatives (frozen, read only)
SPLITS = ["close_val", "close_test", "drone_test"]
# pre-registered (written before any mixed-precision result existed)
STABILITY_RULES = {"best_weights_finite": True, "max_skipped_step_fraction": 0.01, "nonfinite_update_allowed": False,
                   "max_val_fine_macroF1_drop_vs_fp32_same_model_seed": 0.02}
FP16_DEPLOY_GATE = {"min_top1_agreement_fine": 0.999, "min_top1_agreement_coarse": 0.999, "min_unknown_agreement": 0.999,
                    "max_mean_abs_prob_diff": 1e-3, "max_abs_prob_diff": 0.05, "max_pck0.1_drop_close_test": 0.005, "all_outputs_finite": True}
DEPLOY_RULE = "Model E, seed 123; training precision with the highest VALIDATION fine macro-F1 among P0/P1/P2 (tie -> fp32)"
OWL_ID, DA_ID = "google/owlv2-base-patch16-ensemble", "depth-anything/Depth-Anything-V2-Small-hf"
PIPE_CONFIGS = {"C0_all_fp32": ("fp32", "fp32", "fp32"), "C1_rhinovit_amp_fp16": ("fp32", "fp32", "amp_fp16"),
                "C2_detector_amp_fp16": ("amp_fp16", "fp32", "fp32"), "C3_depth_amp_fp16": ("fp32", "amp_fp16", "fp32"),
                "C4_full_mixed_fp16": ("amp_fp16", "amp_fp16", "amp_fp16"),
                "C5_round2_reference": ("amp_fp16", "fp16_weights", "amp_bf16"),
                "C6_fp16_deployment": ("amp_fp16", "fp16_weights", "fp16_deploy")}
SPECIES5 = ["Rhinoceros", "Elephant", "Giraffe", "Zebra", "Antelope"]
F2C = np.array(FINE_TO_COARSE)
POLICY = {"fp32": "FP32 weights, FP32 compute, TF32 off",
          "amp_fp16": "FP32 master weights, torch.autocast(float16), GradScaler (training)",
          "amp_bf16": "FP32 master weights, torch.autocast(bfloat16), no GradScaler",
          "fp16_deploy": "FP16 weights (model.half() of FP32 weights), FP16 image input, FP32 depth input, no autocast"}
_SPLIT_CACHE: dict = {}
ENV: dict = {}
OUT = RES          # where evaluation / benchmark / pipeline outputs are written (hardware runs: results/mixed_precision/hw/<gpu>/)


# ----------------------------------------------------------------------------------------------- utilities
def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, torch.dtype)):
        return str(o)
    return str(o)


def jdump(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_js)
    os.replace(tmp, path)


def jload(path):
    with open(path) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def tsave(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp"); torch.save(obj, tmp); os.replace(tmp, path)


class Tee:
    def __init__(self, path, stream):
        Path(path).parent.mkdir(parents=True, exist_ok=True); self.f = open(path, "a", buffering=1); self.s = stream

    def write(self, x):
        self.s.write(x); self.f.write(x)

    def flush(self):
        self.s.flush(); self.f.flush()


def split(name):
    if name not in _SPLIT_CACHE:
        with open(CACHE / f"{name}.pkl", "rb") as f:
            _SPLIT_CACHE[name] = pickle.load(f)
    return _SPLIT_CACHE[name]


def setup_backend(tf32=False):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def autocast_ctx(prec):
    if prec == "amp_fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    if prec == "amp_bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def fwd(net, prec, img, dep, pose):
    """One forward pass in a given precision. dep = () or (depth[B,1,H,W] fp32, valid bool)."""
    x = img.half() if prec == "fp16_deploy" else img
    with autocast_ctx(prec):
        return net(x, *dep, with_pose=pose)


def softmax_np(logits):
    return torch.softmax(torch.from_numpy(np.asarray(logits, np.float32)), -1).numpy()


def coarse(pf):
    pc = np.zeros((len(pf), 3)); np.add.at(pc.T, F2C, pf.T); return pc


def rss_mb(children=False):
    try:
        import psutil
        p = psutil.Process(); r = p.memory_info().rss
        if children:
            for c in p.children(recursive=True):
                with contextlib.suppress(Exception):
                    r += c.memory_info().rss
        return r / 2 ** 20
    except ImportError:
        def one(pid):
            with contextlib.suppress(Exception), open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        return int(line.split()[1]) * 1024
            return 0
        me = os.getpid(); r = one(me)
        if children:
            for d in os.listdir("/proc"):
                if d.isdigit():
                    with contextlib.suppress(Exception), open(f"/proc/{d}/stat") as f:
                        if int(f.read().rsplit(")", 1)[1].split()[1]) == me:
                            r += one(d)
        return r / 2 ** 20


class GpuMonitor:
    """GPU power sampling in a background thread (NVML if importable, else nvidia-smi); energy from the NVML total-energy
    counter when the GPU exposes it, otherwise mean power x time."""

    def __init__(self, dt=0.05):
        self.dt, self.backend, self.nv, self.h = dt, None, None, None
        try:
            import pynvml
            pynvml.nvmlInit(); self.nv = pynvml; self.h = pynvml.nvmlDeviceGetHandleByIndex(0); self.backend = "nvml"
        except Exception:
            try:
                subprocess.run(["nvidia-smi", "-L"], capture_output=True, check=True, timeout=10)
                self.backend, self.dt = "nvidia-smi", max(dt, 0.25)
            except Exception:
                self.backend = None

    def sample(self):
        """(power W, SM clock MHz)"""
        if self.backend == "nvml":
            return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0, float(self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM))
        if self.backend == "nvidia-smi":
            o = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, timeout=5).stdout
            a, b = o.strip().splitlines()[0].split(",")
            return float(a), float(b)
        return None, None

    def energy_mj(self):
        if self.backend == "nvml":
            with contextlib.suppress(Exception):
                return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        return None

    def start(self):
        self.samples, self.clocks, self._stop = [], [], threading.Event(); self.e0 = self.energy_mj(); self.t0 = time.perf_counter()
        if self.backend:
            self.th = threading.Thread(target=self._run, daemon=True); self.th.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            with contextlib.suppress(Exception):
                pw, ck = self.sample(); self.samples.append(pw); self.clocks.append(ck)
            self._stop.wait(self.dt)

    def stop(self):
        t = time.perf_counter() - self.t0
        if self.backend:
            self._stop.set(); self.th.join()
        e1 = self.energy_mj(); p = [x for x in self.samples if x is not None]
        r = {"power_backend": self.backend, "duration_s": t, "power_mean_W": float(np.mean(p)) if p else None,
             "power_max_W": float(np.max(p)) if p else None, "n_power_samples": len(p),
             "sm_clock_MHz_mean": float(np.mean([c for c in self.clocks if c is not None])) if any(c is not None for c in self.clocks) else None}
        if self.e0 is not None and e1 is not None and e1 > self.e0:
            r["energy_J"], r["energy_source"] = (e1 - self.e0) / 1000.0, "nvml_total_energy_counter"
        else:
            r["energy_J"], r["energy_source"] = (r["power_mean_W"] * t, "mean_power_x_time") if p else (None, None)
        return r

    def device_info(self):
        out = {"power_backend": self.backend}
        q = "name,driver_version,power.limit,power.default_limit,power.max_limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,pstate"
        with contextlib.suppress(Exception):
            o = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True, timeout=10).stdout.strip()
            out["nvidia_smi"] = dict(zip(q.split(","), [x.strip() for x in o.split(",")]))
        return out


def pkg_versions():
    names = ["torch", "torchvision", "numpy", "opencv-python-headless", "opencv-python", "transformers", "timm", "scikit-learn", "scipy",
             "pillow", "pycocotools", "matplotlib", "safetensors", "huggingface-hub", "accelerate", "einops", "nvidia-ml-py", "psutil", "tokenizers"]
    out = {}
    for n in names:
        with contextlib.suppress(Exception):
            out[n] = metadata.version(n)
    return out


def sdpa_probe():
    """Which scaled-dot-product-attention kernels accept the model's attention shape (B=1, 6 heads, 197 tokens, 64-d)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import warnings
    res = {}
    for dn, dt in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        q = torch.randn(1, 6, 197, 64, device="cuda", dtype=dt); ok = []
        for be in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
            if not hasattr(SDPBackend, be):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with sdpa_kernel(getattr(SDPBackend, be)):
                        F.scaled_dot_product_attention(q, q, q)
                torch.cuda.synchronize(); ok.append(be)
            except Exception:
                pass
        res[dn] = ok
    return res


def env_info():
    setup_backend()
    p = torch.cuda.get_device_properties(0)
    return {"time": now(), "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
            "gpu_capability": f"{p.major}.{p.minor}", "gpu_total_memory_MB": p.total_memory / 2 ** 20, "gpu_sm_count": p.multi_processor_count,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "tf32": {"matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32},
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_benchmark_during_training": True,
            "sdpa_enabled_flags": {"flash": torch.backends.cuda.flash_sdp_enabled(), "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                                   "math": torch.backends.cuda.math_sdp_enabled(),
                                   "cudnn": (torch.backends.cuda.cudnn_sdp_enabled() if hasattr(torch.backends.cuda, "cudnn_sdp_enabled") else None)},
            "sdpa_usable_backends_for_model_shape": sdpa_probe(), **GpuMonitor().device_info(), "packages": pkg_versions(),
            "cpu_count": os.cpu_count(), "container_cwd": os.getcwd()}


def ensure_pycocotools():
    """pycocotools is declared in the project's requirements.txt (COCO AP of scripts/crossview/drone_pipeline.py). A recreated
    container can lack it; then the declared requirement line is installed - nothing else in the environment is changed."""
    try:
        import pycocotools  # noqa: F401
        return {"pycocotools": metadata.version("pycocotools"), "action": "already installed"}
    except ImportError:
        req = [l.strip() for l in open(ROOT / "requirements.txt") if l.strip().lower().startswith("pycocotools")]
        spec = req[0] if req else "pycocotools"
        log(f"[setup] pycocotools missing in this container -> pip install '{spec}' (declared in requirements.txt)")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", spec], check=True)
        importlib.invalidate_caches()
        import pycocotools  # noqa: F401
        r = {"pycocotools": metadata.version("pycocotools"), "action": f"installed from requirements.txt line '{spec}'", "time": now()}
        jdump(r, RES / "setup_pycocotools.json"); return r


def dataset_manifest():
    f = RES / "dataset_manifest.json"
    if f.exists():
        return jload(f)
    m = {"created": now(), "cache": {}, "protocol": "close-range train/val/test (AP-10K + NESTLER); WildBox drone_test = zero-shot test only",
         "note": "identical files to the Round-2 experiments (cache/crossview/*.pkl); hashes below"}
    for n in ("close_train", "close_val", "close_test", "drone_test", "da_train", "da_val", "da_test"):
        p = CACHE / f"{n}.pkl"
        if p.exists():
            m["cache"][n] = {"path": rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
            if n in ("close_train", "close_val", "close_test", "drone_test"):
                m["cache"][n]["n"] = len(split(n))
    mf = ROOT / "datasets/manifests_crossview/MANIFEST_SHA256.json"
    if mf.exists():
        m["manifests_crossview/MANIFEST_SHA256.json"] = sha256(mf)
    v1 = best_ckpt(); m["v1_initialisation_checkpoint"] = {"path": rel(v1), "sha256": sha256(v1)}
    jdump(m, f); return m


def class_mapping():
    return {"fine_classes": FINE, "coarse_classes": COARSE, "fine_to_coarse": {FINE[i]: COARSE[c] for i, c in enumerate(FINE_TO_COARSE)},
            "fine_to_coarse_index": list(FINE_TO_COARSE),
            "decision": "fine = argmax of 11-way softmax; coarse = argmax of fine probabilities summed per coarse class; "
                        "'Unknown' when max fine probability < model's Unknown threshold (VALIDATION 5th percentile of correct max-probability)"}


def run_name(model, prec, seed):
    P = next(k for k, v in EXPERIMENTS.items() if v == (model, prec))
    return f"{P}_{model}_{prec}_s{seed}"


def load_ckpt(path):
    """Training checkpoint ({'model','cfg'}) or deployment weight file ({'model','meta'} + config.json beside it).
    The network is built exactly as build_species_model does, minus the V1 backbone transfer, which strict loading of the
    full state dict overwrites anyway - so no V1 checkpoint is needed (deployment machines do not have it)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg")
    if cfg is None:
        m = jload(Path(path).parent / "config.json")["model"]
        cfg = {"depth": m["uses_depth"], "pose": m["pose_head"], "aug": "crossview" if m.get("letter") == "E" else "base"}
    net = RhinoViTRecognizer("S1" if cfg["depth"] else "S0")
    net.load_state_dict(ck["model"], strict=True)
    return net, cfg, ck


def inference_nets(net32, precs):
    """FP32 master network (+ an FP16 copy for fp16_deploy). eval(), requires_grad_(False) on both."""
    net32 = net32.cuda().eval(); net32.requires_grad_(False)
    nets = {p: net32 for p in precs if p != "fp16_deploy"}
    if "fp16_deploy" in precs:
        n16 = copy.deepcopy(net32).half().eval(); n16.requires_grad_(False); nets["fp16_deploy"] = n16
    return nets


def dtype_audit(net):
    par, buf = defaultdict(int), {}
    for n, p in net.named_parameters():
        par[str(p.dtype)] += p.numel()
    for n, b in net.named_buffers():
        buf[n] = str(b.dtype)
    return {"parameter_elements_by_dtype": dict(par), "buffers": buf}


def ref_tau(run_id):
    return jload(ROOT / "results/crossview" / run_id / "metrics_val.json")["unknown_threshold"]


# ----------------------------------------------------------------------------------------------- training
def _rows(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("", "None"):
                r[k] = None
            else:
                with contextlib.suppress(ValueError):
                    r[k] = float(v)
    return rows


@torch.inference_mode()
def run_val(net, ds, cfg, prec, bs=128):
    """Validation pass in the run's training precision: probabilities, labels, CE (no smoothing) and pose MSE."""
    net.eval(); L = DataLoader(ds, bs, shuffle=False, num_workers=6, pin_memory=True)
    P, Y, lp, ln = [], [], 0.0, 0
    for b in L:
        dep = (b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else ()
        o = fwd(net, prec, b["img"].cuda(non_blocking=True), dep, cfg["pose"])
        P.append(torch.softmax(o["species"].float(), -1).cpu()); Y.append(b["label"])
        if cfg["pose"]:
            v = (b["hm_weight"] > 0).cuda()
            if bool(v.any()):
                n = int(v.sum()); lp += float(user_model.masked_heatmap_mse(o["heatmap"].float(), b["heatmap"].cuda(), v)) * n; ln += n
    pf, y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    return pf, y, float(-np.log(np.clip(pf[np.arange(len(y)), y], 1e-8, 1)).mean()), (lp / ln if ln else None)


STEP_FIELDS = ["step", "epoch", "phase", "loss", "cls_loss", "pose_loss", "train_acc", "grad_norm", "loss_scale", "skipped", "finite_loss", "lr_head", "lr_backbone"]


def train_run(model, prec, seed, *, bs=None, epochs=None, resume=True, max_steps=0, ck_root=CK, run_root=RUNS, name=None, force=False):
    if prec not in TRAIN_PRECISIONS:
        raise SystemExit(f"--precision {prec} is inference-only; training precisions: {TRAIN_PRECISIONS}")
    name = name or run_name(model, prec, seed); P = next(k for k, v in EXPERIMENTS.items() if v == (model, prec))
    ckd, rund = Path(ck_root) / name, Path(run_root) / name
    if (ckd / "DONE.json").exists() and not force:
        log(f"[train] {name}: finished earlier -> skipped"); return jload(ckd / "DONE.json")
    bs = bs or R2["batch_size"]; E_unf = R2["epochs"] if epochs is None else epochs
    protocol_ok = bs == R2["batch_size"] and E_unf == R2["epochs"] and not max_steps
    setup_backend(); set_seed(seed)                             # same order as train_species.py: seed -> data -> model
    ckd.mkdir(parents=True, exist_ok=True); rund.mkdir(parents=True, exist_ok=True)
    tr, va = split("close_train"), split("close_val")
    assert not ({s.get("group") for s in tr} & {s.get("group") for s in va}), "group leakage train/val"
    assert not any(s["src"].startswith("wildbox") for s in tr + va), "drone data must not be used for training/selection"
    cfg = dict(MODELS[model])
    net, transfer = build_species_model(best_ckpt(), cfg["depth"], seed=seed); net.cuda()
    dc = net.data_config
    dtr = CropDataset(tr, True, cfg["aug"], cfg["depth"], cfg["pose"], dc["mean"], dc["std"])
    dva = CropDataset(va, False, cfg["aug"], cfg["depth"], cfg["pose"], dc["mean"], dc["std"])     # pose targets only add the val pose loss
    y = np.array([s["label"] for s in tr]); cnt = np.bincount(y, minlength=len(FINE)); w = 1.0 / np.maximum(cnt[y], 1)
    g = torch.Generator(); g.manual_seed(seed)
    sampler = WeightedRandomSampler(torch.from_numpy(w), R2["samples_per_epoch"], replacement=True, generator=g)
    L = DataLoader(dtr, bs, sampler=sampler, num_workers=8, pin_memory=True, drop_last=True, worker_init_fn=worker_init_fn, persistent_workers=True)
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "amp_fp16"))
    mon = GpuMonitor()
    st = None
    if resume and (ckd / "last.pth").exists():
        st = torch.load(ckd / "last.pth", map_location="cpu", weights_only=False)
        assert st["precision"] == prec and st["seed"] == seed and st["model_id"] == model, "last.pth belongs to another run"
        net.load_state_dict(st["model"])
        log(f"[train] {name}: resuming after phase {st['phase_index']} epoch {st['epoch_in_phase']} (global {st['ep_global']})")
    else:
        for f in ("epochs.csv", "steps.csv"):
            (rund / f).unlink(missing_ok=True)
    model_cfg = {"model": model, "variant": cfg, "model_py_experiment": transfer["model_py_experiment"],
                 "architecture": "model.py RhinoSpatialModel (ViT-S/16, 384-d, 12 layers, 6 heads, 2D PE, relative depth encoding, "
                                 "PatchHeatmapHead pose head) + SpeciesHead (CLS + attention-pooled patch tokens -> 11 classes)",
                 "spatial_config": net.spatial.config.to_dict(), "n_params": sum(p.numel() for p in net.parameters()),
                 "input": {"size": S, "normalisation": "ImageNet mean/std", "crop": "square 1.5x box, centre view zoom 1.2", "depth": cfg["depth"]},
                 "class_mapping": class_mapping()}
    train_cfg = {"run_id": name, "experiment": P, "model": model, "precision": prec, "precision_policy": POLICY[prec], "seed": seed,
                 "protocol": "Round 2 (scripts/crossview/train_species.py --protocol r2)", "protocol_hyperparameters": R2,
                 "batch_size": bs, "epochs_unfrozen": E_unf, "max_steps": max_steps, "protocol_identical_to_round2": protocol_ok,
                 "validation_precision": prec, "tf32": False, "gradscaler": scaler.is_enabled(),
                 "gradscaler_defaults": {"init_scale": 65536.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000} if scaler.is_enabled() else None,
                 "data": {"train": "cache/crossview/close_train.pkl", "val": "cache/crossview/close_val.pkl", "drone": "not used"},
                 "dataset_manifest": rel(RES / "dataset_manifest.json"), "weight_transfer": transfer, "command": " ".join(sys.argv),
                 "started": now(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    jdump(model_cfg, ckd / "model_config.json"); jdump(train_cfg, ckd / "training_config.json"); jdump(train_cfg, rund / "config.json")
    jdump(class_mapping(), ckd / "class_mapping.json")
    fe = open(rund / "epochs.csv", "a", newline=""); fs = open(rund / "steps.csv", "a", newline="")
    Ws = csv.DictWriter(fs, fieldnames=STEP_FIELDS)
    if fs.tell() == 0:
        Ws.writeheader()
    We = None
    best = st["best"] if st else -1.0; bad = st["bad"] if st else 0; step = st["step"] if st else 0; ep_global = st["ep_global"] if st else 0
    t_start = time.time() - (st["elapsed_s"] if st else 0.0)
    phases = [("frozen", R2["epochs_frozen"], 0), ("unfrozen", E_unf, R2["k_blocks"])]
    start_pi, start_ep = 0, 0
    if st:
        start_pi, start_ep = st["phase_index"], st["epoch_in_phase"] + 1
        if start_ep >= phases[start_pi][1]:
            start_pi, start_ep = start_pi + 1, 0
        if st.get("stop"):
            start_pi = len(phases)
    stop = False
    for pi, (phase, E, K) in enumerate(phases):
        if pi < start_pi or stop:
            continue
        net.set_trainable(K, cfg["pose"], cfg["depth"])          # r2: species / pose / depth modules train in both stages
        bbp = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("spatial.backbone.")]
        oth = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("spatial.backbone.")]
        groups = [{"params": oth, "lr": R2["lr_head_frozen"] if phase == "frozen" else R2["lr_head_unfrozen"]}]
        if bbp:
            groups.append({"params": bbp, "lr": R2["lr_backbone"]})
        opt = torch.optim.AdamW(groups, weight_decay=R2["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, E * len(L)))
        params = [p for p in net.parameters() if p.requires_grad]
        ep0 = 0
        if st and pi == start_pi:
            if pi == st["phase_index"]:
                opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); ep0 = start_ep
            if st["scaler"]:
                scaler.load_state_dict(st["scaler"])
            import random as _r
            _r.setstate(st["rng"]["python"]); np.random.set_state(st["rng"]["numpy"]); torch.set_rng_state(st["rng"]["torch"])
            torch.cuda.set_rng_state_all(st["rng"]["cuda"]); g.set_state(st["rng"]["sampler"])
        for ep in range(ep0, E):
            net.train()
            sk = sl = 0; gns, losses, cls_l, pose_l, accs, scales = [], [], [], [], [], []; nonfin = nonfin_kept = 0; n_samp = 0
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            batches = iter(L)                      # (re)start the worker processes BEFORE the power-sampling thread exists:
            mon.start(); t0 = time.perf_counter()  # forking DataLoader workers while a thread runs can deadlock a worker
            for b in batches:
                img = b["img"].cuda(non_blocking=True); lab = b["label"].cuda(non_blocking=True)
                dep = (b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else ()
                with autocast_ctx(prec):
                    o = net(img, *dep, with_pose=cfg["pose"])
                logits = o["species"].float()
                l_cls = F.cross_entropy(logits, lab, label_smoothing=R2["label_smoothing"]); loss = l_cls; l_pose = None
                if cfg["pose"]:
                    v = (b["hm_weight"] > 0).cuda()
                    if bool(v.any()):
                        l_pose = user_model.masked_heatmap_mse(o["heatmap"].float(), b["heatmap"].cuda(), v)
                        loss = loss + R2["lambda_pose"] * l_pose
                lv = loss.item(); fin = math.isfinite(lv)
                if not fin and not scaler.is_enabled():
                    raise RuntimeError(f"non-finite loss at step {step} ({prec})")
                opt.zero_grad(set_to_none=True)
                s_before = scaler.get_scale() if scaler.is_enabled() else 1.0
                scaler.scale(loss).backward()                    # identity when the scaler is disabled
                scaler.unscale_(opt)                             # gradients back to true scale BEFORE clipping
                gn = float(torch.nn.utils.clip_grad_norm_(params, R2["clip_grad_norm"]))
                if not math.isfinite(gn) and not scaler.is_enabled():
                    raise RuntimeError(f"non-finite gradient at step {step} ({prec})")
                scaler.step(opt)                                 # skipped by the scaler if inf/NaN gradients were found
                scaler.update()
                s_after = scaler.get_scale() if scaler.is_enabled() else 1.0
                skipped = bool(scaler.is_enabled() and s_after < s_before)
                sched.step()
                sk += skipped; nonfin += (not fin); nonfin_kept += (not fin and not skipped)
                acc = float((logits.argmax(1) == lab).float().mean())
                lc, lpv = l_cls.item(), (l_pose.item() if l_pose is not None else None)
                if fin:
                    losses.append(lv); cls_l.append(lc); accs.append(acc)
                    if lpv is not None:
                        pose_l.append(lpv)
                if math.isfinite(gn):
                    gns.append(gn)
                scales.append(s_after); n_samp += img.shape[0]; step += 1
                Ws.writerow({"step": step, "epoch": ep_global, "phase": phase, "loss": lv, "cls_loss": lc,
                             "pose_loss": lpv, "train_acc": acc, "grad_norm": gn,
                             "loss_scale": s_after if scaler.is_enabled() else None, "skipped": int(skipped), "finite_loss": int(fin),
                             "lr_head": opt.param_groups[0]["lr"], "lr_backbone": opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else None})
                if max_steps and step >= max_steps:
                    break
            torch.cuda.synchronize(); t_train = time.perf_counter() - t0; pw = mon.stop()
            peak_a, peak_r = torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20
            cpu_main, cpu_all = rss_mb(False), rss_mb(True)
            t1 = time.perf_counter(); pf, yv, vcls, vpose = run_val(net, dva, cfg, prec); t_val = time.perf_counter() - t1
            m = val_metrics(pf, yv)
            row = {"epoch": ep_global, "phase": phase, "k_blocks": K, "train_loss": float(np.mean(losses)) if losses else None,
                   "train_cls_loss": float(np.mean(cls_l)) if cls_l else None, "train_pose_loss": float(np.mean(pose_l)) if pose_l else None,
                   "train_acc": float(np.mean(accs)) if accs else None,
                   "val_loss": vcls + (R2["lambda_pose"] * vpose if vpose is not None else 0.0), "val_cls_loss": vcls, "val_pose_loss": vpose,
                   **{f"val_{k}": v for k, v in m.items()},
                   "lr_head": opt.param_groups[0]["lr"], "lr_backbone": opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else None,
                   "grad_norm_mean": float(np.mean(gns)) if gns else None, "grad_norm_max": float(np.max(gns)) if gns else None,
                   "loss_scale_end": scales[-1] if scaler.is_enabled() else None, "loss_scale_min": min(scales) if scaler.is_enabled() else None,
                   "overflow_steps": sk, "skipped_steps": sk, "nonfinite_loss_steps": nonfin, "nonfinite_loss_not_skipped": nonfin_kept,
                   "steps": len(scales), "samples": n_samp, "gpu_peak_alloc_MB": peak_a, "gpu_peak_reserved_MB": peak_r,
                   "cpu_rss_main_MB": cpu_main, "cpu_rss_incl_workers_MB": cpu_all, "train_time_s": t_train, "val_time_s": t_val,
                   "samples_per_s": n_samp / t_train, "gpu_power_mean_W": pw["power_mean_W"], "gpu_energy_J": pw["energy_J"],
                   "alpha": net.alpha(), "elapsed_s": time.time() - t_start}
            if We is None:
                We = csv.DictWriter(fe, fieldnames=list(row))
                if fe.tell() == 0:
                    We.writeheader()
            We.writerow(row); fe.flush(); fs.flush()
            log(f"[train] {name} ep{ep_global} {phase} loss={_f(row['train_loss'])} val_loss={_f(row['val_loss'])} "
                f"valF1={m['fine_macroF1']:.4f} gn={_f(row['grad_norm_mean'], 3)} skipped={sk} "
                f"scale={row['loss_scale_end']} {row['samples_per_s']:.0f} img/s peak={peak_a:.0f}MB {t_train:.1f}s")
            if m["fine_macroF1"] > best:
                best, bad = m["fine_macroF1"], 0
                tsave({"model": net.state_dict(), "epoch": ep_global, "phase": phase, "val": m, "cfg": cfg, "seed": seed, "model_id": model,
                       "precision": prec, "run_id": name, "weights_dtype": "float32 (master weights)"}, ckd / "best.pth")
            else:
                bad += 1 if phase == "unfrozen" else 0
            ep_global += 1
            stop = bool(max_steps and step >= max_steps) or (phase == "unfrozen" and bad >= R2["patience"])
            import random as _r
            tsave({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                   "phase_index": pi, "epoch_in_phase": ep, "ep_global": ep_global, "best": best, "bad": bad, "step": step, "stop": stop,
                   "elapsed_s": time.time() - t_start, "precision": prec, "seed": seed, "model_id": model, "run_id": name,
                   "rng": {"python": _r.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                           "cuda": torch.cuda.get_rng_state_all(), "sampler": g.get_state()}}, ckd / "last.pth")
            if stop:
                break
    fe.close(); fs.close()
    del L; gc.collect()
    ckb = torch.load(ckd / "best.pth", map_location="cpu", weights_only=False)
    finite_w = all(bool(torch.isfinite(v).all()) for v in ckb["model"].values() if v.is_floating_point())
    net.load_state_dict(ckb["model"])
    pf, yv, vcls, vpose = run_val(net, dva, cfg, prec)
    m = val_metrics(pf, yv); correct = pf.argmax(1) == yv
    tau = float(np.percentile(pf.max(1)[correct], 5)) if correct.any() else 0.0
    m.update({"unknown_threshold": tau, "unknown_threshold_source": f"close_val, {prec}, 5th percentile of correct max-probability",
              "val_unknown_rate": float((pf.max(1) < tau).mean()), "val_cls_loss": vcls, "val_pose_loss": vpose, "best_val_fine_macroF1": best})
    jdump(m, ckd / "metrics_val.json"); jdump({"unknown_threshold": tau, "source": m["unknown_threshold_source"]}, ckd / "unknown_threshold.json")
    np.savez_compressed(rund / "pred_val.npz", probs=pf, labels=yv)
    E_rows, S_rows = _rows(rund / "epochs.csv"), _rows(rund / "steps.csv")
    sc = [r["loss_scale"] for r in S_rows if r["loss_scale"] is not None]
    tt = sum(r["train_time_s"] for r in E_rows); en = [r["gpu_energy_J"] for r in E_rows if r["gpu_energy_J"] is not None]
    done = {"run_id": name, "experiment": P, "model": model, "precision": prec, "seed": seed, "protocol_identical_to_round2": protocol_ok,
            "best_epoch": ckb["epoch"], "best_phase": ckb["phase"], "best_val_fine_macroF1": best, "val_at_best": m, "unknown_threshold": tau,
            "epochs_run": len(E_rows), "steps": len(S_rows), "skipped_steps": int(sum(r["skipped"] for r in S_rows)),
            "skipped_fraction": float(sum(r["skipped"] for r in S_rows) / max(1, len(S_rows))),
            "nonfinite_loss_steps": int(sum(1 - r["finite_loss"] for r in S_rows)),
            "nonfinite_loss_not_skipped": int(sum(r["nonfinite_loss_not_skipped"] for r in E_rows)),
            "loss_scale_min": min(sc) if sc else None, "loss_scale_final": sc[-1] if sc else None,
            "wall_time_s": time.time() - t_start, "train_loop_time_s": tt, "samples_per_s_mean": float(np.mean([r["samples_per_s"] for r in E_rows])),
            "samples_per_s_unfrozen_mean": float(np.mean([r["samples_per_s"] for r in E_rows if r["phase"] == "unfrozen"] or [np.nan])),
            "gpu_peak_alloc_MB_max": max(r["gpu_peak_alloc_MB"] for r in E_rows), "gpu_peak_reserved_MB_max": max(r["gpu_peak_reserved_MB"] for r in E_rows),
            "cpu_rss_main_MB_max": max(r["cpu_rss_main_MB"] for r in E_rows), "cpu_rss_incl_workers_MB_max": max(r["cpu_rss_incl_workers_MB"] for r in E_rows),
            "gpu_power_mean_W": float(np.mean([r["gpu_power_mean_W"] for r in E_rows if r["gpu_power_mean_W"] is not None] or [np.nan])),
            "gpu_energy_kJ_train_loop": float(sum(en) / 1000) if en else None, "best_weights_finite": finite_w,
            "files": {f: {"bytes": (ckd / f).stat().st_size, "sha256": sha256(ckd / f)} for f in ("best.pth", "last.pth")},
            "file_contents": {"best.pth": "FP32 master weights + metadata (no optimizer)",
                              "last.pth": "FP32 master weights + AdamW state + LR scheduler + GradScaler state + RNG states"},
            "finished": now()}
    jdump(done, ckd / "DONE.json"); jdump(done, rund / "summary.json")
    log(f"[train] {name} DONE best ep{done['best_epoch']} valF1={best:.4f} tau={tau:.4f} skipped={done['skipped_steps']} {done['wall_time_s']:.0f}s")
    del net, ckb; gc.collect(); torch.cuda.empty_cache()
    return done


def stability_check(seed=123):
    out = {"rules": STABILITY_RULES, "seed": seed, "runs": {}}
    for P, (m, p) in EXPERIMENTS.items():
        f = CK / run_name(m, p, seed) / "DONE.json"; f32 = CK / run_name(m, "fp32", seed) / "DONE.json"
        if not f.exists():
            out["runs"][P] = {"pass": False, "reason": "run missing"}; continue
        d = jload(f); ref = jload(f32)["best_val_fine_macroF1"] if f32.exists() else None
        c = {"best_weights_finite": d["best_weights_finite"], "no_nonfinite_update": d["nonfinite_loss_not_skipped"] == 0,
             "skipped_fraction_ok": d["skipped_fraction"] <= STABILITY_RULES["max_skipped_step_fraction"],
             "val_f1_within_tolerance_of_fp32": (ref is None) or (d["best_val_fine_macroF1"] >= ref - STABILITY_RULES["max_val_fine_macroF1_drop_vs_fp32_same_model_seed"])}
        out["runs"][P] = {"run_id": d["run_id"], "checks": c, "pass": all(c.values()), "best_val_fine_macroF1": d["best_val_fine_macroF1"],
                          "fp32_best_val_fine_macroF1": ref, "skipped_fraction": d["skipped_fraction"], "loss_scale_min": d["loss_scale_min"]}
    jdump(out, RES / "stability_check_seed123.json"); return out


# ----------------------------------------------------------------------------------------------- evaluation
@torch.inference_mode()
def predict_multi(nets, cfg, samples, precs, bs=128, pose=True):
    """The same crops, the same batch order, every precision -> logits, keypoints (224-input px) and heatmap peaks."""
    dc = next(iter(nets.values())).data_config
    ds = CropDataset(samples, False, "base", cfg["depth"], False, dc["mean"], dc["std"])
    L = DataLoader(ds, bs, shuffle=False, num_workers=6, pin_memory=True)
    out = {p: {"logits": [], "kp": [], "mv": [], "finite": True} for p in precs}
    for b in L:
        img = b["img"].cuda(non_blocking=True)
        dep = (b["depth"].cuda(non_blocking=True), b["depth_valid"].cuda(non_blocking=True)) if cfg["depth"] else ()
        for p in precs:
            o = fwd(nets[p], p, img, dep, pose and cfg["pose"])
            lg = o["species"].float(); out[p]["finite"] &= bool(torch.isfinite(lg).all())
            out[p]["logits"].append(lg.cpu().numpy())
            if pose and cfg["pose"]:
                hm = o["heatmap"].float(); out[p]["finite"] &= bool(torch.isfinite(hm).all())
                hm = hm.cpu().numpy(); c, mv = decode_heatmaps(hm)
                out[p]["kp"].append(heatmap_to_input(c, S, hm.shape[-1]).astype(np.float32)); out[p]["mv"].append(mv.astype(np.float32))
    for p in precs:
        for k in ("logits", "kp", "mv"):
            out[p][k] = np.concatenate(out[p][k]) if out[p][k] else None
    return out


def compare(A, B, tau, kp_mask=None):
    pa, pb = softmax_np(A["logits"]), softmax_np(B["logits"])
    dl, dp = np.abs(A["logits"] - B["logits"]), np.abs(pa - pb)
    ta, tb = pa.argmax(1), pb.argmax(1); ca, cb = coarse(pa).argmax(1), coarse(pb).argmax(1)
    s = np.sort(pa, 1); margin = s[:, -1] - s[:, -2]; flips = ta != tb
    ua, ub = pa.max(1) < tau, pb.max(1) < tau
    r = {"n": int(len(pa)), "logit_abs_err_mean": float(dl.mean()), "logit_abs_err_max": float(dl.max()),
         "prob_abs_diff_mean": float(dp.mean()), "prob_abs_diff_p99": float(np.percentile(dp.max(1), 99)), "prob_abs_diff_max": float(dp.max()),
         "top1_agreement_fine": float((~flips).mean()), "n_top1_flips_fine": int(flips.sum()),
         "n_top1_flips_fine_reference_margin_gt_0.05": int((flips & (margin > 0.05)).sum()),
         "top1_agreement_coarse": float((ca == cb).mean()), "n_top1_flips_coarse": int((ca != cb).sum()),
         "confidence_abs_diff_mean": float(np.abs(pa.max(1) - pb.max(1)).mean()), "confidence_abs_diff_max": float(np.abs(pa.max(1) - pb.max(1)).max()),
         "unknown_agreement": float((ua == ub).mean()), "n_unknown_flips": int((ua != ub).sum()), "unknown_threshold": tau,
         "finite": bool(A["finite"] and B["finite"])}
    if A.get("kp") is not None and B.get("kp") is not None and kp_mask is not None and kp_mask.any():
        d = np.linalg.norm(A["kp"] - B["kp"], axis=-1)[kp_mask]
        r.update({"keypoint_err_px_mean": float(d.mean()), "keypoint_err_px_p95": float(np.percentile(d, 95)), "keypoint_err_px_max": float(d.max()),
                  "keypoint_identical_fraction": float((d < 1e-6).mean()), "keypoints_compared": int(kp_mask.sum())})
    return r


def evaluate_run(run_id, ck_path, tau, precs=PRECISIONS, splits=SPLITS, force=False):
    out = OUT / "eval" / run_id
    if (out / "metrics.json").exists() and not force:
        log(f"[eval] {run_id}: done earlier -> skipped"); return jload(out / "metrics.json")
    out.mkdir(parents=True, exist_ok=True); setup_backend()
    net32, cfg, ck = load_ckpt(ck_path); nets = inference_nets(net32, precs)
    metrics, cons = {"run_id": run_id, "checkpoint": rel(ck_path), "checkpoint_sha256": sha256(ck_path), "unknown_threshold": tau,
                     "unknown_threshold_note": "fixed for every inference precision (from the run's own VALIDATION pass)",
                     "precisions": precs, "policy": {p: POLICY[p] for p in precs}, "splits": {}}, {"run_id": run_id, "splits": {}}
    if "fp16_deploy" in nets:
        metrics["fp16_deploy_dtype_audit"] = dtype_audit(nets["fp16_deploy"])
    tau_recal = {}
    for sp in splits:
        smp = split(sp); y = np.array([s["label"] for s in smp])
        meta = [{k: v for k, v in s.items() if k not in ("rgb", "depth", "kpts")} for s in smp]
        t0 = time.time(); R = predict_multi(nets, cfg, smp, precs); log(f"[eval] {run_id} {sp} n={len(smp)} {time.time() - t0:.0f}s")
        idx = np.array([i for i, s in enumerate(smp) if "kpts" in s and s.get("n_vis_kpts", 0) > 0], int)
        metrics["splits"][sp] = {}; cons["splits"][sp] = {}
        if cfg["pose"] and len(idx):
            gxy, vis = pose_gt([smp[i] for i in idx]); rh = np.array([smp[i]["label_name"] == "Rhinoceros" for i in idx])
            kmask = np.zeros(R[precs[0]]["kp"].shape[:2], bool); kmask[idx] = vis
        elif cfg["pose"]:
            kmask = R["fp32" if "fp32" in R else precs[0]]["mv"] >= 0.3          # drone: keypoints the renderer would draw
        else:
            kmask = None
        for p in precs:
            pf = softmax_np(R[p]["logits"]); m = summarise(pf, y, tau, meta); m["outputs_finite"] = R[p]["finite"]
            if cfg["pose"] and len(idx):
                kp = R[p]["kp"][idx]
                m["pose"] = {**{f"PCK@{t}": pck(kp, gxy, vis, t) for t in (0.05, 0.1, 0.2)},
                             **{f"rhino_PCK@{t}": pck(kp[rh], gxy[rh], vis[rh], t) for t in (0.05, 0.1, 0.2)},
                             "mean_error_px": float(np.linalg.norm(kp - gxy, axis=-1)[vis].mean()), "n_instances": int(len(idx)),
                             "n_visible_keypoints": int(vis.sum()), "normaliser_px": L_BOX}
            metrics["splits"][sp][p] = m
            np.savez_compressed(out / f"pred_{sp}_{p}.npz", logits=R[p]["logits"], labels=y,
                                **({"keypoints": R[p]["kp"], "peak": R[p]["mv"]} if R[p]["kp"] is not None else {}))
            if sp == "close_val":
                ok = pf.argmax(1) == y; tau_recal[p] = float(np.percentile(pf.max(1)[ok], 5)) if ok.any() else None
            if p != "fp32" and "fp32" in R:
                cons["splits"][sp][f"{p}_vs_fp32"] = compare(R["fp32"], R[p], tau, kmask)
        if "amp_bf16" in R and "amp_fp16" in R:
            cons["splits"][sp]["amp_fp16_vs_amp_bf16"] = compare(R["amp_bf16"], R["amp_fp16"], tau, kmask)
    metrics["unknown_threshold_recalibrated_on_close_val_per_precision"] = {
        "values": tau_recal, "use": "analysis only - every reported metric uses the fixed threshold above"}
    if "fp16_deploy" in precs and "fp32" in precs:
        g = {}
        for sp in splits:
            c = cons["splits"][sp]["fp16_deploy_vs_fp32"]
            g[sp] = {"top1_agreement_fine": c["top1_agreement_fine"] >= FP16_DEPLOY_GATE["min_top1_agreement_fine"],
                     "top1_agreement_coarse": c["top1_agreement_coarse"] >= FP16_DEPLOY_GATE["min_top1_agreement_coarse"],
                     "unknown_agreement": c["unknown_agreement"] >= FP16_DEPLOY_GATE["min_unknown_agreement"],
                     "mean_abs_prob_diff": c["prob_abs_diff_mean"] <= FP16_DEPLOY_GATE["max_mean_abs_prob_diff"],
                     "max_abs_prob_diff": c["prob_abs_diff_max"] <= FP16_DEPLOY_GATE["max_abs_prob_diff"], "finite": c["finite"]}
        if cfg["pose"] and "close_test" in splits:
            a, b = metrics["splits"]["close_test"]["fp32"]["pose"]["PCK@0.1"], metrics["splits"]["close_test"]["fp16_deploy"]["pose"]["PCK@0.1"]
            g["close_test"]["pck0.1_drop"] = (a - b) <= FP16_DEPLOY_GATE["max_pck0.1_drop_close_test"]
        cons["fp16_deploy_gate"] = {"rules": FP16_DEPLOY_GATE, "checks": g, "pass": all(all(v.values()) for v in g.values())}
    jdump(cons, out / "consistency.json"); jdump(metrics, out / "metrics.json")
    del nets, net32; gc.collect(); torch.cuda.empty_cache()
    return metrics


# ----------------------------------------------------------------------------------------------- benchmarks
def _bench_inputs(cfg, n=64):
    smp = split("close_test")[:n]; dc = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
    ds = CropDataset(smp, False, "base", cfg["depth"], False, dc["mean"], dc["std"]); it = [ds[i] for i in range(len(smp))]
    img = torch.stack([i["img"] for i in it]).cuda()
    dep = (torch.stack([i["depth"] for i in it]).cuda(), torch.stack([i["depth_valid"] for i in it]).cuda()) if cfg["depth"] else ()
    return img, dep


@torch.inference_mode()
def _time_forward(net, prec, img, dep, pose, bs, n_iter, warm_s=0.5, warm_min=10):
    """Latency of single synchronised calls (CUDA events + wall clock). No sampling thread runs during timing."""
    x = img[:bs]; d = tuple(t[:bs] for t in dep)
    t0 = time.perf_counter(); k = 0
    while k < warm_min or time.perf_counter() - t0 < warm_s:
        fwd(net, prec, x, d, pose); k += 1
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n_iter)]; wall = []
    for s_, e_ in ev:
        w0 = time.perf_counter(); s_.record(); fwd(net, prec, x, d, pose); e_.record(); e_.synchronize(); wall.append(time.perf_counter() - w0)
    return np.array([s_.elapsed_time(e_) for s_, e_ in ev]), np.array(wall) * 1000, k


@torch.inference_mode()
def _power_forward(net, prec, img, dep, pose, bs, seconds=3.0):
    """Separate power/energy pass: back-to-back calls for `seconds` while the sampler runs."""
    x = img[:bs]; d = tuple(t[:bs] for t in dep)
    for _ in range(10):
        fwd(net, prec, x, d, pose)
    torch.cuda.synchronize(); mon = GpuMonitor(0.1).start(); t0 = time.perf_counter(); n = 0
    while time.perf_counter() - t0 < seconds:
        fwd(net, prec, x, d, pose); n += 1
        if n % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize(); pw = mon.stop(); imgs = n * bs
    return {"gpu_power_mean_W": pw["power_mean_W"], "gpu_power_max_W": pw["power_max_W"], "sm_clock_MHz_mean": pw["sm_clock_MHz_mean"],
            "energy_J": pw["energy_J"], "energy_source": pw["energy_source"], "images": imgs, "throughput_img_per_s_power_pass": imgs / pw["duration_s"],
            "energy_per_image_mJ": (pw["energy_J"] * 1000 / imgs) if pw["energy_J"] else None}


def _state_bytes(sd):
    b = io.BytesIO(); torch.save(sd, b); return b.tell()


def benchmark_models(models=("E", "D"), precs=PRECISIONS, bss=(1, 8, 16, 32, 64), force=False, ckpts=None, rounds=5):
    out = OUT / "benchmark" / "inference_model.json"
    if out.exists() and not force and ckpts is None:
        log("[bench] inference benchmark done earlier -> skipped"); return jload(out)
    ROUNDS = rounds
    res = {"env": env_info(), "rounds": ROUNDS,
           "protocol": "RhinoViT forward (species logits + pose heatmaps) on real close_test crops resident on the GPU; model.eval() + "
                       "requires_grad_(False) + torch.inference_mode(). Every (precision, batch) configuration is first warmed up >= 1 s (memory "
                       "peak recorded there), then timed in 5 rounds; within a round the configurations run in random order and each measurement "
                       "has its own >= 0.5 s / >= 10-call warm-up; latency = one synchronised call (CUDA events), statistics pooled over all "
                       "rounds. No sampling thread runs while timing; power / SM clock / energy come from a separate 3 s pass per configuration. "
                       "Preprocessing and data loading are excluded.", "models": {}}
    for M in models:
        ck_path = Path(ckpts[M]) if ckpts else ROOT / "checkpoints/crossview" / FROZEN_REF[M] / "best.pth"
        net32, cfg, _ = load_ckpt(ck_path); setup_backend()
        nets = inference_nets(net32, [p for p in precs])
        img, dep = _bench_inputs(cfg)
        from torch.utils.flop_counter import FlopCounterMode
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            fwd(nets.get("fp32", net32), "fp32", img[:1], tuple(t[:1] for t in dep), True)
        r = {"checkpoint": rel(ck_path), "gflops_per_image": fc.get_total_flops() / 1e9, "gmacs_per_image": fc.get_total_flops() / 2e9,
             "flops_note": "torch.utils.flop_counter.FlopCounterMode (matmul/conv/SDPA FLOPs, 1 MAC = 2 FLOPs), batch 1, species + pose heads",
             "params": sum(p.numel() for p in net32.parameters()),
             "file_size_bytes": {"fp32_state_dict": _state_bytes(net32.state_dict()),
                                 "fp16_state_dict": _state_bytes({k: (v.half() if v.is_floating_point() else v) for k, v in net32.state_dict().items()})},
             "weights_gpu_MB": {"fp32": sum(p.numel() * p.element_size() for p in net32.parameters()) / 2 ** 20,
                                "fp16": sum(p.numel() * 2 for p in net32.parameters()) / 2 ** 20}, "results": {}}
        plist = list(precs) + (["fp32_tf32"] if "fp32" in precs else []); cfgs = [(p, bs) for p in plist for bs in bss]
        base = lambda p: "fp32" if p == "fp32_tf32" else p
        mem, lat, wall, rmeans = {}, defaultdict(list), defaultdict(list), defaultdict(list)
        for p, bs in cfgs:                                                  # warm-up + memory peak
            setup_backend(tf32=(p == "fp32_tf32")); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            _time_forward(nets[base(p)], base(p), img, dep, True, bs, 20, warm_s=1.0)
            mem[(p, bs)] = (torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20)
        rng = np.random.default_rng(2026)
        for rd in range(ROUNDS):
            for i in rng.permutation(len(cfgs)):
                p, bs = cfgs[i]; setup_backend(tf32=(p == "fp32_tf32"))
                ms, wl, _ = _time_forward(nets[base(p)], base(p), img, dep, True, bs, 100 if bs <= 8 else (60 if bs <= 32 else 40))
                lat[(p, bs)].extend(ms.tolist()); wall[(p, bs)].extend(wl.tolist()); rmeans[(p, bs)].append(float(ms.mean()))
            log(f"[bench] {M} round {rd + 1}/{ROUNDS} done")
        for p, bs in cfgs:
            setup_backend(tf32=(p == "fp32_tf32"))
            pw = _power_forward(nets[base(p)], base(p), img, dep, True, bs)
            ms = np.array(lat[(p, bs)]); rm = np.array(rmeans[(p, bs)])
            t = {"batch_size": bs, "iterations_total": int(len(ms)), "latency_ms_mean": float(ms.mean()), "latency_ms_median": float(np.median(ms)),
                 "latency_ms_p95": float(np.percentile(ms, 95)), "latency_ms_min": float(ms.min()), "latency_ms_std": float(ms.std()),
                 "round_mean_latency_ms": rm.tolist(), "round_to_round_cv": float(rm.std() / rm.mean()),
                 "wall_latency_ms_mean": float(np.mean(wall[(p, bs)])), "fps_calls_per_s": float(1000 / ms.mean()),
                 "throughput_img_per_s": float(bs * 1000 / ms.mean()), "throughput_img_per_s_from_median": float(bs * 1000 / np.median(ms)),
                 "gpu_peak_alloc_MB": mem[(p, bs)][0], "gpu_peak_reserved_MB": mem[(p, bs)][1], "cpu_rss_MB": rss_mb(), **pw}
            r["results"].setdefault(p, {})[str(bs)] = t
            log(f"[bench] {M} {p:12s} bs={bs:2d} median {t['latency_ms_median']:7.2f} ms  p95 {t['latency_ms_p95']:7.2f}  {t['throughput_img_per_s_from_median']:7.0f} img/s  "
                f"cv {t['round_to_round_cv']:.2f}  peak {t['gpu_peak_alloc_MB']:.0f} MB  {pw['gpu_power_mean_W']} W  {pw['sm_clock_MHz_mean']} MHz")
        setup_backend()
        r["note_fp32_tf32"] = "extra row (not one of the four required modes): FP32 with TF32 matmul/cuDNN enabled"
        res["models"][M] = r
        del nets, net32; gc.collect(); torch.cuda.empty_cache()
    if ckpts is None:
        jdump(res, out)
    return res


def benchmark_train_step(models=("E", "D"), precs=TRAIN_PRECISIONS, bs=64, n=60, warm=15, force=False, out=None):
    """GPU-only training-step cost (forward + backward + unscale/clip + AdamW step) on a fixed GPU-resident batch,
    i.e. without the data-loader; unfrozen-stage parameter set (last 4 blocks + heads), as in the Round-2 protocol."""
    out = Path(out) if out else OUT / "benchmark" / "train_step.json"
    if out.exists() and not force:
        log("[bench] train-step benchmark done earlier -> skipped"); return jload(out)
    ROUNDS = 3
    res = {"protocol": benchmark_train_step.__doc__ + " Three rounds (precision order shuffled per round, model rebuilt each time); no sampling "
                       "thread while timing; power / energy from a separate 3 s pass; memory peak from round 1.",
           "batch_size": bs, "iterations_per_round": n, "warmup": warm, "rounds": ROUNDS, "models": {}}
    rng = np.random.default_rng(2026); acc = defaultdict(list); first = {}
    for M, rd, p in [(M, rd, precs[i]) for M in models for rd in range(ROUNDS) for i in rng.permutation(len(precs))]:
        cfg = dict(MODELS[M]); res["models"].setdefault(M, {})
        tr = split("close_train")[:bs]
        if True:
            setup_backend(); set_seed(123)
            net, _ = build_species_model(best_ckpt(), cfg["depth"], seed=123); net.cuda().train()
            dc = net.data_config; ds = CropDataset(tr, True, cfg["aug"], cfg["depth"], cfg["pose"], dc["mean"], dc["std"])
            it = [ds[i] for i in range(bs)]; b = {}
            for k, v0 in it[0].items():                          # tensors are stacked; scalar fields (e.g. the int label) become tensors
                if torch.is_tensor(v0):
                    b[k] = torch.stack([i[k] for i in it]).cuda()
                elif isinstance(v0, (bool, int, float, np.integer, np.floating)):
                    b[k] = torch.tensor([i[k] for i in it]).cuda()
            net.set_trainable(R2["k_blocks"], cfg["pose"], cfg["depth"])
            bbp = [q for nm, q in net.named_parameters() if q.requires_grad and nm.startswith("spatial.backbone.")]
            oth = [q for nm, q in net.named_parameters() if q.requires_grad and not nm.startswith("spatial.backbone.")]
            opt = torch.optim.AdamW([{"params": oth, "lr": 5e-4}, {"params": bbp, "lr": 5e-5}], weight_decay=0.05)
            scaler = torch.amp.GradScaler("cuda", enabled=(p == "amp_fp16")); params = [q for q in net.parameters() if q.requires_grad]
            dep = (b["depth"], b["depth_valid"]) if cfg["depth"] else ()

            def one():
                with autocast_ctx(p):
                    o = net(b["img"], *dep, with_pose=cfg["pose"])
                loss = F.cross_entropy(o["species"].float(), b["label"], label_smoothing=0.1)
                v = b["hm_weight"] > 0
                if cfg["pose"] and bool(v.any()):
                    loss = loss + R2["lambda_pose"] * user_model.masked_heatmap_mse(o["heatmap"].float(), b["heatmap"], v)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            for _ in range(warm):
                one()
            torch.cuda.synchronize()
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
            for s_, e_ in ev:
                s_.record(); one(); e_.record()
            torch.cuda.synchronize(); ms = np.array([s_.elapsed_time(e_) for s_, e_ in ev]); acc[(M, p)].extend(ms.tolist())
            if (M, p) not in first:                                         # memory + power from the first round
                first[(M, p)] = {"gpu_peak_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20, "gpu_peak_reserved_MB": torch.cuda.max_memory_reserved() / 2 ** 20}
                mon = GpuMonitor(0.1).start(); t0 = time.perf_counter(); k = 0
                while time.perf_counter() - t0 < 3.0:
                    one(); k += 1
                torch.cuda.synchronize(); pw = mon.stop()
                first[(M, p)].update({"gpu_power_mean_W": pw["power_mean_W"], "sm_clock_MHz_mean": pw["sm_clock_MHz_mean"],
                                      "energy_per_sample_mJ": (pw["energy_J"] * 1000 / (k * bs)) if pw["energy_J"] else None, "energy_source": pw["energy_source"]})
            log(f"[bench] train-step {M} {p:9s} round {rd + 1}: {ms.mean():.1f} ms/step")
            del net, opt, scaler, b; gc.collect(); torch.cuda.empty_cache()
    for (M, p), v in acc.items():
        ms = np.array(v)
        res["models"][M][p] = {"step_ms_mean": float(ms.mean()), "step_ms_median": float(np.median(ms)), "step_ms_p95": float(np.percentile(ms, 95)),
                               "samples_per_s": float(bs * 1000 / np.median(ms)), "steps_timed": int(len(ms)), **first[(M, p)]}
        log(f"[bench] train-step {M} {p:9s} median {np.median(ms):.1f} ms/step {bs * 1000 / np.median(ms):.0f} samples/s peak {first[(M, p)]['gpu_peak_alloc_MB']:.0f} MB")
    jdump(res, out); return res


# ----------------------------------------------------------------------------------------------- end-to-end drone pipeline
class Owl2:
    """OWLv2 exactly as scripts/crossview/prepare.Owl (FP32 weights), with the autocast precision as a parameter."""

    def __init__(self):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.p = Owlv2Processor.from_pretrained(OWL_ID); self.m = Owlv2ForObjectDetection.from_pretrained(OWL_ID).cuda().eval()
        self.m.requires_grad_(False); self.q = ["a photo of an animal"]

    @torch.inference_mode()
    def __call__(self, rgb, prec, thr, T=None):
        H, W = rgb.shape[:2]; t0 = time.perf_counter()
        inp = self.p(text=[self.q], images=rgb, return_tensors="pt").to("cuda"); torch.cuda.synchronize(); t1 = time.perf_counter()
        with autocast_ctx(prec):
            o = self.m(**inp)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        Sq = max(H, W)
        r = self.p.post_process_object_detection(o, threshold=thr, target_sizes=torch.tensor([[Sq, Sq]], device="cuda"))[0]
        bx = r["boxes"].float().cpu().numpy(); sc = r["scores"].float().cpu().numpy()
        bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, W); bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, H)
        d = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]), float(s)] for b, s in zip(bx, sc) if b[2] > b[0] + 4 and b[3] > b[1] + 4]
        if T is not None:
            T["owl_preprocess_cpu"].append(t1 - t0); T["owl_forward_gpu"].append(t2 - t1); T["owl_postprocess"].append(time.perf_counter() - t2)
        return d


class DA2:
    """Depth Anything V2 Small exactly as scripts/crossview/prepare.Depth; fp16_weights=True is the original setting."""

    def __init__(self, fp16_weights=False):
        from transformers import AutoModelForDepthEstimation
        self.w16 = fp16_weights
        self.m = AutoModelForDepthEstimation.from_pretrained(DA_ID, torch_dtype=torch.float16 if fp16_weights else torch.float32).cuda().eval()
        self.m.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, rgb, prec="fp32"):
        H, W = rgb.shape[:2]; h = 518; w = max(14, int(round(W * h / H / 14)) * 14)
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, (h, w), mode="bicubic", align_corners=False); px = (x - self.mean) / self.std
        if self.w16:
            px = px.half()
        with autocast_ctx("fp32" if self.w16 else prec):
            d = self.m(pixel_values=px).predicted_depth.float()
        d = F.interpolate(d[None], (H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        lo, hi = np.percentile(d, [2, 98])
        return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def _crop_batch(ds, rgb, dep, boxes):
    base_crop, encode = _cv("prepare").base_crop, _cv("prepare").encode
    items = []
    for b in boxes:
        r, d, v, _ = base_crop(rgb, dep, b[:4]); jr, jd = encode(r, d, v); ds.s = [{"rgb": jr, "depth": jd, "label": 0}]; items.append(ds[0])
    img = torch.stack([i["img"] for i in items]).cuda()
    dd = (torch.stack([i["depth"] for i in items]).cuda(), torch.stack([i["depth_valid"] for i in items]).cuda()) if ds.use_depth else ()
    return img, dd


@torch.inference_mode()
def _classify(net, prec, img, dd):
    return torch.softmax(fwd(net, prec, img, dd, False)["species"].float(), -1).cpu().numpy()


def _stat(v):
    v = np.asarray(v, float)
    return {"mean_ms": float(v.mean() * 1000), "median_ms": float(np.median(v) * 1000), "p95_ms": float(np.percentile(v, 95) * 1000), "n": int(len(v))} if len(v) else None


def pipeline_accuracy(ref="r2_E_s123", every=20, force=False):
    out = OUT / "pipeline" / "pipeline_accuracy.json"
    if out.exists() and not force:
        log("[pipeline] accuracy pass done earlier -> skipped"); return jload(out)
    import cv2
    _cv("prepare"); dp = _cv("drone_pipeline"); OP_THR, coco_eval, pr_at, wb_frames = dp.OP_THR, dp.coco_eval, dp.pr_at, dp.wb_frames
    from src.crossview.labels import WILDBOX_MAP
    setup_backend(); frames = wb_frames(); by = defaultdict(list)
    for fp in frames:
        by[fp.rsplit("/", 1)[0]].append(fp)
    sel = [fp for s, fps in sorted(by.items()) for fp in sorted(fps)[::every]]
    tau = ref_tau(ref); raw_f = OUT / "pipeline" / f"pipeline_accuracy_raw_every{every}.pkl"
    if raw_f.exists() and not force:
        with open(raw_f, "rb") as f:
            raw = pickle.load(f)
        log(f"[pipeline] accuracy pass: raw detections loaded from {rel(raw_f)} (inference not repeated)")
    else:
        raw = _pipeline_accuracy_pass(ref, sel, frames, every)
        raw_f.parent.mkdir(parents=True, exist_ok=True)
        with open(raw_f, "wb") as f:
            pickle.dump(raw, f)
    gt_any, gt_sp, det_any, det_sp, T, dd_stats, owl_m, t_wall = (raw[k] for k in ("gt_any", "gt_sp", "det_any", "det_sp", "T", "dd_stats", "owl_m", "wall_time_s"))
    rep = _pipeline_accuracy_score(ref, tau, sel, every, gt_any, gt_sp, det_any, det_sp, T, dd_stats, owl_m, coco_eval, pr_at)
    rep["wall_time_s_inference_pass"] = t_wall; rep["raw_detections_file"] = rel(raw_f)
    jdump(rep, out); gc.collect(); torch.cuda.empty_cache(); return rep


def _pipeline_accuracy_pass(ref, sel, frames, every):
    import cv2
    dp = _cv("drone_pipeline"); OP_THR = dp.OP_THR
    from src.crossview.labels import WILDBOX_MAP
    owl, d32, d16 = Owl2(), DA2(False), DA2(True)
    net32, cfg, _ = load_ckpt(ROOT / "checkpoints/crossview" / ref / "best.pth"); nets = inference_nets(net32, PRECISIONS)
    ds = CropDataset([], False, "base", cfg["depth"], False, net32.data_config["mean"], net32.data_config["std"])
    T = defaultdict(list); gt_any, gt_sp = {}, {}; det_any = {o: {} for o in ("fp32", "amp_fp16")}; det_sp = {c: {} for c in PIPE_CONFIGS}
    dd_stats = {"amp_fp16": [], "fp16_weights": []}; owl_m = {"matched": 0, "only_fp32": 0, "only_amp_fp16": 0, "iou": [], "score_absdiff": []}
    t_start = time.time()
    for i, fp in enumerate(sel):
        rgb = cv2.cvtColor(cv2.imread(str(WB / fp)), cv2.COLOR_BGR2RGB)
        To = {o: defaultdict(list) for o in ("fp32", "amp_fp16")}
        dets = {o: owl(rgb, o, 0.05, To[o])[:100] for o in ("fp32", "amp_fp16")}
        for o in To:
            for k, v in To[o].items():
                T[f"{k}[{o}]"] += v
        deps = {}
        for dk, (mdl, pr) in {"fp32": (d32, "fp32"), "amp_fp16": (d32, "amp_fp16"), "fp16_weights": (d16, "fp32")}.items():
            torch.cuda.synchronize(); t0 = time.perf_counter(); deps[dk] = mdl(rgb, pr); T[f"depth[{dk}]"].append(time.perf_counter() - t0)
        for dk in dd_stats:
            a = np.abs(deps[dk] - deps["fp32"]); dd_stats[dk].append((float(a.mean()), float(np.percentile(a, 99)), float(a.max())))
        A = [d for d in dets["fp32"] if d[4] >= OP_THR]; B = [d for d in dets["amp_fp16"] if d[4] >= OP_THR]; used = set()
        for a in sorted(A, key=lambda d: -d[4]):
            best, bj = 0.0, -1
            for j, b in enumerate(B):
                if j in used:
                    continue
                x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
                inter = max(0, x1 - x0) * max(0, y1 - y0); u = a[2] * a[3] + b[2] * b[3] - inter; iou = inter / u if u > 0 else 0
                if iou > best:
                    best, bj = iou, j
            if best >= 0.5:
                used.add(bj); owl_m["matched"] += 1; owl_m["iou"].append(best); owl_m["score_absdiff"].append(abs(a[4] - B[bj][4]))
            else:
                owl_m["only_fp32"] += 1
        owl_m["only_amp_fp16"] += len(B) - len(used)
        gt_any[fp] = [{"bbox": g["bbox"], "cat": "animal"} for g in frames[fp]]
        gt_sp[fp] = [{"bbox": g["bbox"], "cat": WILDBOX_MAP[g["species"]]} for g in frames[fp]]
        for o in det_any:
            det_any[o][fp] = [{"bbox": d[:4], "score": d[4], "cat": "animal"} for d in dets[o]]
        cache = {}
        for c, (o, dk, v) in PIPE_CONFIGS.items():
            if (o, dk) not in cache:
                t0 = time.perf_counter(); cache[(o, dk)] = _crop_batch(ds, rgb, deps[dk], dets[o]) if dets[o] else None
                T["crop_preparation_per_box_set"].append(time.perf_counter() - t0)
            if cache[(o, dk)] is None:
                P = np.zeros((0, len(FINE)))
            else:
                torch.cuda.synchronize(); t0 = time.perf_counter(); P = _classify(nets[v], v, *cache[(o, dk)]); T[f"rhinovit[{v}]"].append(time.perf_counter() - t0)
            det_sp[c][fp] = [{"bbox": d[:4], "score": float(d[4] * P[k, FINE.index(s)]), "cat": s} for k, d in enumerate(dets[o]) for s in SPECIES5]
        if i % 100 == 0:
            log(f"[pipeline] accuracy pass {i}/{len(sel)} frames ({time.time() - t_start:.0f}s)")
    raw = {"gt_any": gt_any, "gt_sp": gt_sp, "det_any": det_any, "det_sp": det_sp, "T": dict(T), "dd_stats": dd_stats, "owl_m": owl_m,
           "wall_time_s": time.time() - t_start, "frames": sel, "every": every, "model": ref}
    del owl, d32, d16, nets, net32; gc.collect(); torch.cuda.empty_cache()
    return raw


def _pipeline_accuracy_score(ref, tau, sel, every, gt_any, gt_sp, det_any, det_sp, T, dd_stats, owl_m, coco_eval, pr_at):
    rep = {"model": ref, "unknown_threshold": tau, "frames": len(sel), "every_nth_annotated_frame": every, "n_gt_boxes": sum(len(v) for v in gt_any.values()),
           "protocol": "identical to scripts/crossview/drone_pipeline.py --part detect (WildBox GT, detections >=0.05 up to 100 per frame, "
                       "species score = detector score x class probability); only the precision of each module changes",
           "configs": {}, "detector": {}}
    for o in det_any:
        rep["detector"][o] = {"class_agnostic": coco_eval(gt_any, det_any[o], ["animal"])["animal"], "at_operating_threshold": pr_at(gt_any, det_any[o])}
    for c, (o, dk, v) in PIPE_CONFIGS.items():
        ap = coco_eval(gt_sp, det_sp[c], SPECIES5)
        rep["configs"][c] = {"detector": o, "depth": dk, "rhinovit": v, "class_agnostic": rep["detector"][o]["class_agnostic"],
                             "at_operating_threshold": rep["detector"][o]["at_operating_threshold"], "species_aware_AP": ap,
                             "mean_species_AP50": float(np.mean([ap[s]["mAP50"] for s in SPECIES5 if ap[s].get("n_gt", 0)])),
                             "mean_species_AP50_95": float(np.mean([ap[s]["mAP50_95"] for s in SPECIES5 if ap[s].get("n_gt", 0)]))}
    rep["component_latency"] = {k: _stat(v) for k, v in T.items()}
    rep["depth_vs_fp32"] = {k: {"mean_abs_diff": float(np.mean([x[0] for x in v])), "p99_abs_diff_mean": float(np.mean([x[1] for x in v])),
                                "max_abs_diff": float(np.max([x[2] for x in v])), "units": "normalised relative inverse depth [0,1]"} for k, v in dd_stats.items()}
    rep["owl_amp_fp16_vs_fp32_at_operating_threshold"] = {"matched_iou>=0.5": owl_m["matched"], "only_fp32": owl_m["only_fp32"], "only_amp_fp16": owl_m["only_amp_fp16"],
                                                          "iou_mean": float(np.mean(owl_m["iou"])) if owl_m["iou"] else None,
                                                          "iou_min": float(np.min(owl_m["iou"])) if owl_m["iou"] else None,
                                                          "score_absdiff_mean": float(np.mean(owl_m["score_absdiff"])) if owl_m["score_absdiff"] else None,
                                                          "score_absdiff_max": float(np.max(owl_m["score_absdiff"])) if owl_m["score_absdiff"] else None}
    old = ROOT / "results/crossview/drone_pipeline" / ref / "pipeline_report.json"
    if old.exists():
        o = jload(old); rep["round2_published_reference"] = {"class_agnostic": o.get("class_agnostic"), "species_aware_AP": o.get("species_aware_AP"), "n_frames": o.get("n_frames")}
    return rep


def pipeline_speed(ref="r2_E_s123", n=60, warm=5, force=False):
    out = OUT / "pipeline" / "pipeline_speed.json"
    if out.exists() and not force:
        log("[pipeline] speed pass done earlier -> skipped"); return jload(out)
    import cv2
    _cv("prepare"); OP_THR = _cv("drone_pipeline").OP_THR
    setup_backend()
    files = sorted((WB / "rhin2/DJI_20250218175311_0031_D/seg1").glob("*.jpg"))[: n + warm]
    tau = ref_tau(ref); rep = {"model": ref, "frames": [rel(f) for f in files[warm:]], "warmup_frames": warm, "operating_threshold": OP_THR,
                                "protocol": "sequential per-frame pipeline (decode -> OWLv2 -> depth -> crops -> RhinoViT -> decision), every stage synchronised; "
                                            "models of one configuration loaded fresh; peak memory over the timed frames; no sampling thread while timing, "
                                            "power / energy from a second pass over the same frames", "configs": {}}
    for c, (o, dk, v) in PIPE_CONFIGS.items():
        try:
            rep["configs"][c] = _pipeline_speed_one(c, o, dk, v, ref, files, warm, n, tau, OP_THR, cv2)
        except torch.cuda.OutOfMemoryError as e:
            rep["configs"][c] = {"detector": o, "depth": dk, "rhinovit": v, "status": "CUDA out of memory", "error": str(e)[:300]}
            log(f"[pipeline] {c}: CUDA out of memory on {torch.cuda.get_device_name(0)}")
        gc.collect(); torch.cuda.empty_cache()
    jdump(rep, out); return rep


def _pipeline_speed_one(c, o, dk, v, ref, files, warm, n, tau, OP_THR, cv2):
    if True:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
        owl = Owl2(); m1 = torch.cuda.memory_allocated()
        dep_m = DA2(dk == "fp16_weights"); m2 = torch.cuda.memory_allocated()
        net32, cfg, _ = load_ckpt(ROOT / "checkpoints/crossview" / ref / "best.pth"); net32 = net32.cuda()
        nets = inference_nets(net32, [v]); net = nets[v]
        if v == "fp16_deploy":
            del net32; gc.collect(); torch.cuda.empty_cache()
        m3 = torch.cuda.memory_allocated()
        ds = CropDataset([], False, "base", cfg["depth"], False, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        T = defaultdict(list); ndet = []
        for k, f in enumerate(files):
            if k == warm:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); T = defaultdict(list); ndet = []
            t0 = time.perf_counter(); rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB); t1 = time.perf_counter()
            dets = owl(rgb, o, OP_THR, T)[:100]; t2 = time.perf_counter()
            dmap = dep_m(rgb, "fp32" if dk == "fp16_weights" else dk) if cfg["depth"] else None; torch.cuda.synchronize(); t3 = time.perf_counter()
            if dets:
                img, dd = _crop_batch(ds, rgb, dmap, dets); t4 = time.perf_counter(); P = _classify(net, v, img, dd); t5 = time.perf_counter()
                labels = ["Unknown" if p.max() < tau else FINE[int(p.argmax())] for p in P]
            else:
                t4 = t5 = time.perf_counter()
            t6 = time.perf_counter()
            T["decode"].append(t1 - t0); T["owl_total"].append(t2 - t1); T["depth"].append(t3 - t2); T["crop_preparation"].append(t4 - t3)
            T["rhinovit"].append(t5 - t4); T["total_excl_decode"].append(t6 - t1); T["total_incl_decode"].append(t6 - t0); ndet.append(len(dets))
        torch.cuda.synchronize(); peak_a, peak_r = torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20
        mon = GpuMonitor(0.1).start()                                        # separate power pass over the same frames
        for f in files[warm:]:
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB); dets = owl(rgb, o, OP_THR)[:100]
            dmap = dep_m(rgb, "fp32" if dk == "fp16_weights" else dk) if cfg["depth"] else None
            if dets:
                _classify(net, v, *_crop_batch(ds, rgb, dmap, dets))
        torch.cuda.synchronize(); pw = mon.stop()
        r = {"detector": o, "depth": dk, "rhinovit": v, "stages": {k: _stat(x) for k, x in T.items()},
             "fps_excl_decode": float(1 / np.mean(T["total_excl_decode"])), "fps_incl_decode": float(1 / np.mean(T["total_incl_decode"])),
             "owl_share_of_total_excl_decode": float(np.sum(T["owl_total"]) / np.sum(T["total_excl_decode"])),
             "mean_detections_per_frame": float(np.mean(ndet)), "gpu_peak_alloc_MB": peak_a, "gpu_peak_reserved_MB": peak_r,
             "weights_MB": {"owlv2": (m1 - m0) / 2 ** 20, "depth_anything_v2_small": (m2 - m1) / 2 ** 20, "rhinovit": (m3 - m2) / 2 ** 20},
             "cpu_rss_MB": rss_mb(), "gpu_power_mean_W": pw["power_mean_W"], "sm_clock_MHz_mean": pw["sm_clock_MHz_mean"],
             "energy_per_frame_J": (pw["energy_J"] / n) if pw["energy_J"] else None, "energy_source": pw["energy_source"]}
        log(f"[pipeline] {c}: {r['fps_excl_decode']:.2f} FPS (excl. decode), OWL share {r['owl_share_of_total_excl_decode']:.0%}, peak {r['gpu_peak_alloc_MB']:.0f} MB")
        del owl, dep_m, nets, net; net32 = None; gc.collect(); torch.cuda.empty_cache()   # nothing of this config stays resident
        return r


# ----------------------------------------------------------------------------------------------- deployment export
INFERENCE_PY = r'''"""RhinoViT deployment inference - generated by run_mixed_precision.py --mode export (do not edit; see README.md).

Needs the RhinoViT project code (model.py, src/) for the architecture: keep this folder at <project>/deployments/rhinovit_amp
or set RHINOVIT_ROOT. Weights, class mapping, Unknown threshold and preprocessing come from this folder only.

    python deployments/rhinovit_amp/inference.py --selftest                 # SHA-256 + golden-output check (fp32 and fp16)
    python deployments/rhinovit_amp/inference.py --selftest --precision fp32
"""
import argparse, contextlib, hashlib, json, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RHINOVIT_ROOT", HERE.parents[1]))
sys.path.insert(0, str(ROOT))
from src.crossview.data import CropDataset            # exact training/evaluation preprocessing
from src.crossview.model import RhinoViTRecognizer    # model.py RhinoSpatialModel + species head

CFG = json.load(open(HERE / "config.json"))


def _sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


class RhinoViT:
    """precision: 'fp16' (FP16 weights, recommended if present) | 'fp32' (FP32 weights, reference / fallback) |
    'amp_fp16' (FP32 weights + autocast float16)."""

    def __init__(self, precision=None, device="cuda"):
        self.precision = precision or CFG["recommended_precision"]
        wfile = CFG["weights"]["fp16" if self.precision == "fp16" else "fp32"]
        if wfile is None:
            raise RuntimeError("FP16 deployment weights were not released (consistency gate failed) - use precision='fp32'")
        if _sha(HERE / wfile["file"]) != wfile["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {wfile['file']}")
        net = RhinoViTRecognizer(CFG["model"]["model_py_experiment"])
        if self.precision == "fp16":
            net = net.half()
        net.load_state_dict(torch.load(HERE / wfile["file"], map_location="cpu", weights_only=False)["model"], strict=True)
        self.net = net.to(device).eval(); self.net.requires_grad_(False); self.device = device
        self.tau = CFG["unknown_threshold"]; self.f2c = torch.tensor(CFG["class_mapping"]["fine_to_coarse_index"])
        self.fine, self.coarse = CFG["class_mapping"]["fine_classes"], CFG["class_mapping"]["coarse_classes"]
        self.ds = CropDataset([], False, "base", CFG["model"]["uses_depth"], False, CFG["input"]["mean"], CFG["input"]["std"])

    def preprocess(self, crops):
        """crops: list of {'rgb': JPEG bytes of the 224x224 base crop, 'depth': PNG bytes (uint8, 0 = invalid)}."""
        it = []
        for c in crops:
            self.ds.s = [{"rgb": c["rgb"], "depth": c.get("depth"), "label": 0}]; it.append(self.ds[0])
        img = torch.stack([i["img"] for i in it])
        dep = (torch.stack([i["depth"] for i in it]), torch.stack([i["depth_valid"] for i in it])) if CFG["model"]["uses_depth"] else ()
        return img, dep

    @torch.inference_mode()
    def __call__(self, img, dep=(), with_pose=True):
        x = img.to(self.device); dep = tuple(t.to(self.device) for t in dep)
        if self.precision == "fp16":
            x = x.half()
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.precision == "amp_fp16" else contextlib.nullcontext()
        with ctx:
            o = self.net(x, *dep, with_pose=with_pose)
        p = torch.softmax(o["species"].float(), -1).cpu()
        pc = torch.zeros(len(p), len(self.coarse)).index_add_(1, self.f2c, p)
        conf, k = p.max(1)
        out = {"probs": p.numpy(), "coarse_probs": pc.numpy(), "fine": [self.fine[i] for i in k.tolist()],
               "coarse": [self.coarse[i] for i in pc.argmax(1).tolist()], "confidence": conf.numpy(),
               "unknown": (conf < self.tau).numpy(),
               "label": ["Unknown" if c < self.tau else f"{self.fine[i]} | Confidence: {100 * c:.1f}%" for c, i in zip(conf.tolist(), k.tolist())]}
        if with_pose and "heatmap" in o:
            out["heatmaps"] = o["heatmap"].float().cpu().numpy()
        return out


def selftest(precisions):
    g = torch.load(HERE / "golden_io.pt", map_location="cpu", weights_only=False); ok = True
    for p in precisions:
        if p == "fp16" and CFG["weights"]["fp16"] is None:
            continue
        m = RhinoViT(p); r = m(g["img"], tuple(g["dep"]), with_pose=False)
        ref = g["probs"][p]; d = float(np.abs(r["probs"] - ref).max()); same = bool((r["probs"].argmax(1) == ref.argmax(1)).all())
        good = d <= 2e-3 and same; ok &= good
        print(f"{p}: max|dp| vs export-time reference = {d:.2e}, top-1 identical = {same} -> {'PASS' if good else 'FAIL'}")
    print("SELFTEST", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--precision", choices=["fp32", "fp16", "amp_fp16"], default=None)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest([a.precision] if a.precision else ["fp32", "fp16"]) else 1)
    ap.print_help()
'''


def export(force=False):
    if (DEP / "config.json").exists() and not force:
        log("[export] deployment exported earlier -> skipped"); return jload(DEP / "config.json")
    cands = {p: CK / run_name("E", p, 123) for p in TRAIN_PRECISIONS}
    vals = {p: jload(d / "DONE.json")["best_val_fine_macroF1"] for p, d in cands.items() if (d / "DONE.json").exists()}
    assert vals, "no Model E seed-123 run finished"
    prec = max(vals, key=lambda p: (vals[p], p == "fp32")); run = run_name("E", prec, 123); ckd = CK / run
    cons = RES / "eval" / run / "consistency.json"
    if not cons.exists():
        evaluate_run(run, ckd / "best.pth", jload(ckd / "DONE.json")["unknown_threshold"])
    gate = jload(cons)["fp16_deploy_gate"]; done = jload(ckd / "DONE.json"); mcfg = jload(ckd / "model_config.json")
    DEP.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckd / "best.pth", map_location="cpu", weights_only=False); sd32 = ck["model"]
    assert all(v.dtype == torch.float32 for v in sd32.values() if v.is_floating_point())
    meta = {"source_run": run, "source_checkpoint": rel(ckd / "best.pth"), "source_sha256": sha256(ckd / "best.pth"), "training_precision": prec,
            "epoch": ck["epoch"], "val": ck["val"], "selection_rule": DEPLOY_RULE}
    tsave({"model": sd32, "meta": {**meta, "weights_dtype": "float32"}}, DEP / "rhinovit_fp32.pth")
    f16 = None
    if gate["pass"]:
        tsave({"model": {k: (v.half() if v.is_floating_point() else v) for k, v in sd32.items()}, "meta": {**meta, "weights_dtype": "float16",
               "fp16_gate": gate}}, DEP / "rhinovit_fp16.pth")
        f16 = {"file": "rhinovit_fp16.pth", "sha256": sha256(DEP / "rhinovit_fp16.pth"), "bytes": (DEP / "rhinovit_fp16.pth").stat().st_size}
    # golden I/O for the self-test (64 close_test crops, references computed now with the project code)
    net32, cfg, _ = load_ckpt(ckd / "best.pth"); nets = inference_nets(net32, ["fp32", "fp16_deploy"]); img, dep = _bench_inputs(cfg, 64)
    with torch.inference_mode():
        gp = {"fp32": torch.softmax(fwd(nets["fp32"], "fp32", img, dep, False)["species"].float(), -1).cpu().numpy(),
              "fp16": torch.softmax(fwd(nets["fp16_deploy"], "fp16_deploy", img, dep, False)["species"].float(), -1).cpu().numpy()}
    torch.save({"img": img.cpu(), "dep": [t.cpu() for t in dep], "probs": gp, "source": "first 64 crops of cache/crossview/close_test.pkl"}, DEP / "golden_io.pt")
    ev = jload(RES / "eval" / run / "metrics.json")
    conf = {"name": "RhinoViT mixed-precision deployment", "created": now(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "model": {"letter": "E", "model_py_experiment": mcfg["model_py_experiment"], "uses_depth": cfg["depth"], "pose_head": cfg["pose"],
                      "architecture": mcfg["architecture"], "spatial_config": mcfg["spatial_config"], "n_params": mcfg["n_params"]},
            "source": meta, "unknown_threshold": done["unknown_threshold"], "unknown_threshold_source": done["val_at_best"]["unknown_threshold_source"],
            "class_mapping": class_mapping(),
            "input": {"size": S, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                      "crop": "square crop centred on the box, side 1.5 x max(w, h), warped to 224x224; RGB JPEG q95 + depth PNG uint8 round-trip; "
                              "centre view with zoom 1.2 (CropDataset eval path)",
                      "depth": "Depth Anything V2 Small (HF depth-anything/Depth-Anything-V2-Small-hf), 518 px high, 2-98 percentile normalised per frame, 1 = near"},
            "detector": {"model": OWL_ID, "query": "a photo of an animal", "operating_threshold": 0.2},
            "weights": {"fp32": {"file": "rhinovit_fp32.pth", "sha256": sha256(DEP / "rhinovit_fp32.pth"), "bytes": (DEP / "rhinovit_fp32.pth").stat().st_size},
                        "fp16": f16},
            "training_checkpoint_bytes": {"best.pth (FP32 master weights, no optimizer)": done["files"]["best.pth"]["bytes"],
                                          "last.pth (weights + AdamW + scheduler + GradScaler + RNG)": done["files"]["last.pth"]["bytes"]},
            "fp16_deploy_gate": gate, "recommended_precision": "fp16" if gate["pass"] else "fp32",
            "precision_options": {"fp16": POLICY["fp16_deploy"], "fp32": POLICY["fp32"], "amp_fp16": "FP32 weights + torch.autocast(float16)"},
            "reference_metrics": {sp: {p: {k: ev["splits"][sp][p].get(k) for k in ("coarse_balanced_accuracy", "fine_macroF1_present_classes", "rhino_recall",
                                                                                     "rhino_precision", "unknown_rejection_rate", "rhino_recall_with_unknown_as_miss")}
                                       for p in ("fp32", "fp16_deploy")} for sp in ("close_test", "drone_test")},
            "inference_rules": "model.eval(); model.requires_grad_(False); torch.inference_mode()"}
    jdump(conf, DEP / "config.json")
    (DEP / "inference.py").write_text(INFERENCE_PY)
    pk = pkg_versions(); req = ["# exact versions of the RTX 5080 Laptop environment the deployment was exported from",
                               f"# python {platform.python_version()}, CUDA runtime {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}"]
    for n in ("torch", "torchvision", "numpy", "opencv-python-headless", "opencv-python", "pillow", "transformers", "safetensors", "huggingface-hub", "timm", "scikit-learn", "scipy"):
        if n in pk:
            req.append(f"{n}=={pk[n]}")
    (DEP / "requirements.txt").write_text("\n".join(req) + "\n")
    rc = "PASS" if gate["pass"] else "FAIL"
    (DEP / "README.md").write_text(f"""# RhinoViT mixed-precision deployment (`deployments/rhinovit_amp`)

Exported {conf['created']} on {conf['gpu']} by `run_mixed_precision.py --mode export`. Model E (cross-view augmentation, relative depth, pose head),
source run `{run}` (training precision **{prec}**, selected by the pre-registered rule: {DEPLOY_RULE}).

| File | Content |
|---|---|
| `rhinovit_fp32.pth` | FP32 weights only ({conf['weights']['fp32']['bytes'] / 2**20:.1f} MiB) - high-precision reference and fallback |
| `rhinovit_fp16.pth` | {"FP16 weights only (" + f"{f16['bytes'] / 2**20:.1f}" + " MiB) - recommended deployment weights" if f16 else "NOT released: the FP16 consistency gate failed"} |
| `config.json` | architecture, input/preprocessing, class mapping, Unknown threshold, SHA-256 of the weights, FP16 gate result, reference metrics |
| `inference.py` | inference wrapper (`model.eval()`, `requires_grad_(False)`, `torch.inference_mode()`) + `--selftest` |
| `golden_io.pt` | 64 preprocessed close-range test crops and the export-time FP32 / FP16 probabilities (self-test) |
| `requirements.txt` | exact package versions of the export environment |
| `SHA256SUMS.txt` | checksums of every file in this folder |

Training checkpoints (FP32 master weights + optimizer + GradScaler) stay in `checkpoints/mixed_precision/{run}/` and are not needed for inference:
`best.pth` {done['files']['best.pth']['bytes'] / 2**20:.1f} MiB (weights + metadata), `last.pth` {done['files']['last.pth']['bytes'] / 2**20:.1f} MiB (full training state).

## FP16 deployment gate: {rc}
FP16 weights are released only if, against FP32 inference of the same checkpoint on close_val, close_test and drone_test, top-1 (fine and coarse)
and Unknown decisions agree on >= 99.9 % of crops, mean |dp| <= 1e-3, max |dp| <= 0.05, all outputs are finite and close-range PCK@0.1 drops by <= 0.005.
Details: `config.json -> fp16_deploy_gate`, `results/mixed_precision/eval/{run}/consistency.json`.

## Use
```bash
docker compose exec vit python deployments/rhinovit_amp/inference.py --selftest
```
```python
from deployments.rhinovit_amp.inference import RhinoViT      # or import by path
m = RhinoViT()                       # recommended precision ({conf['recommended_precision']}); RhinoViT('fp32') = reference
img, dep = m.preprocess(crops)       # crops: JPEG/PNG bytes of 224x224 base crops (see config.json -> input)
out = m(img, dep)                    # probs, fine / coarse labels, confidence, Unknown flags, 'Rhinoceros | Confidence: 96.2%'
```
The detector (OWLv2) and the depth model (Depth Anything V2 Small) are loaded from Hugging Face by the project pipeline; see the report for
their precision results. The Unknown threshold ({conf['unknown_threshold']:.4f}) is fixed for every precision. No retraining, fine-tuning,
INT8 quantisation or distillation was applied. Results: `reports/RHINOVIT_MIXED_PRECISION_REPORT.md`.
""")
    spec = importlib.util.spec_from_file_location("rhinovit_amp_inference", DEP / "inference.py"); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); st_ok = mod.selftest(["fp32", "fp16"])
    conf["export_selftest"] = "PASS" if st_ok else "FAIL"; jdump(conf, DEP / "config.json")
    files = sorted(p for p in DEP.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (DEP / "SHA256SUMS.txt").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    log(f"[export] {run} -> {rel(DEP)}  fp16 gate {rc}, selftest {conf['export_selftest']}")
    del nets, net32; gc.collect(); torch.cuda.empty_cache(); return conf


def freeze():
    reg = {"created": now(), "note": "SHA-256 of every new mixed-precision artefact; existing Round-1/2/DA/V1 files were not touched", "files": {}}
    for base in (CK, DEP):
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                reg["files"][rel(p)] = {"sha256": sha256(p), "bytes": p.stat().st_size}
                if p.suffix == ".pth":
                    with contextlib.suppress(Exception):
                        os.chmod(p, 0o444)
    jdump(reg, RES / "SHA256_REGISTRY.json")
    (CK / "SHA256SUMS.txt").write_text("".join(f"{v['sha256']}  {k}\n" for k, v in reg["files"].items() if k.startswith("checkpoints/")))
    (CK / "FROZEN.json").write_text(json.dumps({"frozen": now(), "n_files": len(reg["files"]), "registry": rel(RES / "SHA256_REGISTRY.json")}, indent=1))
    log(f"[freeze] {len(reg['files'])} files hashed; .pth set read-only where the file system allows it"); return reg


# ----------------------------------------------------------------------------------------------- aggregation + report
COL = {"fp32": "#0072B2", "amp_fp16": "#E69F00", "amp_bf16": "#009E73", "fp16_deploy": "#CC79A7", "fp32_tf32": "#56B4E9"}


def aggregate():
    rows = []
    for d in sorted(CK.glob("P*_s*/DONE.json")):
        x = jload(d); ev = RES / "eval" / x["run_id"] / "metrics.json"
        r = {k: x[k] for k in ("run_id", "experiment", "model", "precision", "seed", "best_epoch", "best_val_fine_macroF1", "unknown_threshold", "epochs_run", "steps",
                               "skipped_steps", "skipped_fraction", "loss_scale_min", "loss_scale_final", "wall_time_s", "train_loop_time_s",
                               "samples_per_s_mean", "gpu_peak_alloc_MB_max", "gpu_peak_reserved_MB_max", "cpu_rss_main_MB_max",
                               "cpu_rss_incl_workers_MB_max", "gpu_power_mean_W", "gpu_energy_kJ_train_loop")}
        if ev.exists():
            e = jload(ev)["splits"]; p = x["precision"]
            for sp, tag in (("close_test", "close"), ("drone_test", "drone")):
                m = e[sp][p]
                r.update({f"{tag}_coarse_bal_acc": m["coarse_balanced_accuracy"], f"{tag}_fine_macroF1": m["fine_macroF1_present_classes"],
                          f"{tag}_rhino_recall": m["rhino_recall"], f"{tag}_rhino_precision": m["rhino_precision"],
                          f"{tag}_unknown_rate": m["unknown_rejection_rate"], f"{tag}_rhino_recall_unknown_miss": m["rhino_recall_with_unknown_as_miss"]})
            r["close_PCK@0.1"] = e["close_test"][p].get("pose", {}).get("PCK@0.1"); r["close_rhino_PCK@0.1"] = e["close_test"][p].get("pose", {}).get("rhino_PCK@0.1")
        rows.append(r)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(RES / "summary_training_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    agg = {}
    for P in EXPERIMENTS:
        rs = [r for r in rows if r["experiment"] == P]
        if rs:
            agg[P] = {"model": rs[0]["model"], "precision": rs[0]["precision"], "seeds": [r["seed"] for r in rs]}
            for k in rs[0]:
                vals = [r.get(k) for r in rs if isinstance(r.get(k), (int, float)) and r.get(k) is not None]
                if vals and k not in ("seed",):
                    agg[P][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)}
    jdump(agg, RES / "summary_by_experiment.json")
    inf = []
    for d in sorted((RES / "eval").glob("*/metrics.json")):
        x = jload(d)
        for sp, pm in x["splits"].items():
            for p, m in pm.items():
                inf.append({"run_id": x["run_id"], "split": sp, "inference_precision": p, "n": m["n"], "coarse_accuracy": m["coarse_accuracy"],
                            "coarse_balanced_accuracy": m["coarse_balanced_accuracy"], "fine_macroF1": m["fine_macroF1_present_classes"],
                            "fine_accuracy": m["fine_accuracy"], "rhino_recall": m["rhino_recall"], "rhino_precision": m["rhino_precision"],
                            "unknown_rejection_rate": m["unknown_rejection_rate"], "rhino_recall_unknown_as_miss": m["rhino_recall_with_unknown_as_miss"],
                            "PCK@0.1": m.get("pose", {}).get("PCK@0.1"), "rhino_PCK@0.1": m.get("pose", {}).get("rhino_PCK@0.1")})
    if inf:
        with open(RES / "summary_recognition_by_inference_precision.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(inf[0])); w.writeheader(); w.writerows(inf)
    return rows, agg


def figures():
    try:
        import matplotlib
        matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        log("[report] matplotlib unavailable:", e); return []
    figd = RES / "figures"; figd.mkdir(parents=True, exist_ok=True); made = []
    # 1 epoch-level loss curves
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, M in enumerate(("E", "D")):
        for p in TRAIN_PRECISIONS:
            for s in SEEDS:
                rr = _rows(RUNS / run_name(M, p, s) / "epochs.csv")
                if not rr:
                    continue
                ep = [r["epoch"] for r in rr]; kw = dict(color=COL[p], lw=2 if s == 123 else 0.8, alpha=1 if s == 123 else 0.5, label=f"{p}" if s == 123 else None)
                ax[i, 0].plot(ep, [r["train_loss"] for r in rr], **kw); ax[i, 1].plot(ep, [r["val_loss"] for r in rr], **kw)
                ax[i, 2].plot(ep, [r["val_fine_macroF1"] for r in rr], **kw)
        for j, t in enumerate(("train total loss", "validation total loss (CE + 100 x pose MSE)", "validation fine macro-F1")):
            ax[i, j].set_title(f"Model {M}: {t}", fontsize=10); ax[i, j].grid(alpha=0.25)
        ax[i, 0].legend(frameon=False, fontsize=8)
    for a in ax[1]:
        a.set_xlabel("epoch (0-1 frozen backbone, 2+ last 4 blocks unfrozen)")
    fig.suptitle("Loss convergence by training precision (thick = seed 123, thin = seeds 42 / 2026)"); fig.tight_layout()
    fig.savefig(figd / "fig1_loss_curves_epoch.png", dpi=130); plt.close(fig); made.append("fig1_loss_curves_epoch.png")
    # 2 step-level loss (seed 123) + 3 fp16 loss scale
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for i, M in enumerate(("E", "D")):
        for p in TRAIN_PRECISIONS:
            rr = _rows(RUNS / run_name(M, p, 123) / "steps.csv")
            if rr:
                v = np.array([r["loss"] if r["finite_loss"] else np.nan for r in rr], float); k = 25
                sm = np.convolve(np.nan_to_num(v, nan=np.nanmean(v)), np.ones(k) / k, mode="valid")
                ax[i].plot(np.arange(len(sm)) + k, sm, color=COL[p], lw=1.4, label=p)
        ax[i].set_title(f"Model {M}, seed 123: training loss per step (moving average, 25 steps)", fontsize=10); ax[i].set_xlabel("optimizer step"); ax[i].grid(alpha=0.25); ax[i].legend(frameon=False)
    fig.tight_layout(); fig.savefig(figd / "fig2_loss_curves_step.png", dpi=130); plt.close(fig); made.append("fig2_loss_curves_step.png")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for M, ls in (("E", "-"), ("D", "--")):
        for s in SEEDS:
            rr = _rows(RUNS / run_name(M, "amp_fp16", s) / "steps.csv")
            if rr:
                ax.plot([r["step"] for r in rr], [r["loss_scale"] for r in rr], ls, color=COL["amp_fp16"], alpha=1 if s == 123 else 0.5, lw=1.2, label=f"{M} s{s}")
    ax.set_yscale("log", base=2); ax.set_xlabel("optimizer step"); ax.set_title("GradScaler loss scale (FP16 AMP runs)", fontsize=10); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(figd / "fig3_loss_scale.png", dpi=130); plt.close(fig); made.append("fig3_loss_scale.png")
    # 4 training efficiency
    ts = RES / "benchmark" / "train_step.json"; agg = RES / "summary_by_experiment.json"
    if ts.exists() and agg.exists():
        t, a = jload(ts), jload(agg); fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        Ps = [P for P in EXPERIMENTS if P in a]; lab = [f"{P}\n{a[P]['model']} {a[P]['precision']}" for P in Ps]; c = [COL[a[P]["precision"]] for P in Ps]
        ax[0].bar(lab, [a[P]["samples_per_s_mean"]["mean"] for P in Ps], color=c); ax[0].set_title("end-to-end training throughput (img/s, incl. data loading)", fontsize=9)
        ax[1].bar(lab, [t["models"][a[P]["model"]][a[P]["precision"]]["samples_per_s"] for P in Ps], color=c); ax[1].set_title("GPU-only training step throughput (img/s, bs 64)", fontsize=9)
        ax[2].bar(lab, [a[P]["gpu_peak_alloc_MB_max"]["mean"] for P in Ps], color=c); ax[2].set_title("peak GPU memory allocated in training (MB)", fontsize=9)
        for x in ax:
            x.tick_params(labelsize=8); x.grid(alpha=0.25, axis="y")
        fig.tight_layout(); fig.savefig(figd / "fig4_training_efficiency.png", dpi=130); plt.close(fig); made.append("fig4_training_efficiency.png")
    # 5 inference latency / throughput
    ib = RES / "benchmark" / "inference_model.json"
    if ib.exists():
        b = jload(ib)["models"]["E"]["results"]; fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for p, rr in b.items():
            bs = [int(k) for k in rr]; ax[0].plot(bs, [rr[k]["latency_ms_median"] for k in rr], "o-", color=COL[p], label=p)
            ax[1].plot(bs, [rr[k]["throughput_img_per_s_from_median"] for k in rr], "o-", color=COL[p], label=p); ax[2].plot(bs, [rr[k]["gpu_peak_alloc_MB"] for k in rr], "o-", color=COL[p], label=p)
        for x, t in zip(ax, ("median latency per call (ms)", "throughput (img/s, from median latency)", "peak GPU memory allocated (MB)")):
            x.set_xscale("log", base=2); x.set_xlabel("batch size"); x.set_title(f"RhinoViT (Model E) inference: {t}", fontsize=9); x.grid(alpha=0.25)
        ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(figd / "fig5_inference_benchmark.png", dpi=130); plt.close(fig); made.append("fig5_inference_benchmark.png")
    # 6 pipeline breakdown
    ps = RES / "pipeline" / "pipeline_speed.json"
    if ps.exists():
        p = jload(ps)["configs"]; st = ["decode", "owl_preprocess_cpu", "owl_forward_gpu", "owl_postprocess", "depth", "crop_preparation", "rhinovit"]
        cl = ["#999999", "#E69F00", "#D55E00", "#F0E442", "#56B4E9", "#009E73", "#CC79A7"]
        fig, ax = plt.subplots(figsize=(11, 4.5)); names = list(p)
        left = np.zeros(len(names))
        for s, c in zip(st, cl):
            v = np.array([(p[n]["stages"].get(s) or {"median_ms": 0})["median_ms"] for n in names]); ax.barh(names, v, left=left, color=c, label=s, edgecolor="white", lw=1); left += v
        ax.invert_yaxis(); ax.set_xlabel("median time per 1080p frame (ms)"); ax.grid(alpha=0.25, axis="x")
        ax.legend(frameon=False, fontsize=8, ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        ax.set_title("End-to-end drone pipeline per frame by stage and precision configuration", fontsize=10)
        fig.tight_layout(); fig.savefig(figd / "fig6_pipeline_breakdown.png", dpi=130, bbox_inches="tight"); plt.close(fig); made.append("fig6_pipeline_breakdown.png")
    return made


def _plot_cm(ax, cm, labels, title):
    """Confusion matrix: rows = true class, columns = predicted (argmax; Unknown is not a separate column).
    Colour = row-normalised share (recall per true class, one sequential hue); text = count + row %."""
    cm = np.asarray(cm, float); rs = cm.sum(1, keepdims=True); pr = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0)
    im = ax.imshow(pr, cmap="Blues", vmin=0, vmax=1); n = len(labels); fs = 9 if n <= 3 else 6
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, f"{int(cm[i, j])}\n{100 * pr[i, j]:.1f}%", ha="center", va="center", fontsize=fs, color="white" if pr[i, j] > 0.55 else "#1a1a1a")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=40 if n > 3 else 0, ha="right" if n > 3 else "center", fontsize=fs + 1)
    ax.set_yticklabels([f"{l} (n={int(r)})" for l, r in zip(labels, rs[:, 0])], fontsize=fs + 1)
    ax.set_xlabel("predicted class"); ax.set_ylabel("true class"); ax.set_title(title, fontsize=9)
    return im


CONF_SUMMARY = ["fig7_confusion_drone_coarse_by_training_precision.png", "fig8_confusion_drone_fine_modelE_seed123.png",
                "fig9_confusion_drone_fine_modelD_seed123.png", "fig10_confusion_drone_coarse_by_inference_precision_round2.png"]


def confusion_figures(force=False):
    """PNG + CSV of every saved confusion matrix (results/mixed_precision/eval/<run>/metrics.json) and summary panels.
    Reads stored evaluation results only - no model is run."""
    out = RES / "figures" / "confusion"
    if (out / "INDEX.json").exists() and not force:
        log("[confusion] figures exist -> skipped"); return jload(out / "INDEX.json")
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    labs = {"coarse": COARSE, "fine": FINE}; index = {"note": "rows = true class, columns = predicted class (argmax); colour = row-normalised share", "files": {}}
    M = {}
    for f in sorted((RES / "eval").glob("*/metrics.json")):
        x = jload(f); run = x["run_id"]; d = out / run; d.mkdir(parents=True, exist_ok=True)
        for sp, pm in x["splits"].items():
            for p, m in pm.items():
                for kind in ("coarse", "fine"):
                    cm = m[f"confusion_{kind}"]; M[(run, sp, p, kind)] = (cm, m["n"])
                    fig, ax = plt.subplots(figsize=(5.2, 4.2) if kind == "coarse" else (9.5, 8.2))
                    im = _plot_cm(ax, cm, labs[kind], f"{run} | {sp} | inference {p} | n={m['n']}")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of true class")
                    fig.tight_layout(); fn = d / f"{sp}__{p}__{kind}.png"; fig.savefig(fn, dpi=120); plt.close(fig)
                    with open(d / f"{sp}__{p}__{kind}.csv", "w", newline="") as fc:
                        w = csv.writer(fc); w.writerow(["true \\ predicted"] + labs[kind])
                        for lab, row in zip(labs[kind], cm):
                            w.writerow([lab] + list(row))
                    index["files"][f"{run}|{sp}|{p}|{kind}"] = rel(fn)
        log(f"[confusion] {run}: {len(x['splits'])} splits x {len(x['precisions'])} precisions x 2")
    figd = RES / "figures"

    def panel(cells, kind, shape, size, fname, suptitle):
        fig, axs = plt.subplots(*shape, figsize=size, constrained_layout=True); axs = np.atleast_1d(axs).ravel(); im = None
        fig.get_layout_engine().set(w_pad=0.25, h_pad=0.25, wspace=0.12, hspace=0.12)
        for ax, (run, sp, p, ttl) in zip(axs, cells):
            if (run, sp, p, kind) in M:
                cm, n = M[(run, sp, p, kind)]; im = _plot_cm(ax, cm, labs[kind], f"{ttl}\n{run} | {p} | n={n}")
            else:
                ax.axis("off")
        if im is not None:
            fig.colorbar(im, ax=list(axs), shrink=0.6, label="share of true class")
        fig.suptitle(suptitle, fontsize=11); fig.savefig(figd / fname, dpi=120, bbox_inches="tight"); plt.close(fig)
    cells = [(run_name(Mo, p, 123), "drone_test", p, f"{P}: Model {Mo}, trained {p}") for P, (Mo, p) in EXPERIMENTS.items()]
    panel(cells, "coarse", (2, 3), (17, 9.5), CONF_SUMMARY[0], "WildBox drone zero-shot test, coarse classes, seed 123 (each checkpoint in its training precision)")
    panel([c for c in cells if c[3].startswith(("P0", "P1", "P2"))], "fine", (1, 3), (30, 9), CONF_SUMMARY[1], "WildBox drone zero-shot test, fine classes, Model E seed 123")
    panel([c for c in cells if c[3].startswith(("P3", "P4", "P5"))], "fine", (1, 3), (30, 9), CONF_SUMMARY[2], "WildBox drone zero-shot test, fine classes, Model D seed 123")
    cells = [(r, "drone_test", p, f"Round-2 frozen, inference {p}") for r in (FROZEN_REF["E"], FROZEN_REF["D"]) for p in PRECISIONS]
    panel(cells, "coarse", (2, 4), (22, 9.5), CONF_SUMMARY[3], "Same frozen checkpoint, four inference precisions (WildBox drone test, coarse classes)")
    index["summary_figures"] = [rel(figd / f) for f in CONF_SUMMARY]
    jdump(index, out / "INDEX.json"); log(f"[confusion] {len(index['files'])} matrices -> {rel(out)}"); return index


def _f(x, n=4):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def _ms(d, k, n=4):
    v = d.get(k)
    return "-" if not v else (f"{v['mean']:.{n}f} ± {v['std']:.{n}f}" if v["n"] > 1 else f"{v['mean']:.{n}f}")


def report():
    rows, agg = aggregate(); figs = figures() + [f for f in CONF_SUMMARY if (RES / "figures" / f).exists()]; env = jload(RES / "env.json") if (RES / "env.json").exists() else {}
    L = [f"# RhinoViT — Mixed Precision Training and Inference Deployment", "",
         f"Generated {now()} by `run_mixed_precision.py --mode report` from the result files under `results/mixed_precision/` (all numbers measured; none edited).", "",
         "## 0. Environment", "", "| Item | Value |", "|---|---|"]
    for k in ("gpu", "gpu_capability", "gpu_total_memory_MB", "torch", "cuda_runtime", "cudnn", "python", "tf32", "float32_matmul_precision",
              "sdpa_enabled_flags", "sdpa_usable_backends_for_model_shape", "nvidia_smi", "power_backend"):
        if k in env:
            L.append(f"| {k} | `{json.dumps(env[k]) if isinstance(env[k], (dict, list)) else env[k]}` |")
    L += ["", "## 1. Training runs (FP32 baseline, FP16 AMP, BF16 AMP)", "",
          "Round-2 protocol for every run; every run starts from the same V1 weights; model selection and the Unknown threshold use VALIDATION in the run's own precision.", "",
          "| Run | val F1 (best) | best ep | τ | skipped steps | min loss scale | time (s) | img/s | peak alloc (MB) | peak reserved (MB) | CPU RSS incl. workers (MB) | GPU W | energy (kJ) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['run_id']} | {_f(r['best_val_fine_macroF1'])} | {r['best_epoch']} | {_f(r['unknown_threshold'])} | {r['skipped_steps']} | {_f(r['loss_scale_min'], 0)} | "
                 f"{_f(r['wall_time_s'], 0)} | {_f(r['samples_per_s_mean'], 0)} | {_f(r['gpu_peak_alloc_MB_max'], 0)} | {_f(r['gpu_peak_reserved_MB_max'], 0)} | "
                 f"{_f(r['cpu_rss_incl_workers_MB_max'], 0)} | {_f(r['gpu_power_mean_W'], 1)} | {_f(r['gpu_energy_kJ_train_loop'], 1)} |")
    r2 = {f"r2_{M}_s{s}": ROOT / "results/crossview" / f"r2_{M}_s{s}" / "metrics_val.json" for M in ("E", "D") for s in SEEDS}
    L += ["", "Round-2 originals (scripts/crossview/train_species.py, BF16 autocast) for comparison with P2 / P5 (same protocol re-run here):", "",
          "| Round-2 run | val F1 (best) | τ | new run, same model / seed, BF16 | val F1 | τ |", "|---|---|---|---|---|---|"]
    for k, f in r2.items():
        if f.exists():
            o = jload(f); M, s = k.split("_")[1], int(k.split("_s")[1]); n = CK / run_name(M, "amp_bf16", s) / "DONE.json"; nd = jload(n) if n.exists() else {}
            L.append(f"| {k} | {_f(o.get('best_val_fine_macroF1'))} | {_f(o.get('unknown_threshold'))} | {run_name(M, 'amp_bf16', s)} | {_f(nd.get('best_val_fine_macroF1'))} | {_f(nd.get('unknown_threshold'))} |")
    if (RES / "stability_check_seed123.json").exists():
        s = jload(RES / "stability_check_seed123.json")
        L += ["", "Numerical-stability gate after seed 123 (pre-registered; seeds 42 / 2026 were run only for configurations that passed):", "",
              "| Exp | run | checks | pass |", "|---|---|---|---|"] + [f"| {P} | {v.get('run_id', '-')} | `{json.dumps(v.get('checks', v.get('reason')))}` | {v['pass']} |" for P, v in s["runs"].items()]
    L += ["", "## 2. Recognition by training precision (mean ± sd over seeds; each checkpoint evaluated in its own training precision)", "",
          "| Exp | model | precision | n | val F1 | close coarse bal.acc | close fine F1 | close PCK@0.1 | drone coarse bal.acc | drone rhino recall | drone rhino precision | drone Unknown rate | drone rhino recall (Unknown = miss) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for P, a in agg.items():
        L.append(f"| {P} | {a['model']} | {a['precision']} | {len(a['seeds'])} | {_ms(a, 'best_val_fine_macroF1')} | {_ms(a, 'close_coarse_bal_acc')} | {_ms(a, 'close_fine_macroF1')} | "
                 f"{_ms(a, 'close_PCK@0.1')} | {_ms(a, 'drone_coarse_bal_acc')} | {_ms(a, 'drone_rhino_recall')} | {_ms(a, 'drone_rhino_precision')} | "
                 f"{_ms(a, 'drone_unknown_rate')} | {_ms(a, 'drone_rhino_recall_unknown_miss')} |")
    L += ["", "## 3. Inference precision on the same frozen checkpoint", ""]
    for run in [FROZEN_REF["E"], FROZEN_REF["D"]] + [run_name(m, p, 123) for P, (m, p) in EXPERIMENTS.items()]:
        f = RES / "eval" / run / "metrics.json"
        if not f.exists():
            continue
        x, c = jload(f), jload(RES / "eval" / run / "consistency.json")
        L += [f"### {run} (τ = {x['unknown_threshold']:.4f}, fixed)", "",
              "| split | precision | coarse bal.acc | fine F1 | rhino recall | rhino precision | Unknown rate | rhino recall (Unknown = miss) | PCK@0.1 | top-1 agree vs FP32 | max abs logit err | mean / max abs dp | Unknown agree | kp err px (mean / p95) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for sp, pm in x["splits"].items():
            for p, m in pm.items():
                cc = c["splits"][sp].get(f"{p}_vs_fp32", {})
                L.append(f"| {sp} | {p} | {_f(m['coarse_balanced_accuracy'])} | {_f(m['fine_macroF1_present_classes'])} | {_f(m['rhino_recall'])} | {_f(m['rhino_precision'])} | "
                         f"{_f(m['unknown_rejection_rate'])} | {_f(m['rhino_recall_with_unknown_as_miss'])} | {_f(m.get('pose', {}).get('PCK@0.1'))} | "
                         f"{_f(cc.get('top1_agreement_fine'), 5)} | {_f(cc.get('logit_abs_err_max'), 4)} | {_f(cc.get('prob_abs_diff_mean'), 6)} / {_f(cc.get('prob_abs_diff_max'), 4)} | "
                         f"{_f(cc.get('unknown_agreement'), 5)} | {_f(cc.get('keypoint_err_px_mean'), 3)} / {_f(cc.get('keypoint_err_px_p95'), 3)} |")
        if "fp16_deploy_gate" in c:
            L += ["", f"FP16 deployment gate: **{'PASS' if c['fp16_deploy_gate']['pass'] else 'FAIL'}** `{json.dumps(c['fp16_deploy_gate']['checks'])}`", ""]
    ib = RES / "benchmark" / "inference_model.json"
    if ib.exists():
        b = jload(ib)
        L += ["## 4. GPU inference benchmark (RhinoViT forward only)", "", b["protocol"],
              "Power comes from polling `nvidia-smi` (NVML is not installed in the container). In the short CPU-bound runs (batch 1-8) the polling process "
              "itself slows the loop, so W and mJ/image there are not reliable; energy comparisons use batch >= 32 and the full training runs.", ""]
        for M, r in b["models"].items():
            L += [f"Model {M}: {r['params'] / 1e6:.2f} M parameters, {r['gflops_per_image']:.2f} GFLOPs / image, state-dict size FP32 {r['file_size_bytes']['fp32_state_dict'] / 2**20:.1f} MiB, "
                  f"FP16 {r['file_size_bytes']['fp16_state_dict'] / 2**20:.1f} MiB", "",
                  "| precision | bs | mean ms | median ms | p95 ms | round CV | FPS (calls/s) | img/s (median) | alloc MB | reserved MB | CPU RSS MB | GPU W | SM MHz | mJ / image |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for p, rr in r["results"].items():
                for bs, t in rr.items():
                    L.append(f"| {p} | {bs} | {t['latency_ms_mean']:.3f} | {t['latency_ms_median']:.3f} | {t['latency_ms_p95']:.3f} | {t['round_to_round_cv']:.2f} | {t['fps_calls_per_s']:.1f} | "
                             f"{t['throughput_img_per_s_from_median']:.0f} | {t['gpu_peak_alloc_MB']:.0f} | {t['gpu_peak_reserved_MB']:.0f} | {t['cpu_rss_MB']:.0f} | "
                             f"{_f(t['gpu_power_mean_W'], 1)} | {_f(t['sm_clock_MHz_mean'], 0)} | {_f(t['energy_per_image_mJ'], 3)} |")
            L.append("")
    ts = RES / "benchmark" / "train_step.json"
    if ts.exists():
        t = jload(ts); L += ["## 5. Training-step benchmark (GPU only, batch 64, unfrozen stage)", "", "| model | precision | ms / step | img/s | peak alloc MB | peak reserved MB | GPU W | mJ / sample |", "|---|---|---|---|---|---|---|---|"]
        for M, pm in t["models"].items():
            for p, r in pm.items():
                L.append(f"| {M} | {p} | {r['step_ms_mean']:.1f} | {r['samples_per_s']:.0f} | {r['gpu_peak_alloc_MB']:.0f} | {r['gpu_peak_reserved_MB']:.0f} | {_f(r['gpu_power_mean_W'], 1)} | {_f(r['energy_per_sample_mJ'], 2)} |")
        L.append("")
    pa, ps = RES / "pipeline" / "pipeline_accuracy.json", RES / "pipeline" / "pipeline_speed.json"
    if pa.exists():
        a = jload(pa); pub = a.get("round2_published_reference", {})
        L += ["## 6. End-to-end drone pipeline", "", f"Accuracy pass: {a['frames']} WildBox frames, {a['n_gt_boxes']} GT boxes, model {a['model']}. {a['protocol']}",
              f"(The Round-2 pipeline report used {pub.get('n_frames')} frames; the frame set is larger now because more WildBox videos were extracted for the "
              "domain-adaptation study, so only configurations inside this table are directly comparable.)", "",
                             "| config | OWLv2 | depth | RhinoViT | class-agnostic mAP50 | mAP50-95 | P@0.2 | R@0.2 | Rhino AP50 | Rhino AP50-95 | mean species AP50 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, r in a["configs"].items():
            L.append(f"| {c} | {r['detector']} | {r['depth']} | {r['rhinovit']} | {_f(r['class_agnostic']['mAP50'])} | {_f(r['class_agnostic']['mAP50_95'])} | {_f(r['at_operating_threshold']['precision'])} | "
                     f"{_f(r['at_operating_threshold']['recall'])} | {_f(r['species_aware_AP']['Rhinoceros']['mAP50'])} | {_f(r['species_aware_AP']['Rhinoceros']['mAP50_95'])} | {_f(r['mean_species_AP50'])} |")
        L += ["", f"OWLv2 FP16 AMP vs FP32 detections (score ≥ 0.2): `{json.dumps(a['owl_amp_fp16_vs_fp32_at_operating_threshold'])}`",
              f"Depth vs FP32 depth: `{json.dumps(a['depth_vs_fp32'])}`", ""]
    if ps.exists():
        s = jload(ps); L += [f"Speed pass: {len(s['frames'])} consecutive 1080p frames (+{s['warmup_frames']} warm-up), operating threshold {s['operating_threshold']}.", "",
                             "Stage times are MEDIANS per frame (the means are inflated by occasional CPU stalls of the laptop / container); FPS = 1000 / median frame time.", "",
                             "| config | FPS excl. decode (median) | FPS incl. decode (median) | FPS excl. decode (mean-based) | OWLv2 ms | of which CPU preprocessing ms | OWL GPU ms | depth ms | crops ms | RhinoViT ms | OWL share (median) | peak alloc MB | peak reserved MB | GPU W | J / frame | dets / frame |",
                             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, r in s["configs"].items():
            g = lambda k: (r["stages"].get(k) or {}).get("median_ms")
            L.append(f"| {c} | {1000 / g('total_excl_decode'):.2f} | {1000 / g('total_incl_decode'):.2f} | {r['fps_excl_decode']:.2f} | {_f(g('owl_total'), 1)} | {_f(g('owl_preprocess_cpu'), 1)} | "
                     f"{_f(g('owl_forward_gpu'), 1)} | {_f(g('depth'), 1)} | {_f(g('crop_preparation'), 1)} | {_f(g('rhinovit'), 1)} | {g('owl_total') / g('total_excl_decode'):.0%} | "
                     f"{r['gpu_peak_alloc_MB']:.0f} | {r['gpu_peak_reserved_MB']:.0f} | {_f(r['gpu_power_mean_W'], 1)} | {_f(r['energy_per_frame_J'], 1)} | {r['mean_detections_per_frame']:.1f} |")
        w0 = s["configs"]["C0_all_fp32"]["weights_MB"]; w5 = s["configs"]["C5_round2_reference"]["weights_MB"]; w6 = s["configs"]["C6_fp16_deployment"]["weights_MB"]
        L += ["", f"Model weights on the GPU (allocation increase when loading, first configuration of each kind): OWLv2 {w0['owlv2']:.0f} MB (FP32 weights; AMP keeps them FP32), "
                  f"Depth Anything V2 Small {w0['depth_anything_v2_small']:.0f} MB FP32 / {w5['depth_anything_v2_small']:.0f} MB FP16 weights, RhinoViT {w0['rhinovit']:.0f} MB FP32 / "
                  f"{w6['rhinovit']:.0f} MB FP16. (The per-configuration allocation deltas of OWLv2 after C0 are not valid - the CUDA caching allocator reused the freed blocks - "
                  "and are therefore not reported.)", ""]
    if (DEP / "config.json").exists():
        d = jload(DEP / "config.json")
        L += ["## 7. Model files and deployment", "", f"Deployment source: `{d['source']['source_run']}` ({d['source']['selection_rule']}); recommended precision **{d['recommended_precision']}**; "
              f"FP16 gate {'PASS' if d['fp16_deploy_gate']['pass'] else 'FAIL'}; export self-test {d.get('export_selftest')}.", "",
              "| file | bytes | MiB |", "|---|---|---|"]
        for k, v in d["weights"].items():
            if v:
                L.append(f"| deployments/rhinovit_amp/{v['file']} | {v['bytes']} | {v['bytes'] / 2**20:.2f} |")
        for k, v in d["training_checkpoint_bytes"].items():
            L.append(f"| {k} | {v} | {v / 2**20:.2f} |")
        L.append("")
    L += ["## Figures", ""] + [f"![{f}](../results/mixed_precision/figures/{f})" for f in figs] + [""]
    L += ["## Files", "", "- `results/mixed_precision/summary_training_runs.csv`, `summary_by_experiment.json`, `summary_recognition_by_inference_precision.csv`",
          "- `results/mixed_precision/eval/<run>/metrics.json`, `consistency.json`, `pred_<split>_<precision>.npz`",
          "- `results/mixed_precision/figures/confusion/<run>/<split>__<precision>__{coarse,fine}.png` / `.csv` (every confusion matrix; index in `INDEX.json`)",
          "- `results/mixed_precision/benchmark/*.json`, `pipeline/*.json`, `stability_check_seed123.json`, `SHA256_REGISTRY.json`, `env.json`, `dataset_manifest.json`",
          "- `runs/mixed_precision/<run>/epochs.csv`, `steps.csv` (complete loss / grad-norm / loss-scale logs)", "- `checkpoints/mixed_precision/<run>/` and `deployments/rhinovit_amp/`", ""]
    keep = ""
    if REPORT.exists():                                                     # hand-written analysis survives regeneration
        old = REPORT.read_text(encoding="utf-8"); a0, a1 = old.find("<!-- ANALYSIS START -->"), old.find("<!-- ANALYSIS END -->")
        if a0 >= 0 and a1 > a0:
            keep = old[a0:a1 + len("<!-- ANALYSIS END -->")]
    if keep:
        L = L[:3] + [keep, ""] + L[3:]
    REPORT.parent.mkdir(parents=True, exist_ok=True); REPORT.write_text("\n".join(L), encoding="utf-8")
    log(f"[report] {rel(REPORT)} ({len(L)} lines, {len(figs)} figures)")


# ----------------------------------------------------------------------------------------------- deployment: video inference, portable package, hardware comparison
PROFILES = {"deploy": ("amp_fp16", "fp16_weights", "fp32"), "all_fp32": ("fp32", "fp32", "fp32"), "full_mixed_fp16": ("amp_fp16", "amp_fp16", "amp_fp16")}
PROFILE_NOTE = {"deploy": "OWLv2 FP16 AMP + Depth Anything V2 FP16 weights (the setting the training depth cache was built with) + RhinoViT FP32 "
                          "deployment weights (the FP16 weights did not pass the pre-registered gate)",
                "all_fp32": "every module FP32 (reference)", "full_mixed_fp16": "every module FP16 AMP"}
# pre-registered before any RTX 4060 result existed: same weights + same inputs on two GPUs
CROSS_GPU_GATE = {"fp32": {"max_abs_prob_diff": 1e-3, "min_top1_agreement_fine": 0.999, "min_unknown_agreement": 0.999},
                  "reduced_precision": {"max_mean_abs_prob_diff": 1e-3, "min_top1_agreement_fine": 0.995, "min_unknown_agreement": 0.995}}
PKG = ROOT / "deployments" / "rhinovit_rtx4060_package.zip"
BENCH_SEG = "rhin2/DJI_20250218175311_0031_D/seg1"


def gpu_tag():
    return re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name(0).lower().replace("nvidia", "").replace("geforce", "")).strip("_")


def reference_gpu():
    f = RES / "env.json"
    return jload(f).get("gpu") if f.exists() else None


def _crop_batch_m(ds, rgb, dep, boxes):
    base_crop, encode = _cv("prepare").base_crop, _cv("prepare").encode
    items, Ms = [], []
    for b in boxes:
        r, d, v, M = base_crop(rgb, dep, b[:4]); jr, jd = encode(r, d, v); ds.s = [{"rgb": jr, "depth": jd, "label": 0}]; items.append(ds[0]); Ms.append(M)
    img = torch.stack([i["img"] for i in items]).cuda()
    dd = (torch.stack([i["depth"] for i in items]).cuda(), torch.stack([i["depth_valid"] for i in items]).cuda()) if ds.use_depth else ()
    return img, dd, Ms


@torch.inference_mode()
def _classify_pose(net, prec, img, dd, Ms, pose):
    """Probabilities + keypoints in FRAME coordinates (same geometry as scripts/crossview/drone_pipeline.Classifier)."""
    from src.crossview.data import EVAL_ZOOM, center_affine
    o = fwd(net, prec, img, dd, pose); P = torch.softmax(o["species"].float(), -1).cpu().numpy()
    if not pose:
        return P, np.full((len(P), 17, 2), np.nan), np.zeros((len(P), 17))
    hm = o["heatmap"].float().cpu().numpy(); c, mv = decode_heatmaps(hm); xy = heatmap_to_input(c, S, hm.shape[-1])
    Me_inv = np.linalg.inv(center_affine(EVAL_ZOOM, 0, 0, 0, False)); K = []
    for n in range(len(P)):
        q = np.concatenate([xy[n], np.ones((17, 1))], 1) @ Me_inv.T; q = q[:, :2] / q[:, 2:3]
        Mb = np.vstack([Ms[n], [0, 0, 1]]); q = np.concatenate([q, np.ones((17, 1))], 1) @ np.linalg.inv(Mb).T; K.append(q[:, :2])
    return P, np.stack(K), mv


def _frames_from(inp, stride, max_frames):
    import cv2
    p = Path(inp)
    if p.is_dir():
        fs = sorted(f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))[::stride]
        for i, f in enumerate(fs[:max_frames] if max_frames else fs):
            yield i, f.name, cv2.imread(str(f))
        return
    cap = cv2.VideoCapture(str(p)); i = k = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            yield k, f"{p.name}#frame{i}", bgr; k += 1
            if max_frames and k >= max_frames:
                break
        i += 1
    cap.release()


def infer(inp, out, profile="deploy", stride=1, max_frames=0, render=True, weights=None, fps_out=None):
    """Drone video / frame-folder inference: OWLv2 ('a photo of an animal', threshold 0.2) -> Depth Anything V2 -> RhinoViT
    (deployment weights, Unknown threshold from deployments/rhinovit_amp/config.json). Writes annotated.mp4, predictions.json/.csv
    and run_summary.json (per-stage timing, FPS, VRAM). Behaviour is not predicted; drone keypoints have no ground truth."""
    import cv2
    dp = _cv("drone_pipeline"); OP_THR = dp.OP_THR
    o_p, d_p, v_p = PROFILES[profile]; weights = Path(weights) if weights else DEP / "rhinovit_fp32.pth"
    inp, out = Path(inp), Path(out); out.mkdir(parents=True, exist_ok=True); setup_backend()
    conf = jload(DEP / "config.json"); tau = conf["unknown_threshold"]
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    owl = Owl2(); dep_m = DA2(d_p == "fp16_weights")
    net32, cfg, _ = load_ckpt(weights); net = inference_nets(net32, [v_p])[v_p]
    ds = CropDataset([], False, "base", cfg["depth"], False, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    src_fps = cv2.VideoCapture(str(inp)).get(cv2.CAP_PROP_FPS) if inp.is_file() else 10.0
    fps_out = fps_out or ((src_fps or 10.0) / stride)
    writer, recs, T = None, [], defaultdict(list); t_render = []
    col = lambda t: (40, 120, 235) if t.startswith("Rhinoceros") else ((150, 150, 150) if t == "Unknown" else (40, 180, 90))
    for k, name, bgr in _frames_from(inp, stride, max_frames):
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        dets = owl(rgb, o_p, OP_THR, T)[:100]; t1 = time.perf_counter()
        dmap = dep_m(rgb, "fp32" if d_p == "fp16_weights" else d_p) if cfg["depth"] else None; torch.cuda.synchronize(); t2 = time.perf_counter()
        P, KP, KV = np.zeros((0, len(FINE))), np.zeros((0, 17, 2)), np.zeros((0, 17)); t3 = t2
        if dets:
            img, dd, Ms = _crop_batch_m(ds, rgb, dmap, dets); t3 = time.perf_counter()
            P, KP, KV = _classify_pose(net, v_p, img, dd, Ms, cfg["pose"]); torch.cuda.synchronize()
        t4 = time.perf_counter()
        for key, v in (("owl_total", t1 - t0), ("depth", t2 - t1), ("crop_preparation", t3 - t2), ("rhinovit", t4 - t3), ("total", t4 - t0)):
            T[key].append(v)
        texts = [dp.label_text(p, tau) for p in P]
        if render:
            r0 = time.perf_counter(); frame = dp.draw(rgb, dets, texts, [col(t) for t in texts], KP if cfg["pose"] else None, KV)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W, H))
            writer.write(frame); t_render.append(time.perf_counter() - r0)
        for d, p, kk, vv in zip(dets, P, KP, KV):
            j = int(p.argmax()); pc = coarse(p[None])[0]
            recs.append({"frame_index": k, "source": name, "time_s": round(k / fps_out, 3), "bbox_xywh": [round(float(x), 1) for x in d[:4]],
                         "detector_score": round(float(d[4]), 4), "label": "Unknown" if p[j] < tau else FINE[j], "top1_species": FINE[j],
                         "confidence": round(float(p[j]), 4), "coarse": COARSE[int(pc.argmax())], "coarse_confidence": round(float(pc.max()), 4),
                         "unknown": bool(p[j] < tau),
                         "keypoints_xy_peak": [[round(float(kk[q, 0]), 1), round(float(kk[q, 1]), 1), round(float(vv[q]), 3)] for q in range(17)] if cfg["pose"] else None,
                         "behaviour": None})
        if k % 50 == 0:
            log(f"[infer] frame {k}: {len(dets)} detections, {1000 * (t4 - t0):.0f} ms")
    if writer is not None:
        writer.release()
    jdump(recs, out / "predictions.json")
    with open(out / "predictions.csv", "w", newline="") as f:
        keys = [k for k in (recs[0] if recs else {}) if k != "keypoints_xy_peak"]; w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(recs)
    skip = 3 if len(T["total"]) > 10 else 0                                       # first frames include CUDA / cuDNN warm-up
    st = {k: _stat(v[skip:]) for k, v in T.items()}
    summ = {"input": str(inp), "frames": len(T["total"]), "warmup_frames_excluded_from_timing": skip, "stride": stride, "profile": profile,
            "profile_note": PROFILE_NOTE[profile], "precisions": {"owlv2": o_p, "depth": d_p, "rhinovit": v_p}, "weights": rel(weights),
            "weights_sha256": sha256(weights), "unknown_threshold": tau, "detector_threshold": OP_THR, "gpu": torch.cuda.get_device_name(0),
            "stage_ms": st, "fps_median": 1000 / st["total"]["median_ms"] if st.get("total") else None,
            "fps_mean": 1000 / st["total"]["mean_ms"] if st.get("total") else None, "render_ms_median": float(np.median(t_render) * 1000) if t_render else None,
            "gpu_peak_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20, "gpu_peak_reserved_MB": torch.cuda.max_memory_reserved() / 2 ** 20,
            "detections": len(recs), "labels": {l: sum(r["label"] == l for r in recs) for l in sorted({r["label"] for r in recs})},
            "outputs": {"video": rel(out / "annotated.mp4") if render else None, "json": rel(out / "predictions.json"), "csv": rel(out / "predictions.csv")},
            "behaviour": "not predicted - no human-reviewed behaviour labels exist", "keypoints": "drone keypoints have no ground truth (visual only)"}
    jdump(summ, out / "run_summary.json")
    log(f"[infer] {summ['frames']} frames, {summ['detections']} detections, {_f(summ['fps_median'], 2)} FPS (median, excl. render), peak {summ['gpu_peak_alloc_MB']:.0f} MB -> {rel(out)}")
    del owl, dep_m, net, net32; gc.collect(); torch.cuda.empty_cache(); return summ


def _hf_items():
    """Pinned local snapshots of OWLv2 and Depth Anything V2 Small from the Hugging Face cache (resolved blobs)."""
    from huggingface_hub import scan_cache_dir
    items, refs = [], {}
    for repo in scan_cache_dir().repos:
        if repo.repo_type != "model" or repo.repo_id not in (OWL_ID, DA_ID):
            continue
        rv = sorted(repo.revisions, key=lambda r: ("main" in r.refs, r.last_modified), reverse=True)[0]
        base = f"hf_cache/hub/{repo.repo_path.name}"; refs[f"{base}/refs/main"] = rv.commit_hash
        for f in rv.files:
            items.append((Path(f.blob_path), f"{base}/snapshots/{rv.commit_hash}/{Path(f.file_path).relative_to(rv.snapshot_path).as_posix()}"))
        ne = repo.repo_path / ".no_exist" / rv.commit_hash
        if ne.exists():
            items += [(f, f"{base}/.no_exist/{rv.commit_hash}/{f.relative_to(ne).as_posix()}") for f in ne.rglob("*") if f.is_file()]
    assert len(refs) == 2, f"OWLv2 / Depth Anything V2 not both in the HF cache: {list(refs)}"
    return items, refs


README_PKG = """# RhinoViT deployment package for RTX 4060 Laptop (8 GB) - hardware comparison with RTX 5080 Laptop (16 GB)

Built {created} on {ref_gpu} by `run_mixed_precision.py --mode package`. Nothing in it is retrained, fine-tuned or quantised.

## Contents (same layout as the project; SHA-256 of every file in PACKAGE.json)
- `run_mixed_precision.py` + the project code it needs (`model.py`, `src/`, `scripts/crossview/`), `Dockerfile`, `compose.yaml`, `requirements.txt`
- `deployments/rhinovit_amp/` - frozen deployment (FP32 RhinoViT weights from {deploy_run}, config, Unknown threshold, inference.py, golden I/O)
- `checkpoints/crossview/r2_E_s123`, `r2_D_s123` - the frozen Round-2 models used for the RTX 5080 benchmarks
- `hf_cache/` - pinned offline snapshots of OWLv2 (google/owlv2-base-patch16-ensemble) and Depth Anything V2 Small
- `cache/crossview/close_val|close_test|drone_test.pkl`, `datasets/wildbox/` ({n_frames} frames: the RTX 5080 pipeline accuracy set + benchmark frames)
- `results/mixed_precision/` - the RTX 5080 reference results the comparison is computed against

## Run on the RTX 4060 laptop
1. Unzip anywhere (e.g. `D:\\Github\\rhinvit4060`), keep the folder structure. Install the NVIDIA driver and Docker Desktop (WSL2 + GPU).
2. Environment - identical software is part of the comparison:
   - best: on the RTX 5080 machine `docker save rhino-vit:cu128 -o rhino-vit.tar`, copy, then `docker load -i rhino-vit.tar` on the 4060;
   - otherwise `docker compose build` (pip installs the pinned requirements; the PyTorch base image is the same tag).
3. Run (PyCharm "Run current file" with the Docker Compose interpreter, or a terminal):
   `docker compose run --rm vit python run_mixed_precision.py`
   With no arguments it sees a GPU different from the {ref_gpu} reference and runs the hardware comparison:
   package SHA-256 check -> deployment self-test -> numerical parity (same weights, same inputs, 4 precisions) -> RhinoViT benchmark
   (batch 1-64) -> pipeline accuracy (1,673 frames) and speed (7 precision configurations) -> annotated demo video -> report
   `reports/RHINOVIT_HARDWARE_COMPARISON_<gpu>.md`. Outputs: `results/mixed_precision/hw/<gpu>/`. Expected time about 1-1.5 h.
4. Drone video inference with the frozen deployment:
   `docker compose run --rm vit python run_mixed_precision.py --mode infer --input <video.mp4 or frame folder> --out outputs/infer_<name>`
   (`--profile deploy|all_fp32|full_mixed_fp16`, `--stride 2`, `--max-frames 300`, `--no-render`).
"""


def package(force=False, selftest=True):
    if PKG.exists() and not force:
        log("[package] exists -> skipped"); return jload(PKG.with_suffix(".json")) if PKG.with_suffix(".json").exists() else {}
    dp = _cv("drone_pipeline"); items = []
    add = lambda p, arc=None: items.append((Path(p), arc or rel(p)))
    for f in ("run_mixed_precision.py", "model.py", "Dockerfile", "compose.yaml", "requirements.txt", ".dockerignore"):
        if (ROOT / f).exists():
            add(ROOT / f)
    for f in sorted((ROOT / "src").rglob("*.py")):
        add(f)
    add(ROOT / "scripts/scripts_v2_helpers.py")
    for n in ("evaluate", "train_species", "pose_eval", "prepare", "drone_pipeline"):
        add(ROOT / "scripts/crossview" / f"{n}.py")
    for f in sorted(DEP.iterdir()):
        if f.is_file():
            add(f)
    deploy_run = jload(DEP / "config.json")["source"]["source_run"]
    for r in FROZEN_REF.values():
        add(ROOT / "checkpoints/crossview" / r / "best.pth"); add(ROOT / "results/crossview" / r / "metrics_val.json")
    for n in SPLITS:
        add(CACHE / f"{n}.pkl")
    frames = dp.wb_frames(); by = defaultdict(list)
    for fp in frames:
        by[fp.rsplit("/", 1)[0]].append(fp)
    sel = {fp for s_, fps in sorted(by.items()) for fp in sorted(fps)[::20]}
    sel |= {f"{BENCH_SEG}/{f.name}" for f in sorted((WB / BENCH_SEG).glob("*.jpg"))[:65]}
    for j in ("WildBox_train.json", "WildBox_val.json"):
        add(WB / j)
    for m in sorted(WB.glob("*/*/.extracted_ok")):
        add(m)
    for fp in sorted(sel):
        add(WB / fp)
    for f in ("env.json", "dataset_manifest.json", "benchmark/inference_model.json", "benchmark/train_step.json", "pipeline/pipeline_accuracy.json",
              "pipeline/pipeline_speed.json", "pipeline/pipeline_accuracy_raw_every20.pkl", "SHA256_REGISTRY.json", "summary_by_experiment.json"):
        if (RES / f).exists():
            add(RES / f)
    for r in list(FROZEN_REF.values()) + [deploy_run]:
        for f in sorted((RES / "eval" / r).glob("*")):
            add(f)
    if REPORT.exists():
        add(REPORT)
    hf, refs = _hf_items(); items += hf
    STORE = {".jpg", ".jpeg", ".png", ".pkl", ".pth", ".pt", ".npz", ".safetensors", ".bin", ".mp4"}
    manifest = {}; tmp = PKG.with_suffix(".zip.tmp"); t0 = time.time()
    log(f"[package] writing {len(items)} files ...")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for p, arc in items:
            zf.write(p, arc, compress_type=zipfile.ZIP_STORED if p.suffix.lower() in STORE else zipfile.ZIP_DEFLATED)
            manifest[arc] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        for arc, txt in refs.items():
            zf.writestr(arc, txt); manifest[arc] = {"bytes": len(txt), "sha256": hashlib.sha256(txt.encode()).hexdigest()}
        meta = {"created": now(), "reference_gpu": torch.cuda.get_device_name(0), "deployment_source_run": deploy_run, "n_files": len(manifest),
                "bytes": sum(v["bytes"] for v in manifest.values()), "n_wildbox_frames": len(sel), "hf_snapshots": refs, "files": manifest}
        zf.writestr("PACKAGE.json", json.dumps(meta, indent=1))
        zf.writestr("README_RTX4060.md", README_PKG.format(created=meta["created"], ref_gpu=meta["reference_gpu"], deploy_run=deploy_run, n_frames=len(sel)))
    os.replace(tmp, PKG)
    info = {k: v for k, v in meta.items() if k != "files"}; info.update({"zip": rel(PKG), "zip_bytes": PKG.stat().st_size, "zip_sha256": sha256(PKG), "build_s": time.time() - t0})
    log(f"[package] {rel(PKG)}: {info['zip_bytes'] / 2 ** 30:.2f} GiB, {info['n_files']} files")
    if selftest:
        info["selftest"] = package_selftest()
    jdump(info, PKG.with_suffix(".json")); return info


def package_selftest():
    """Unzip the package into the container's /tmp and run its hardware mode in quick form from there (offline HF snapshots,
    no access to the project folder): proves the package is complete before it is copied to another machine."""
    d = Path("/tmp/rhinovit_package_selftest"); shutil.rmtree(d, ignore_errors=True)
    with zipfile.ZipFile(PKG) as zf:
        bad = zf.testzip(); zf.extractall(d)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "TRANSFORMERS_"))}
    t0 = time.time(); r = subprocess.run([sys.executable, "run_mixed_precision.py", "--mode", "hw", "--quick"], cwd=d, env=env, capture_output=True, text=True)
    res = {"zip_crc_ok": bad is None, "exit_code": r.returncode, "seconds": time.time() - t0, "stdout_tail": r.stdout[-3000:], "stderr_tail": r.stderr[-3000:]}
    q = list((d / "results/mixed_precision/hw_quicktest").glob("*/hw_summary.json"))
    if q:
        res["hw_summary"] = jload(q[0]); dst = RES / "package_selftest"; dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(q[0].parent, dst / q[0].parent.name, dirs_exist_ok=True)
    res["pass"] = bool(res["zip_crc_ok"] and r.returncode == 0 and q)
    shutil.rmtree(d, ignore_errors=True)
    log(f"[package] self-test {'PASS' if res['pass'] else 'FAIL'} (exit {r.returncode}, {res['seconds']:.0f}s)"); return res


def verify_package():
    f = ROOT / "PACKAGE.json"
    if not f.exists():
        return {"package": False, "note": "running in the original project, not from a package"}
    m = jload(f)["files"]; missing, bad = [], []
    for arc, v in m.items():
        p = ROOT / arc
        if not p.exists():
            missing.append(arc)
        elif v["bytes"] != p.stat().st_size or sha256(p) != v["sha256"]:
            bad.append(arc)
    r = {"package": True, "n_files": len(m), "missing": missing[:50], "sha256_mismatch": bad[:50], "pass": not missing and not bad}
    log(f"[hw] package integrity {'PASS' if r['pass'] else 'FAIL'} ({len(m)} files, {len(missing)} missing, {len(bad)} mismatched)"); return r


def deploy_selftest():
    spec = importlib.util.spec_from_file_location("rhinovit_amp_inference", DEP / "inference.py"); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = mod.selftest(["fp32", "fp16"])
    return {"pass": bool(ok), "output": buf.getvalue()}


def cross_gpu_parity(run, refrun, splits, tau):
    refd, newd = RES / "eval" / refrun, OUT / "eval" / run; mr, mn = jload(refd / "metrics.json")["splits"], jload(newd / "metrics.json")["splits"]
    out = {}
    for sp in splits:
        for p in PRECISIONS:
            a, b = np.load(refd / f"pred_{sp}_{p}.npz"), np.load(newd / f"pred_{sp}_{p}.npz")
            A = {"logits": a["logits"], "kp": a["keypoints"] if "keypoints" in a.files else None, "finite": True}
            B = {"logits": b["logits"], "kp": b["keypoints"] if "keypoints" in b.files else None, "finite": bool(mn[sp][p].get("outputs_finite", True))}
            c = compare(A, B, tau, (a["peak"] >= 0.3) if "peak" in a.files else None)
            c["metric_delta_this_minus_reference"] = {k: mn[sp][p][k] - mr[sp][p][k] for k in ("coarse_balanced_accuracy", "fine_macroF1_present_classes", "rhino_recall",
                                                      "rhino_precision", "unknown_rejection_rate", "rhino_recall_with_unknown_as_miss")
                                                      if mr[sp][p].get(k) is not None and mn[sp][p].get(k) is not None}
            if "pose" in mr[sp][p] and "pose" in mn[sp][p]:
                c["metric_delta_this_minus_reference"]["PCK@0.1"] = mn[sp][p]["pose"]["PCK@0.1"] - mr[sp][p]["pose"]["PCK@0.1"]
            if p == "fp32":
                g = CROSS_GPU_GATE["fp32"]; chk = {"max_abs_prob_diff": c["prob_abs_diff_max"] <= g["max_abs_prob_diff"],
                                                     "top1_agreement_fine": c["top1_agreement_fine"] >= g["min_top1_agreement_fine"],
                                                     "unknown_agreement": c["unknown_agreement"] >= g["min_unknown_agreement"], "finite": c["finite"]}
            else:
                g = CROSS_GPU_GATE["reduced_precision"]; chk = {"mean_abs_prob_diff": c["prob_abs_diff_mean"] <= g["max_mean_abs_prob_diff"],
                                                                  "top1_agreement_fine": c["top1_agreement_fine"] >= g["min_top1_agreement_fine"],
                                                                  "unknown_agreement": c["unknown_agreement"] >= g["min_unknown_agreement"], "finite": c["finite"]}
            c["gate"] = chk; c["pass"] = all(chk.values()); out[f"{sp}|{p}"] = c
    return out


def _match_dets(A, B, thr=0.2, iou_min=0.5):
    A = [d for d in A if d["score"] >= thr]; B = [d for d in B if d["score"] >= thr]; used, ious, sd = set(), [], []
    for a in sorted(A, key=lambda d: -d["score"]):
        best, bj = 0.0, -1
        for j, b in enumerate(B):
            if j in used:
                continue
            x0, y0 = max(a["bbox"][0], b["bbox"][0]), max(a["bbox"][1], b["bbox"][1])
            x1, y1 = min(a["bbox"][0] + a["bbox"][2], b["bbox"][0] + b["bbox"][2]), min(a["bbox"][1] + a["bbox"][3], b["bbox"][1] + b["bbox"][3])
            inter = max(0, x1 - x0) * max(0, y1 - y0); u = a["bbox"][2] * a["bbox"][3] + b["bbox"][2] * b["bbox"][3] - inter
            if u > 0 and inter / u > best:
                best, bj = inter / u, j
        if best >= iou_min:
            used.add(bj); ious.append(best); sd.append(abs(a["score"] - B[bj]["score"]))
    return len(ious), len(A) - len(ious), len(B) - len(used), ious, sd


def mode_hw(a):
    """Hardware comparison on the current GPU against the RTX 5080 reference results (same frozen weights, same inputs)."""
    global OUT
    quick = bool(getattr(a, "quick", False)); tag = gpu_tag(); OUT = RES / ("hw_quicktest" if quick else "hw") / tag
    log(f"[hw] {torch.cuda.get_device_name(0)} vs reference {reference_gpu()} -> {rel(OUT)}{' (quick self-test)' if quick else ''}")
    ensure_pycocotools(); jdump(env_info(), OUT / "env.json")
    summ = {"gpu": torch.cuda.get_device_name(0), "reference_gpu": reference_gpu(), "quick": quick, "started": now()}
    summ["package_integrity"] = verify_package(); jdump(summ["package_integrity"], OUT / "package_integrity.json")
    summ["deploy_selftest"] = deploy_selftest(); jdump(summ["deploy_selftest"], OUT / "deploy_selftest.json")
    splits = ["close_val"] if quick else SPLITS; conf = jload(DEP / "config.json"); drun = conf["source"]["source_run"]
    runs = [(r, ROOT / "checkpoints/crossview" / r / "best.pth", ref_tau(r), r) for r in (FROZEN_REF["E"], FROZEN_REF["D"])]
    runs.append((f"deploy_{drun}", DEP / "rhinovit_fp32.pth", conf["unknown_threshold"], drun))
    parity = {"gate": CROSS_GPU_GATE, "runs": {}}
    for run, ck, tau, refrun in runs:
        evaluate_run(run, ck, tau, PRECISIONS, splits); parity["runs"][run] = cross_gpu_parity(run, refrun, splits, tau)
    parity["pass"] = all(c["pass"] for r in parity["runs"].values() for c in r.values()); jdump(parity, OUT / "parity.json")
    summ["parity_pass"] = parity["pass"]; log(f"[hw] numerical parity vs reference: {'PASS' if parity['pass'] else 'FAIL'}")
    benchmark_models(bss=(1, 64) if quick else (1, 8, 16, 32, 64), rounds=1 if quick else 5)
    every = 400 if quick else a.every
    try:
        pa = pipeline_accuracy(every=every)
        ref_raw = RES / "pipeline" / f"pipeline_accuracy_raw_every{every}.pkl"; new_raw = OUT / "pipeline" / f"pipeline_accuracy_raw_every{every}.pkl"
        if ref_raw.exists() and new_raw.exists():
            with open(ref_raw, "rb") as f:
                R0 = pickle.load(f)
            with open(new_raw, "rb") as f:
                R1 = pickle.load(f)
            agree = {}
            for o in ("fp32", "amp_fp16"):
                m = [_match_dets(R0["det_any"][o][fp], R1["det_any"][o][fp]) for fp in R1["det_any"][o] if fp in R0["det_any"][o]]
                ious = [x for r in m for x in r[3]]; sd = [x for r in m for x in r[4]]
                agree[o] = {"frames": len(m), "matched": sum(r[0] for r in m), "only_reference": sum(r[1] for r in m), "only_this_gpu": sum(r[2] for r in m),
                            "iou_mean": float(np.mean(ious)) if ious else None, "iou_min": float(np.min(ious)) if ious else None,
                            "score_absdiff_mean": float(np.mean(sd)) if sd else None, "score_absdiff_max": float(np.max(sd)) if sd else None}
            jdump(agree, OUT / "pipeline" / "detection_agreement_vs_reference.json"); summ["detection_agreement"] = agree
    except torch.cuda.OutOfMemoryError as e:
        summ["pipeline_accuracy_error"] = f"CUDA out of memory: {str(e)[:200]}"; log("[hw] pipeline accuracy pass: CUDA out of memory"); gc.collect(); torch.cuda.empty_cache()
    pipeline_speed(n=10 if quick else 60)
    summ["demo_video"] = infer(WB / BENCH_SEG, OUT / "demo_video", "deploy", max_frames=12 if quick else 65)   # the 65 consecutive benchmark frames
    summ["finished"] = now(); jdump(summ, OUT / "hw_summary.json")
    hw_report(quick); log("[hw] finished")
    return summ


def hw_report(quick=False):
    """Side-by-side report: reference (RTX 5080) vs this GPU. Every number comes from the result files."""
    tag = gpu_tag(); E0, E1 = jload(RES / "env.json"), jload(OUT / "env.json"); g0, g1 = E0["gpu"], E1["gpu"]
    sh = lambda x: x.replace("NVIDIA GeForce ", "").replace(" GPU", "")
    L = [f"# RhinoViT hardware comparison: {sh(g1)} vs {sh(g0)}", "",
         f"Generated {now()} by `run_mixed_precision.py --mode hw` on {g1}. Same frozen weights, same inputs, same code and protocols as the "
         f"{sh(g0)} reference run; nothing retrained, fine-tuned or quantised. {'QUICK SELF-TEST (reduced protocol) - not a result.' if quick else ''}", "",
         "## 1. Hardware and software", "", f"| item | {sh(g0)} (reference) | {sh(g1)} |", "|---|---|---|"]
    for k in ("gpu", "gpu_capability", "gpu_total_memory_MB", "gpu_sm_count", "torch", "cuda_runtime", "cudnn", "python", "cpu_count", "power_backend"):
        L.append(f"| {k} | {E0.get(k)} | {E1.get(k)} |")
    for k in ("driver_version", "enforced.power.limit", "power.max_limit", "clocks.max.sm"):
        L.append(f"| {k} | {E0.get('nvidia_smi', {}).get(k)} | {E1.get('nvidia_smi', {}).get(k)} |")
    L.append(f"| transformers | {E0['packages'].get('transformers')} | {E1['packages'].get('transformers')} |")
    s = jload(OUT / "hw_summary.json")
    L += ["", f"Package integrity: `{json.dumps({k: v for k, v in s['package_integrity'].items() if k in ('package', 'n_files', 'pass')})}`; "
              f"deployment self-test: **{'PASS' if s['deploy_selftest']['pass'] else 'FAIL'}**.", ""]
    par = jload(OUT / "parity.json")
    L += ["## 2. Numerical parity (same weights, same crops, same precision on both GPUs)", "",
          f"Pre-registered gate: `{json.dumps(CROSS_GPU_GATE)}`. Overall: **{'PASS' if par['pass'] else 'FAIL'}**", "",
          "| model | split | precision | top-1 agreement | flips | max abs dp | mean abs dp | Unknown agreement | keypoint diff px (mean) | delta rhino recall | delta coarse bal.acc | gate |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run, cs in par["runs"].items():
        for key, c in cs.items():
            sp, p = key.split("|"); d = c["metric_delta_this_minus_reference"]
            L.append(f"| {run} | {sp} | {p} | {c['top1_agreement_fine']:.5f} | {c['n_top1_flips_fine']} | {c['prob_abs_diff_max']:.2e} | {c['prob_abs_diff_mean']:.2e} | "
                     f"{c['unknown_agreement']:.5f} | {_f(c.get('keypoint_err_px_mean'), 3)} | {_f(d.get('rhino_recall'), 4)} | {_f(d.get('coarse_balanced_accuracy'), 4)} | "
                     f"{'PASS' if c['pass'] else 'FAIL'} |")
    b0, b1 = jload(RES / "benchmark" / "inference_model.json")["models"], jload(OUT / "benchmark" / "inference_model.json")["models"]
    L += ["", "## 3. RhinoViT inference benchmark (forward only, median latency, same protocol)", ""]
    for M in b1:
        L += [f"Model {M}", "", f"| precision | batch | {sh(g0)} ms | {sh(g1)} ms | ratio | {sh(g0)} img/s | {sh(g1)} img/s | {sh(g0)} peak MB | {sh(g1)} peak MB | {sh(g1)} W |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p, rr in b1[M]["results"].items():
            for bs, t in rr.items():
                r0 = b0.get(M, {}).get("results", {}).get(p, {}).get(bs)
                L.append(f"| {p} | {bs} | {_f(r0['latency_ms_median'], 2) if r0 else '-'} | {t['latency_ms_median']:.2f} | "
                         f"{(t['latency_ms_median'] / r0['latency_ms_median']):.2f}x | {_f(r0['throughput_img_per_s_from_median'], 0) if r0 else '-'} | "
                         f"{t['throughput_img_per_s_from_median']:.0f} | {_f(r0['gpu_peak_alloc_MB'], 0) if r0 else '-'} | {t['gpu_peak_alloc_MB']:.0f} | {_f(t['gpu_power_mean_W'], 1)} |")
        L.append("")
    p0, p1 = jload(RES / "pipeline" / "pipeline_speed.json")["configs"], jload(OUT / "pipeline" / "pipeline_speed.json")["configs"]
    L += ["## 4. End-to-end pipeline speed (median per 1080p frame)", "",
          f"| config | {sh(g0)} FPS | {sh(g1)} FPS | ratio | OWL CPU pre ms ({sh(g0)} / {sh(g1)}) | OWL GPU ms | depth ms | RhinoViT ms | OWL share ({sh(g1)}) | "
          f"peak alloc MB ({sh(g0)} / {sh(g1)}) | peak reserved MB | J/frame ({sh(g1)}) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, r1 in p1.items():
        r0 = p0.get(c, {})
        if "stages" not in r1:
            L.append(f"| {c} | {1000 / r0['stages']['total_excl_decode']['median_ms']:.2f} | {r1.get('status')} | - | - | - | - | - | - | - | - | - |"); continue
        m = lambda r, k: (r.get("stages", {}).get(k) or {}).get("median_ms")
        f0, f1 = 1000 / m(r0, "total_excl_decode"), 1000 / m(r1, "total_excl_decode")
        L.append(f"| {c} | {f0:.2f} | {f1:.2f} | {f1 / f0:.2f}x | {_f(m(r0, 'owl_preprocess_cpu'), 0)} / {_f(m(r1, 'owl_preprocess_cpu'), 0)} | "
                 f"{_f(m(r0, 'owl_forward_gpu'), 0)} / {_f(m(r1, 'owl_forward_gpu'), 0)} | {_f(m(r0, 'depth'), 0)} / {_f(m(r1, 'depth'), 0)} | "
                 f"{_f(m(r0, 'rhinovit'), 1)} / {_f(m(r1, 'rhinovit'), 1)} | {m(r1, 'owl_total') / m(r1, 'total_excl_decode'):.0%} | "
                 f"{r0['gpu_peak_alloc_MB']:.0f} / {r1['gpu_peak_alloc_MB']:.0f} | {r0['gpu_peak_reserved_MB']:.0f} / {r1['gpu_peak_reserved_MB']:.0f} | {_f(r1.get('energy_per_frame_J'), 1)} |")
    pa1 = OUT / "pipeline" / "pipeline_accuracy.json"
    if pa1.exists():
        A0, A1 = jload(RES / "pipeline" / "pipeline_accuracy.json"), jload(pa1)
        L += ["", f"## 5. End-to-end pipeline accuracy ({A1['frames']} frames, {A1['n_gt_boxes']} GT boxes)", "",
              f"| config | class-agnostic mAP50 ({sh(g0)} / {sh(g1)}) | mAP50-95 | Rhino AP50 | Rhino AP50-95 | mean species AP50 |", "|---|---|---|---|---|---|"]
        for c, r1 in A1["configs"].items():
            r0 = A0["configs"].get(c) if A0["frames"] == A1["frames"] else None
            g = lambda r, *k: _f(r[k[0]][k[1]] if len(k) == 2 else r[k[0]], 4) if r else "-"
            L.append(f"| {c} | {g(r0, 'class_agnostic', 'mAP50')} / {g(r1, 'class_agnostic', 'mAP50')} | {g(r0, 'class_agnostic', 'mAP50_95')} / {g(r1, 'class_agnostic', 'mAP50_95')} | "
                     f"{_f(r0['species_aware_AP']['Rhinoceros']['mAP50'], 4) if r0 else '-'} / {_f(r1['species_aware_AP']['Rhinoceros']['mAP50'], 4)} | "
                     f"{_f(r0['species_aware_AP']['Rhinoceros']['mAP50_95'], 4) if r0 else '-'} / {_f(r1['species_aware_AP']['Rhinoceros']['mAP50_95'], 4)} | "
                     f"{g(r0, 'mean_species_AP50')} / {g(r1, 'mean_species_AP50')} |")
        if s.get("detection_agreement"):
            L += ["", f"OWLv2 detections (score >= 0.2) this GPU vs reference: `{json.dumps(s['detection_agreement'])}`"]
    elif s.get("pipeline_accuracy_error"):
        L += ["", f"## 5. End-to-end pipeline accuracy: not run - {s['pipeline_accuracy_error']}"]
    dv = s.get("demo_video", {})
    L += ["", "## 6. Deployment demo video (profile `deploy`)", "",
          f"{dv.get('frames')} frames of `{BENCH_SEG}`, {dv.get('detections')} detections, {_f(dv.get('fps_median'), 2)} FPS (median, rendering excluded), "
          f"peak {_f(dv.get('gpu_peak_alloc_MB'), 0)} MB allocated / {_f(dv.get('gpu_peak_reserved_MB'), 0)} MB reserved. Outputs: `{json.dumps(dv.get('outputs'))}`.", "",
          "## 7. Reading the comparison", "",
          "- Latencies are medians of interleaved rounds; laptop GPUs change clocks with temperature and power limits, and Windows + Docker adds tail outliers.",
          "- CPU-side stages (OWLv2 preprocessing, crop preparation, JPEG decode) depend on the laptop CPU, not on the GPU.",
          "- Power is read with nvidia-smi polling (approximate); batch <= 8 energy values are not reliable.",
          "- Different GPU architectures do not give bit-identical floating-point results; the parity gate above was fixed before any result of this GPU existed.", ""]
    dst = OUT / "report.md" if quick else ROOT / "reports" / f"RHINOVIT_HARDWARE_COMPARISON_{tag}.md"
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text("\n".join(L), encoding="utf-8"); log(f"[hw] report -> {rel(dst)}")


# ----------------------------------------------------------------------------------------------- smoke test + orchestration
def smoke(force=False):
    out = RES / "smoke" / "smoke_report.json"
    if out.exists() and not force and jload(out).get("pass"):
        log("[smoke] passed earlier -> skipped"); return jload(out)
    rep = {"started": now(), "train": {}, "inference": {}}
    for M in ("E", "D"):
        for p in TRAIN_PRECISIONS:
            nm = f"smoke_{M}_{p}"
            d = train_run(M, p, 123, max_steps=30, resume=False, ck_root=RES / "smoke/ckpt", run_root=RES / "smoke/runs", name=nm, force=True)
            last = torch.load(RES / "smoke/ckpt" / nm / "last.pth", map_location="cpu", weights_only=False)
            rep["train"][nm] = {"steps": d["steps"], "finite_weights": d["best_weights_finite"], "skipped": d["skipped_steps"], "loss_scale_final": d["loss_scale_final"],
                                "val_fine_macroF1_after_30_steps": d["best_val_fine_macroF1"], "last_has_scaler_state": bool(last["scaler"]) == (p == "amp_fp16"),
                                "last_has_optimizer_state": "state" in last["opt"], "peak_alloc_MB": d["gpu_peak_alloc_MB_max"]}
    for M, ref in FROZEN_REF.items():
        net32, cfg, _ = load_ckpt(ROOT / "checkpoints/crossview" / ref / "best.pth"); nets = inference_nets(net32, PRECISIONS)
        R = predict_multi(nets, cfg, split("close_val"), PRECISIONS)
        orig = np.load(ROOT / "results/crossview" / ref / "pred_val.npz")["probs"]
        r = {"finite": {p: R[p]["finite"] for p in PRECISIONS}, "fp16_deploy_dtype_audit": dtype_audit(nets["fp16_deploy"]),
             "amp_bf16_vs_round2_saved_val_probs_max_abs": float(np.abs(softmax_np(R["amp_bf16"]["logits"]) - orig).max()),
             "vs_fp32": {p: compare(R["fp32"], R[p], ref_tau(ref)) for p in PRECISIONS if p != "fp32"}}
        rep["inference"][ref] = r
        del nets, net32; gc.collect(); torch.cuda.empty_cache()
    ok = all(v["finite_weights"] and v["last_has_scaler_state"] and v["last_has_optimizer_state"] for v in rep["train"].values()) and \
        all(all(v["finite"].values()) for v in rep["inference"].values())
    rep["pass"] = bool(ok); rep["finished"] = now(); jdump(rep, out)
    log(f"[smoke] {'PASS' if ok else 'FAIL'} -> {rel(out)}")
    return rep


def mode_all(a):
    ensure_pycocotools(); jdump(env_info(), RES / "env.json"); dataset_manifest()
    s = smoke()
    if not s["pass"]:
        raise SystemExit("smoke test failed - see results/mixed_precision/smoke/smoke_report.json")
    for M, ref in FROZEN_REF.items():                                   # inference precision on the same frozen checkpoint
        evaluate_run(ref, ROOT / "checkpoints/crossview" / ref / "best.pth", ref_tau(ref))
    for P, (M, p) in EXPERIMENTS.items():                               # seed 123 first
        train_run(M, p, 123, resume=True)
    st = stability_check(123)
    for seed in SEEDS[1:]:
        for P, (M, p) in EXPERIMENTS.items():
            if st["runs"][P]["pass"]:
                train_run(M, p, seed, resume=True)
            else:
                log(f"[all] {P} failed the stability gate -> seed {seed} not run")
    for d in sorted(CK.glob("P*_s*/DONE.json")):
        x = jload(d); evaluate_run(x["run_id"], d.parent / "best.pth", x["unknown_threshold"])
    benchmark_models(); benchmark_train_step()
    pipeline_accuracy(every=a.every); pipeline_speed()
    export(); freeze(); confusion_figures(); report(); package()
    log("[all] finished")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="all", choices=["smoke", "train", "validate", "test", "benchmark", "pipeline", "export", "freeze", "confusion", "report", "package", "hw", "infer", "all"])
    ap.add_argument("--model", choices=["D", "E"], default=None); ap.add_argument("--precision", choices=PRECISIONS, default=None)
    ap.add_argument("--seed", type=int, default=123); ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--batch-size", type=int, default=None, help="training: protocol value 64 (other values are recorded as non-protocol)")
    ap.add_argument("--epochs", type=int, default=None, help="training: unfrozen-stage epochs (protocol 10)")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--force", action="store_true", help="recompute even if results exist")
    ap.add_argument("--every", type=int, default=20, help="pipeline accuracy pass: every n-th annotated WildBox frame (Round-2 value 20)")
    ap.add_argument("--quick", action="store_true", help="hw: reduced protocol (package self-test only)")
    ap.add_argument("--input", default=None, help="infer: drone video file or folder of frames"); ap.add_argument("--out", default=None, help="infer: output folder")
    ap.add_argument("--profile", choices=list(PROFILES), default="deploy", help="infer: precision profile")
    ap.add_argument("--stride", type=int, default=1, help="infer: use every n-th frame"); ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-render", action="store_true", help="infer: skip the annotated video"); ap.add_argument("--weights", default=None, help="infer: RhinoViT weights")
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(_LOG, sys.stdout)
    log(f"=== run_mixed_precision.py {' '.join(sys.argv[1:]) or '(no arguments -> --mode all)'} | cwd {os.getcwd()} | {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    setup_backend()
    if a.mode == "all":
        ref = reference_gpu()
        if ref and ref != torch.cuda.get_device_name(0):                 # e.g. the RTX 4060 laptop running the package
            return mode_hw(a)
        return mode_all(a)
    if a.mode == "hw":
        return mode_hw(a)
    if a.mode == "package":
        return package(force=True)
    if a.mode == "infer":
        if not a.input:
            raise SystemExit("--mode infer needs --input <video file or frame folder>")
        return infer(a.input, a.out or (ROOT / "outputs" / "infer" / (Path(a.input).stem + "_" + time.strftime("%Y%m%d_%H%M%S"))), a.profile,
                     a.stride, a.max_frames, not a.no_render, a.weights)
    if a.mode == "smoke":
        jdump(env_info(), RES / "env.json"); return smoke(force=True)
    if a.mode == "train":
        if not (a.model and a.precision):
            raise SystemExit("--mode train needs --model and --precision")
        dataset_manifest(); return train_run(a.model, a.precision, a.seed, bs=a.batch_size, epochs=a.epochs, resume=a.resume, force=a.force)
    if a.mode in ("validate", "test"):
        M = a.model or "E"
        if a.checkpoint:
            ck = Path(a.checkpoint); run = ck.parent.name
            tau = jload(ck.parent / "DONE.json")["unknown_threshold"] if (ck.parent / "DONE.json").exists() else ref_tau(run)
        elif a.precision in TRAIN_PRECISIONS and (CK / run_name(M, a.precision, a.seed) / "DONE.json").exists():
            run = run_name(M, a.precision, a.seed); ck = CK / run / "best.pth"; tau = jload(CK / run / "DONE.json")["unknown_threshold"]
        else:
            run = FROZEN_REF[M]; ck = ROOT / "checkpoints/crossview" / run / "best.pth"; tau = ref_tau(run)
        precs = [a.precision] if a.precision else PRECISIONS
        if a.precision and a.precision != "fp32":
            precs = ["fp32", a.precision]                                    # FP32 always computed as the comparison reference
        sp = ["close_val"] if a.mode == "validate" else ["close_test", "drone_test"]
        return evaluate_run(f"{run}__{a.mode}_{'-'.join(precs)}", ck, tau, precs, sp, force=True)
    if a.mode == "benchmark":
        models = [a.model] if a.model else ["E", "D"]; precs = [a.precision] if a.precision else PRECISIONS
        ck = {M: Path(a.checkpoint) for M in models} if a.checkpoint else None
        r = benchmark_models(models, precs, force=True, ckpts=ck or {M: ROOT / "checkpoints/crossview" / FROZEN_REF[M] / "best.pth" for M in models})
        jdump(r, RES / "benchmark" / f"inference_{'-'.join(models)}_{'-'.join(precs)}.json")
        if not a.precision or a.precision in TRAIN_PRECISIONS:
            tp = [a.precision] if a.precision else TRAIN_PRECISIONS; out = RES / "benchmark" / f"train_step_{'-'.join(models)}_{'-'.join(tp)}.json"
            benchmark_train_step(models, tp, force=True, out=out)
        return r
    if a.mode == "pipeline":
        ensure_pycocotools(); pipeline_accuracy(every=a.every, force=a.force); return pipeline_speed(force=a.force)
    if a.mode == "export":
        return export(force=True)
    if a.mode == "freeze":
        return freeze()
    if a.mode == "confusion":
        return confusion_figures(force=True)
    if a.mode == "report":
        return report()


if __name__ == "__main__":
    main()
