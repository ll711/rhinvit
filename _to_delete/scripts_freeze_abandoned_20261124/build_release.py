"""Freeze RhinoViT (2026-11-24) - end of model training.

1. Project-wide freeze manifests (freeze/2026-11-24/): SHA-256 of EVERY weight file under checkpoints/
   (V1, cross-view round 1, round 2, domain adaptation, K-selection and smoke runs), of all code and of the frozen
   configuration files. Nothing is deleted, moved or rewritten.
2. Standalone deployment release (deploy/rhinovit_frozen_2026-11-24/): byte-identical copies of the selected
   recognizer checkpoints, verbatim copies of the model / preprocessing code, the inference-only package, pinned
   local copies of OWLv2 and Depth Anything V2 Small, frozen configs, golden test data, environment snapshot,
   README, and SHA256SUMS.txt.
No model is trained, fine-tuned, quantised or modified. Refuses to overwrite an existing frozen release.
"""
import glob, hashlib, json, os, pickle, shutil, stat, subprocess, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

from src.crossview.labels import COARSE, FINE, FINE_TO_COARSE
from src.data.ap10k_meta import KEYPOINT_NAMES

DATE = "2026-11-24"
REL = ROOT / "deploy" / f"rhinovit_frozen_{DATE}"
FRZ = ROOT / "freeze" / DATE
PKG = ROOT / "scripts/freeze/deploy_pkg"
RES = ROOT / "results/crossview"
CACHE = ROOT / "cache/crossview"
RNG = np.random.default_rng(2026)
VERBATIM = ["model.py", "src/__init__.py", "src/crossview/__init__.py", "src/crossview/model.py", "src/crossview/data.py", "src/crossview/labels.py",
            "src/data/__init__.py", "src/data/transforms.py", "src/data/ap10k_meta.py", "src/metrics/__init__.py", "src/metrics/decode.py"]


def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_sums(files, base, out):
    rows = [f"{sha(p)}  {p.relative_to(base).as_posix()}" for p in sorted(files)]
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def project_freeze():
    FRZ.mkdir(parents=True, exist_ok=True)
    wfiles = sorted(p for p in (ROOT / "checkpoints").rglob("*") if p.is_file())
    n_w = write_sums(wfiles, ROOT, FRZ / "WEIGHTS_SHA256.txt")
    cat = Counter()
    for p in wfiles:
        parts = p.relative_to(ROOT / "checkpoints").parts
        c = "V1" if parts[0] != "crossview" else ("cross-view round 2" if parts[1].startswith("r2_") else "domain adaptation" if parts[1].startswith("da_")
                                                   else "smoke tests" if parts[1].startswith("smoke") else "K selection (round 1)" if parts[1].startswith("kselect") else "cross-view round 1")
        cat[c] += 1
    code = [ROOT / "model.py", ROOT / "requirements.txt", ROOT / "compose.yaml", ROOT / "Dockerfile"]
    for g in ("src/**/*.py", "scripts/**/*.py", "tests/**/*.py", "configs/**/*", "tools/**/*.py"):
        code += [p for p in ROOT.glob(g) if p.is_file() and "__pycache__" not in p.parts]
    code = sorted({p for p in code if p.exists()})
    n_c = write_sums(code, ROOT, FRZ / "CODE_SHA256.txt")
    cfgs = [ROOT / "outputs/EXPERIMENT_CONFIG_FROZEN.json", ROOT / "outputs/crossview/CONFIG_FROZEN.json", ROOT / "outputs/crossview/CONFIG_FROZEN_r2.json",
            ROOT / "datasets/manifests_crossview/MANIFEST_SHA256.json", ROOT / "datasets/manifests_crossview/da_split.json",
            ROOT / "datasets/wildbox/download_manifest.json", ROOT / "datasets/wildbox/download_manifest_nonrhino_test.json",
            ROOT / "datasets/wildbox/download_manifest_nonrhino_da.json", ROOT / "results/v2/v1_baseline_snapshot.json"]
    n_f = write_sums([p for p in cfgs if p.exists()], ROOT, FRZ / "CONFIG_SHA256.txt")
    rec = {"frozen_at": time.strftime("%FT%T"), "statement": "RhinoViT model training ended; all weights, architectures and inference configurations are frozen. "
           "No retraining, fine-tuning, quantisation or modification is permitted on frozen artefacts.",
           "weights_files": n_w, "weights_bytes": sum(p.stat().st_size for p in wfiles), "weights_by_category": dict(cat),
           "code_files": n_c, "config_files": n_f, "deployment_release": str(REL.relative_to(ROOT).as_posix())}
    json.dump(rec, open(FRZ / "FREEZE_MANIFEST.json", "w"), indent=1)
    print("project freeze:", json.dumps(rec), flush=True)
    return rec


def select_models():
    fr2 = json.load(open(ROOT / "outputs/crossview/CONFIG_FROZEN_r2.json"))
    reps = fr2["representatives"]; main = fr2["main_model_run"]
    da_rep = {}
    for L in ("D", "E"):
        runs = [f"da_r2_{L}_s{s}" for s in (42, 123, 2026)]
        m = {r: json.load(open(RES / r / "metrics_val.json")) for r in runs}
        da_rep[L] = max(runs, key=lambda r: (m[r]["coarse_balanced_acc"], m[r]["fine_macroF1"]))
    ids = [reps["A"], reps["B"], reps["C"]] + [f"r2_{L}_s{s}" for L in ("D", "E") for s in (42, 123, 2026)] + [f"da_r2_{L}_s{s}" for L in ("D", "E") for s in (42, 123, 2026)]
    primary = {main: "round-2 MAIN model (pre-registered rule: best mean close-range validation fine macro-F1); zero-shot",
               reps["E"]: "round-2 model E representative (cross-view augmentation; best zero-shot drone recall); zero-shot",
               da_rep["D"]: "domain-adapted D (optional DA experiment; representative = best DA-val coarse balanced accuracy)",
               da_rep["E"]: "domain-adapted E (optional DA experiment; representative = best DA-val coarse balanced accuracy)"}
    return ids, primary, main, fr2, da_rep


def models_json(ids, primary, main, fr2):
    da = json.load(open(RES / "da/da_metrics.json"))
    ev = {sp: json.load(open(RES / f"r2/eval_{sp}/metrics.json")) for sp in ("close_test", "drone_test")}
    keys = ["coarse_balanced_accuracy", "rhino_recall", "rhino_precision", "other_animal_as_rhino_rate", "unknown_rejection_rate", "fine_macroF1_present_classes"]
    out = {}
    for r in ids:
        src = ROOT / "checkpoints/crossview" / r / "best.pth"
        import torch
        ck = torch.load(src, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]; mv = json.load(open(RES / r / "metrics_val.json"))
        letter = r.split("_")[-2]; is_da = r.startswith("da_")
        e = {"run_id": r, "model_letter": letter, "stage": "domain adaptation (optional experiment)" if is_da else "cross-view round 2 (zero-shot)",
             "description": {"A": "RGB standard ViT", "B": "RGB + relative depth (model.py S1)", "C": "RGB + pose auxiliary",
                             "D": "RGB + relative depth + pose auxiliary", "E": "D + cross-view augmentation"}[letter] + (" + drone domain adaptation" if is_da else ""),
             "role": "primary" if r in primary else "secondary", "role_note": primary.get(r, ""),
             "model_py_experiment": "S1" if cfg["depth"] else "S0", "uses_depth": bool(cfg["depth"]), "pose_head_trained": bool(cfg["pose"]),
             "training_augmentation": cfg["aug"], "seed": ck.get("seed"), "checkpoint_epoch": ck.get("epoch"), "init": ck.get("init"),
             "weights": f"recognizer/{r}/best.pth", "source_checkpoint": f"checkpoints/crossview/{r}/best.pth", "sha256": sha(src), "bytes": src.stat().st_size,
             "unknown_threshold": float(mv["unknown_threshold"]),
             "unknown_threshold_source": "DA-val (5th percentile of max-prob of correct predictions)" if is_da else "close-range validation (5th percentile of max-prob of correct predictions)",
             "validation": {k: mv[k] for k in ("fine_macroF1", "coarse_balanced_acc", "rhino_recall", "rhino_precision") if k in mv}}
        if not is_da:
            e["test_close_range"] = {k: ev["close_test"][r][k] for k in keys}
            e["test_drone_zero_shot"] = {k: ev["drone_test"][r][k] for k in keys}
            if f"ZS+cal|{r}" in da["runs"]:
                e["unknown_threshold_drone_recalibrated_on_DA_val"] = float(da["runs"][f"ZS+cal|{r}"]["unknown_threshold"])
        else:
            e["test_DA_test"] = {k: da["runs"][f"DA|{r}"][k] for k in keys}
            e["test_close_range_after_DA"] = {k: da["runs"][f"DA_close_test|{r}"][k] for k in keys}
        out[r] = e
    return {"frozen_at": time.strftime("%FT%T"), "default_model": main, "selection_rules": {"round2": fr2["rule"], "domain_adaptation": "best DA-val coarse balanced accuracy, tie -> fine macro-F1"},
            "not_in_release_but_frozen": "all other weights (V1, cross-view round 1, other seeds, K selection, smoke runs) remain in checkpoints/ and are listed in freeze/2026-11-24/WEIGHTS_SHA256.txt",
            "models": out}


def third_party():
    from huggingface_hub import scan_cache_dir
    want = {"google/owlv2-base-patch16-ensemble": ("owlv2-base-patch16-ensemble", "Apache-2.0"),
            "depth-anything/Depth-Anything-V2-Small-hf": ("depth-anything-v2-small-hf", "Apache-2.0")}
    info = scan_cache_dir(); out = {}
    for repo in info.repos:
        if repo.repo_id in want and repo.repo_type == "model":
            name, lic = want[repo.repo_id]
            revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
            rv = next((r for r in revs if "main" in r.refs), revs[0])
            dst = REL / "weights/third_party" / name
            shutil.copytree(rv.snapshot_path, dst, symlinks=False)
            files = {p.relative_to(dst).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(dst.rglob("*")) if p.is_file()}
            (dst / "SOURCE.json").write_text(json.dumps({"repo_id": repo.repo_id, "revision": rv.commit_hash, "refs": sorted(rv.refs), "license": lic,
                                                         "copied_from_cache": str(rv.snapshot_path), "files": files}, indent=1))
            out[repo.repo_id] = {"local_path": f"third_party/{name}", "revision": rv.commit_hash, "license": lic, "n_files": len(files)}
    missing = set(want) - set(out)
    if missing:
        raise SystemExit(f"third-party models not in the local Hugging Face cache: {missing}")
    return out


def inference_json(tp, main):
    from src.crossview.data import EVAL_ZOOM, S
    owl, dav2 = tp["google/owlv2-base-patch16-ensemble"], tp["depth-anything/Depth-Anything-V2-Small-hf"]
    return {"release": REL.name, "frozen_at": time.strftime("%FT%T"), "training_ended": True, "default_model": main,
            "torch_inference_mode": ["model.eval()", "model.requires_grad_(False)", "torch.inference_mode() around every forward pass"],
            "input": {"colour": "RGB uint8 (frames read with OpenCV are converted BGR->RGB)", "crop_size_px": S, "base_crop_padding": 1.5, "eval_zoom": EVAL_ZOOM,
                      "effective_padding": 1.5 / EVAL_ZOOM, "crop_window": "square, side = padding x max(box w, box h), centred on the box",
                      "warp": "cv2.warpAffine INTER_LINEAR, constant 0 border (base crop); cv2.warpPerspective INTER_LINEAR (evaluation view)",
                      "crop_roundtrip": {"rgb": "JPEG quality 95", "depth": "PNG uint8: round(d*254+1) for valid pixels, 0 = invalid"},
                      "normalisation": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                      "depth_per_crop": "src.data.transforms.normalize_depth (robust per-crop normalisation, no fitted statistics); depth models only"},
            "depth": {"model": "depth-anything/Depth-Anything-V2-Small-hf", "revision": dav2["revision"], "local_path": dav2["local_path"], "dtype": "float16",
                      "input_height": 518, "input_width": "round(W*518/H/14)*14 (min 14)", "input_resize": "bicubic", "output_resize": "bilinear to frame size",
                      "normalisation": "per-image 2-98 percentile -> [0, 1] (relative inverse depth, 1 = near)", "used_by": "models with uses_depth = true"},
            "detector": {"model": "google/owlv2-base-patch16-ensemble", "revision": owl["revision"], "local_path": owl["local_path"], "text_queries": ["a photo of an animal"],
                         "autocast": "float16", "score_threshold": 0.2, "score_threshold_note": "fixed a priori, never tuned on WildBox", "min_box_side_px": 4,
                         "box_coordinates": "post-processed in the max(H, W) padded square, clipped to the frame"},
            "recognizer": {"precision": "bf16", "precision_note": "bf16 autocast was used for every reported result; fp32 is supported for reference",
                           "batch_size": 128, "fine_classes": FINE, "coarse_classes": COARSE, "fine_to_coarse": FINE_TO_COARSE},
            "decision": {"fine_label": "argmax of the 11-way softmax", "coarse": "sum of fine probabilities per coarse class, argmax",
                         "unknown": "'Unknown' when max fine probability < the model's frozen unknown_threshold (configs/models.json)",
                         "display": "'<Species> | Confidence: xx.x%' or 'Unknown'"},
            "pose": {"keypoints": KEYPOINT_NAMES, "heatmap_size": 56, "decode": "argmax + quarter-pixel shift (src.metrics.decode)", "draw_threshold": 0.3,
                     "available_for": "models with pose_head_trained = true (C, D, E and their DA versions)", "note": "drone-view keypoints have no ground truth (visualisation only)"},
            "behaviour": "not available - no human-reviewed behaviour labels exist; the behaviour head was never trained"}


def golden():
    G = REL / "golden"; (G / "frames").mkdir(parents=True); (G / "bench_frames").mkdir()
    sets = {"drone_zs": ("drone_test.pkl", {"Rhinoceros": 96, "Elephant": 40, "Zebra": 40, "Antelope": 40, "Giraffe": 8, "Background": 32}),
            "close": ("close_test.pkl", {"Rhinoceros": 32, "Elephant": 8, "Hippopotamus": 8, "Buffalo": 8, "Zebra": 8, "Giraffe": 8, "Antelope": 8, "Horse": 8, "Cattle": 8,
                                         "Other Animal": 16, "Background": 16}),
            "da_test": ("da_test.pkl", {"Rhinoceros": 64, "Elephant": 32, "Zebra": 32, "Antelope": 32, "Giraffe": 8, "Background": 24})}
    out, idx = {}, {}
    for name, (fn, quota) in sets.items():
        S = pickle.load(open(CACHE / fn, "rb")); lab = np.array([s["label_name"] for s in S]); sel = []
        for c, n in quota.items():
            cand = np.where(lab == c)[0]; sel += sorted(RNG.choice(cand, min(n, len(cand)), replace=False).tolist())
        idx[name] = sel
        out[name] = [{k: v for k, v in S[i].items() if k != "kpts"} for i in sel]
    pickle.dump({"sets": out, "source_indices": idx, "sources": {k: v[0] for k, v in sets.items()},
                 "licence": "crops derived from WildBox (CC-BY-4.0, Shukla et al.) and AP-10K / NESTLER (CC-BY-4.0)"}, open(G / "golden_crops.pkl", "wb"))
    exp = {}
    for r in json.load(open(REL / "configs/models.json"))["models"]:
        if r.startswith("r2_"):
            exp[f"drone_zs|{r}"] = np.load(RES / f"r2/eval_drone_test/pred_{r}.npz")["probs"][idx["drone_zs"]]
            exp[f"close|{r}"] = np.load(RES / f"r2/eval_close_test/pred_{r}.npz")["probs"][idx["close"]]
            p = RES / f"da/pred_ZS_{r}.npz"
            if p.exists():
                exp[f"da_test|{r}"] = np.load(p)["probs"][idx["da_test"]]
        else:
            exp[f"da_test|{r}"] = np.load(RES / f"da/pred_DA_{r}.npz")["probs"][idx["da_test"]]
    np.savez_compressed(G / "experiment_reference.npz", **exp)
    # golden frames with ground-truth boxes
    wb = ROOT / "datasets/wildbox"; ann = {}
    for sp in ("train", "val"):
        d = json.load(open(wb / f"WildBox_{sp}.json")); ims = {im["id"]: im["file_path"] for im in d["images"]}; cats = {c["id"]: c["name"] for c in d["categories"]}
        for a in d["annotations"]:
            ann.setdefault(ims[a["image_id"]], []).append({"bbox": [float(v) for v in a["bbox"]], "species": cats[a["category_id"]]})
    def pick(prefix, min_n=1):
        cands = sorted(f for f in ann if f.startswith(prefix) and len(ann[f]) >= min_n)
        return cands[len(cands) // 2]
    chosen = [pick("rhin2/DJI_20250218175311_0031_D/seg1/", 3), pick("rhin1/DJI_20250304161940_0002_D/", 2),
              pick("elep3/DJI_20260227083814_0001_V/seg1/", 3), pick("zebr1/DJI_20230607092100_0001_V/seg1/", 1)]
    frames = []
    for i, fp in enumerate(chosen):
        name = f"golden_{i}_{fp.split('/')[0]}.jpg"; shutil.copy2(wb / fp, G / "frames" / name)
        frames.append({"file": name, "source": f"WildBox {fp}", "gt": ann[fp]})
    json.dump({"licence": "WildBox frames, CC-BY-4.0 (Shukla et al., NeurIPS 2026 D&B)", "frames": frames}, open(G / "golden_frames.json", "w"), indent=1)
    seg = sorted((wb / "rhin2/DJI_20250218175311_0031_D/seg1").glob("frame_*.jpg"))[:60]
    for f in seg:
        shutil.copy2(f, G / "bench_frames" / f.name)
    (G / "bench_frames/SOURCE.txt").write_text("60 consecutive frames of WildBox rhin2/DJI_20250218175311_0031_D/seg1 (CC-BY-4.0), used only for hardware benchmarking\n")
    return {k: len(v) for k, v in out.items()}, chosen


def environment():
    E = REL / "env"; E.mkdir()
    fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (E / "pip_freeze_rtx5080_container.txt").write_text(fr)
    pins = []
    for line in fr.splitlines():
        n = line.split("==")[0].lower().replace("_", "-")
        if n in ("torch", "torchvision", "transformers", "huggingface-hub", "safetensors", "tokenizers", "numpy", "opencv-python", "opencv-python-headless",
                 "opencv-contrib-python", "pillow", "scipy", "packaging", "pyyaml", "regex", "requests", "tqdm", "filelock", "fsspec", "typing-extensions", "sympy", "networkx", "jinja2"):
            pins.append(line)
    (E / "requirements_deploy.txt").write_text("# exact versions of the reference environment (RTX 5080 container); install the matching CUDA build of torch\n" + "\n".join(sorted(pins)) + "\n")
    for f in ("requirements.txt", "compose.yaml", "Dockerfile"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, E / f"project_{f}")
    import torch, transformers, cv2
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:                                      # noqa: BLE001 - informational only
        smi = f"nvidia-smi unavailable: {e}"
    (E / "nvidia_smi_rtx5080.txt").write_text(smi)
    json.dump({"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
               "transformers": transformers.__version__, "opencv": cv2.__version__, "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0),
               "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32},
              open(E / "environment_rtx5080.json", "w"), indent=1)
    return len(pins)


def make_read_only(base):
    n = 0
    for p in base.rglob("*"):
        if p.is_file() and "results" not in p.relative_to(base).parts:
            try:
                p.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH); n += 1
            except OSError:
                pass
    return n


def lock():
    """After verification: mark every release file (except results/) and every checkpoint file read-only."""
    n = make_read_only(REL) + make_read_only(ROOT / "checkpoints")
    rec = json.load(open(FRZ / "FREEZE_MANIFEST.json")); rec["read_only_files"] = n; rec["locked_at"] = time.strftime("%FT%T")
    json.dump(rec, open(FRZ / "FREEZE_MANIFEST.json", "w"), indent=1); print("read-only files:", n)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--lock":
        return lock()
    if (REL / "SHA256SUMS.txt").exists():
        raise SystemExit(f"{REL} is already frozen - refusing to overwrite")
    if REL.exists():
        raise SystemExit(f"{REL} exists (incomplete build?) - inspect it manually; nothing was changed")
    t0 = time.time()
    pf = project_freeze()
    ids, primary, main, fr2, da_rep = select_models()
    (REL / "configs").mkdir(parents=True)
    # code: verbatim copies + inference-only package
    for rel in VERBATIM:
        dst = REL / "code" / rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / rel, dst)
        assert sha(dst) == sha(ROOT / rel)
    shutil.copytree(PKG / "rhinovit_deploy", REL / "code/rhinovit_deploy"); shutil.copytree(PKG / "tools", REL / "code/tools")
    shutil.copy2(PKG / "README_DEPLOY.md", REL / "README_DEPLOY.md")
    # weights
    for r in ids:
        src = ROOT / "checkpoints/crossview" / r / "best.pth"; dst = REL / "weights/recognizer" / r / "best.pth"
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
        assert sha(dst) == sha(src), r
    tp = third_party()
    mj = models_json(ids, primary, main, fr2)
    json.dump(mj, open(REL / "configs/models.json", "w"), indent=1)
    json.dump(inference_json(tp, main), open(REL / "configs/inference_config.json", "w"), indent=1)
    json.dump({"fine_classes": FINE, "coarse_classes": COARSE, "fine_to_coarse": {f: COARSE[c] for f, c in zip(FINE, FINE_TO_COARSE)},
               "source_label_mappings": "see code/src/crossview/labels.py (AP10K_MAP, NESTLER_MAP, WILDBOX_MAP)"}, open(REL / "configs/class_mapping.json", "w"), indent=1)
    gs, chosen = golden()
    n_pins = environment()
    print("release assembled; computing reference outputs on this GPU ...", flush=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, str(REL / "code/tools/make_reference.py")], cwd=str(REL), env=env)
    if r.returncode != 0:
        raise SystemExit("make_reference failed")
    files = [p for p in REL.rglob("*") if p.is_file() and "results" not in p.relative_to(REL).parts and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt"]
    n = write_sums(files, REL, REL / "SHA256SUMS.txt")
    total = sum(p.stat().st_size for p in files)
    man = {"release": REL.name, "frozen_at": time.strftime("%FT%T"), "files": n, "bytes": total, "sha256sums_sha256": sha(REL / "SHA256SUMS.txt"),
           "models": {k: {"role": v["role"], "sha256": v["sha256"], "unknown_threshold": v["unknown_threshold"]} for k, v in mj["models"].items()},
           "primary_models": list(primary), "default_model": main, "third_party": tp, "golden_sets": gs, "golden_frames": chosen,
           "requirements_pins": n_pins, "project_freeze": pf}
    json.dump(man, open(REL / "RELEASE_MANIFEST.json", "w"), indent=1)
    (FRZ / "RELEASE_SHA256SUMS_COPY.txt").write_text((REL / "SHA256SUMS.txt").read_text())
    print(json.dumps({k: v for k, v in man.items() if k not in ("models", "project_freeze")}, indent=1))
    print(f"done in {time.time() - t0:.0f}s (files are made read-only by --lock after verification on this GPU)")


if __name__ == "__main__":
    main()
