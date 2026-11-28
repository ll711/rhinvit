#!/usr/bin/env python
"""RhinoViT V3-CvT-D test package for the RTX 4060 Laptop: parity self-test, hardware benchmark, drone video inference.

Run in this folder (Docker Compose service `vit`, image rhino-vit:cu128 - the same image as on the RTX 5080):
    docker compose run --rm vit python rhinovit_v3_cvt_4060.py
        -> self-test (same 16 frames as the RTX 5080, compared with the RTX 5080 outputs) + benchmark + demo inference + report
    docker compose run --rm vit python rhinovit_v3_cvt_4060.py --mode infer --input inputs/<video, image or folder> [--fps 1]
        -> per-frame detections of all four models (CSV + JSONL) and annotated frames; no ground truth is read or evaluated
Models (frozen; trained on the RTX 5080 Laptop in the V3-CvT-D study; thresholds and the Unknown threshold were chosen on the
validation sets and must not be tuned on blind test data):
    Baseline (original V3), A_CvT (recommended), B_CvT_DepthInput, C_CvT_DepthAttn (B and C also run Depth Anything V2 Small, offline copy)
"""
from __future__ import annotations

import argparse, csv, importlib.util, json, os, platform, shutil, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parent
if (PKG / "hf_cache" / "hub").is_dir():                       # offline Depth Anything V2 snapshot shipped with the package
    os.environ["HF_HUB_CACHE"] = str(PKG / "hf_cache" / "hub"); os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
_spec = importlib.util.spec_from_file_location("v3cvtd", PKG / "RhinoViT V3-CvT-D.py")
cvtd = importlib.util.module_from_spec(_spec); sys.modules["v3cvtd"] = cvtd; _spec.loader.exec_module(cvtd)
v3 = cvtd.v3                                                  # original RhinoViT V3 code (rhinovit_v3/rhinovit_v3.py, unchanged)

import cv2
import numpy as np
import torch

GROUPS = ["Baseline", "A_CvT", "B_CvT_DepthInput", "C_CvT_DepthAttn"]
RECOMMENDED = "A_CvT"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".ts"}
SCORE_FLOOR = 0.05                                            # detections below this score are not written
v3.DATA = Path("/")                                           # frames are addressed by absolute path


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def gpu_tag():
    n = gpu_name().lower().replace("nvidia geforce ", "")
    return "".join(c if c.isalnum() else "_" for c in n).strip("_")


def jdump(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def nvidia_smi():
    try:
        q = "name,driver_version,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pstate,memory.used,memory.total"
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return dict(zip(q.split(","), [x.strip() for x in r.stdout.strip().split(",")])) if r.returncode == 0 else None
    except Exception:
        return None


def load_group(name):
    """Frozen model of one group: architecture from the study code, weights from models/<group>/best.pth (no download)."""
    d = json.load(open(PKG / "models" / name / "DONE.json")); cfg = v3.exp_cfg(name); torch.manual_seed(cfg["seed"])
    m = cvtd.CvTDetector(cfg) if cfg.get("backbone") == "cvt" else v3.V3Detector(cfg)
    ck = torch.load(PKG / "models" / name / "best.pth", map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"], strict=True); m.ablate = None
    return m.cuda().eval(), cfg, d


def as_item(path):
    return {"file": str(Path(path).resolve()).lstrip("/"), "boxes": []}


# ------------------------------------------------------------------------------------------------------------- inputs
def collect_inputs(inp, work, fps=1.0, stride=None, max_frames=None):
    p = Path(inp)
    if not p.is_absolute():
        p = Path.cwd() / p
    if p.is_dir():
        imgs = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT); vids = sorted(f for f in p.rglob("*") if f.suffix.lower() in VID_EXT)
    elif p.suffix.lower() in VID_EXT:
        imgs, vids = [], [p]
    elif p.suffix.lower() in IMG_EXT:
        imgs, vids = [p], []
    else:
        raise SystemExit(f"input not found or not an image / video / folder: {p}")
    name = lambda f: str(f.relative_to(p)) if p.is_dir() else f.name
    frames = [{"source": name(f), "frame_index": 0, "time_s": None, "path": f} for f in imgs][: max_frames or None]
    for v in vids:
        cap = cv2.VideoCapture(str(v)); vf = cap.get(cv2.CAP_PROP_FPS) or 25.0
        st = stride or max(1, int(round(vf / fps))); d = work / "frames" / Path(name(v)).with_suffix(""); d.mkdir(parents=True, exist_ok=True); i = k = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % st == 0:
                fp = d / f"{i:07d}.png"                       # lossless, so the model sees the decoded frame exactly
                if not fp.exists():
                    cv2.imwrite(str(fp), fr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                frames.append({"source": name(v), "frame_index": i, "time_s": round(i / vf, 3), "path": fp}); k += 1
                if max_frames and k >= max_frames:
                    break
            i += 1
        cap.release(); log(f"[input] {name(v)}: {vf:.2f} fps, every {st}th frame -> {k} frames")
    if not frames:
        raise SystemExit(f"no images or videos found in {p}")
    return frames


# ------------------------------------------------------------------------------------------------------------- inference
def detections(name, d, frames, preds, domain):
    thr = d["thresholds"]["wb" if domain == "drone" else "ap"]; tau = d["unknown_threshold"]; rows = []
    for f, p in zip(frames, preds):
        for b, s, pr in zip(p["boxes"], p["scores"], p["probs"]):
            if s < SCORE_FLOOR:
                continue
            c = int(pr.argmax()); unk = c == v3.BG or float(pr.max()) < tau; above = bool(s >= thr)
            rows.append({"model": name, "source": f["source"], "frame_index": f["frame_index"], "time_s": f["time_s"], "image": str(f["path"]),
                         "x": round(float(b[0]), 1), "y": round(float(b[1]), 1), "w": round(float(b[2] - b[0]), 1), "h": round(float(b[3] - b[1]), 1),
                         "score": round(float(s), 4), "above_threshold": above, "label": "Unknown" if unk else v3.FINE[c], "top_species": v3.FINE[c],
                         "top_species_prob": round(float(pr.max()), 4), "rhino_prob": round(float(pr[0]), 4), "is_rhino": bool(above and not unk and c == 0)})
    return rows, thr, tau


def render(rows, frames, outdir, model):
    by = defaultdict(list)
    for r in rows:
        if r["above_threshold"]:
            by[r["image"]].append(r)
    outdir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        img = cv2.imread(str(f["path"]))
        for r in by.get(str(f["path"]), []):
            x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]); col = (60, 200, 60) if r["is_rhino"] else (40, 150, 240)
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 3 if r["is_rhino"] else 2)
            cv2.putText(img, f"{r['label']} {r['score']:.2f}", (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        cv2.putText(img, f"{model} | {f['source']} #{f['frame_index']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        stem = Path(f["source"]).with_suffix("").as_posix().replace("/", "__")
        cv2.imwrite(str(outdir / f"{stem}_{f['frame_index']:07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def infer(inp, out, models, fps=1.0, stride=None, max_frames=None, domain="drone", render_mode="recommended", batch=8, workers=4):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); work = out / "_work"
    frames = collect_inputs(inp, work, fps, stride, max_frames); items = [as_item(f["path"]) for f in frames]
    log(f"[infer] {len(frames)} frames from {inp} -> {out}")
    summary = {"input": str(inp), "frames": len(frames), "domain": domain, "gpu": gpu_name(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": {},
               "note": "detections only; thresholds fixed from the validation sets of the V3-CvT-D study"}
    if any(v3.exp_cfg(g)["depth"] for g in models):
        v3.DEPTH_CACHE = work / "depth_cache"; t0 = time.time(); v3.depth_cache(items=items)
        summary["depth_anything_v2_s"] = time.time() - t0
    allrows = []
    for g in models:
        m, cfg, d = load_group(g); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        preds = v3.predict(m, cfg, items, bs=batch, workers=workers); torch.cuda.synchronize(); dt = time.time() - t0
        rows, thr, tau = detections(g, d, frames, preds, domain); allrows += rows
        with open(out / f"detections_{g}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["model"]); w.writeheader(); w.writerows(rows)
        per = defaultdict(lambda: {"frames": 0, "animals_above_threshold": 0, "rhinos": 0})
        for f in frames:
            per[f["source"]]["frames"] += 1
        for r in rows:
            per[r["source"]]["animals_above_threshold"] += int(r["above_threshold"]); per[r["source"]]["rhinos"] += int(r["is_rhino"])
        summary["models"][g] = {"threshold": thr, "unknown_threshold": tau, "seconds": dt, "frames_per_s_incl_loading": len(frames) / dt,
                                "gpu_peak_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20, "detections_written": len(rows),
                                "above_threshold": sum(r["above_threshold"] for r in rows), "rhinos": sum(r["is_rhino"] for r in rows), "per_source": dict(per)}
        log(f"[infer] {g}: {summary['models'][g]['rhinos']} rhino detections, {summary['models'][g]['above_threshold']} animals above threshold {thr:.3f}, "
            f"{len(frames) / dt:.2f} frames/s incl. loading")
        if render_mode == "all" or (render_mode == "recommended" and g == RECOMMENDED):
            render(rows, frames, out / "annotated" / g, g)
        del m; torch.cuda.empty_cache()
    with open(out / "detections_all_models.jsonl", "w") as fh:
        for r in allrows:
            fh.write(json.dumps(r) + "\n")
    jdump(summary, out / "summary.json"); log(f"[infer] done -> {out}"); return summary


# ------------------------------------------------------------------------------------------------------------- self-test
def _unpack(z, g):
    n = z[f"{g}__n"]; b, s, p = z[f"{g}__boxes"], z[f"{g}__scores"], z[f"{g}__probs"]; out, o = [], 0
    for k in n:
        out.append({"boxes": b[o:o + k], "scores": s[o:o + k], "probs": p[o:o + k]}); o += k
    return out


def compare(new, ref, thr):
    """Every RTX 5080 detection above the operating threshold must be reproduced (IoU >= 0.9) with the same species."""
    n_ref = matched = same = n_new = 0; ds, ious = [], []
    for a, b in zip(new, ref):
        n_new += int((a["scores"] >= thr).sum()); k = b["scores"] >= thr; rb, rs, rp = b["boxes"][k], b["scores"][k], b["probs"][k]
        if not len(rb):
            continue
        I = v3.iou_np(rb, a["boxes"]); used = set()
        for i in np.argsort(-rs):
            n_ref += 1; cand = [(I[i, j], j) for j in range(I.shape[1]) if j not in used]
            if cand:
                iou, j = max(cand)
                if iou >= 0.9:
                    used.add(j); matched += 1; ious.append(float(iou)); ds.append(abs(float(a["scores"][j]) - float(rs[i]))); same += int(int(a["probs"][j].argmax()) == int(rp[i].argmax()))
    r = {"reference_detections": n_ref, "new_detections_above_threshold": n_new, "matched_fraction": matched / max(1, n_ref), "species_agreement": same / max(1, matched),
         "mean_abs_score_diff": float(np.mean(ds)) if ds else None, "max_abs_score_diff": float(np.max(ds)) if ds else None, "mean_iou": float(np.mean(ious)) if ious else None}
    r["pass"] = bool(r["matched_fraction"] >= 0.95 and r["species_agreement"] >= 0.98 and (r["mean_abs_score_diff"] or 0) <= 0.02)
    return r


def selftest(out):
    meta = json.load(open(PKG / "selftest" / "frames.json")); z = dict(np.load(PKG / "selftest" / "reference_5080.npz"))
    items = [as_item(PKG / "selftest" / m["file"]) for m in meta]; dmap = {it["file"]: PKG / "selftest" / m["depth"] for it, m in zip(items, meta)}
    R = {"gpu": gpu_name(), "frames": len(items), "models": {}}; orig = v3.depth_path
    v3.depth_path = lambda file: dmap[file]                    # model parity on the RTX 5080 depth maps
    try:
        for g in GROUPS:
            m, cfg, d = load_group(g); pr = v3.predict(m, cfg, items, bs=8, workers=2)
            R["models"][g] = compare(pr, _unpack(z, g), d["thresholds"]["wb"]); log(f"[selftest] {g}: {json.dumps(R['models'][g])}"); del m; torch.cuda.empty_cache()
    finally:
        v3.depth_path = orig
    v3.DEPTH_CACHE = out / "_selftest_depth"; v3.depth_cache(items=items); diffs = []   # Depth Anything V2 parity on this GPU
    for it, mt in zip(items, meta):
        a = cv2.imread(str(v3.depth_path(it["file"])), cv2.IMREAD_GRAYSCALE).astype(np.int16); b = cv2.imread(str(PKG / "selftest" / mt["depth"]), cv2.IMREAD_GRAYSCALE).astype(np.int16)
        diffs.append((np.abs(a - b).mean(), np.abs(a - b).max(), float((np.abs(a - b) > 2).mean())))
    R["depth_anything_v2"] = {"mean_abs_diff_levels": float(np.mean([x[0] for x in diffs])), "max_abs_diff_levels": int(max(x[1] for x in diffs)),
                              "fraction_pixels_diff_gt2": float(np.mean([x[2] for x in diffs]))}
    R["depth_anything_v2"]["pass"] = R["depth_anything_v2"]["mean_abs_diff_levels"] < 2.0
    R["pass"] = all(v["pass"] for v in R["models"].values()) and R["depth_anything_v2"]["pass"]
    jdump(R, out / "selftest.json"); log(f"[selftest] {'PASS' if R['pass'] else 'CHECK'} depth {json.dumps(R['depth_anything_v2'])}"); return R


# ------------------------------------------------------------------------------------------------------------- benchmark
def prep(rgb, cfg, dfull=None):
    """In-memory copy of the evaluation preprocessing (V3 DetDataset, eval branch) incl. the 8-bit depth cache step."""
    H, W = cfg["canvas"]; h0, w0 = rgb.shape[:2]; s = min(W / w0, H / h0); nw, nh = max(1, int(round(w0 * s))), max(1, int(round(h0 * s)))
    img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR); x1, y1 = min(nw, W), min(nh, H)
    can = np.empty((H, W, 3), np.uint8); can[:] = v3.PAD_RGB; can[:y1, :x1] = img[:y1, :x1]; valid = np.zeros((H, W), bool); valid[:y1, :x1] = True
    x = (can.astype(np.float32) - v3.MEAN) / v3.STD; x[~valid] = 0.0; t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].cuda()
    if dfull is None:
        return t, (None, None)
    hd, wd = dfull.shape; sc = min(1.0, 480 / max(hd, wd)); small = cv2.resize(dfull, (max(1, int(wd * sc)), max(1, int(hd * sc))), interpolation=cv2.INTER_AREA)
    q = (small * 255).round().astype(np.uint8); dd = cv2.resize(q, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    dc = np.zeros((H, W), np.float32); dc[:y1, :x1] = dd[:y1, :x1]
    return t, (torch.from_numpy(v3.normalize_depth(dc, valid))[None, None].cuda(), torch.from_numpy(valid)[None, None].cuda())


def bench(out, iters=200, passes=3):
    from torch.utils.flop_counter import FlopCounterMode
    meta = json.load(open(PKG / "selftest" / "frames.json")); files = [PKG / "selftest" / m["file"] for m in meta]
    B = {"gpu": gpu_name(), "nvidia_smi_before": nvidia_smi(), "torch": torch.__version__, "cuda": torch.version.cuda, "cpu": platform.processor() or platform.machine(),
         "protocol": f"batch 1, FP16 AMP. model-only: one 1080p DA-test frame resident on the GPU, 30 warm-up + {iters} timed calls (forward + post-processing). "
                     f"end-to-end: {len(files)} DA-test 1080p frames x {passes} passes (first 4 excluded): decode -> [Depth Anything V2] -> letterbox -> model -> boxes", "models": {}}
    dm = v3.DepthModel()
    for g in GROUPS:
        m, cfg, d = load_group(g); rgb0 = cv2.cvtColor(cv2.imread(str(files[0])), cv2.COLOR_BGR2RGB)
        img, dep = prep(rgb0, cfg, dm(rgb0) if cfg["depth"] else None)
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            m(img, *dep)

        def call():
            with v3.autocast("amp_fp16"):
                o = m(img, *dep)
            return v3.postprocess(m, o, cfg)
        with torch.inference_mode():
            for _ in range(30):
                call()
            torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
            for a, b in ev:
                a.record(); call(); b.record(); b.synchronize()
        ms = np.array([a.elapsed_time(b) for a, b in ev]); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); T = defaultdict(list); k = 0
        with torch.inference_mode():
            for _ in range(passes):
                for f in files:
                    t0 = time.perf_counter(); bgr = cv2.imread(str(f)); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); t1 = time.perf_counter()
                    dfull = dm(rgb) if cfg["depth"] else None; torch.cuda.synchronize(); t2 = time.perf_counter()
                    im, dp = prep(rgb, cfg, dfull); torch.cuda.synchronize(); t3 = time.perf_counter()
                    with v3.autocast("amp_fp16"):
                        o = m(im, *dp)
                    v3.postprocess(m, o, cfg); torch.cuda.synchronize(); t4 = time.perf_counter(); k += 1
                    if k > 4:
                        for n_, v in (("decode", t1 - t0), ("depth", t2 - t1), ("preprocess", t3 - t2), ("model_and_postprocess", t4 - t3), ("total", t4 - t0)):
                            T[n_].append(v * 1000)
        tot = np.array(T["total"])
        B["models"][g] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, "gflops_per_frame": fc.get_total_flops() / 1e9,
                          "model_ms": {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "p99": float(np.percentile(ms, 99))},
                          "end_to_end_ms": {"median": float(np.median(tot)), "p95": float(np.percentile(tot, 95)), "p99": float(np.percentile(tot, 99))},
                          "end_to_end_fps_median": 1000 / float(np.median(tot)), "stage_median_ms": {k_: float(np.median(v)) for k_, v in T.items()},
                          "gpu_peak_alloc_MB": torch.cuda.max_memory_allocated() / 2 ** 20, "gpu_peak_reserved_MB": torch.cuda.max_memory_reserved() / 2 ** 20,
                          "weights_MB": (PKG / "models" / g / "best.pth").stat().st_size / 2 ** 20}
        log(f"[bench] {g}: model {np.median(ms):.1f} ms (p99 {np.percentile(ms, 99):.1f}), end-to-end {np.median(tot):.1f} ms = {1000 / np.median(tot):.2f} FPS, "
            f"peak {B['models'][g]['gpu_peak_alloc_MB']:.0f} MB")
        del m; torch.cuda.empty_cache()
    B["nvidia_smi_after"] = nvidia_smi(); jdump(B, out / "bench.json"); return B


# ------------------------------------------------------------------------------------------------------------- report
def report(out):
    S = json.load(open(out / "selftest.json")) if (out / "selftest.json").exists() else None
    B = json.load(open(out / "bench.json")) if (out / "bench.json").exists() else None
    RS = json.load(open(PKG / "reference_5080" / "selftest.json")) if (PKG / "reference_5080" / "selftest.json").exists() else None
    RB = json.load(open(PKG / "reference_5080" / "bench.json")) if (PKG / "reference_5080" / "bench.json").exists() else None
    L = [f"# RhinoViT V3-CvT-D on {gpu_name()}", "", f"Generated {time.strftime('%Y-%m-%dT%H:%M:%S')} by `rhinovit_v3_cvt_4060.py`. Reference: RTX 5080 Laptop results shipped in `reference_5080/`.", ""]
    if B:
        L += [f"- GPU before / after: `{json.dumps(B.get('nvidia_smi_before'))}` / `{json.dumps(B.get('nvidia_smi_after'))}`", f"- torch {B['torch']}, CUDA {B['cuda']}", ""]
    if S:
        L += ["## Self-test (same 16 frames and depth maps as the RTX 5080; every RTX 5080 detection above the threshold must be reproduced)", "",
              "| model | matched | species agreement | mean / max abs score diff | mean IoU | pass |", "|---|---|---|---|---|---|"]
        for g, r in S["models"].items():
            L.append(f"| {g} | {r['matched_fraction']:.3f} ({r['reference_detections']}) | {r['species_agreement']:.3f} | {r['mean_abs_score_diff'] or 0:.4f} / {r['max_abs_score_diff'] or 0:.4f} | {r['mean_iou'] or 0:.4f} | {r['pass']} |")
        L += ["", f"Depth Anything V2 on this GPU vs the RTX 5080 depth maps (8-bit levels): `{json.dumps(S['depth_anything_v2'])}`", f"Overall: **{'PASS' if S['pass'] else 'CHECK'}**", ""]
    if B:
        L += ["## Speed and memory (batch 1, FP16 AMP)", "", B["protocol"], "",
              "| model | model ms (median / p99) | end-to-end ms (median / p99) | FPS | stages (median ms) | peak alloc MB | GFLOPs | RTX 5080: model ms / FPS |", "|---|---|---|---|---|---|---|---|"]
        for g, r in B["models"].items():
            ref = (RB or {}).get("models", {}).get(g, {})
            L.append(f"| {g} | {r['model_ms']['median']:.1f} / {r['model_ms']['p99']:.1f} | {r['end_to_end_ms']['median']:.1f} / {r['end_to_end_ms']['p99']:.1f} | {r['end_to_end_fps_median']:.2f} | "
                     f"{json.dumps({k: round(v, 1) for k, v in r['stage_median_ms'].items()})} | {r['gpu_peak_alloc_MB']:.0f} | {r['gflops_per_frame']:.0f} | "
                     f"{ref.get('model_ms', {}).get('median', float('nan')):.1f} / {ref.get('end_to_end_fps_median', float('nan')):.2f} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8"); log(f"[report] {out / 'report.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="all", choices=["all", "selftest", "bench", "infer", "report"])
    ap.add_argument("--input", help="video file, image file or folder (videos and images, searched recursively)")
    ap.add_argument("--out", help="output folder (default results/<gpu>/infer_<input name>)")
    ap.add_argument("--models", default=",".join(GROUPS), help="comma-separated subset of " + ",".join(GROUPS))
    ap.add_argument("--fps", type=float, default=1.0, help="frames per second sampled from videos (default 1)")
    ap.add_argument("--stride", type=int, default=None, help="take every N-th video frame instead of --fps")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--domain", default="drone", choices=["drone", "closeup"], help="threshold set: drone (DA-val) or closeup (AP-10K val)")
    ap.add_argument("--render", default="recommended", choices=["none", "recommended", "all"])
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); out = PKG / "results" / gpu_tag(); out.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    bad = [m for m in models if m not in GROUPS]
    if bad:
        raise SystemExit(f"unknown model(s) {bad}; choose from {GROUPS}")
    log(f"=== RhinoViT V3-CvT-D package | {gpu_name()} | torch {torch.__version__} | mode {a.mode}")
    if a.mode == "infer":
        if not a.input:
            raise SystemExit("--input is required for --mode infer")
        return infer(a.input, a.out or out / f"infer_{Path(a.input).stem}", models, a.fps, a.stride, a.max_frames, a.domain, a.render, a.batch, a.workers)
    if a.mode in ("all", "selftest"):
        selftest(out)
    if a.mode in ("all", "bench"):
        bench(out)
    if a.mode == "all":
        infer(PKG / "selftest" / "frames", out / "demo_infer", [RECOMMENDED], render_mode="recommended", batch=a.batch, workers=2)
        if a.input:
            infer(a.input, a.out or out / f"infer_{Path(a.input).stem}", models, a.fps, a.stride, a.max_frames, a.domain, a.render, a.batch, a.workers)
    report(out); log("[done]")


if __name__ == "__main__":
    main()
