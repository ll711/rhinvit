"""Read measured artifacts and generate CVT research reports and plots."""
import csv
import math
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from core import BENCH, CONFIG, MODEL_IDS, RESULTS, ROOT, checkpoint_path, csv_write, digest, experiment, read, write
from confusion import export as export_confusion, plot as plot_confusion


FIG = ROOT / "figures"
REPORT = ROOT / "reports"
BASE = tuple(CONFIG["performance"]["base_canvas_hw"])
PALETTE = {"A":"#335f8a", "B":"#8172b2", "C":"#b85031", "D":"#007b70", "E":"#cc882b",
           "SingleConv":"#6a7784", "V3":"#455853", "CvT":"#a54265", "V1":"#7d6d4e"}


def table(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def num(value, default=float("nan")):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def fmt(value, places=2):
    v = num(value)
    return f"{v:.{places}f}" if math.isfinite(v) else "—"


def pct(value):
    v = num(value)
    return f"{100*v:.2f}%" if math.isfinite(v) and v >= 0 else "—"


def markdown(columns, rows):
    return "| " + " | ".join(columns) + " |\n|" + "|".join("---" for _ in columns) + "|\n" + "".join(
        "| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row) + " |\n" for row in rows)


def matching(rows, model, mode, *, amp="bf16", batch=1, hw=BASE):
    return next((r for r in rows if r["model"] == model and r["mode"] == mode and r["precision"] == amp
                 and int(r["batch"]) == batch and (int(r["height"]),int(r["width"])) == hw and r["status"] == "ok"), {})


def window_samples(rows, start, end):
    return [row for row in rows if start <= num(row.get("timestamp_unix_s")) <= end]


def telemetry_summary(samples):
    fields = ("gpu_temp_c", "gpu_power_w", "gpu_util_pct", "gpu_vram_used_mib", "gpu_sm_mhz", "gpu_memory_mhz",
              "host_cpu_util_pct", "host_ram_used_mib")
    out = {"sensor_samples": len(samples)}
    for key in fields:
        values = [num(row.get(key)) for row in samples]
        values = [v for v in values if math.isfinite(v)]
        out[key + "_mean"] = float(np.mean(values)) if values else None
        out[key + "_max"] = max(values) if values else None
    return out


def energy_from_configs(perf, telemetry):
    output = []
    for row in perf:
        if row["status"] != "ok":
            continue
        tag = f"{row['model']}_{row['mode']}_{row['width']}x{row['height']}_{row['precision']}_b{row['batch']}"
        raw = table(BENCH / "configurations" / f"{tag}.csv")
        groups = defaultdict(list)
        for sample in raw:
            groups[sample["repeat"]].append(sample)
        sensors = []
        for source in groups.values():
            sensors.extend(window_samples(telemetry, num(source[0]["repeat_start_unix"]), num(source[-1]["sample_unix"])))
        out = telemetry_summary(sensors)
        power = out["gpu_power_w_mean"]
        out["energy_per_frame_j"] = power / float(row["fps"]) if power and float(row["fps"]) > 0 else None
        scope = "image end-to-end" if row["mode"].startswith("image") else "estimated active-forward energy"
        output.append({"model": row["model"], "mode": row["mode"], "precision": row["precision"], "width": row["width"],
                       "height": row["height"], "batch": row["batch"], "fps": row["fps"], "energy_scope": scope, **out})
    csv_write(BENCH / "config_telemetry_energy.csv", output)
    return output


def config_energy(rows, model, mode, *, amp="bf16", batch=1, hw=BASE):
    return next((r for r in rows if r["model"] == model and r["mode"] == mode and r["precision"] == amp
                 and int(r["batch"]) == batch and (int(r["height"]),int(r["width"])) == hw), {})


def export_memory(perf, energy):
    rows = []
    for config in perf:
        fields = ("model", "mode", "width", "height", "precision", "batch", "status", "fps",
                  "allocated_mib", "reserved_mib", "process_rss_mib")
        usage = config_energy(energy, config["model"], config["mode"], amp=config["precision"],
                              batch=int(config["batch"]), hw=(int(config["height"]), int(config["width"])))
        sensors = ("gpu_vram_used_mib_mean", "gpu_vram_used_mib_max", "host_ram_used_mib_mean",
                   "host_ram_used_mib_max", "sensor_samples")
        rows.append({**{key: config.get(key) for key in fields}, **{key: usage.get(key) for key in sensors}})
    csv_write(BENCH / "memory_summary.csv", rows)


def save_figure(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / (name + ".png"), facecolor="white", dpi=170, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def axes_style(ax, title, x, y):
    ax.set_title(title, loc="left", fontweight="bold", color="#15333c", pad=8)
    ax.set(xlabel=x,ylabel=y)
    ax.grid(color="#e3eaec",linewidth=0.8,alpha=0.8)
    ax.spines[["top","right"]].set_visible(False)


def draw_resolution(perf, panels):
    subset = [r for r in perf if r["mode"] == "gpu_detection" and r["batch"] == "1" and r["precision"] == "bf16" and r["status"] == "ok"]
    dims = [tuple(hw) for hw in CONFIG["performance"]["resolutions_hw"]]
    fig, axs = plt.subplots(1,3,figsize=(15.4,4.9),layout="constrained")
    for name in ("D","E","A","SingleConv","V3","CvT"):
        rows = [r for r in subset if r["model"] == name]
        marks = sorted([(dims.index((int(r["height"]),int(r["width"]))),r) for r in rows],key=lambda a:a[0])
        if marks:
            for ax, key in ((axs[0],"fps"),(axs[2],"gmacs_covered")):
                ax.plot([i for i,_ in marks],[num(r.get(key)) for _,r in marks],"o-",color=PALETTE[name],label=name)
        info = sorted([(dims.index(tuple(r["input_hw"])),r) for r in panels if r["model"]==name and "wb" in r and "error" not in r],key=lambda a:a[0])
        if info:
            axs[1].plot([i for i,_ in info],[100*r["wb"]["box_ap"] for _,r in info],"s-",color=PALETTE[name],label=name)
    for ax,title,y in zip(axs,("Resolution and GPU forward","Held-out WildBox panel","Compute by input canvas"),
                          ("FPS, batch 1","Box AP (%)","Covered GMAC per image")):
        axes_style(ax,title,"Model input, width × height",y)
        ax.set_xticks(range(len(dims)),[f"{w}×{h}" for h,w in dims],rotation=42,ha="right")
    axs[0].set_yscale("log")
    axs[2].set_yscale("log")
    axs[0].legend(frameon=False,ncol=2,fontsize=8)
    save_figure(fig,"resolution_accuracy_efficiency")
    fig,ax = plt.subplots(figsize=(7.5,4.3),layout="constrained")
    for name in CONFIG["performance"]["image_resolution_models"]:
        marks = sorted([(dims.index((int(r["height"]),int(r["width"]))),r) for r in perf if r["mode"]=="image_detection"
                         and r["batch"]=="1" and r["precision"]=="bf16" and r["model"]==name and r["status"]=="ok"],key=lambda a:a[0])
        if marks:
            ax.plot([i for i,_ in marks],[num(r["fps"]) for _,r in marks],"o-",color=PALETTE[name],label=name)
    axes_style(ax,"Resolution and image throughput","Model input, width × height","Image end-to-end FPS")
    ax.set_xticks(range(len(dims)),[f"{w}×{h}" for h,w in dims],rotation=27,ha="right")
    if ax.has_data():
        ax.set_yscale("log")
        ax.legend(frameon=False,ncol=2)
    save_figure(fig,"resolution_image_fps")


def draw_batch(perf):
    subset = [r for r in perf if r["mode"] == "gpu_detection" and r["height"]=="224" and r["width"]=="224"
              and r["precision"]=="bf16" and r["status"]=="ok"]
    fig, axs = plt.subplots(1,2,figsize=(11.6,4.4),layout="constrained")
    for name in MODEL_IDS:
        rows = sorted([r for r in subset if r["model"]==name],key=lambda r:int(r["batch"]))
        if not rows:
            continue
        for ax,key in ((axs[0],"fps"),(axs[1],"p95_ms")):
            ax.plot([int(r["batch"]) for r in rows],[float(r[key]) for r in rows],"o-",color=PALETTE[name],label=name)
    for ax,title,y in zip(axs,("Batched throughput","Batch latency"),("Images per second","P95 batch latency (ms)")):
        axes_style(ax,title,"Batch size at 224 × 224",y)
        ax.set_xscale("log",base=2)
        ax.set_xticks([1,2,4,8,16],["1","2","4","8","16"])
    axs[0].legend(frameon=False,ncol=2,fontsize=8)
    save_figure(fig,"batch_scaling")


def frontier(points):
    return sorted([p for p in points if not any(q[1]>=p[1] and q[2]>=p[2] and (q[1]>p[1] or q[2]>p[2]) for q in points)],key=lambda p:p[1])


def draw_pareto(perf, accuracy):
    fig, axs = plt.subplots(2,2,figsize=(11.5,8.6),layout="constrained")
    frontiers = {}
    for ax,key,title in zip(axs.flat,("rhino","box","pose","semantic"),
                            ("Rhino detection","Class-agnostic detection","AP-10K rhino pose","Annotated geometry proxies")):
        points = []
        for name,res in accuracy.items():
            if key in ("rhino","box"):
                if "wb" not in res:
                    continue
                fps = matching(perf,name,"image_detection").get("fps")
                score = res["wb"]["rhino_joint_score_ap50"] if key=="rhino" else res["wb"]["class_agnostic"]["AP50:95"]
            else:
                fps = matching(perf,name,"gpu_pose_rgb",hw=(224,224)).get("fps")
                score = res.get("pose",{}).get("AP") if key=="pose" else res.get("semantics",{}).get("geometry_pck")
            if math.isfinite(num(fps)) and math.isfinite(num(score)):
                points.append((name,float(fps),100*float(score)))
        boundary = frontier(points)
        frontiers[key] = [p[0] for p in boundary]
        if boundary:
            ax.plot([p[1] for p in boundary],[p[2] for p in boundary],"--",color="#478981",alpha=0.8,linewidth=1.2)
        for p in points:
            ax.scatter(p[1],p[2],s=40,color=PALETTE[p[0]],zorder=2)
            ax.annotate(p[0],p[1:],xytext=(5,4),textcoords="offset points",fontsize=8,color="#14303b")
        axes_style(ax,title,"Image end-to-end FPS" if key in ("rhino","box") else "224 × 224 crop GPU FPS",
                   {"rhino":"Joint-score Rhino AP50 (%)","box":"Box AP (%)","pose":"OKS AP (%)","semantic":"Landmark PCK@0.10 (%)"}[key])
        ax.margins(0.16,0.15)
    save_figure(fig,"accuracy_fps_pareto")
    fig, ax = plt.subplots(figsize=(7.3,4.8),layout="constrained")
    for name in MODEL_IDS:
        row = matching(perf,name,"gpu_detection")
        if row:
            x,y = num(row.get("allocated_mib")),num(row.get("fps"))
            ax.scatter(x,y,s=46,color=PALETTE[name])
            ax.annotate(name,(x,y),xytext=(5,4),textcoords="offset points",fontsize=8)
    axes_style(ax,"Memory and throughput at 384 × 224","Peak PyTorch allocated (MiB)","Batch-one GPU FPS")
    ax.margins(0.2,0.15)
    save_figure(fig,"fps_vram")
    return frontiers


def draw_video(records):
    rr = [r for r in records if r["protocol"]=="sequence" and r["source"].startswith("nestler_")]
    means = defaultdict(list)
    for r in rr:
        means[(r["mode"],r["source"])].append(num(r["average_fps"]))
    order = list(dict.fromkeys(r["mode"] for r in rr))
    fig,ax = plt.subplots(figsize=(11.5,4.8),layout="constrained")
    for offset,source,color in ((-0.18,"nestler_1","#376382"),(0.18,"nestler_2","#007b70")):
        ax.bar(np.arange(len(order))+offset,[np.mean(means[(m,source)]) if (m,source) in means else np.nan for m in order],
               width=0.35,color=color,label=source.replace("_"," ").title())
    for q in (15,30,60):
        ax.axhline(q,linestyle="--",linewidth=0.8,color="#a6b2b6")
    ax.set_xticks(range(len(order)),[key.replace("detection_","det. + ").replace("_"," ") for key in order],rotation=19,ha="right")
    axes_style(ax,"Measured processing rate on original rhino footage","D output stage","Frames per second")
    ax.legend(frameon=False)
    save_figure(fig,"video_modes")


def sustained_evidence(video_rows, telemetry):
    long_runs = [r for r in video_rows if r["protocol"] == "sustained"]
    summary = next((r for r in long_runs if r["source"] == "nestler_2_close"), long_runs[0] if long_runs else None)
    if summary is None:
        return None
    tag = f"sustained_{summary['model']}_{summary['mode']}_{summary['source']}_rep{summary['repeat']}"
    frames = table(BENCH / "video" / (tag + ".csv"))
    then, end = num(summary["start_unix"]),num(summary["end_unix"])
    samples = window_samples(telemetry,then,end)
    limits = window_samples(table(BENCH/"thermal_reasons.csv"),then,end)
    duration = num(summary["elapsed_s"])
    windows = defaultdict(list)
    for r in frames:
        windows[int(num(r["seconds_from_start"])//10)].append(num(r["latency_ms"]))
    result = {**summary,**telemetry_summary(samples), "limit_samples":len(limits),
              "hw_thermal_samples_active":sum(r.get("gpu_hw_thermal_slowdown", "").lower()=="active" for r in limits),
              "sw_thermal_samples_active":sum(r.get("gpu_sw_thermal_slowdown", "").lower()=="active" for r in limits),
              "power_cap_samples_active":sum(r.get("gpu_sw_power_cap", "").lower()=="active" for r in limits),
              "first_minute":telemetry_summary(window_samples(samples,then,then+60)),
              "last_minute":telemetry_summary(window_samples(samples,end-60,end)),
              "first_minute_fps":sum(num(r["seconds_from_start"])<60 for r in frames)/60,
              "last_minute_fps":sum(num(r["seconds_from_start"])>=duration-60 for r in frames)/60,
              "first_allocated_mib":num(frames[0]["allocated_mib"]),"last_allocated_mib":num(frames[-1]["allocated_mib"])}
    mean_w = result["gpu_power_w_mean"]
    result["energy_per_frame_j"] = mean_w/num(summary["average_fps"]) if mean_w else None
    write(BENCH / "sustained_summary.json",result)
    fig, axs = plt.subplots(2,2,figsize=(12,7.4),layout="constrained")
    xs = [k*10/60 for k in windows if len(windows[k])>10 and (k+1)*10<=duration]
    ys = [len(windows[k])/10 for k in windows if len(windows[k])>10 and (k+1)*10<=duration]
    axs[0,0].plot(xs,ys,"o-",ms=2.8,color="#007b70")
    for threshold in (15,30,60): axs[0,0].axhline(threshold,linestyle="--",color="#aab7bb",linewidth=0.8)
    axes_style(axs[0,0],"10-second throughput","Elapsed minutes","Frames per second")
    ts = [(num(s["timestamp_unix_s"])-then)/60 for s in samples]
    for ax,key,title,y,color in ((axs[0,1],"gpu_temp_c","GPU temperature","°C","#b85031"),
                                  (axs[1,0],"gpu_power_w","GPU board power","Watts","#335f8a"),
                                  (axs[1,1],"gpu_vram_used_mib","GPU memory occupancy","MiB","#6c63a0")):
        if ts:
            ax.plot(ts,[num(s.get(key)) for s in samples],color=color,linewidth=1)
        axes_style(ax,title,"Elapsed minutes",y)
    save_figure(fig,"sustained_video")
    return result


def result_report(name, content):
    REPORT.mkdir(exist_ok=True)
    (REPORT / name).write_text(content,encoding="utf-8")


def fps_report(perf, energy, environ):
    common = []
    for name in MODEL_IDS:
        for dtype in CONFIG["performance"]["precisions"]:
            gpu = matching(perf,name,"gpu_detection",amp=dtype)
            e2e = matching(perf,name,"image_detection",amp=dtype)
            if gpu or e2e:
                power = config_energy(energy,name,"image_detection",amp=dtype)
                common.append((name,dtype,fmt(gpu.get("fps")),fmt(gpu.get("p50_ms")),fmt(gpu.get("p95_ms")),
                               fmt(e2e.get("fps")),fmt(e2e.get("p95_ms")),fmt(gpu.get("allocated_mib"),1),
                               fmt(power.get("gpu_power_w_mean"),1),fmt(power.get("energy_per_frame_j"),3)))
    failures = [(r["model"],r["mode"],f"{r['width']} × {r['height']}",r["precision"],r["batch"],r["status"],
                 fmt(r.get("projected_one_repeat_s"),1),r.get("error","").splitlines()[0][:140] if r.get("error") else "")
                for r in perf if r["status"]!="ok"]
    rates = []
    for r in perf:
        if not r["mode"].endswith("cached_depth"):
            continue
        rates.append((r["model"],r["mode"],r["precision"],r["batch"],r["status"],fmt(r.get("fps")),fmt(r.get("p95_ms"))))
    host = environ.get("host") or {}
    heading = f"""# FPS and latency benchmark

The platform used {environ.get('gpu','the recorded RTX device')}, {host.get('cpu','the recorded host CPU').strip()} and the existing `{environ.get('image','rhino-vit:cu128')}` environment. See [benchmark environment](../benchmarks/benchmark_environment.json) for the actual driver, CUDA, PyTorch, cuDNN, physical memory and library versions. The host sampler uses GPU driver sensor readings and Windows system counters.

## Workload definitions

- The primary detector comparison uses 384 × 224 real WildBox frames, batch size one, with distinct FP32, FP16 and BF16 runs. These are single-factor sweeps. The resolution axis uses BF16 and batch one, including separate image end-to-end sweeps for D, E, V3 and CvT. The batch axis uses 224 × 224 and BF16. All rows in a comparison use the same inputs, precision and batch policy.
- GPU forward timing uses CUDA events and synchronization. The selective proposal NMS inside the V3 forward remains in the actual computation. Its separately timed contribution is subtracted from GPU-forward latency. Final box NMS, disk I/O, CPU preprocessing and data transfer are outside the GPU-forward measurement. The full timing before subtractions and the internal NMS interval are preserved per iteration.
- Image end-to-end FPS includes file read, decode, letterbox, normalisation, upload, forward, box decoding, NMS, species inference, clipping to original coordinates and materialised outputs. Outputs are materialised in host memory. Each image is read and decoded during the timed iteration.
- At standard resolutions the successful configurations use 50 warm-ups followed by 300 timed iterations in each of three independent repetitions. At widths 640 and up the high-resolution sweep uses one repetition. A high-resolution qualification exceeded the budget when the median of three timed probes projected more than {CONFIG['performance']['high_resolution_seconds_per_config']} seconds for one 50+300 repetition. The exact model, shape and precision were retained in these attempts. A failed or budget-limited probe is recorded as such and contributes no formal FPS.
- FP32 uses TF32 disabled. FP16/BF16 use CUDA autocast with inherited FP32 geometry and species operations. V1 uses its original pose path with a real cached-depth tensor. The depth-assisted CvT rows also receive real cached depth. They are listed separately because these workloads and input modalities differ from the RGB-only comparison.

## Matched RGB detector comparison

"""
    body = markdown(("Model","Precision","GPU FPS","GPU P50 ms","GPU P95 ms","Image FPS","Image P95 ms",
                     "GPU alloc MiB","Image GPU W","Image J/frame"),common)
    body += "\n## Cached-depth and pose-only workloads\n\n"
    body += markdown(("Model","Mode","Precision","Batch","Status","FPS","P95 ms"),rates)
    body += "\nA cached-depth pose input includes the original depth preprocessing where applicable. The cached-depth timing excludes running a depth estimator on the image.\n"
    body += "\n## Unsupported or budget-limited attempts\n\n"
    body += markdown(("Model","Mode","Exact canvas","Precision","Batch","Status","Projected s","Measured issue"),failures)
    body += "\n![Resolution, accuracy and compute](../figures/resolution_accuracy_efficiency.png)\n\n![Resolution and image FPS](../figures/resolution_image_fps.png)\n\n![Batch scaling](../figures/batch_scaling.png)\n\n"
    body += "[Raw FPS](../benchmarks/fps_raw.csv) · [Summary](../benchmarks/fps_summary.csv) · [Latency distribution](../benchmarks/latency_distribution.csv) · [Resolution](../benchmarks/resolution_benchmark.csv) · [Batch](../benchmarks/batch_size_benchmark.csv)\n"
    result_report("FPS_AND_LATENCY_BENCHMARK_REPORT.md",heading+body)


def video_report(records, sustain, telemetry):
    summaries = []
    for mode, source in dict.fromkeys((r["mode"],r["source"]) for r in records if r["protocol"]=="sequence"):
        group = [r for r in records if r["protocol"]=="sequence" and r["mode"]==mode and r["source"]==source]
        frames = sum(num(r["frames"]) for r in group)
        elapsed = sum(num(r["elapsed_s"]) for r in group)
        sensors = [s for r in group for s in window_samples(telemetry,num(r["start_unix"]),num(r["end_unix"]))]
        powers = telemetry_summary(sensors)
        gpu_w = powers["gpu_power_w_mean"]
        summary = {"mode":mode,"source":source,"replicates":len(group),"frames":int(frames),"fps":frames/elapsed,
                   "repeat_min_fps":min(num(r["average_fps"]) for r in group),"repeat_max_fps":max(num(r["average_fps"]) for r in group),
                   "mean_pose_crops":np.mean([num(r["mean_pose_crops"]) for r in group]),"power_w":gpu_w,
                   "energy_j_per_frame":gpu_w*elapsed/frames if gpu_w else None}
        summaries.append(summary)
    write(BENCH / "video_sequence_summary.json",summaries)
    head = """# Real-time video inference benchmark

The main video tests process the two original 640 × 360 Nestler rhinoceros MP4 clips in source frame order at batch size one. The detector input canvas is 384 × 224. The shared pose encoder uses 224 × 224 crops extracted from actual score-filtered model detections after NMS. The detector receives RGB alone. The clip's playback FPS and achieved processing FPS are separate quantities. Each sequence repeat decodes 50 warm-up frames and then 300 timed frames. No playback pacing is imposed.

The six D modes select which outputs are processed or rendered. D always executes its semantic predictors and fusion internally. The semantic-output stages materialise those outputs on the host. Visualization additionally draws boxes, poses and feature readouts and encodes annotated video to a sink. The measurements include decoding and preprocessing. Display-compositor time is outside this offline rendering test. Model A serves as the separate architecture without semantic extraction or fusion. The AP-10K validation score cutoff is applied to the close camera views. The annotated aerial sequence uses the WildBox validation cutoff.

Where present, the WildBox annotated sequence encodes the real ordered held-out frames at their manifest's 1-Hz sampling cadence. This is reported as a reconstructed sequence apart from the original video files. Reference animal counts for that sequence are used to stratify latency after inference and are excluded from model inputs. Source videos without reference counts use the measured detection count for stratification. Correlation between counts and latency can also reflect other changes in scene content.

## Per-mode sequence throughput

"""
    body = markdown(("Source","D mode","Repeats","Frames","FPS","Repeat min–max","Pose crops/frame","GPU W","J/frame"),
                    [(r["source"],r["mode"],r["replicates"],r["frames"],fmt(r["fps"]),
                      f"{fmt(r['repeat_min_fps'])}–{fmt(r['repeat_max_fps'])}",fmt(r["mean_pose_crops"]),fmt(r["power_w"],1),
                      fmt(r["energy_j_per_frame"],3)) for r in summaries])
    from_counts = [r for r in table(BENCH / "video_instance_scaling.csv") if r["count_basis"] == "reference_animals"]
    if from_counts:
        body += "\n## Instance counts on the annotated sequence\n\n"
        body += markdown(("Reference animals","Timed frames","FPS","P95 ms"),
                         [(r["instances"],r["frames"],fmt(r["fps"]),fmt(r["p95_ms"])) for r in from_counts])
    if sustain:
        body += f"""
## Sustained full perception

The D full workload at the close-view cutoff ran continuously for {fmt(sustain['elapsed_s'],1)} seconds, processing {sustain['frames']} frames. The source clip was reopened at its end while keeping the same model, output policy and measurement window. The highest measured pose workload was {sustain['max_pose_crops']} crops per frame. Pose ran on {sustain['frames_with_pose_output']} frames ({pct(num(sustain['frames_with_pose_output'])/num(sustain['frames']))}).

"""
        metrics = [("Average FPS",fmt(sustain["average_fps"])),("Median per-frame FPS",fmt(sustain["median_frame_fps"])),
                   ("1% low FPS",fmt(sustain["low_1pct_fps"])),("0.1% low FPS",fmt(sustain["low_0_1pct_fps"])),
                   ("P50 / P95 / P99 latency (ms)"," / ".join(fmt(sustain[k]) for k in ("p50_ms","p95_ms","p99_ms"))),
                   ("Mean / peak GPU temperature (°C)",f"{fmt(sustain['gpu_temp_c_mean'],1)} / {fmt(sustain['gpu_temp_c_max'],1)}"),
                   ("Mean / peak GPU power (W)",f"{fmt(sustain['gpu_power_w_mean'],1)} / {fmt(sustain['gpu_power_w_max'],1)}"),
                   ("Mean GPU and host CPU utilisation (%)",f"{fmt(sustain['gpu_util_pct_mean'],1)} / {fmt(sustain['host_cpu_util_pct_mean'],1)}"),
                   ("Mean / peak driver VRAM (MiB)",f"{fmt(sustain['gpu_vram_used_mib_mean'],1)} / {fmt(sustain['gpu_vram_used_mib_max'],1)}"),
                   ("Peak allocated / reserved (MiB)",f"{fmt(sustain['gpu_peak_allocated_mib'],1)} / {fmt(sustain['gpu_peak_reserved_mib'],1)}"),
                   ("Mean / peak host RAM used (MiB)",f"{fmt(sustain['host_ram_used_mib_mean'],1)} / {fmt(sustain['host_ram_used_mib_max'],1)}"),
                   ("Estimated GPU energy per output frame (J)",fmt(sustain["energy_per_frame_j"],3))]
        body += markdown(("Quantity","Measured value"),metrics)
        first,last = sustain["first_minute"],sustain["last_minute"]
        flags = [(n,"Met" if num(sustain["average_fps"])>=n and num(sustain["low_1pct_fps"])>=n else "Below criterion") for n in (15,30,60)]
        body += "\n" + markdown(("Target FPS","Average and 1% low threshold"),flags)
        alternative = next((r for r in records if r["protocol"]=="sustained" and r["source"]=="nestler_2"),None)
        if alternative:
            body += f"\nThe separately retained initial run applied the aerial validation cutoff of {alternative['score_threshold']} to the same original clip. "
            body += f"It measured {fmt(alternative['average_fps'])} FPS over {fmt(alternative['elapsed_s'],1)} seconds, "
            body += f"with pose in {alternative['frames_with_pose_output']} of {alternative['frames']} frames. The threshold comparison illustrates dependence on the number of predicted instances.\n"
        body += f"\nThe first and last 60 seconds reached {fmt(sustain['first_minute_fps'])} and {fmt(sustain['last_minute_fps'])} FPS. "
        body += f"Their mean SM clocks were {fmt(first['gpu_sm_mhz_mean'],0)} and {fmt(last['gpu_sm_mhz_mean'],0)} MHz, "
        body += f"with mean temperatures of {fmt(first['gpu_temp_c_mean'],1)} and {fmt(last['gpu_temp_c_mean'],1)} °C. "
        body += f"Mean driver VRAM was {fmt(first['gpu_vram_used_mib_mean'],1)} and {fmt(last['gpu_vram_used_mib_mean'],1)} MiB. "
        body += f"Mean host RAM used was {fmt(first['host_ram_used_mib_mean'],1)} and {fmt(last['host_ram_used_mib_mean'],1)} MiB. "
        if sustain["limit_samples"]:
            body += f"Of {sustain['limit_samples']} driver event-reason samples, hardware thermal slowdown was active in {sustain['hw_thermal_samples_active']}, "
            body += f"software thermal slowdown in {sustain['sw_thermal_samples_active']}, and the software power cap in {sustain['power_cap_samples_active']}. "
            body += "Sampling can miss short events between readings. See the [driver reason trace](../benchmarks/thermal_reasons.csv).\n"
        else:
            body += "Performance and clock changes describe the workload under the observed temperatures. Confirmation of a specific thermal limit requires a hardware throttle-reason trace.\n"
        body += "\n![Sustained video telemetry](../figures/sustained_video.png)\n"
    body += "\nThe low FPS statistics are reciprocals of the mean of the slowest 1% and 0.1% of measured frame intervals. Board energy estimates use time-aligned sample power and measured throughput.\n"
    body += "\n![Video mode rates](../figures/video_modes.png)\n\n[Video cases](../benchmarks/video_benchmark.csv) · [Instance counts and latency](../benchmarks/video_instance_scaling.csv) · [GPU and host telemetry](../benchmarks/gpu_telemetry.csv)\n"
    result_report("REAL_TIME_VIDEO_INFERENCE_REPORT.md",head+body)
    return summaries


def efficiency_report(perf,energy,modules):
    names = ["A","B","C","D","E","SingleConv","V3","CvT"]
    rows = []
    for name in names:
        gpu, image = matching(perf,name,"gpu_detection"),matching(perf,name,"image_detection")
        if not gpu:
            continue
        p = config_energy(energy,name,"image_detection")
        rows.append((name,gpu["params"],gpu["encoder_params"],gpu["trainable_params"],fmt(gpu.get("gmacs_covered")),
                     fmt(gpu.get("gflops_covered")),fmt(gpu.get("mean_ms")),fmt(image.get("mean_ms")),
                     fmt(gpu.get("allocated_mib"),1),fmt(gpu.get("reserved_mib"),1),fmt(gpu.get("process_rss_mib"),1),
                     fmt(p.get("energy_per_frame_j"),3)))
    body = """# Computational efficiency report

## Matched operating point

All detector rows below use 384 × 224 RGB, BF16 and batch size one. GMACs and GFLOPs are covered arithmetic estimates from profiler-observed convolution and matrix operations with fused SDPA products counted from the executed tensor dimensions. They quantify computation and are separate from measured FPS. Sensor-based energy uses measured image FPS and board power over its measurement windows. RAM refers to the container process resident memory in the image benchmark. Windows system memory is available in telemetry.

"""
    body += markdown(("Model","Parameters","Encoder","Trainable","GMACs","GFLOPs","GPU mean ms","Image mean ms",
                      "Allocated MiB","Reserved MiB","RSS MiB","Image J/frame"),rows)
    body += "\n## Absolute latency and relative throughput changes\n\n"
    pairs = []
    for new,old in (("B","A"),("C","A"),("D","A"),("E","A"),("D","E"),("D","V3"),("D","CvT")):
        for mode in ("gpu_detection","image_detection"):
            current,baseline = matching(perf,new,mode),matching(perf,old,mode)
            if current and baseline:
                pairs.append((new,old,mode,fmt(num(current["mean_ms"])-num(baseline["mean_ms"]),3),
                              fmt(100*(num(current["fps"])-num(baseline["fps"]))/num(baseline["fps"]))+"%"))
    body += markdown(("Model","Reference","Path","Latency delta (ms)","FPS change"),pairs)
    body += "\nThe full model adds five rows to the joint sequence. D and E both retain global attention over the full spatial lattice. The additional interaction count from those five rows is small relative to the spatial attention count at long input sequences. Dynamic explicit fusion uses five structured predictions at each site. A measured difference between D and E includes dispatch and GPU timing variation.\n"
    body += "\n## Stage timing on the real complete pipeline\n\n"
    for name in ("D","E","A"):
        stage = sorted([r for r in modules if r["model"]==name],key=lambda r:num(r["cuda_mean_ms"]),reverse=True)
        if stage:
            body += f"\n### Model {name}\n\n" + markdown(("Module","Frames with calls","CUDA mean ms","CUDA P95 ms","Host dispatch mean ms"),
                        [(r["module"],r["profiled_frames"],fmt(r["cuda_mean_ms"],3),fmt(r["cuda_p95_ms"],3),
                          fmt(r["host_dispatch_mean_ms"],3)) for r in stage])
    body += "\nInstrumentation runs separately from the uninstrumented video FPS. A single frame can call the encoder once for detection and multiple times for pose crops. The timings aggregate calls within each frame. Profile-stage wall and CUDA intervals can overlap or include host dispatch gaps.\n\n[Module latency](../benchmarks/module_latency.csv) · [Power and energy](../benchmarks/config_telemetry_energy.csv)\n"
    result_report("COMPUTATIONAL_EFFICIENCY_REPORT.md",body)
    return pairs


def accuracy_report(perf,acc,panels,frontiers):
    rows = []
    for name,result in acc.items():
        wb,ap = result.get("wb",{}),result.get("ap",{})
        pose = result.get("pose",{})
        sem = result.get("semantics",{})
        e2e = matching(perf,name,"image_detection")
        gfps = matching(perf,name,"gpu_pose_rgb",hw=(224,224))
        rows.append((name,wb.get("images","—"),pct(wb.get("rhino_joint_score_ap50")),pct(wb.get("class_agnostic",{}).get("AP50:95")),
                     pct(wb.get("species_aware",{}).get("mAP50:95_species")),pct(ap.get("class_agnostic",{}).get("AP50:95")),
                     pct(pose.get("AP")),pct(sem.get("geometry_pck")),fmt(e2e.get("fps")),fmt(gfps.get("fps"))))
    body = """# Accuracy and FPS Pareto benchmark

Detection numbers use the full original WildBox DA-test and AP-10K split-1 test lists at the matched 384 × 224 canvas. Species-aware mAP uses the inherited V3 label space. Standalone Rhino AP50 uses objectness times rhino probability for ranking on the original test frames with all non-rhino frames retained. AP-10K rhino keypoint OKS uses reference boxes. It is a distinct accuracy protocol from the detected-box video speed test.

The box and Rhino frontiers pair held-out WildBox accuracy with measured image end-to-end FPS. The pose and landmark-proxy frontiers pair crop accuracy with observed RGB crop GPU FPS. V1 can be compared within its cached-depth pose path. Its throughput is outside the RGB crop frontier because its input modality differs. Frontiers are descriptive at these tested operating points.

"""
    body += markdown(("Model","WB images","WB Rhino AP50","WB box AP","WB species mAP","AP-10K box AP","Pose OKS AP",
                       "Proxy geometry PCK","Image FPS","RGB crop FPS"),rows)
    body += "\n![Accuracy and FPS frontiers](../figures/accuracy_fps_pareto.png)\n\n"
    body += markdown(("Frontier","Observed non-dominated models"),[(k,", ".join(v)) for k,v in frontiers.items()])
    body += "\n## Semantic proxy results\n\n"
    body += markdown(("Model","Head PCK","Body PCK","Head drop MAE (box heights)","Context RGB MAE (8-bit levels)","Appearance RGB MAE (8-bit levels)"),
                     [(k,pct(r.get("head_xy",{}).get("pck_at_0_10")),pct(r.get("body_xy",{}).get("pck_at_0_10")),
                       fmt(r.get("head_drop",{}).get("mae_in_box_heights"),3),fmt(r.get("context_rgb",{}).get("mae_8bit_levels")),
                       fmt(r.get("appearance_rgb",{}).get("mae_8bit_levels"))) for k,v in acc.items() if (r:=v.get("semantics"))])
    body += "\nLandmark PCK uses a distance of 0.10 of the crop side and a visibility mask. C produces feature values used by fusion and was trained with task supervision for the detector and pose only. The available AP-10K labels directly support geometry. Context and appearance RGB are box-based image descriptors. Head drop is a geometric proxy. Eating, habitat class and material semantics need corresponding labels.\n"
    body += "\n## Fixed held-out resolution panel\n\n"
    body += markdown(("Model","Exact canvas","WB images","WB box AP","WB Rhino AP50","AP-10K images","AP-10K box AP"),
                     [(p["model"],f"{p['input_hw'][1]} × {p['input_hw'][0]}",p.get("wb",{}).get("images","—"),
                       pct(p.get("wb",{}).get("box_ap")),pct(p.get("wb",{}).get("rhino_ap50")),
                       p.get("ap",{}).get("images","—"),pct(p.get("ap",{}).get("box_ap"))) for p in panels])
    body += "\nThe deterministic panel keeps the same test images across resolutions. Its AP is reported separately from full-test AP. Resolution changes reuse frozen weights. Shapes with failed forward or budget qualifications do not have full accuracy panel comparisons.\n\n![FPS and VRAM](../figures/fps_vram.png) · [Panel file list](../results/accuracy/resolution_panel_files.json)\n"
    result_report("ACCURACY_FPS_PARETO_REPORT.md",body)


def final_report(perf, acc, sustain, video, mods, energy, confusion_cases):
    pilot = ROOT / "experiments/pilot_binary_feature/semantic_audit.json"
    start = f"""# Semantic Feature Fusion RhinoViT

Five variants started from the same compatible tensors of the archived single-convolution RhinoViT. This run kept the original AP-10K and WildBox label sources and V3 detection/species heads. It used the earlier 384 × 224 training canvas, two epochs per variant, the same two draws from each detector training split, and the AP-10K rhino pose crops. Seed, weights, data manifests and experiment receipts are retained with the results.

## Architecture and research design

The encoder forms 64-channel CNN tokens with one 3 × 3 stride-two convolution and aligns them with a linear projection of sampled RGB. An input-dependent gate fuses the branches and the image lattice receives two-dimensional position encoding. Five learned queries read a pooled image memory. The prediction heads emit three head landmark pairs, a continuous nose-to-neck vertical displacement, fourteen body landmark pairs, a background RGB descriptor and a central-box RGB descriptor. A dynamic fusion path maps the five predicted vectors to feature embeddings $E$. At each spatial position the fused representation uses

$$X'_i = X_i + \\gamma \\operatorname{{softmax}}(W_g X_i \\operatorname{{LN}}(E)^T / \\sqrt{{64}})E.$$

Model D appends the five conditioned feature tokens, carrying the explicit embeddings, to the image sequence. Model E retains explicit fusion and semantic supervision with only the spatial tokens in the global encoder. Average pooling and a linear readout after the joint encoder provide the inherited stride-16 task-head grid. At 1920 × 1080 the new architecture retains the complete stride-two sequence in attention. The fixed readout pools its complete stride-16 cells. Historical checkpoints use their original input constraints.

"""
    variants = []
    for name,spec in CONFIG["variants"].items():
        path = experiment(name)/"TRAIN_DONE.json"
        record = read(path) if path.exists() else {}
        variants.append((name,"Yes" if spec["features"] else "—","Yes" if spec["supervise"] else "—",
                         "Yes" if spec["fusion"] else "—","Yes" if spec["joint"] else "—",record.get("optimizer_steps","—"),
                         record.get("best_epoch","—"),pct(record.get("best_wb_val_ap"))))
    start += markdown(("Model","Structured heads","Proxy loss","Explicit fusion","Joint feature rows","Updates","Best epoch","DA-val AP"),variants)
    start += "\nThe auxiliary loss is visibility-masked Smooth L1 averaged within each target group. B, D and E add the sum of those losses with weight 0.5 on both the detector's labelled AP images and rhino pose crops. The archived V3 and CvT comparisons use compatible released checkpoints with different historical training schedules. They are efficiency references and are outside the causal A–E contrast.\n"
    if pilot.exists():
        counts = read(pilot)["splits"]["test"]["head_lowering_class_counts"]
        start += f"\nA short stopped pilot exposed a degenerate binary head-lowering proxy with test support {counts}. The ablation series restarted from the shared checkpoint with continuous geometry. [Pilot evidence](../experiments/pilot_binary_feature/semantic_audit.json) is separate from the reported runs.\n"
    dimg = matching(perf,"D","image_detection")
    aimg = matching(perf,"A","image_detection")
    eimg = matching(perf,"E","image_detection")
    dpure = matching(perf,"D","gpu_detection")
    epure = matching(perf,"E","gpu_detection")
    observed = [(r["source"],r["fps"]) for r in video if r["mode"] == "complete_pipeline" and str(r["source"]).startswith("nestler_")]
    sustained_value = fmt(sustain["average_fps"]) if sustain else "—"
    low_value = fmt(sustain["low_1pct_fps"]) if sustain else "—"
    stable = [k for k in (15,30,60) if sustain and num(sustain["average_fps"])>=k and num(sustain["low_1pct_fps"])>=k]
    stable_text = ", ".join(str(k) for k in stable) if stable else "None of the tested thresholds"
    body = f"""
## Research questions and measured answers

1. **End-to-end image throughput.** D achieved **{fmt(dimg.get('fps'))} FPS** in BF16 at 384 × 224 and batch one. Its mean image latency was {fmt(dimg.get('mean_ms'))} ms. Its GPU forward was {fmt(dpure.get('fps'))} FPS under the separate NMS-excluded timing scope.
2. **Cost of the full feature path.** D minus A changed mean end-to-end latency by **{fmt(num(dimg.get('mean_ms'))-num(aimg.get('mean_ms')),3)} ms** at the matched input and precision. This end-to-end delta includes deployment overhead and the learned model differences. The per-module recordings isolate the executed layers. Reported layer timings are collected on a separate instrumented workload.
3. **Dropping the joint feature rows.** At the same canvas, D/E GPU mean latencies were {fmt(dpure.get('mean_ms'),3)}/{fmt(epure.get('mean_ms'),3)} ms, and their image mean latencies were {fmt(dimg.get('mean_ms'),3)}/{fmt(eimg.get('mean_ms'),3)} ms. The retained geometry-proxy PCK values for D and E were {pct(acc.get('D',{}).get('semantics',{}).get('geometry_pck'))} and {pct(acc.get('E',{}).get('semantics',{}).get('geometry_pck'))}. Their head-drop and RGB-proxy errors are listed separately. This is one seed and one short adaptation schedule.
4. **Resolution.** The resolution sweep measures the same weights on the exact canvases. The accompanying fixed held-out panel links box AP and Rhino AP50 to the tested resolution, rather than comparing scores from different subsets or counting resized source frames as larger model inputs.
5. **Sustained targets.** The full video path averaged **{sustained_value} FPS**, with a **{low_value} FPS** 1% low. The targets met by both mean and 1% low were **{stable_text}**. The first and last minutes and the aligned sensor data are in the video report.
6. **Full video perception.** D's complete pipeline integrates score-filtered detected boxes, species outputs, the five structured feature readouts and pose from the predicted boxes. The two unpaced original videos gave {', '.join(f'{s} {fmt(f)} FPS' for s,f in observed) or 'no completed sequence measurement'}. The annotated overlay sink has its own measured rate.
7. **Accuracy–efficiency references.** The table below places D/E and the historical RGB detectors at the matched input, precision and batch. The Pareto report also shows the entire A–E panel, pose and proxy metrics. The performance trade-off depends on which metric and operating point is chosen.

"""
    records = []
    for name in ("A","B","C","D","E","SingleConv","V3","CvT"):
        record = acc.get(name,{}).get("wb",{})
        image = matching(perf,name,"image_detection")
        gpu = matching(perf,name,"gpu_detection")
        usage = config_energy(energy,name,"image_detection")
        records.append((name,fmt(gpu.get("fps")),fmt(image.get("fps")),
                        pct(record.get("class_agnostic",{}).get("AP50:95")),pct(record.get("rhino_joint_score_ap50")),
                        fmt(gpu.get("allocated_mib"),1),fmt(gpu.get("reserved_mib"),1),
                        fmt(usage.get("gpu_vram_used_mib_max"),1),fmt(usage.get("host_ram_used_mib_max"),1)))
    body += markdown(("Model","GPU FPS","Image FPS","DA-test Box AP","DA-test Rhino AP50","CUDA allocated MiB",
                     "CUDA reserved MiB","Image driver VRAM peak MiB","Image host RAM peak MiB"),records)
    d_box = acc.get("D",{}).get("wb",{}).get("class_agnostic",{}).get("AP50:95")
    d_rhino = acc.get("D",{}).get("wb",{}).get("rhino_joint_score_ap50")
    for name in ("V3", "CvT"):
        image = matching(perf,name,"image_detection")
        other = acc.get(name,{}).get("wb",{})
        if not image or not other or not dimg:
            continue
        ratio = num(dimg["fps"]) / num(image["fps"])
        box_delta = 100*(num(d_box)-num(other["class_agnostic"]["AP50:95"]))
        rhino_delta = 100*(num(d_rhino)-num(other["rhino_joint_score_ap50"]))
        body += f"\nRelative to {name}, D measured {ratio:.3f}× the end-to-end image throughput, "
        body += f"{box_delta:+.2f} percentage points of box AP, and {rhino_delta:+.2f} points of Rhino AP50."
        if ratio < 1 and box_delta < 0 and rhino_delta < 0:
            body += f" {name} had higher throughput and higher accuracy on both matched detection metrics."
        body += "\n"
    body += "\nPyTorch peaks in the table come from the GPU forward run. Driver VRAM and Windows RAM peaks are sampled system totals during the image measurements. They include occupancy outside the model. [Per-configuration memory and FPS](../benchmarks/memory_summary.csv)\n"
    if sustain:
        body += f"\nDuring the 610-second complete video run, PyTorch peaked at {fmt(sustain['gpu_peak_allocated_mib'],1)} MiB allocated and {fmt(sustain['gpu_peak_reserved_mib'],1)} MiB reserved. Driver VRAM peaked at {fmt(sustain['gpu_vram_used_mib_max'],1)} MiB. Windows RAM peaked at {fmt(sustain['host_ram_used_mib_max'],1)} MiB. [Sustained memory and throughput](../benchmarks/sustained_summary.json)\n"
    if mods:
        largest = max((r for r in mods if r["model"]=="D"),key=lambda r:num(r["cuda_mean_ms"]),default=None)
        if largest:
            body += f"\nThe largest separately timed D substage was **{largest['module']}**, averaging {fmt(largest['cuda_mean_ms'],3)} ms per profiled frame with calls to that stage. The FPS report distinguishes image processing, pure GPU forward and full video throughput.\n"
    body += "\n## Species confusion matrices\n\n"
    body += "Rows represent annotated species, plus a Background row for unmatched detections. Columns include Unknown for abstentions and Missed for unmatched annotations. Matching is one-to-one at IoU ≥ 0.50, with the score and species abstention thresholds fixed on validation data. The cells show counts and colour encodes the percentage of the reference row. V1 provides pose outputs and has no species matrix. [All count and row-normalised CSVs](../results/confusion/index.json)\n"
    for case in (r for r in confusion_cases if r["model"]=="D"):
        rhino = case["rhino_outcomes"]
        body += f"\n### Model D on {case['dataset']}\n\n"
        body += f"Of {sum(rhino.values()):,} annotated rhinos, {rhino['correct_rhino']:,} were identified as rhinos, {rhino['unknown']:,} were assigned Unknown, {rhino['other_species']:,} were assigned another species, and {rhino['missed']:,} were missed. The matrix totals agree with the localisation evaluation of {case['tp']:,} matches, {case['fp']:,} unmatched detections and {case['fn']:,} unmatched annotations. [Count matrix](../{case['counts_csv']})\n\n"
        body += f"![Model D species confusion on {case['dataset']}](../figures/confusion_D_{case['split']}.png)\n"
    if confusion_cases:
        body += "\n[Rhino outcomes across models](../figures/confusion_rhino_outcomes.png)\n"
    body += """
## Evidence scope

The AP-10K anatomy supervision supports the measured landmark tasks. The nose–neck signal describes vertical geometry, and the two mean RGB descriptors use documented pixel regions. These proxies have no independent behaviour, habitat or body-material label in the evaluated data. Single-seed adaptation and the original official test protocols define the scope of the conclusions. The archived V3 audit flags possible near duplicates within the source AP-10K official protocol. Exact split identity overlap is checked in this run. Pose accuracy uses reference boxes, while every pose crop timed on video comes from a model detection.

- [FPS and latency](FPS_AND_LATENCY_BENCHMARK_REPORT.md)
- [Real-time video inference](REAL_TIME_VIDEO_INFERENCE_REPORT.md)
- [Computational efficiency](COMPUTATIONAL_EFFICIENCY_REPORT.md)
- [Accuracy and FPS Pareto report](ACCURACY_FPS_PARETO_REPORT.md)
- [Raw data and reproducibility guide](../README.md)
"""
    result_report("FINAL_RESEARCH_REPORT.md",start+body)


def verify(perf,accuracy,videos,sustain,telemetry,confusion_cases):
    from benchmark import plans

    problems = []
    verified = {}
    for name in CONFIG["variants"]:
        path = experiment(name)/"TRAIN_DONE.json"
        if not path.exists():
            problems.append(f"Training receipt missing for {name}")
            continue
        rec = read(path)
        ck = checkpoint_path(name)
        if digest(ck) != rec["weight_sha256"] or digest(ck.with_name("last.pth")) != rec["last_sha256"]:
            problems.append(f"Training checkpoint hash mismatch for {name}")
        if accuracy.get(name,{}).get("sha256") != rec["weight_sha256"]:
            problems.append(f"Held-out accuracy does not identify the selected checkpoint for {name}")
        verified[name] = rec["optimizer_steps"]
    stage_dir = BENCH / "stages"
    stage_status = {name: (stage_dir / (name+".exit")).read_text().strip() if (stage_dir/(name+".exit")).exists() else "missing"
                    for name in ("video_sustained","video_sequences","accuracy","image_main","module_latency","image_batch","accuracy_resolutions")}
    for name,code in stage_status.items():
        if code != "0":
            problems.append(f"{name} exited with {code}")
    valid = [r for r in perf if r["status"]=="ok"]
    names = (*MODEL_IDS, "CvT-depth-input", "CvT-depth-attn")
    expected_configs = {(name, mode, height, width, amp, batch) for name in names
                        for mode,(height,width),amp,batch in plans(name)}
    recorded_configs = {(r["model"],r["mode"],int(r["height"]),int(r["width"]),r["precision"],int(r["batch"])) for r in perf}
    if expected_configs != recorded_configs:
        problems.append(f"Configuration coverage differs from the plan. Missing {sorted(expected_configs-recorded_configs)}")
    for r in valid:
        high = int(r["width"]) >= CONFIG["performance"]["high_resolution_min_width"]
        expected_repeats = CONFIG["performance"]["high_resolution_repeats" if high else "repeats"]
        if (int(r["warmup_per_repeat"]) != CONFIG["performance"]["warmup"] or
                int(r["measurements_per_repeat"]) != CONFIG["performance"]["iterations"] or
                int(r["repeats"]) != expected_repeats or
                int(r["samples"]) != expected_repeats * CONFIG["performance"]["iterations"]):
            problems.append(f"Unexpected performance sample count for {r['model']} {r['mode']}")
    expected = {"detection_only","detection_species","detection_species_semantics","detection_species_pose",
                "complete_pipeline","complete_with_visualisation"}
    for src in ("nestler_1","nestler_2"):
        rows = [v for v in videos if v["source"]==src and v["protocol"]=="sequence"]
        if {v["mode"] for v in rows}!=expected or len(rows)!=len(expected)*CONFIG["performance"]["video_repeats"]:
            problems.append(f"Missing video modes or repeats for {src}")
    if sustain is None or num(sustain["elapsed_s"])<600 or int(sustain["frames_with_pose_output"])==0:
        problems.append("Missing ≥10-minute sustained evidence with detector-driven pose")
    if not telemetry or (sustain and sustain["sensor_samples"]<60):
        problems.append("Missing time-aligned host telemetry")
    for name in MODEL_IDS:
        if name not in accuracy:
            problems.append(f"Full test missing for {name}")
        check = matching(perf,name,"gpu_pose_cached_depth",hw=(224,224)) if name=="V1" else matching(perf,name,"gpu_detection")
        if not check:
            problems.append(f"Matched timing missing for {name}")
    required_matrices = {(name,group) for name in MODEL_IDS if name!="V1" for group in ("wb","ap")}
    if {(r["model"],r["split"]) for r in confusion_cases} != required_matrices:
        problems.append("Missing held-out species confusion matrices")
    result = {"status":"passed" if not problems else "review_required","issues":problems,"stage_exits":stage_status,
              "train_updates":verified,"successful_configs":len(valid),"attempted_configs":len(perf),
              "planned_configs":len(expected_configs),
              "formal_measurements":sum(int(r["samples"]) for r in valid),"video_runs":len(videos),
              "sustained_seconds":num(sustain["elapsed_s"]) if sustain else None,
              "species_confusion_matrices":len(confusion_cases)}
    write(RESULTS/"VERIFIED.json",result)
    return result


def main():
    prerequisites = ("video_sustained", "video_sequences", "accuracy", "image_main", "module_latency",
                     "image_batch", "accuracy_resolutions")
    incomplete = [name for name in prerequisites if not (p:=BENCH/"stages"/(name+".exit")).exists()
                  or p.read_text().strip() != "0"]
    if incomplete:
        raise SystemExit("Final report awaits completed stages: " + ", ".join(incomplete))
    perf = table(BENCH/"fps_summary.csv")
    video = table(BENCH/"video_benchmark.csv")
    modules = table(BENCH/"module_latency.csv")
    telemetry = table(BENCH/"gpu_telemetry.csv")
    env_file = BENCH/"benchmark_environment.json"
    environment = read(env_file) if env_file.exists() else {}
    accuracy = {name:read(path) for name in MODEL_IDS if (path:=RESULTS/"accuracy"/name/"full_test.json").exists()}
    panels = [read(path) for path in sorted((RESULTS/"accuracy").glob("*/shape_*.json"))]
    energy = energy_from_configs(perf,telemetry)
    export_memory(perf,energy)
    sustained = sustained_evidence(video,telemetry)
    draw_resolution(perf,panels)
    draw_batch(perf)
    frontiers = draw_pareto(perf,accuracy)
    draw_video(video)
    fps_report(perf,energy,environment)
    video_summaries = video_report(video,sustained,telemetry)
    efficiency_report(perf,energy,modules)
    accuracy_report(perf,accuracy,panels,frontiers)
    confusion_cases = export_confusion(accuracy)
    plot_confusion(confusion_cases,FIG)
    final_report(perf,accuracy,sustained,video_summaries,modules,energy,confusion_cases)
    evidence = verify(perf,accuracy,video,sustained,telemetry,confusion_cases)
    print(evidence,flush=True)
    if evidence["status"] != "passed":
        raise SystemExit(2)
    (BENCH/"TELEMETRY_DONE").write_text("verified\n",encoding="utf-8")


if __name__=="__main__":
    main()
