"""Scientific figures and test-sample diagnostics for the research report."""
import csv

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common import MEAN, STD, OUT, amp, cosine, det_data, read_json, write_json
from model import FEATURES, ROOT, v3
from src.utils.vis import draw_pose


FIGURES = ROOT / "figures"
INK = "#142d37"
TEAL = "#007e77"
BLUE = "#376382"
RUST = "#af562f"
MUTED = "#526975"
GRID = "#dce7e9"


def save_figure(fig, name, svg=False):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.24)
    if svg:
        with matplotlib.rc_context({"svg.fonttype": "none"}):
            fig.savefig(FIGURES / f"{name}.svg", facecolor="white", bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def architecture(cfg):
    h, w = cfg["detection"]["canvas"]
    p = cfg["pose"]["input_size"]
    n = h * w // 4
    fig, ax = plt.subplots(figsize=(15.6, 8.4))
    ax.set(xlim=(0, 156), ylim=(0, 84))
    ax.axis("off")
    ax.text(3, 80, "Image and Feature Driven RhinoViT", fontsize=24, weight="bold", color=INK, va="center")
    ax.text(3, 75, "One RGB encoder with global attention and two inherited task paths", fontsize=12, color=MUTED)

    def box(x, y, w_, h_, title, detail, color=TEAL, fill="#eff6f5"):
        ax.add_patch(FancyBboxPatch((x, y), w_, h_, boxstyle="round,pad=0.38,rounding_size=1.25",
                                    linewidth=1, edgecolor=color, facecolor=fill))
        ax.text(x + 2, y + h_ - 3, title, fontsize=11, fontweight="bold", color=INK, va="top")
        ax.text(x + 2, y + h_ - 7.5, detail, fontsize=9.1, color=MUTED, va="top", linespacing=1.3)

    def arrow(a, b, color=MUTED):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.25, color=color))

    box(3, 52, 23, 15, "RGB input", f"Detection  {w} × {h}\nPose crop  {p} × {p}", BLUE, "#f0f4f8")
    box(32, 56, 29, 13, "One 3 × 3 convolution", "64 channels, stride 2, pad 1\nFlatten the full spatial grid", BLUE, "#f0f4f8")
    box(32, 40, 29, 13, "RGB projection", "Sample pixel centres (2i, 2j)\nLinear 3 → 64", BLUE, "#f0f4f8")
    box(68, 53, 26, 15, "Gated fusion + 2D PE", "Gate per site and channel\nOne 64-wide token per site")
    box(68, 38, 26, 12, "Five feature queries", "Head, feeding, posture\nEnvironment, appearance", RUST, "#faeee7")
    box(100, 45, 25, 18, "Cross-attention", "Queries read spatial tokens\nResidual + layer norm\n5 image-conditioned tokens", RUST, "#faeee7")
    box(131, 45, 22, 23, "Joint encoder", f"{cfg['encoder']['layers']} global encoder blocks\nAll N + 5 tokens attend\n{n + 5:,} detector tokens\n{p*p//4 + 5:,} pose tokens")
    arrow((26.6, 60), (31.5, 62.5), BLUE)
    arrow((26.6, 55), (31.5, 47), BLUE)
    arrow((61.6, 62.5), (67.5, 62.5), BLUE)
    arrow((61.6, 46.5), (67.5, 56.5), BLUE)
    arrow((94.5, 57), (99.6, 57), RUST)
    arrow((94.5, 43), (99.6, 50), RUST)
    arrow((125.5, 52), (130.5, 52), RUST)
    ax.plot([94.5, 96.0, 96.0, 128.3], [65.5, 65.5, 69.4, 69.4], lw=1.25, color=TEAL)
    arrow((128.3, 69.4), (132.5, 68.4), TEAL)

    box(128, 22, 25, 13, "Spatial output", "Reshape the N image tokens\nFixed 8 × 8 average pooling")
    box(98, 22, 24, 13, "Head input grid", "Stride 16, linear 64 → 384\nShared by both task paths")
    box(57, 20, 34, 16, "V3 detection and species", "Feature pyramid + dense head\nRegion decoder + species head", BLUE, "#f0f4f8")
    box(57, 3, 34, 13, "AP-10K keypoints", "V1 heatmap head\n17 maps, 56 × 56 per crop", BLUE, "#f0f4f8")
    box(99, 3, 54, 13, "Feature token diagnostics", "The five tokens influence spatial tokens through global attention.", RUST, "#faeee7")
    arrow((142, 44.5), (142, 35.5), TEAL)
    arrow((127.5, 28.5), (122.5, 28.5), TEAL)
    arrow((97.5, 28.5), (91.5, 28.5), BLUE)
    ax.plot([96.3, 96.3], [28.5, 9], lw=1.25, color=BLUE)
    arrow((96.3, 9), (91.5, 9), BLUE)
    ax.plot([150.3, 154.6, 154.6], [44.5, 42.1, 10], lw=1.25, color=RUST)
    arrow((154.6, 10), (153.5, 10), RUST)
    save_figure(fig, "architecture", svg=True)


def style_axis(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=9)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)


def training_curves():
    with (OUT / "steps.csv").open(newline="", encoding="utf-8") as stream:
        steps = list(csv.DictReader(stream))
    with (OUT / "epochs.csv").open(newline="", encoding="utf-8") as stream:
        epochs = list(csv.DictReader(stream))
    update = np.array([int(row["update"]) for row in steps])
    epoch = [int(row["epoch"]) for row in epochs]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), layout="constrained")
    for ax, key, title in ((axes[0, 0], "det_loss", "Detection training loss"),
                           (axes[0, 1], "pose_loss", "Pose training loss")):
        y = np.array([float(row[key]) for row in steps])
        window = min(25, len(y))
        ax.plot(update, y, color=BLUE, alpha=0.28, linewidth=0.7, label="Update")
        ax.plot(update[window - 1:], np.convolve(y, np.ones(window) / window, "valid"), color=TEAL,
                linewidth=1.6, label="25-update mean")
        style_axis(ax, title, "Optimizer update", "Loss")
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    for key, color, label in (("train_det_loss", TEAL, "Detection train"), ("val_wb_loss", BLUE, "WildBox validation"),
                              ("val_ap_loss", RUST, "AP-10K validation")):
        axes[1, 0].plot(epoch, [float(row[key]) for row in epochs], "o-", color=color, label=label)
    style_axis(axes[1, 0], "Detection loss by epoch", "Epoch", "Loss")
    axes[1, 0].legend(frameon=False, fontsize=9)
    for key, color, label in (("val_wb_ap", BLUE, "WildBox box AP"), ("val_ap_ap", RUST, "AP-10K box AP"),
                              ("val_pose_oks_ap", TEAL, "AP-10K rhino OKS AP")):
        axes[1, 1].plot(epoch, [100 * float(row[key]) for row in epochs], "o-", color=color, label=label)
    style_axis(axes[1, 1], "Validation metrics", "Epoch", "AP (%)")
    axes[1, 1].legend(frameon=False, fontsize=9)
    for ax in axes[1]:
        ax.set_xticks(epoch)
    save_figure(fig, "training_curves")
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for key, color, label in (("train_pose_loss", TEAL, "Training"), ("val_pose_loss", BLUE, "Validation")):
        ax.plot(epoch, [float(row[key]) for row in epochs], "o-", color=color, label=label)
    style_axis(ax, "Pose heatmap loss by epoch", "Epoch", "Weighted MSE")
    ax.legend(frameon=False)
    ax.set_xticks(epoch)
    save_figure(fig, "pose_loss_curves")


def raw_rgb(tensor):
    return np.clip(tensor.float().cpu().numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)


def feature_panels(image, details, title, name):
    conv = np.sqrt(np.square(details["conv"][0]).mean(0))
    gate = details["gate"][0].mean(-1)
    attention = details["cross_attention"][0]
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), layout="constrained")
    axes = list(axes.flat)
    axes[0].imshow(image)
    axes[0].set_title("RGB at model input")
    image1 = axes[1].imshow(conv, cmap="magma")
    axes[1].set_title("Convolution RMS across channels")
    fig.colorbar(image1, ax=axes[1], shrink=0.67)
    image2 = axes[2].imshow(gate, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("Mean CNN gate across channels")
    fig.colorbar(image2, ax=axes[2], shrink=0.67)
    for ax, label, weights in zip(axes[3:], FEATURES, attention):
        resized = cv2.resize(weights, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        ax.imshow(image)
        ax.imshow(resized / weights.mean(), cmap="inferno", alpha=0.58, vmin=0, vmax=3)
        ax.set_title(label + " query")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=15, color=INK, weight="bold")
    fig.supxlabel("Query overlays show attention relative to uniform mass per site. The display scale is 0 to 3.", color=MUTED)
    save_figure(fig, name)


def detection_figure(items, predictions, keys, cal):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), layout="constrained")
    for row, (name, index) in enumerate(keys):
        item = items[name][index]
        result = predictions[name][index]
        rgb = cv2.cvtColor(cv2.imread(str(v3.DATA / item["file"])), cv2.COLOR_BGR2RGB)
        a, b = axes[row]
        for ax in (a, b):
            ax.imshow(rgb)
            ax.axis("off")
        a.set_title(("WildBox DA-test" if name == "wb" else "AP-10K test") + " RGB", loc="left", color=INK)
        threshold = cal["score_thresholds"][name]
        keep = np.flatnonzero(result["scores"] >= threshold)[:12]
        for i in keep:
            x0, y0, x1, y1 = result["boxes"][i]
            species = int(result["probs"][i].argmax())
            valid = species != v3.BG and result["probs"][i, species] >= cal["unknown_threshold"]
            label = v3.FINE[species] if valid else "Unknown"
            b.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="#5aeee6", linewidth=1.35))
            b.text(x0, y0, f"{label} {result['scores'][i]:.2f}", color=INK, fontsize=8, va="bottom",
                   bbox={"facecolor": "#d2fff7", "edgecolor": "none", "pad": 1.5, "alpha": 0.9})
        b.set_title(f"Prediction at cutoff {threshold:.3f}  ·  {len(keep)} displayed", loc="left", color=INK)
    save_figure(fig, "test_detections")


def pose_figure(dataset, dest):
    saved = read_json(dest / "pred_pose.json")
    item = next(inst for inst in dataset.instances if inst["num_keypoints"] > 0)
    image = dataset.get_image(item["image_id"])
    ground = np.array(item["keypoints"], np.float32).reshape(-1, 3)
    pred = np.array(saved["coords"][str(item["id"])], np.float32)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4), layout="constrained")
    images = (image, draw_pose(image, ground[:, :2], ground[:, 2]), draw_pose(image, pred))
    for ax, img, title in zip(axes, images, ("Original image", "Annotated keypoints", "Predicted keypoints")):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title, loc="left", color=INK)
    fig.suptitle(f"AP-10K rhino {item['image_id']}  ·  Pose estimated from a padded reference box", color=INK)
    save_figure(fig, "test_keypoints")


def visualise_test(model, cfg, items, predictions, pose_dataset, cal, dest):
    FIGURES.mkdir(parents=True, exist_ok=True)
    wb_rhinos = [i for i, row in enumerate(items["wb"]) if any(box["label"] == "Rhinoceros" for box in row["boxes"])]
    ap_rhino = next(i for i, row in enumerate(items["ap"]) if any(box["label"] == "Rhinoceros" for box in row["boxes"]))
    pose_indices = [i for i, ann in enumerate(pose_dataset.instances) if ann["num_keypoints"] > 0]
    sources = {
        "detector": (det_data(cfg, [items["wb"][j] for j in wb_rhinos]), list(range(len(wb_rhinos)))),
        "pose": (pose_dataset, pose_indices),
    }
    output, gates = {}, {}
    query_cos = cosine(model.backbone.queries).detach().cpu().numpy()
    for task, (ds, eligible) in sources.items():
        sample_indices = [eligible[j] for j in np.linspace(0, len(eligible) - 1, num=min(12, len(eligible)), dtype=int)]
        conditioned, final, gate_values, mean_maps, identifiers = [], [], [], [], []
        for j, index in enumerate(sample_indices):
            sample = ds[index]
            tensor = sample["img"]
            with amp():
                _, diag = model.backbone(tensor.unsqueeze(0).cuda(), diagnostics=True)
            identifiers.append(ds.items[index]["file"] if task == "detector" else int(sample["ann_id"]))
            gate = diag["gate"][0].float().cpu().numpy()
            gate_values.append(gate.ravel())
            mean_maps.append(gate.mean(-1))
            conditioned.append(cosine(diag["conditioned"])[0].cpu().numpy())
            final.append(cosine(diag["feature_out"])[0].cpu().numpy())
            if j == 0:
                arrays = {key: diag[key].float().cpu().numpy() for key in ("conv", "gate", "cross_attention", "conditioned", "feature_out")}
                np.savez_compressed(dest / f"features_{task}.npz", rgb=raw_rgb(tensor), **arrays)
                feature_panels(raw_rgb(tensor), arrays, "WildBox test input" if task == "detector" else "AP-10K rhino test crop",
                               f"features_{task}")
        arr = np.concatenate(gate_values)
        counts, edges = np.histogram(arr, bins=40, range=(0.0, 1.0))
        gates[task] = (counts / counts.sum(), edges)
        conditioned_cos, final_cos = np.mean(conditioned, 0), np.mean(final, 0)
        upper = np.triu_indices(len(FEATURES), k=1)
        final_pairs = np.stack(final)[:, upper[0], upper[1]]
        output[task] = {
            "samples": identifiers, "gate_mean": float(arr.mean()), "gate_std": float(arr.std()),
            "gate_percentiles_01_05_50_95_99": np.percentile(arr, [1, 5, 50, 95, 99]).tolist(),
            "gate_mean_spatial_map_first_last_abs_delta": float(np.abs(mean_maps[0] - mean_maps[-1]).mean()),
            "gate_histogram_counts": counts.tolist(), "gate_histogram_edges": edges.tolist(),
            "conditioned_cosine_mean": conditioned_cos.tolist(), "final_cosine_mean": final_cos.tolist(),
            "conditioned_mean_off_diagonal": float(conditioned_cos[upper].mean()),
            "final_mean_off_diagonal": float(final_cos[upper].mean()),
            "final_cosine_fraction_above_0_95": float((final_pairs > 0.95).mean()),
        }
    output["learned_query_cosine"] = query_cos.tolist()
    output["query_mean_off_diagonal"] = float(query_cos[np.triu_indices(len(FEATURES), k=1)].mean())
    write_json(dest / "feature_diagnostics.json", output)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), layout="constrained")
    names = ("Head", "Feeding", "Posture", "Context", "Appearance")
    matrices = (query_cos, np.asarray(output["detector"]["final_cosine_mean"]),
                np.asarray(output["pose"]["final_cosine_mean"]))
    for ax, mat, title in zip(axes, matrices, ("Learned queries", "WildBox output tokens", "AP-10K pose output tokens")):
        image = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(5), names, rotation=37, ha="right", fontsize=9)
        ax.set_yticks(range(5), names, fontsize=9)
        ax.set_title(title, color=INK, fontsize=11)
        for y, x in np.ndindex(5, 5):
            ax.text(x, y, f"{mat[y, x]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(mat[y, x]) > 0.74 else INK)
    fig.colorbar(image, ax=axes, shrink=0.72, label="Cosine similarity")
    save_figure(fig, "query_cosine")
    fig, ax = plt.subplots(figsize=(7.7, 4), layout="constrained")
    for (task, (hist, edges)), color in zip(gates.items(), (BLUE, RUST)):
        ax.stairs(hist * 100, edges, color=color, lw=1.6, label="WildBox" if task == "detector" else "AP-10K pose")
    style_axis(ax, "RGB–CNN fusion gate on test samples", "Weight applied to CNN branch", "Values per bin (%)")
    ax.legend(frameon=False)
    save_figure(fig, "fusion_gate_distribution")
    detection_figure(items, predictions, (("wb", wb_rhinos[0]), ("ap", ap_rhino)), cal)
    pose_figure(pose_dataset, dest)
    return output


if __name__ == "__main__":
    architecture(read_json(OUT / "FROZEN_CONFIG.json"))
    if (OUT / "TRAIN_DONE.json").exists():
        training_curves()
