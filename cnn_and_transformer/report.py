"""Validate the completed run and render the English research deliverables."""
import csv
import math
import random

import numpy as np

from common import OUT, pose_data, read_json, sha256, write_json
from model import FEATURES, ROOT, v3
from plots import architecture, training_curves
from src.data.transforms import affine_points, invert_affine


def rows(name):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def pct(x):
    return f"{100 * x:.2f}%" if x is not None and x >= 0 else "n/a"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(cfg, train, test, source, steps, epochs):
    spec = cfg["training"]
    require(len(steps) == train["updates"] == source["total_updates"], "Update counts differ")
    require([int(row["update"]) for row in steps] == list(range(1, len(steps) + 1)), "Noncontiguous update log")
    require(len(epochs) == spec["epochs"] == train["epoch"], "Incomplete epoch log")
    require(all(math.isfinite(float(value)) for row in steps + epochs for value in row.values()), "Non-finite training log")
    require(sum(int(row["batch"]) for row in steps) == sum(spec["images_per_epoch"].values()) * len(epochs),
            "Training exposure count differs from frozen configuration")
    chosen = max(epochs, key=lambda row: float(row["val_wb_ap"]))
    require(int(chosen["epoch"]) == train["best_epoch"] == test["best_epoch"], "Best epoch differs from validation criterion")
    require(train["master_dtypes"] == train["optimizer_dtypes"] == ["torch.float32"], "Unexpected checkpoint precision")
    checkpoint = {p: sha256(OUT / "checkpoints" / p) for p in ("best.pth", "last.pth")}
    require(checkpoint == train["checkpoint_sha256"] and checkpoint["best.pth"] == test["checkpoint_sha256"],
            "Best or last checkpoint checksum mismatch")
    for p, expected in source["source_sha256"].items():
        require(sha256(ROOT.parent / p) == expected, f"Source changed after config freeze: {p}")
    for record in source["initialisation"].values():
        require(sha256(ROOT.parent / record["path"]) == record["sha256"], "Initial task weights changed")
    for filename in ("rhinovit_v3.py", "rhinovit_v1_model.py"):
        require(sha256(ROOT / "v3_reference" / filename) == sha256(ROOT.parent / "rhinovit_v3" / filename),
                f"Upstream reference {filename} differs from its isolated copy")
    require(all(value == 0 for value in test["cross_split_overlaps"].values()), "Cross-split identity overlap")
    for group, record in test["detection"].items():
        require(sha256(v3.MAN / f"{group}_test.json") == record["manifest_sha256"], "Test manifest changed")
        with np.load(OUT / "test" / f"pred_{group}_test.npz") as preds:
            require(len(preds["n"]) == record["images"], "Missing detection test images")
            require(preds["n"].sum() == len(preds["scores"]) == len(preds["boxes"]) == len(preds["probs"]),
                    "Detection prediction arrays differ in length")
            require(all(np.isfinite(preds[key]).all() for key in ("boxes", "scores", "probs")), "Non-finite predictions")
    pose = pose_data(cfg, "test")
    pose_pred = read_json(OUT / "test" / "pred_pose.json")
    require(len(pose_pred["coords"]) == len(pose) == test["pose"]["instances"], "Missing pose instances")
    sample = pose[0]
    points = np.array(pose.instances[0]["keypoints"], np.float64).reshape(-1, 3)[:, :2]
    affine = sample["M"].numpy()
    reconstructed = affine_points(sample["kpts_crop"].numpy(), invert_affine(affine))
    affine_error = float(np.abs(reconstructed - points).max())
    require(affine_error < 0.002, "Pose crop coordinate round trip failed")
    paths = {name: set() for name in spec["images_per_epoch"]}
    train_sets = {name: v3.manifest(name + "_train") for name in paths}
    for epoch in range(len(epochs)):
        rng = random.Random(cfg["seed"] * 1000 + epoch)
        for name, items in train_sets.items():
            paths[name].update(item["file"] for item in rng.sample(items, spec["images_per_epoch"][name]))
    result = {"status": "passed", "updates": len(steps), "epochs": len(epochs), "best_epoch": train["best_epoch"],
              "checkpoint_sha256": checkpoint, "pose_affine_roundtrip_max_abs_px": affine_error,
              "distinct_training_detector_images": {name: len(files) for name, files in paths.items()},
              "detector_image_exposures": sum(int(row["batch"]) for row in steps),
              "pose_crop_exposures": len(steps) * spec["pose_batch"]}
    write_json(OUT / "VERIFIED.json", result)
    return result


def write_method(cfg):
    h, w = cfg["detection"]["canvas"]
    n = h * w // 4
    text = f"""## Architecture and Methodology

The Image and Feature Driven RhinoViT encodes normalised RGB with one 64-channel convolution of kernel size 3 × 3, stride two and padding one. The convolution output is flattened into spatial tokens. The parallel RGB path samples the input at the same kernel centres, `(2i, 2j)`, and linearly projects each RGB triplet to 64 dimensions. A sigmoid gate computed from the concatenated branch outputs assigns complementary weights to the CNN and RGB tokens. A separable two-dimensional sinusoidal encoding marks each spatial site.

Five independently parameterised queries read the image tokens through four-head cross-attention. A query residual and layer normalisation produce five image-conditioned feature tokens. The two pre-normalised Transformer blocks jointly process these tokens and the entire image lattice using unmasked global self-attention and linear Q, K and V projections. The {w} × {h} detector canvas contributes {n:,} spatial tokens. A 224 × 224 pose crop contributes 12,544 spatial tokens. The five additional tokens can influence task predictions through their interactions with spatial tokens in either direction.

The image portion of the joint output returns to its two-dimensional grid. Fixed 8 × 8 average pooling and a linear 64-to-384 channel projection provide stride-16 input to the inherited heads. Full-frame detection uses the RhinoViT V3 pyramid, dense proposal head, region decoder and species head. The AP-10K pose path applies the original 17-keypoint heatmap head to RGB crops defined by a 1.25× padded reference box. The pose coordinates follow the same affine transform as the crop and are restored to the original image after heatmap decoding. Species, detection boxes and available AP-10K keypoints supply supervision. The query names describe design intent.

One optimisation schedule updates the encoder and both head paths. Each update adds the original visibility-weighted AP-10K heatmap loss to the microbatch-weighted V3 detection and species objective. Compatible task heads are initialised from the available RhinoViT checkpoints and updated during training. BF16 autocast runs on an RTX 5080 Laptop GPU with FP32 model parameters and AdamW state. Fused PyTorch SDPA and activation checkpointing keep the complete spatial lattice in each joint attention block. WildBox validation box AP selects the best checkpoint. Evaluation uses the held-out WildBox DA-test and AP-10K split-1 lists and the inherited AP-10K rhino OKS protocol.
"""
    (ROOT / "ARCHITECTURE_AND_METHODOLOGY.md").write_text(text, encoding="utf-8")


def write_report(cfg, train, test, source, checks, steps, epochs, verified):
    spec = cfg["training"]
    h, w = cfg["detection"]["canvas"]
    n = h * w // 4
    full = next(row for row in checks["checks"] if row["canvas"] == [544, 960] and row["batch"] == 4)
    formal = next(row for row in checks["checks"] if row["canvas"] == [h, w] and row["batch"] == 4)
    ops = next(row["ops"] for row in checks["checks"] if row["canvas"] == [h, w] and row["batch"] == 1)
    frozen_s = (OUT / "TRAIN_DONE.json").stat().st_mtime - (OUT / "FROZEN_CONFIG.json").stat().st_mtime
    d, a, p = test["detection"]["wb"], test["detection"]["ap"], test["pose"]
    kpt_conf = p["instances"]
    diag = test["diagnostics"]
    warmest = max((float(row["grad_global"]) for row in steps))
    cover = max(epochs, key=lambda row: float(row["val_wb_ap"]))
    before, after = epochs[0], epochs[-1]
    parts = [f"""# Image and Feature Driven Single-Convolution RhinoViT

A single formal training run completed {len(epochs)} epochs and {len(steps):,} optimiser updates. The held-out WildBox and AP-10K lists contained {d['images']:,} and {a['images']:,} detector images. On the selected checkpoint, class-agnostic box AP was {pct(d['class_agnostic']['AP50:95'])} on WildBox DA-test and {pct(a['class_agnostic']['AP50:95'])} on AP-10K test. Rhino keypoint OKS AP under the reference-box protocol was {pct(p['AP'])} over {kpt_conf} test instances.

## 1. Research Motivation

RhinoViT V3 originally used a patch-embedded ViT backbone with separate prediction heads for spatial detection and species. This experiment tests whether image tokens generated by one shallow convolution can support these tasks and AP-10K keypoint prediction while carrying an explicit RGB path and five image-conditioned feature tokens. The encoder is shared across the two task paths.

## 2. RhinoViT Visual Feature Objectives

| Query | Intended image information | Relevant existing supervision |
|---|---|---|
| Head structure | Horn, nose and ear geometry, head orientation | AP-10K eye, nose and neck keypoints |
| Feeding | Head height, mouth position and interaction with vegetation | Pose geometry can be related to this objective in future work |
| Body posture | Limb placement, torso direction and head-to-body geometry | AP-10K limb, neck and tail-root keypoints |
| Environment | Ground, vegetation, foreground and occlusion context | Context visible in full frames and padded crops |
| Appearance | Body colour, texture, silhouette, illumination and mud | RGB and species supervision |

The V3 RGB detector provides region tokens for detection and species. Its region-token decoder operates within the inherited detection path. The audited V3 RGB encoder exposes no independent inference-time measurements of the five categories. The original keypoints supervise the heatmap output and remain outside the encoder input. Horn and ear positions, feeding, environmental categories and body colour would need dedicated annotations to establish query semantics.

## 3. Single-Convolution Spatial Encoding

For normalised RGB $I \\in \\mathbb{{R}}^{{B \\times 3 \\times H \\times W}}$, the encoder computes $F=\\operatorname{{Conv}}_{{3\\times3,s=2,p=1}}(I)$ with 64 output channels and a learned bias. The output has grid $h=H/2$, $w=W/2$ for the even configured dimensions. The encoder flattens this grid in row-major order and transposes the channel axis to form $X_{{cnn}}$ with shape $B \\times N \\times 64$, where $N=hw$. All $N$ sites are retained through the joint encoder.

## 4. Original RGB Information Preservation

The RGB branch samples $I_{{:,:,2i,2j}}$ for all valid $i,j$ and applies a learned $3 \\to 64$ linear projection. These centres match the convolution sampling grid when kernel size is three and padding is one. Both branches receive the same ImageNet-normalised RGB. Their token indices have one-to-one correspondence. The fixed sampling operation has zero learned parameters.

## 5. Dynamic Image–Feature Fusion

The per-image, per-site and per-channel gate is

$$G=\\sigma(W_g[X_{{cnn}};X_{{rgb}}]+b_g),\\quad X_{{image}}=G\\odot X_{{cnn}}+(1-G)\\odot X_{{rgb}}+P_{{2D}}.$$

The 2D encoding concatenates sine and cosine terms for the row and column indices. Each axis uses 16 angular frequencies $10000^{{-j/16}}$, $0 \\le j < 16$. The quantity $G$ measures the contribution weight of the CNN branch at the fusion operation. The projected RGB contribution uses $1-G$.

## 6. Image-Conditioned Feature Queries

The trainable seed matrix $S$ has five 64-dimensional rows. For each of four attention heads with key width 16, the query is projected from $S$ and the keys and values from $X_{{image}}$. The heads are concatenated and linearly projected. The residual update is $S_{{image}}=\\operatorname{{LN}}(S+\\operatorname{{MHA}}(S,X_{{image}},X_{{image}}))$. Each image supplies the keys and values that condition its feature tokens. The diagnostic figure computes only the five query-to-image attention rows.

## 7. Joint Image–Feature Attention

The two global attention blocks process $Z_0=[X_{{image}};S_{{image}}]$. Each block uses separate linear $Q$, $K$, $V$ and output projections, pre-normalisation, residual connections and a 64–256–64 GELU feed-forward network. Attention covers all image-to-image, image-to-feature, feature-to-image and feature-to-feature pairs with a shared softmax over the full sequence. Both branches of the joint representation continue through both blocks. The output's five feature rows are retained for diagnostics. The V3 region decoder uses its own inherited proposal mask downstream of this encoder.

## 8. Mathematical Formulation

With $A(Y)=\\operatorname{{MHA}}(Y,Y,Y)$, each joint block computes

$$U_\\ell=Z_\\ell+A(\\operatorname{{LN}}_1(Z_\\ell)),\\qquad Z_{{\\ell+1}}=U_\\ell+\\operatorname{{FFN}}(\\operatorname{{LN}}_2(U_\\ell)).$$

Multi-head attention applies $\\operatorname{{softmax}}(QK^\\mathsf{{T}}/\\sqrt{{16}})V$ per head. The implementation uses exact fused SDPA for these operations. A final layer normalisation precedes the image/feature split. The image output reshapes to $B\\times64\\times h\\times w$. Spatial pooling over disjoint 8 × 8 cells on this lattice creates the original stride-16 head grid and a linear map projects the channels from 64 to 384. The two head paths receive the resulting grid. The 17-channel pose heatmap has spatial size 56 × 56.

| Shape per image | Detection | Pose |
|---|---:|---:|
| RGB input | 3 × {h} × {w} | 3 × 224 × 224 |
| Convolution | 64 × {h//2} × {w//2} | 64 × 112 × 112 |
| CNN, RGB and fusion gate sequences | {n:,} × 64 | 12,544 × 64 |
| Image-conditioned queries | 5 × 64 | 5 × 64 |
| Joint sequence | {n+5:,} × 64 | 12,549 × 64 |
| Head input | 384 × {h//16} × {w//16} | 384 × 14 × 14 |

![Model architecture](figures/architecture.png)

[Architecture SVG](figures/architecture.svg) · [Architecture and Methodology subsection](ARCHITECTURE_AND_METHODOLOGY.md)

## 9. End-to-End Gradient Optimisation

One update adds the detector and pose objectives. In terms of detector microbatches $B_i$ and a pose crop batch $P$,

$$L=\\sum_i \\frac{{|B_i|}}{{\\sum_j|B_j|}}L_{{V3}}(B_i)+L_{{pose}}(P).$$

The V3 terms use the inherited focal and box losses, Hungarian assignment, region-level classification and the original loss weights. The pose term is 0.5 times the mean squared heatmap error with per-keypoint visibility weights, using the existing Gaussian target and decode rules. The optimiser updates both task heads, all fusion parameters, the five learned rows of $S$ and the Transformer. Query gradients reach the task objectives through their influence on the spatial tokens. All recorded gradient norms here precede the global norm clip of 1.0. The largest global norm was {warmest:.3f}.

| Module or query | Median update gradient norm | Updates with positive norm |
|---|---:|---:|
"""]
    for key in ("conv", "rgb", "gate", "cross", "joint", "readout", *FEATURES, "pose_head"):
        grad = np.array([float(row["grad_" + key]) for row in steps])
        parts.append(f"| {key} | {np.median(grad):.6g} | {(grad > 0).sum():,}/{len(grad):,} |\n")
    parts.append(f"""
## 10. Computational Complexity

The dominant work of one joint block is $2L^2D+4LD^2+2LDM$ multiply–accumulates, where $L=N+5$, $D=64$ and $M=256$. The terms account for attention products, attention projections and FFN projections. The cross stage adds attention work proportional to $5ND$ plus the query, key, value and output projections. Fused SDPA avoids an explicit $L\\times L$ tensor in the training code. Profiling observed `{ops[-1]}`. Joint block activation checkpointing recomputes blocks during backpropagation.

The measured full-size preflight at 960 × 544 used 130,565 joint tokens and reached {full['peak_train_allocated_mib']:,.1f} MiB allocated with a batch of four. Its checked forward/backward time was {full['det_fwd_backward_s']/4:.3f} s per image. The corresponding 384 × 224 check was {formal['det_fwd_backward_s']/4:.3f} s per image. These checks include the inherited detector heads and start-up effects. The formal run used the smaller frame to bound computation time.

| Inference path | GMACs per image | GPU forward median / p95 | End-to-end median | Peak allocated |
|---|---:|---:|---:|---:|
""")
    for name, timing in test["timing_and_macs"].items():
        parts.append(f"| {name} | {timing['macs']['total'] / 1e9:.3f} | {timing['forward_ms_median']:.2f} / "
                     f"{timing['forward_ms_p95']:.2f} ms | {timing['end_to_end_ms_median']:.2f} ms | "
                     f"{timing['gpu_peak_allocated_mib']:.1f} MiB |\n")
    parts.append(f"""
The MAC count covers convolution, transposed convolution, linear projections and attention products, including the inherited detector's species pooling. Scalar nonlinearities, normalisation, pooling, NMS and image I/O are omitted from MAC totals. GPU time is measured with CUDA events, five warm-up calls and 20 batch-one forward calls. Detector GPU forward includes spatial boxes and region queries. End-to-end latency includes image decode, preprocessing, transfer, species postprocessing or pose decoding, measured over 12 calls on one sample per path. These are local timings for the tested hardware and images.

| Parameter group | Count |
|---|---:|
""")
    for name, count in source["parameters"].items():
        parts.append(f"| {name} | {count:,} |\n")
    parts.append(f"""
## 11. Training Methodology

The run used seed {cfg['seed']}, AdamW, {spec['weight_decay']} weight decay, encoder learning rate {spec['lr_encoder']}, head learning rate {spec['lr_heads']}, a {100*spec['warmup_fraction']:.0f}% linear warm-up and cosine decay. The effective detection batch was {spec['effective_detection_batch']} with microbatch {source['microbatch_selected']} and one pose batch of {spec['pose_batch']} per update. The frozen architecture and schedule are recorded in [FROZEN_CONFIG.json](run/FROZEN_CONFIG.json). The model and optimiser states used FP32. The preflight recorded BF16 outputs for the convolution, RGB projection, gate and joint sequence. Geometry, matching, original species logits and pose loss are evaluated in FP32. No loss scaler was used.

The detector used the existing WildBox DA and AP-10K official split-1 manifests and their mapped species labels. Each epoch drew {spec['images_per_epoch']['wb']:,} distinct WildBox and {spec['images_per_epoch']['ap']:,} distinct AP-10K detector images from their respective training sets. Across the run this gave {verified['detector_image_exposures']:,} detector image exposures, with {verified['distinct_training_detector_images']['wb']:,} unique WildBox files and {verified['distinct_training_detector_images']['ap']:,} unique AP-10K files. The {source['pose_train_instances']} annotated rhino instances were visited in reshuffled cycles with the original crop augmentations, for {verified['pose_crop_exposures']:,} pose exposures. Detection retains a full-image letterbox with V3's original jitter policy. The 1.25× square pose crop retains available surrounding context. Inverse affine mapping of the tested crop had maximum round-trip error {verified['pose_affine_roundtrip_max_abs_px']:.3g} pixels.

The new encoder was randomly initialised. The V3 V5 neck, dense head, region decoder, projection and species head were loaded from `rhinovit_v3/checkpoints/V5/best.pth`. The heatmap head was loaded from `checkpoints/rhinovit/seed123/best.pth`. The source checkpoints and reused tensors are documented in [training_manifest.json](run/training_manifest.json). All heads were updated. Training-loop time was {train['train_s']/60:.2f} minutes and per-epoch validation totalled {train['val_s']/60:.2f} minutes. Elapsed time from config freeze to completion was {frozen_s/60:.2f} minutes. Peak training allocation was {train['peak_train_mib']:,.1f} MiB, with {train['peak_reserved_mib']:,.1f} MiB reserved by PyTorch.

## 12. Experimental Results

WildBox validation box AP selected epoch {train['best_epoch']}, where WildBox box AP was {pct(float(cover['val_wb_ap']))}, AP-10K validation box AP was {pct(float(cover['val_ap_ap']))}, and AP-10K rhino validation OKS AP was {pct(float(cover['val_pose_oks_ap']))}. Mean detector training loss moved from {float(before['train_det_loss']):.4f} in epoch 1 to {float(after['train_det_loss']):.4f} in epoch {len(epochs)}. Pose validation loss moved from {float(before['val_pose_loss']):.6f} to {float(after['val_pose_loss']):.6f}. Full per-epoch validation and loss are in [epochs.csv](run/epochs.csv).

| Held-out detection set | Images | Annotated boxes | Box AP | Box AP50 | Species-aware mAP | Rhino species AP50 |
|---|---:|---:|---:|---:|---:|---:|
""")
    for name, metric in (("WildBox DA-test", d), ("AP-10K test", a)):
        c, s = metric["class_agnostic"], metric["species_aware"]
        parts.append(f"| {name} | {metric['images']:,} | {metric['boxes']:,} | {pct(c['AP50:95'])} | {pct(c['AP50'])} | "
                     f"{pct(s['mAP50:95_species'])} | {pct(s['per_class_AP50'].get('Rhinoceros'))} |\n")
    parts.append("\n| Held-out detection set | Operating threshold | F1 at IoU 0.5 | Species top-1 on matched boxes | Rhino precision | Rhino recall |\n"
                 "|---|---:|---:|---:|---:|---:|\n")
    for name, metric in (("WildBox DA-test", d), ("AP-10K test", a)):
        op = metric["operating_point"]
        parts.append(f"| {name} | {op['threshold']:.3f} | {pct(op['f1'])} | {pct(op['species_top1_accuracy_on_tp'])} | "
                     f"{pct(op['rhino_precision'])} | {pct(op['rhino_recall'])} |\n")
    parts.append(f"""
The test score cutoffs and unknown-species cutoff of {test['thresholds']['unknown_threshold']:.4f} were estimated on the validation lists using the inherited V3 rule. Box AP uses COCO IoU thresholds from 0.50 to 0.95. Species-aware AP uses the V3 label mapping. Class accuracy on matched boxes is conditional on a successful detection.

AP-10K rhino pose test covered {p['instances']} instances in {p['images']} images under the original top-down reference-box protocol. OKS AP was {pct(p['AP'])}, AP50 was {pct(p['AP50'])}, AP75 was {pct(p['AP75'])}, AR was {pct(p['AR'])}, and visibility-weighted heatmap loss was {p['loss']:.6f}. The pose benchmark evaluates coordinates from an available instance box. Automated detection-to-pose performance requires a separate evaluation.

![Training and validation curves](figures/training_curves.png)

[Pose loss curves](figures/pose_loss_curves.png) · [Raw predictions and test metrics](run/test/metrics.json) · [Verification receipt](run/VERIFIED.json)

## 13. Feature Visualisation

The test diagnostics use fixed, evenly spaced manifest indices from rhino-bearing WildBox frames and annotated AP-10K rhino crops. Each row below summarises {len(diag['detector']['samples'])} or {len(diag['pose']['samples'])} samples across all spatial positions and channels. The gate changed across inputs. The average off-diagonal cosine of the learned query seeds was {diag['query_mean_off_diagonal']:.4f}.

| Test diagnostic path | CNN gate mean ± SD | Gate P05 / P95 | Mean-map difference, first vs last | Mean conditioned cosine | Mean output cosine | Output pairs above 0.95 |
|---|---:|---:|---:|---:|---:|---:|
""")
    for name in ("detector", "pose"):
        group = diag[name]
        q = group["gate_percentiles_01_05_50_95_99"]
        parts.append(f"| {name} | {group['gate_mean']:.4f} ± {group['gate_std']:.4f} | {q[1]:.4f} / {q[3]:.4f} | "
                     f"{group['gate_mean_spatial_map_first_last_abs_delta']:.4f} | "
                     f"{group['conditioned_mean_off_diagonal']:.4f} | {group['final_mean_off_diagonal']:.4f} | "
                     f"{pct(group['final_cosine_fraction_above_0_95'])} |\n")
    high_similarity = max(diag[name]["final_cosine_fraction_above_0_95"] for name in ("detector", "pose"))
    feature_text = ("Many final feature-token pairs exceeded cosine 0.95 on the sampled inputs. This indicates strong representational concentration under the current supervision."
                    if high_similarity >= 0.5 else
                    "Fewer than half of final feature-token pairs exceeded cosine 0.95 on either sampled path. This diagnostic quantifies separation on the sampled representations.")
    parts.append(f"""
{feature_text} The heatmaps display query-to-image attention averaged over four heads and normalised to show mass relative to a uniform spatial distribution. Interpretation of their locations as distinct visual semantics would require targeted annotations and evaluation.

![WildBox input, convolution, RGB gate and cross-attention](figures/features_detector.png)

[AP-10K feature panels](figures/features_pose.png) · [Fusion gate histogram](figures/fusion_gate_distribution.png) · [Cosine matrices](figures/query_cosine.png) · [Detection examples](figures/test_detections.png) · [Keypoint examples](figures/test_keypoints.png)

## 14. Limitations and Future Work

The results describe one short schedule, one seed and one formal detector resolution. The detector training draws are subsets of the source training split. The 384 × 224 canvas reduces detail for small animals. Comparisons with published or archived RhinoViT and CvT results would require matched input sizes, optimisation schedules and planned controls. The official splits were retained. This run verified zero exact cross-split overlap in file paths and AP-10K image IDs, and zero WildBox video overlap. The [prior V3 split audit](../rhinovit_v3/reports/SPLIT_CONTAMINATION_AUDIT.md) reported 24 possible AP-10K near-duplicate train–test pairs across the full source manifests using its pHash criterion. The official test score reflects the original protocol.

The five query names encode design objectives and have shared task supervision. The evidence quantifies gradient flow, visual attention, token similarities, detection, species recognition and top-down pose. Behaviour classification, habitat classification, horn and ear localisation, and query-specific semantic roles require corresponding labels. Larger experiments could measure small-object performance at the original canvas and evaluate pose with predicted boxes under a dedicated protocol.
""")
    destination = ROOT / "IMAGE_FEATURE_DRIVEN_TRANSFORMER_REPORT.md"
    destination.write_text("".join(parts), encoding="utf-8")


def main():
    cfg = read_json(OUT / "FROZEN_CONFIG.json")
    train = read_json(OUT / "TRAIN_DONE.json")
    test = read_json(OUT / "test" / "metrics.json")
    source = read_json(OUT / "training_manifest.json")
    preflight = read_json(OUT / "preflight.json")
    step_rows, epoch_rows = rows("steps.csv"), rows("epochs.csv")
    verified = verify(cfg, train, test, source, step_rows, epoch_rows)
    architecture(cfg)
    training_curves()
    write_method(cfg)
    write_report(cfg, train, test, source, preflight, step_rows, epoch_rows, verified)
    print("Verified checkpoints, manifests and prediction counts. English reports and figures written.")


if __name__ == "__main__":
    main()
