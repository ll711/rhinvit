# Image and Feature Driven RhinoViT

The experiment uses the existing `rhino-vit:cu128` Docker image and RTX 5080 Laptop GPU. The project tree is mounted read-only at `/workspace` and this experiment directory is mounted writable over `/workspace/cnn_and_transformer`. The run container has networking disabled. Its image dependencies and the local `pycocotools` wheel installation in `.deps/` supply the evaluation runtime.

## Entry points

The configuration is in [config.json](config.json). The original V3 task-head source is copied byte-for-byte into `v3_reference/` because importing it creates a log relative to its own source file. The data and initial weights continue to come from the original project paths. `model.py` defines the new trainable encoder and connects it to the original V3 detection heads and AP-10K pose head.

Run inside the isolated training container from `/workspace`. The completed run's checkpoint and logs remain in `run/`.

From Windows PowerShell, open the experiment container with `docker exec -it rhinovit-singleconv-20261205 sh`.

```bash
python cnn_and_transformer/preflight.py --canvases 544x960 224x384 --batches 1 2 4
python cnn_and_transformer/train.py
python cnn_and_transformer/infer.py
python cnn_and_transformer/report.py
```

`train.py --resume` continues an interrupted run using `last.pth` and the frozen configuration. A completed schedule is detected automatically. The supplied experiment used detector canvas 384 × 224, pose crops of 224 × 224, three epochs and seed 123. `preflight.py` checks memory, shapes, gradient flow and fused attention using training samples without optimizer updates.

The first test invocation produced all raw predictions and metrics before a cosine-plot indexing error. `infer.py --finish-analysis` verified saved outputs against the selected checkpoint and regenerated the test figures. See `run/test.log` for the initial invocation, `run/test_analysis.log` for the recovery and `run/VERIFIED.json` for the final consistency checks.

Standalone inference loads the verified `best.pth`. It accepts a file visible to the container, such as an AP-10K image already under `/workspace/datasets`. With `--bbox X Y W H`, it predicts 17 keypoints in original image coordinates using a padded reference crop. With only `--image`, it returns V3 detection boxes, objectness scores and per-class probabilities.

```bash
python cnn_and_transformer/infer.py --image /workspace/datasets/ap10k/ap-10k/data/000000000102.jpg \
  --output /workspace/cnn_and_transformer/run/example_detection.json
```

## Evidence

| Path | Contents |
|---|---|
| `run/FROZEN_CONFIG.json` | Exact configuration used for training |
| `run/preflight.json` | Real forward/backward checks at both canvases |
| `run/checkpoints/best.pth` | Best model selected using WildBox validation box AP |
| `run/checkpoints/last.pth` | Finish checkpoint with model, FP32 AdamW state, scheduler and RNG state |
| `run/steps.csv`, `run/epochs.csv`, `run/train.log` | Training losses, gradients, validation metrics and console output |
| `run/test/` | Raw held-out predictions, validation thresholds, numerical metrics and diagnostic arrays |
| `figures/` | Model diagram, learning curves, gates, query heatmaps and prediction examples |
| [Research report](IMAGE_FEATURE_DRIVEN_TRANSFORMER_REPORT.md) | English mathematical formulation and experimental results |
| [Architecture and methodology](ARCHITECTURE_AND_METHODOLOGY.md) | English report subsection |
