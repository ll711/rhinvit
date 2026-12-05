# Semantic Feature Fusion RhinoViT

The isolated project uses the existing RhinoViT repository and `rhino-vit:cu128` image. The Docker experiment container mounts the parent project at `/workspace` read-only. `/workspace/CVT` is writable. The dataset, original detector and pose code, and historic model weights remain reference inputs. Training and benchmark measurements run serially on one RTX 5080 Laptop GPU.

## Reproduce or inspect

Run the commands inside `rhinovit-cvt-20261205` from `/workspace`. The container uses `/workspace:/workspace/CVT:/workspace/cnn_and_transformer/.deps` as `PYTHONPATH` for the existing PyTorch and local COCO evaluation runtime.

```text
python CVT/scripts/train.py
sh CVT/scripts/run_benchmarks.sh
python CVT/scripts/report.py
```

`train.py` continues at the last completed epoch of an unfinished variant and skips completed variants. `run_benchmarks.sh` skips stages whose exit receipts are zero, and the individual benchmark scripts skip completed measured configurations. On Windows, `CVT/scripts/telemetry.ps1` samples GPU and host counters during the stages. It exits on the final verified marker. The final reports use actual raw data and mark failed or budget-limited shape attempts as such.

## Pausing measured work

The benchmark can stop at the next saved configuration or video-run boundary when `benchmarks/PAUSE_REQUEST.json` is present. A pause is recorded separately from a failed test. See `benchmarks/PAUSED.json` for the paused session's completed results and next stage. On resume, archive the pause request and reset the host telemetry stop marker before relaunching the benchmark script. The saved `best.pth` and `last.pth` are independent of benchmark progress.

| Location | Contents |
|---|---|
| `configs/` | Frozen training schedule and documented benchmark protocol |
| `datasets/` | Reused manifest paths and checksums, AP-10K landmark and feature-proxy label files, label audit |
| `models/` | New semantic fusion architecture and isolated copies of the existing task-head and encoder code |
| `experiments/` | A–E training logs, epoch metrics, completed-run receipts and the stopped binary-feature pilot |
| `checkpoints/` | Best and last weights per variant |
| `benchmarks/` | CUDA, image, video, per-module and sustained outputs with raw iteration data, memory summary and sensor telemetry |
| `results/accuracy/` | Independent list predictions, COCO metrics, pose predictions and resolution panel |
| `results/confusion/` | Species confusion matrices including misses, unmatched detections and Unknown decisions |
| `figures/` | Accuracy–speed frontiers, batch and resolution curves, video modes, sustained telemetry |
| [Final research report](reports/FINAL_RESEARCH_REPORT.md) | Design, measured trade-offs and limits of the available semantic labels |

The 224 × 224 batch axis, the 384 × 224 precision axis, and the BF16 batch-one resolution axis are matched single-factor sweeps. The held-out accuracy results use their documented split and input protocols. Cached-depth pose or detector rows are displayed separately from RGB workloads. The video stages use predicted boxes for every evaluated pose crop. The retained target names `head_drop`, `context_rgb`, and `appearance_rgb` refer to measured image and landmark quantities.
