# RhinoViT V3 - end-to-end ViT detector (no OWLv2)

Independent version of RhinoViT. The original project (`..`) is only read: datasets, the V0 baseline code and the
deployed RhinoViT weights (V5 initialisation). Nothing outside this folder is modified.

| path | content |
|---|---|
| `rhinovit_v3.py` | the whole V3 project: manifests and audits, data loading, model, Hungarian matching, losses, FP16 mixed-precision training, evaluation, V0 baseline, benchmark, figures, report |
| `rhinovit_v1_model.py` | unchanged copy of the project's `model.py` (ViT-S/16 `SpatialBackbone`, `RelativeDepthEncoding`); SHA-256 checked in the audit |
| `docker/` | `Dockerfile`, `requirements.txt` (copies of the project's), `compose.yaml` |
| `data/manifests/` | per-split image lists with ground-truth boxes (built from WildBox / AP-10K annotations) |
| `data/depth_cache/` | Depth Anything V2 maps (V4 only) |
| `configs/` | training configuration of every experiment |
| `checkpoints/<exp>/` | `best.pth`, `last.pth` (model + optimiser + GradScaler), `config.json`, `DONE.json` |
| `runs/<exp>/` | `epochs.csv`, `steps.csv` (complete loss / gradient / loss-scale logs) |
| `results/` | audits, smoke test, predictions, test metrics, V0 baseline, benchmark |
| `figures/` | architecture, curves, ablation, recall by size, success / failure cases |
| `reports/` | `RHINOVIT_V3_TECHNICAL_REPORT.md`, `DATASET_AUDIT.md`, `SPLIT_CONTAMINATION_AUDIT.md` |

Run (inside the project's Docker Compose service `vit`, or `docker/compose.yaml`):

```bash
python rhinovit_v3/rhinovit_v3.py                    # everything, resumable (finished stages are skipped)
python rhinovit_v3/rhinovit_v3.py --mode train --exp V3
python rhinovit_v3/rhinovit_v3.py --mode eval --exp V3
```

Experiments implemented: V0 (OWLv2 + depth + RhinoViT baseline), V1 (ViT + detection head + classification head), V2 (+ region-aware
attention), V3 (+ multi-scale features), V4 (+ depth fusion), V5 (V3 + RhinoViT initialisation), resolution ablations at 1280x720.
Trained in this round (user decision, compute budget): V0 + V5 (RhinoViT initialisation, 960x544) + V5_r1280 (V5 at 1280x720), 12 epochs each.
Training: FP16 mixed precision (FP32 master weights + autocast + GradScaler).
The 23 unfamiliar videos are frozen and are not used anywhere.
