# RhinoViT V1

Top-down rhino pose estimation on AP-10K (category 45) with a pretrained ViT-S/16 and a
**Hybrid Depth-Aware Positional Encoding (HDPE)**:

    Z_i = E_patch(I_i) + E_2D(x_i, y_i) + alpha * E_depth(d_i)

`d_i` is the per-patch mean of a frozen Depth Anything V2 Small *relative inverse depth*
map (normalised per crop to [0,1], 1 = nearest). It is not metric distance.
Full results and limitations: `reports/RHINOVIT_V1_TECHNICAL_REPORT.md`.

## Environment (Docker + PyCharm)

Everything runs in the existing Docker Compose service `vit` (image `rhino-vit:cu128`,
container `rhino-vit`, project mounted at `/workspace`). No local Windows venv is used.

* PyCharm interpreter: *Settings → Python Interpreter → Docker Compose → service `vit`*
  (already configured as `Docker Compose (vit)`; `.idea/misc.xml`).
* Run configurations: create a Python run config with *Script path* = a file in `scripts/`,
  *Working directory* = project root, interpreter = `Docker Compose (vit)`. Set breakpoints
  as usual; PyCharm's debugger attaches inside the container.
* `job_runner` run config (`.idea/runConfigurations/job_runner.xml`) starts
  `tools/job_runner.py` in the container: it executes `jobs/queue/*.sh` one at a time and
  writes `jobs/logs/<job>.log`. It was used to drive training from outside the IDE.
  Stop it with PyCharm's Stop button.
* From a Windows terminal: `docker compose exec vit python scripts/train.py --config configs/rhinovit.yaml --seed 42`
* Dependencies: `requirements.txt` (adds `pycocotools` for OKS AP). After changing it,
  `docker compose build vit` makes the image reproducible; the running container had it
  installed with `pip install "pycocotools>=2.0.8,<3"`.

## Pipeline (run inside the container, from /workspace)

```bash
python scripts/inspect_dataset.py              # stats + GT visualisations -> outputs/dataset
python scripts/generate_depth_cache.py         # Depth Anything V2 Small -> depth_cache/da2_small (FP16)
python -m pytest                               # 33 functional tests (incl. alpha=0 equivalence)
python scripts/run_ablation.py --stage hparam  # val-only HP search on Model A (3 seeds)
python scripts/run_ablation.py --stage alpha_c # val-only choice of Model C's fixed alpha
python scripts/run_ablation.py --stage main    # A/B/C/D + 2 depth controls x 3 seeds
python scripts/evaluate.py --split val
python scripts/evaluate.py --split test --final   # only after outputs/EXPERIMENT_CONFIG_FROZEN.json
python scripts/benchmark.py                    # params, FLOPs/MACs, per-stage + end-to-end latency
python scripts/depth_analysis.py
python scripts/visualise.py
python scripts/make_report_tables.py
```

## Layout

```
configs/      base.yaml + baseline (A) / depth_only (B) / fixed_depth (C) / rhinovit (D) / ctrl_*
src/data      AP-10K loader, aligned RGB/depth/keypoint transforms, keypoint metadata
src/models    vit_backbone (timm ViT-S/16), positional_encoding (HDPE), depth_encoding,
              depth_estimator (frozen DA-V2-S), keypoint_head, rhinovit
src/metrics   heatmap decoding, OKS AP (pycocotools + AP-10K sigmas), per-keypoint errors
scripts/      inspect / depth cache / train / evaluate / benchmark / visualise / ablation
tests/        pytest suite
outputs/      stats, logs, eval CSV/JSON, figures, benchmark
checkpoints/  best.pth per model/seed (git-ignored)
```
