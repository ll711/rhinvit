# RhinoViT mixed-precision deployment (`deployments/rhinovit_amp`)

Exported 2026-11-24T18:33:44 on NVIDIA GeForce RTX 5080 Laptop GPU by `run_mixed_precision.py --mode export`. Model E (cross-view augmentation, relative depth, pose head),
source run `P0_E_fp32_s123` (training precision **fp32**, selected by the pre-registered rule: Model E, seed 123; training precision with the highest VALIDATION fine macro-F1 among P0/P1/P2 (tie -> fp32)).

| File | Content |
|---|---|
| `rhinovit_fp32.pth` | FP32 weights only (87.3 MiB) - high-precision reference and fallback |
| `rhinovit_fp16.pth` | NOT released: the FP16 consistency gate failed |
| `config.json` | architecture, input/preprocessing, class mapping, Unknown threshold, SHA-256 of the weights, FP16 gate result, reference metrics |
| `inference.py` | inference wrapper (`model.eval()`, `requires_grad_(False)`, `torch.inference_mode()`) + `--selftest` |
| `golden_io.pt` | 64 preprocessed close-range test crops and the export-time FP32 / FP16 probabilities (self-test) |
| `requirements.txt` | exact package versions of the export environment |
| `SHA256SUMS.txt` | checksums of every file in this folder |

Training checkpoints (FP32 master weights + optimizer + GradScaler) stay in `checkpoints/mixed_precision/P0_E_fp32_s123/` and are not needed for inference:
`best.pth` 87.3 MiB (weights + metadata), `last.pth` 150.8 MiB (full training state).

## FP16 deployment gate: FAIL
FP16 weights are released only if, against FP32 inference of the same checkpoint on close_val, close_test and drone_test, top-1 (fine and coarse)
and Unknown decisions agree on >= 99.9 % of crops, mean |dp| <= 1e-3, max |dp| <= 0.05, all outputs are finite and close-range PCK@0.1 drops by <= 0.005.
Details: `config.json -> fp16_deploy_gate`, `results/mixed_precision/eval/P0_E_fp32_s123/consistency.json`.

## Use
```bash
docker compose exec vit python deployments/rhinovit_amp/inference.py --selftest
```
```python
from deployments.rhinovit_amp.inference import RhinoViT      # or import by path
m = RhinoViT()                       # recommended precision (fp32); RhinoViT('fp32') = reference
img, dep = m.preprocess(crops)       # crops: JPEG/PNG bytes of 224x224 base crops (see config.json -> input)
out = m(img, dep)                    # probs, fine / coarse labels, confidence, Unknown flags, 'Rhinoceros | Confidence: 96.2%'
```
The detector (OWLv2) and the depth model (Depth Anything V2 Small) are loaded from Hugging Face by the project pipeline; see the report for
their precision results. The Unknown threshold (0.6257) is fixed for every precision. No retraining, fine-tuning,
INT8 quantisation or distillation was applied. Results: `reports/RHINOVIT_MIXED_PRECISION_REPORT.md`.
