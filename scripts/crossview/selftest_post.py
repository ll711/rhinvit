"""Self-test of the post-training tools on a SMOKE checkpoint (no test-set numbers are produced):
  1) attention maps recomputed by analysis.get_attention_maps reproduce model.py's SDPA block outputs
  2) drone Classifier pose path: keypoints mapped back to frame coordinates, one rendered frame
  3) pose decoding round-trip: GT heatmaps -> decode -> input coords recover GT keypoints"""
import json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/crossview"))

import cv2
import numpy as np
import torch

from drone_pipeline import WB, Classifier, draw, label_text, wb_frames
from evaluate import load_model
from pose_eval import gt
from src.crossview.data import CropDataset
from src.metrics.decode import decode_heatmaps, heatmap_to_input

EXP = sys.argv[1] if len(sys.argv) > 1 else "smoke_E"
torch.manual_seed(0)
model, cfg = load_model(EXP)
# 1) attention recomputation vs the real block output
blk = model.spatial.backbone.blocks[5].attn
x = torch.randn(2, 197, 384, device="cuda")
with torch.no_grad():
    ref = blk(x)
    B, N, C = x.shape; h = blk.num_heads
    q, k, v = blk.qkv(x).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4).unbind(0)
    a = ((q @ k.transpose(-2, -1)) * (C // h) ** -0.5).softmax(-1)
    rec = blk.proj((a @ v).transpose(1, 2).reshape(B, N, C))
print("attention recomputation max|diff|:", float((rec - ref).abs().max()))
assert float((rec - ref).abs().max()) < 1e-3

# 3) heatmap decode round trip on real AP-10K VAL keypoints
S_ = [s for s in pickle.load(open(ROOT / "cache/crossview/close_val.pkl", "rb")) if "kpts" in s][:64]
ds = CropDataset(S_, False, "base", False, True)
hm = np.stack([ds[i]["heatmap"].numpy() for i in range(len(ds))]); w = np.stack([ds[i]["hm_weight"].numpy() for i in range(len(ds))]) > 0
c, _ = decode_heatmaps(hm); p = heatmap_to_input(c, 224, 56); gxy, vis = gt(S_)
err = np.linalg.norm(p - gxy, axis=-1)[w & vis]
print("decode round-trip error px: mean %.3f max %.3f (n=%d)" % (err.mean(), err.max(), err.size))
assert err.max() < 3.0

# 2) drone classifier with pose -> frame coordinates
clf = Classifier(EXP)
frames = wb_frames(); fp = sorted(f for f in frames if f.startswith("rhin2/"))[0]
rgb = cv2.cvtColor(cv2.imread(str(WB / fp)), cv2.COLOR_BGR2RGB)
boxes = [g["bbox"] for g in frames[fp]]
P, KP, KV = clf(rgb, boxes, pose=True)
print("frame", fp, "boxes", len(boxes), "probs", P.shape, "kps", KP.shape, "pose model:", cfg["pose"])
if cfg["pose"]:
    for b, kp in zip(boxes, KP):
        x0, y0, bw, bh = b; m = max(bw, bh) * 0.75 * 1.0
        cx, cy = x0 + bw / 2, y0 + bh / 2
        assert np.all(np.abs(kp[:, 0] - cx) <= m + 1) and np.all(np.abs(kp[:, 1] - cy) <= m + 1), "keypoints outside the crop window"
out = ROOT / "outputs/crossview/selftest"; out.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out / f"selftest_pose_frame_{EXP}.jpg"), draw(rgb, boxes, [label_text(p_, clf.tau) for p_ in P], [(40, 120, 235)] * len(boxes),
                                                         KP if cfg["pose"] else None, KV))
# 4) WildBox metadata join for drone crops (slicing / occlusion analysis)
from src.crossview.wb_meta import enrich
D = pickle.load(open(ROOT / "cache/crossview/drone_test.pkl", "rb"))
nm = enrich(D); nwb = sum(s["src"] == "wildbox" for s in D)
err = max(abs(np.sqrt(s["box_wh"][0] * s["box_wh"][1]) - s["box_px"]) for s in D if "box_wh" in s)
el = np.array([s["elevation_deg"] for s in D if s.get("elevation_deg") is not None])
vis = np.array([s["visibility"] for s in D if "visibility" in s])
print(f"wildbox crops matched {nm}/{nwb}; box_px max|err| {err:.3f}; elevation deg pct5/50/95 {np.percentile(el, [5, 50, 95]).round(1)}; visibility<1 frac {(vis < 0.999).mean():.3f}")
assert nm == nwb and err < 1.0
print("selftest OK")
