"""Frozen third-party models, loaded ONLY from the release (weights/third_party/, pinned Hugging Face revisions).
The computation is identical to scripts/crossview/prepare.py (Depth, Owl) used in all reported experiments;
only the weight location changed (local folder instead of the Hugging Face cache) and gradients are disabled.

  OWLv2  google/owlv2-base-patch16-ensemble   - class-agnostic animal proposals, text query "a photo of an animal",
                                                fp16 autocast, boxes in the max(H, W) padded square, min side 4 px
  Depth Anything V2 Small (HF port)          - fp16, 518-px height input (width multiple of 14), bicubic in /
                                                bilinear out, per-image 2-98 percentile normalisation to [0, 1]
                                                (relative inverse depth, 1 = near)
"""
import numpy as np
import torch
import torch.nn.functional as F

from .release import WEIGHTS, inference_config


class DepthEstimator:
    def __init__(self, device="cuda"):
        from transformers import AutoModelForDepthEstimation
        path = WEIGHTS / inference_config()["depth"]["local_path"]
        self.m = AutoModelForDepthEstimation.from_pretrained(str(path), torch_dtype=torch.float16, local_files_only=True).to(device).eval()
        self.m.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.device = device

    @torch.inference_mode()
    def __call__(self, rgb):
        H, W = rgb.shape[:2]; h = 518; w = max(14, int(round(W * h / H / 14)) * 14)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, (h, w), mode="bicubic", align_corners=False)
        d = self.m(pixel_values=((x - self.mean) / self.std).half()).predicted_depth.float()
        d = F.interpolate(d[None], (H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        lo, hi = np.percentile(d, [2, 98])
        return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


class Detector:
    def __init__(self, device="cuda"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        cfg = inference_config()["detector"]
        path = str(WEIGHTS / cfg["local_path"])
        self.p = Owlv2Processor.from_pretrained(path, local_files_only=True)
        self.m = Owlv2ForObjectDetection.from_pretrained(path, local_files_only=True).to(device).eval()
        self.m.requires_grad_(False)
        self.q = list(cfg["text_queries"])
        self.default_threshold = float(cfg["score_threshold"])
        self.device = device

    @torch.inference_mode()
    def __call__(self, rgb, thr=None):
        thr = self.default_threshold if thr is None else thr
        H, W = rgb.shape[:2]
        inp = self.p(text=[self.q], images=rgb, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            o = self.m(**inp)
        S = max(H, W)
        r = self.p.post_process_object_detection(o, threshold=thr, target_sizes=torch.tensor([[S, S]], device=self.device))[0]
        bx = r["boxes"].float().cpu().numpy(); sc = r["scores"].float().cpu().numpy()
        bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, W); bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, H)
        return [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]), float(s)] for b, s in zip(bx, sc) if b[2] > b[0] + 4 and b[3] > b[1] + 4]
