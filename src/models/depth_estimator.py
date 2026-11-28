"""Frozen monocular depth estimator (Depth Anything V2 Small, HF transformers).

Output convention: Depth Anything V2 predicts *relative inverse depth*
(disparity-like, affine-invariant): LARGER value = CLOSER to the camera. It is
NOT metric depth and must not be read as physical distance."""
import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class FrozenDepthEstimator:
    def __init__(self, model_id=DEFAULT_MODEL, device="cuda", dtype=torch.float16, revision=None):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id, revision=revision, torch_dtype=dtype)
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device, self.dtype = device, dtype
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.output_convention = "relative_inverse_depth (larger = closer)"

    @torch.no_grad()
    def predict(self, images_rgb):
        """images_rgb: list of HxWx3 uint8 RGB arrays. Returns list of float32 maps
        at each image's original resolution (raw relative inverse depth)."""
        inputs = self.processor(images=images_rgb, return_tensors="pt")
        pv = inputs["pixel_values"].to(self.device, self.dtype)
        pred = self.model(pixel_values=pv).predicted_depth.float()          # [B, h, w]
        outs = []
        for i, im in enumerate(images_rgb):
            H, W = im.shape[:2]
            d = F.interpolate(pred[i:i + 1, None], size=(H, W), mode="bicubic", align_corners=False)[0, 0]
            outs.append(d.cpu().numpy().astype(np.float32))
        return outs
