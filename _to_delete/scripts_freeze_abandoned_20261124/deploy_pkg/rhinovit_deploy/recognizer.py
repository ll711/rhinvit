"""Frozen species recognizer: the project's model.py core (RhinoSpatialModel, unchanged) + SpeciesHead from
src/crossview/model.py, loaded STRICTLY from a release checkpoint (byte-identical copy of the training
checkpoint, SHA-256 verified). Inference only:
    model.eval(); model.requires_grad_(False); all forward passes under torch.inference_mode().
Pre-processing is the exact evaluation path used in every reported experiment (src/crossview/data.py,
CropDataset with train=False): 224-px base crop at 1.5x box padding -> centre view with zoom 1.2 (1.25x
padding), ImageNet normalisation, per-crop robust depth normalisation (depth models only).
"""
import numpy as np
import torch

from src.crossview.data import EVAL_ZOOM, S, CropDataset, center_affine
from src.crossview.labels import COARSE, FINE, FINE_TO_COARSE
from src.crossview.model import RhinoViTRecognizer
from src.metrics.decode import decode_heatmaps, heatmap_to_input

from .release import WEIGHTS, models_config, sha256

F2C = np.array(FINE_TO_COARSE)


class FrozenRecognizer:
    def __init__(self, model_id, device="cuda", verify_checksum=True):
        cfg = models_config()["models"][model_id]
        path = WEIGHTS / cfg["weights"]
        if verify_checksum and sha256(path) != cfg["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {path}: refusing to load a modified checkpoint")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if bool(ck["cfg"]["depth"]) != bool(cfg["uses_depth"]):
            raise RuntimeError("checkpoint/config mismatch (depth)")
        net = RhinoViTRecognizer(cfg["model_py_experiment"])
        net.load_state_dict(ck["model"], strict=True)           # every tensor must match: no silent re-initialisation
        net.eval()
        net.requires_grad_(False)
        self.net = net.to(device)
        self.cfg, self.model_id, self.device = cfg, model_id, device
        self.tau = float(cfg["unknown_threshold"])
        self.uses_depth = bool(cfg["uses_depth"])
        self.pose = bool(cfg["pose_head_trained"])
        dc = net.data_config
        self.mean, self.std = dc["mean"], dc["std"]

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    @torch.inference_mode()
    def predict_samples(self, samples, precision="bf16", batch_size=128, with_pose=None):
        """samples: list of dicts with 'rgb' (JPEG bytes) and 'depth' (PNG bytes or None), as produced by
        rhinovit_deploy.preprocess.encode. Returns probs [N,11] (float32) and, for pose-trained models,
        keypoints [N,17,2] in 224-px model-input coordinates plus heatmap peak values [N,17]."""
        assert precision in ("bf16", "fp32")
        with_pose = self.pose if with_pose is None else with_pose
        ds = CropDataset(samples, False, "base", self.uses_depth, False, self.mean, self.std)
        P, K, V = [], [], []
        for i in range(0, len(ds), batch_size):
            items = [ds[j] for j in range(i, min(len(ds), i + batch_size))]
            img = torch.stack([it["img"] for it in items]).to(self.device, non_blocking=True)
            args = ()
            if self.uses_depth:
                args = (torch.stack([it["depth"] for it in items]).to(self.device), torch.stack([it["depth_valid"] for it in items]).to(self.device))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
                o = self.net(img, *args, with_pose=with_pose)
            P.append(torch.softmax(o["species"].float(), -1).cpu().numpy())
            if with_pose:
                hm = o["heatmap"].float().cpu().numpy()
                c, mv = decode_heatmaps(hm)
                K.append(heatmap_to_input(c, S, hm.shape[-1])); V.append(mv)
        P = np.concatenate(P) if P else np.zeros((0, len(FINE)), np.float32)
        if with_pose and K:
            return P, np.concatenate(K), np.concatenate(V)
        return P, None, None

    def decide(self, probs):
        """Frozen decision rule: fine label = argmax; coarse = sum of fine probabilities;
        'Unknown' when the max fine probability < tau (this model's frozen threshold)."""
        probs = np.asarray(probs)
        k = probs.argmax(1); conf = probs.max(1)
        pc = np.zeros((len(probs), len(COARSE))); np.add.at(pc.T, F2C, probs.T)
        unknown = conf < self.tau
        return [{"species": "Unknown" if u else FINE[i], "top1_species": FINE[i], "confidence": float(c), "unknown": bool(u),
                 "coarse": COARSE[int(pc[n].argmax())], "p_rhino_coarse": float(pc[n, 0])}
                for n, (i, c, u) in enumerate(zip(k, conf, unknown))]


def keypoints_to_frame(kp_input, M_base):
    """Map keypoints from 224-px model-input coordinates back to frame coordinates
    (inverse of the evaluation view and of the base crop)."""
    Me_inv = np.linalg.inv(center_affine(EVAL_ZOOM, 0, 0, 0, False))
    p = np.concatenate([kp_input, np.ones((len(kp_input), 1))], 1) @ Me_inv.T; p = p[:, :2] / p[:, 2:3]
    Mb = np.vstack([M_base, [0, 0, 1]])
    q = np.concatenate([p, np.ones((len(p), 1))], 1) @ np.linalg.inv(Mb).T
    return q[:, :2]
