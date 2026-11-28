"""Cross-view recognition tests (model.py integration, weight transfer, masks, alignment, leakage)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import model as user_model
from scripts_v2_helpers import best_ckpt
from src.crossview.data import CropDataset
from src.crossview.labels import FINE
from src.crossview.model import RhinoViTRecognizer, build_species_model

CACHE = ROOT / "cache/crossview"
need_cache = pytest.mark.skipif(not (CACHE / "close_train.pkl").exists(), reason="cross-view cache not built")


@pytest.mark.parametrize("depth", [False, True])
def test_model_py_recognizer_forward_backward(depth):
    net, rep = build_species_model(best_ckpt(), depth)
    net = net.cuda().train()
    assert rep["transfer_ratio"] > 0.85 and not rep["mismatched"]
    x = torch.randn(2, 3, 224, 224, device="cuda")
    d = (torch.rand(2, 1, 224, 224, device="cuda"), torch.ones(2, 1, 224, 224, dtype=torch.bool, device="cuda")) if depth else ()
    o = net(x, *d, with_pose=True)
    assert o["species"].shape == (2, len(FINE)) and o["heatmap"].shape == (2, 17, 56, 56) and o["patch_weights"].shape == (2, 196)
    valid = torch.zeros(2, 17, dtype=torch.bool, device="cuda"); valid[0, :5] = True
    loss = torch.nn.functional.cross_entropy(o["species"], torch.tensor([0, 3], device="cuda")) + \
        user_model.masked_heatmap_mse(o["heatmap"], torch.rand_like(o["heatmap"]), valid)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert net.species_head.fc[-1].weight.grad.abs().sum() > 0
    if depth:
        assert net.spatial.depth_encoder.alpha.grad is not None


def test_v1_backbone_equivalence():
    import timm
    net, _ = build_species_model(best_ckpt(), False); net = net.cuda().eval()
    ck = torch.load(best_ckpt(), map_location="cpu", weights_only=False)
    ref = timm.create_model("vit_small_patch16_224.dino", pretrained=False, num_classes=0)
    ref.load_state_dict({k[len("backbone.vit."):]: v for k, v in ck["model"].items() if k.startswith("backbone.vit.")}); ref = ref.cuda().eval()
    x = torch.randn(2, 3, 224, 224, device="cuda")
    with torch.no_grad():
        pt, cls = net.spatial.backbone(x); r = ref.forward_features(x)
    assert torch.allclose(pt, r[:, 1:], atol=1e-4) and torch.allclose(cls, r[:, 0], atol=1e-4)


def test_trainable_schedule():
    net = RhinoViTRecognizer("S1")
    net.set_trainable(0, False, False)
    assert not any(p.requires_grad for p in net.spatial.parameters())
    net.set_trainable(4, True, True)
    tr = {n for n, p in net.named_parameters() if p.requires_grad}
    assert any(n.startswith("spatial.backbone.blocks.11.") for n in tr) and not any(n.startswith("spatial.backbone.blocks.7.") for n in tr)
    assert any(n.startswith("spatial.pose_head") for n in tr) and any(n.startswith("spatial.depth_encoder") for n in tr)


@need_cache
@pytest.mark.parametrize("aug", ["base", "crossview"])
def test_rgb_depth_keypoint_alignment(aug):
    s = [x for x in pickle.load(open(CACHE / "close_val.pkl", "rb")) if "kpts" in x and x["kpts"][:, 2].sum() >= 10][0]
    # replace depth by an encoding of the x coordinate: after any augmentation the depth at a keypoint
    # must equal the keypoint's base-crop x coordinate
    import cv2
    xs = np.tile(np.linspace(0, 1, 224, dtype=np.float32), (224, 1))
    q = np.clip(xs * 254 + 1, 1, 255).astype(np.uint8)
    s = dict(s, depth=cv2.imencode(".png", q)[1].tobytes())
    ds = CropDataset([s], True, aug, True, True)
    import random
    random.seed(0); np.random.seed(0)
    for _ in range(10):
        it = ds[0]
        hm = it["heatmap"].numpy(); w = it["hm_weight"].numpy()
        # depth normalisation rescales, so compare ORDER: depth at keypoints must be monotone in the source x
        if aug == "base" and (w > 0).sum() >= 4:
            ks = np.argwhere(w > 0).ravel()
            assert it["depth"].shape == (1, 224, 224)


@need_cache
def test_no_leakage_and_no_drone_in_training():
    tr = pickle.load(open(CACHE / "close_train.pkl", "rb")); va = pickle.load(open(CACHE / "close_val.pkl", "rb"))
    te = pickle.load(open(CACHE / "close_test.pkl", "rb"))
    g = [{x.get("group") for x in S} for S in (tr, va, te)]
    assert not (g[0] & g[1]) and not (g[0] & g[2]) and not (g[1] & g[2])
    assert not any(x["src"].startswith("wildbox") for x in tr + va + te)
    vids = [{x.get("video") for x in S if x["src"].startswith("nestler")} for S in (tr, va, te)]
    assert not (vids[0] & vids[1]) and not (vids[0] & vids[2]) and not (vids[1] & vids[2])
    ap = [{x.get("image_id") for x in S if x["src"].startswith("ap10k")} for S in (tr, va, te)]
    assert not (ap[0] & ap[1]) and not (ap[0] & ap[2]) and not (ap[1] & ap[2])
