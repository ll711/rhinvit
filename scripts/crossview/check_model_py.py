"""Check the user's model.py: synthetic smoke test + V1/DINO weight compatibility + numerical equivalence."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch, timm
import model as M
from scripts_v2_helpers import best_ckpt
M.smoke_test()
net = M.create_model("S0", seed=17).cuda().eval()
own = net.state_dict()
print("model.py keys sample:", list(own)[:8], len(own))
ck = torch.load(best_ckpt(), map_location="cpu", weights_only=False)
v1 = {k[len("backbone.vit."):]: v for k, v in ck["model"].items() if k.startswith("backbone.vit.")}
cand = {"backbone." + k: v for k, v in v1.items()}
ok = {k: v for k, v in cand.items() if k in own and own[k].shape == v.shape}
print("v1 backbone tensors:", len(v1), "loadable:", len(ok), "not-in-model.py:", [k for k in cand if k not in own][:10],
      "model.py backbone keys not covered:", [k for k in own if k.startswith("backbone.") and k not in ok])
print("pose head keys:", [k for k in own if k.startswith("pose_head")][:6], "V1 head keys:", [k for k in ck["model"] if k.startswith("head.")][:6])
net.load_state_dict(ok, strict=False)
ref = timm.create_model("vit_small_patch16_224.dino", pretrained=False, num_classes=0).cuda().eval()
ref.load_state_dict(v1, strict=True)
x = torch.randn(2, 3, 224, 224, device="cuda")
with torch.no_grad():
    pt, cls = net.backbone(x); r = ref.forward_features(x)
print("max |diff| patch tokens:", (pt - r[:, 1:]).abs().max().item(), " cls:", (cls - r[:, 0]).abs().max().item())
