"""Freeze the experiment configuration before the single test-set evaluation."""
import _bootstrap  # noqa: F401
import datetime
import hashlib
import json

ROOT = _bootstrap.ROOT
files = sorted((ROOT / "configs").glob("*.yaml"))
ck = sorted((ROOT / "checkpoints").glob("*/seed*/best.pth"))
rec = {"frozen_at": datetime.datetime.now().isoformat(),
       "configs": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
       "checkpoints": {str(c.relative_to(ROOT)): c.stat().st_size for c in ck},
       "selection": "best.pth chosen per run by max validation OKS AP; HPs chosen on val (Model A); "
                    "Model C alpha chosen on val; test split never used before this point"}
json.dump(rec, open(ROOT / "outputs/EXPERIMENT_CONFIG_FROZEN.json", "w"), indent=2)
print(json.dumps(rec, indent=1))
