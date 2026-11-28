"""Download the official-TRAIN non-rhino WildBox videos used ONLY for the optional domain-adaptation experiment
(DA-train / DA-val; see prepare_da.py for the selection rule). Pinned to the same revision as all other WildBox files."""
import json, sys, zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/crossview"))
from prepare_da import NONRHINO

wb = ROOT / "datasets/wildbox"
rev = json.load(open(wb / "download_manifest.json"))["revision"]
info = HfApi().dataset_info("3DOMFBK/WildBox", revision=rev, files_metadata=True)
size = {s.rfilename: s.size for s in info.siblings}
got = []
for sp, vids in NONRHINO.items():
    for gv in vids:
        fn = f"{gv}.zip"; group, video = gv.split("/")
        p = hf_hub_download("3DOMFBK/WildBox", fn, repo_type="dataset", revision=rev, local_dir=wb)
        assert Path(p).stat().st_size == size[fn], fn
        tgt = wb / group / video
        if not (tgt / ".extracted_ok").exists():
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None; n = len(z.namelist()); z.extractall(wb / group)
            (tgt / ".extracted_ok").write_text(str(n))
        got.append({"group": group, "video": video, "da_split": sp, "zip_bytes": size[fn]})
        print("wildbox", fn, round(size[fn] / 1e6, 1), "MB", flush=True)
json.dump({"rule": "official-TRAIN non-rhino WildBox videos, used ONLY for the optional domain-adaptation experiment (DA-train / DA-val)",
           "license": "CC-BY-4.0", "revision": rev, "videos": got}, open(wb / "download_manifest_nonrhino_da.json", "w"), indent=1)
print("done", sum(g["zip_bytes"] for g in got) / 1e9, "GB")
