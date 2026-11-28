"""Cross-view experiment data: NESTLER other-species videos (Zenodo 17036940, CC BY 4.0),
WildBox non-rhino drone videos (TEST ONLY; official-val videos of every non-rhino species),
and the OWLv2 open-vocabulary detector weights (HF)."""
import csv, hashlib, json, time, urllib.request, zipfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
ROOT = Path(__file__).resolve().parents[2]
UA = {"User-Agent": "RhinoViT-research/0.3 (academic)"}
rec = json.load(open(ROOT / "datasets/nestler/zenodo_record_17036940.json"))
out = ROOT / "datasets/nestler"; man = {}
for f in rec["files"]:
    if f["key"] not in ("Elephant.zip", "Hippopotamus.zip", "Buffaloes.zip", "Zebra.zip", "Girafe.zip", "Warthog.zip", "Impala.zip", "Topi.zip", "Baboons.zip", "Gorilla.zip"):
        continue
    dst = out / f["key"]
    if not dst.exists() or dst.stat().st_size != f["size"]:
        urllib.request.urlretrieve(f["links"]["self"], dst)
    b = dst.read_bytes(); md5 = hashlib.md5(b).hexdigest()
    assert "md5:" + md5 == f["checksum"], f["key"]
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None; names = z.namelist(); z.extractall(out / "raw")
    man[f["key"]] = {"size": f["size"], "md5": md5, "sha256": hashlib.sha256(b).hexdigest(), "members": names}
    print("nestler", f["key"], len(names), flush=True)
json.dump({"source": "https://zenodo.org/records/17036940", "license": "CC-BY-4.0", "files": man, "downloaded": time.strftime("%FT%T")},
          open(out / "download_manifest_other_species.json", "w"), indent=1)
# ---- WildBox non-rhino, official VAL videos only (pre-defined rule), test-only use
wb = ROOT / "datasets/wildbox"
rows = list(csv.DictReader(open(wb / "metadata/videos.csv")))
sel = [r for r in rows if r["species"] != "rhino" and r["split"] == "val"]
info = HfApi().dataset_info("3DOMFBK/WildBox", files_metadata=True)
size = {s.rfilename: s.size for s in info.siblings}
rev = json.load(open(wb / "download_manifest.json"))["revision"]
got = []
for r in sel:
    fn = f"{r['group']}/{r['video']}.zip"
    p = hf_hub_download("3DOMFBK/WildBox", fn, repo_type="dataset", revision=rev, local_dir=wb)
    assert Path(p).stat().st_size == size[fn]
    tgt = wb / r["group"] / r["video"]
    if not (tgt / ".extracted_ok").exists():
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None; n = len(z.namelist()); z.extractall(wb / r["group"])
        (tgt / ".extracted_ok").write_text(str(n))
    got.append({"group": r["group"], "video": r["video"], "species": r["species"], "n_frames": r["n_frames"], "n_annotations": r["n_annotations"], "zip_bytes": size[fn]})
    print("wildbox", fn, size[fn] / 1e6, "MB", flush=True)
json.dump({"rule": "all official-VAL WildBox videos of non-rhino species; used ONLY as drone-view negative test data", "revision": rev, "videos": got},
          open(wb / "download_manifest_nonrhino_test.json", "w"), indent=1)
# ---- detector weights
from transformers import Owlv2ForObjectDetection, Owlv2Processor
Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble"); Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble")
print("owlv2 ok")
