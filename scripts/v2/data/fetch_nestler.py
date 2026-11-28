"""Download NESTLER Rhinoceros.zip (Zenodo 17036940, CC BY 4.0) with MD5 verification."""
import hashlib, json, sys, urllib.request, zipfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "datasets/nestler"; OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "RhinoViT-research/0.2 (academic; University of Bristol MSc project)"}
rec = json.load(urllib.request.urlopen(urllib.request.Request("https://zenodo.org/api/records/17036940", headers=UA), timeout=60))
json.dump(rec, open(OUT / "zenodo_record_17036940.json", "w"), indent=1)
f = [x for x in rec["files"] if x["key"] == "Rhinoceros.zip"][0]
print("license:", rec["metadata"].get("license"), "doi:", rec.get("doi"), "version:", rec["metadata"].get("version"))
print("file:", f["key"], f["size"], f["checksum"])
dst = OUT / "Rhinoceros.zip"
if not dst.exists() or dst.stat().st_size != f["size"]:
    urllib.request.urlretrieve(f["links"]["self"], dst)
md5 = hashlib.md5(dst.read_bytes()).hexdigest(); sha = hashlib.sha256(dst.read_bytes()).hexdigest()
ok = "md5:" + md5 == f["checksum"]
print("md5 ok:", ok, "sha256:", sha)
if not ok: sys.exit(1)
with zipfile.ZipFile(dst) as z:
    assert z.testzip() is None
    names = z.namelist(); print(len(names), names[:50])
    z.extractall(OUT / "raw")
json.dump({"source": "https://zenodo.org/records/17036940", "doi": rec.get("doi"), "license": "CC-BY-4.0",
           "creator": "NESTLER consortium (EU Horizon GA 101060762)", "file": "Rhinoceros.zip", "size": f["size"],
           "md5": md5, "sha256": sha, "members": names, "downloaded": time.strftime("%Y-%m-%dT%H:%M:%S")},
          open(OUT / "download_manifest.json", "w"), indent=1)
