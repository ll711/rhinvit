"""Download the rhino subset of WildBox (CC-BY-4.0, public, no gating) and
extract each per-video zip IN PLACE inside its group folder (required for the
JSON file_path fields to resolve). Original zips are kept unchanged."""
import json
import sys
import time
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets/wildbox"
REPO = "3DOMFBK/WildBox"
PATTERNS = ["rhin1/*", "rhin2/*", "WildBox_train.json", "WildBox_val.json", "metadata/*", "README.md"]


def main():
    info = HfApi().dataset_info(REPO, files_metadata=True)
    rev = info.sha
    t0 = time.time()
    snapshot_download(REPO, repo_type="dataset", revision=rev, local_dir=OUT, allow_patterns=PATTERNS, max_workers=4)
    t_dl = time.time() - t0
    files = {s.rfilename: {"size": s.size, "lfs_sha256": (s.lfs or {}).get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None)}
             for s in info.siblings if any(Path(s.rfilename).match(p) or s.rfilename.startswith(p.rstrip("*")) for p in PATTERNS)}
    bad = [f for f, m in files.items() if not (OUT / f).exists() or (OUT / f).stat().st_size != m["size"]]
    print("size mismatches / missing:", bad)
    t1 = time.time(); extracted = {}
    for z in sorted(OUT.glob("rhin*/*.zip")):
        target = z.parent / z.stem
        marker = target / ".extracted_ok"
        if marker.exists():
            extracted[str(z.relative_to(OUT))] = "already"
            continue
        with zipfile.ZipFile(z) as zf:
            badf = zf.testzip()
            if badf:
                raise SystemExit(f"corrupt member {badf} in {z}")
            names = zf.namelist()
            zf.extractall(z.parent)
        if not target.exists():
            raise SystemExit(f"{z}: expected folder {target} after extraction; top-level names: {sorted({n.split('/')[0] for n in names})[:5]}")
        marker.write_text(str(len(names)))
        extracted[str(z.relative_to(OUT))] = len(names)
        print("extracted", z.name, len(names), flush=True)
    rec = {"repo": REPO, "revision": rev, "license": "CC-BY-4.0", "patterns": PATTERNS, "download_s": t_dl,
           "extract_s": time.time() - t1, "files": files, "missing_or_size_mismatch": bad, "extracted_members": extracted}
    json.dump(rec, open(OUT / "download_manifest.json", "w"), indent=1)
    print("done", rev, f"{t_dl:.0f}s download")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
