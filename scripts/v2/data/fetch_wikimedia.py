"""Download every video listed in commons_listing.json whose OWN file page states a
free licence (checked per file), verify SHA-1 against the Commons API, and write
license_registry entries. Originals are never modified."""
import hashlib, json, re, time, urllib.request, urllib.error, html
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "datasets/wikimedia_rhino"; RAW = OUT / "raw"; RAW.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "RhinoViT-research-dataset-audit/0.2 (non-commercial academic research; python-urllib; sequential, rate-limited)"}


def polite_get(url):
    """Sequential download honouring HTTP 429 Retry-After with exponential backoff."""
    for i in range(8):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 15 * 2 ** i
            print(f"  429 -> waiting {wait}s", flush=True); time.sleep(min(wait, 600))
    raise RuntimeError("rate limited: " + url)
OK = re.compile(r"^(CC0|Public domain|CC BY(-SA)? \d\.\d|CC BY(-SA)? \d\.\d [A-Za-z]+)$")
L = json.load(open(OUT / "commons_listing.json"))
reg = []
strip = lambda x: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x or ""))).strip()
for r in L["files"]:
    lic = r["license_short"] or ""
    ok = bool(OK.match(lic.strip()))
    fn = r["title"].replace("File:", "")
    safe = re.sub(r"[^A-Za-z0-9._()-]+", "_", fn)
    entry = {"dataset": "wikimedia_rhino", "original_file_name": fn, "local_file": f"raw/{safe}", "original_url": r["url"],
             "source_page": r["descriptionurl"], "author": strip(r["artist"]), "credit": strip(r["credit"]), "license": lic,
             "license_url": r["license_url"], "attribution_required": r["attribution_required"], "usage_terms": r["usage_terms"],
             "restrictions": r["restrictions"], "original_description": strip(r["description"]), "date_original": strip(r["date_original"]),
             "uploader": r["uploader"], "upload_timestamp": r["upload_ts"], "commons_sha1": r["sha1"], "accepted": ok}
    if ok:
        dst = RAW / safe
        if not dst.exists() or hashlib.sha1(dst.read_bytes()).hexdigest() != r["sha1"]:
            dst.write_bytes(polite_get(r["url"])); time.sleep(10)
        b = dst.read_bytes()
        entry.update({"sha1_verified": hashlib.sha1(b).hexdigest() == r["sha1"], "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)})
    reg.append(entry); print(ok, entry.get("sha1_verified"), lic, fn[:80], flush=True)
json.dump(reg, open(OUT / "license_registry_wikimedia.json", "w"), indent=1)
