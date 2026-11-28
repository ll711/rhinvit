"""List video files under Category:Videos_of_Rhinocerotidae (recursive, depth<=3)
with per-file license/author/description metadata from the Commons API."""
import json, time, urllib.parse, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "datasets/wikimedia_rhino"; OUT.mkdir(parents=True, exist_ok=True)
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "RhinoViT-research/0.2 (academic dataset audit; contact via project owner)"}


def q(params):
    params = dict(params, format="json", formatversion=2)
    for i in range(5):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers=UA), timeout=60))
        except Exception as e:
            time.sleep(2 + 2 * i); err = e
    raise err


def members(cat, cmtype):
    out, cont = [], {}
    while True:
        r = q({"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": cmtype, "cmlimit": 500, **cont})
        out += r["query"]["categorymembers"]
        if "continue" not in r:
            return out
        cont = r["continue"]


seen_cats, files, frontier = set(), {}, [("Category:Videos_of_Rhinocerotidae", 0)]
while frontier:
    cat, d = frontier.pop(0)
    if cat in seen_cats:
        continue
    seen_cats.add(cat)
    for m in members(cat, "file"):
        files.setdefault(m["title"], set()).add(cat)
    if d < 3:
        for s in members(cat, "subcat"):
            frontier.append((s["title"], d + 1))
titles = sorted(files)
info = {}
for i in range(0, len(titles), 40):
    r = q({"action": "query", "titles": "|".join(titles[i:i + 40]), "prop": "imageinfo",
           "iiprop": "url|size|mime|mediatype|extmetadata|metadata|sha1|timestamp|user", "iiextmetadatalanguage": "en"})
    for p in r["query"]["pages"]:
        if "imageinfo" in p:
            info[p["title"]] = p["imageinfo"][0]
    time.sleep(0.5)
rows = []
for t in titles:
    ii = info.get(t, {})
    em = ii.get("extmetadata", {})
    g = lambda k: (em.get(k) or {}).get("value")
    md = {m["name"]: m["value"] for m in (ii.get("metadata") or []) if isinstance(m, dict) and "name" in m}
    rows.append({"title": t, "categories": sorted(files[t]), "mime": ii.get("mime"), "mediatype": ii.get("mediatype"),
                 "size": ii.get("size"), "width": ii.get("width"), "height": ii.get("height"), "duration_api": ii.get("duration") or md.get("length") or md.get("playtime_seconds"),
                 "url": ii.get("url"), "descriptionurl": ii.get("descriptionurl"), "sha1": ii.get("sha1"), "upload_ts": ii.get("timestamp"), "uploader": ii.get("user"),
                 "license_short": g("LicenseShortName"), "license_url": g("LicenseUrl"), "usage_terms": g("UsageTerms"),
                 "attribution_required": g("AttributionRequired"), "copyrighted": g("Copyrighted"), "restrictions": g("Restrictions"),
                 "artist": g("Artist"), "credit": g("Credit"), "attribution": g("Attribution"), "description": g("ImageDescription"),
                 "date_original": g("DateTimeOriginal"), "object_name": g("ObjectName")})
json.dump({"queried": time.strftime("%Y-%m-%dT%H:%M:%S"), "root_category": "Category:Videos_of_Rhinocerotidae",
           "categories_visited": sorted(seen_cats), "files": rows}, open(OUT / "commons_listing.json", "w"), indent=1)
from collections import Counter
print("categories", len(seen_cats), "files", len(rows))
print(Counter(r["mime"] for r in rows)); print(Counter(r["license_short"] for r in rows))
print("total GB", sum(r["size"] or 0 for r in rows) / 1e9)
for r in sorted(rows, key=lambda r: -(r["size"] or 0))[:10]: print(r["size"], r["mime"], r["title"][:90])
