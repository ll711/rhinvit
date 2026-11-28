"""Cross-view recognition data preparation (split BEFORE any frame extraction / augmentation).

Close-range (train / val / test):
  * AP-10K split-1 (official, kept: V1 weights were trained/selected on its rhino train/val)
    - every annotated instance -> species crop (+17 keypoints for pose supervision)
    - background crops from the same images (no overlap with any annotated box)
  * NESTLER species videos (video-level species labels) -> group-based 70/15/15 split per species
    BEFORE sampling frames; frames sampled at 2 fps inside shots; animal boxes from OWLv2
    (automatic, NOT ground truth); background crops away from all detections.
Drone (TEST ONLY, never used for training / selection / thresholds / normalisation):
  * WildBox rhino videos (all 19) + official-val non-rhino videos; GT boxes; 1 frame per second;
    background crops away from all GT boxes.
Each sample is stored as a 1.5x padded square base crop (224 px) RGB (JPEG q95) + relative depth
(Depth Anything V2 Small, per-IMAGE robust normalisation, PNG uint8). Writes cache/crossview/.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import hashlib, itertools, json, pickle, random, time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.crossview.labels import AP10K_MAP, FINE, NESTLER_MAP, WILDBOX_MAP, fine_id
from src.data import transforms as T
from src.v2.video_io import hamming, phash, scan_video, shots_from_cuts

OUT = ROOT / "cache/crossview"; OUT.mkdir(parents=True, exist_ok=True)
MAN = ROOT / "datasets/manifests_crossview"; MAN.mkdir(parents=True, exist_ok=True)
SEED = 2026; BASE = 224; PAD = 1.5
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


class Depth:
    def __init__(self):
        from transformers import AutoModelForDepthEstimation
        self.m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", torch_dtype=torch.float16).cuda().eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[:2]; h = 518; w = max(14, int(round(W * h / H / 14)) * 14)
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, (h, w), mode="bicubic", align_corners=False)
        d = self.m(pixel_values=((x - self.mean) / self.std).half()).predicted_depth.float()
        d = F.interpolate(d[None], (H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        lo, hi = np.percentile(d, [2, 98])
        return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)       # relative inverse depth, 1 = near


def base_crop(rgb, dep, box, pad=PAD):
    c, size = T.bbox_center_size(box, 1.0, pad)
    M = T.get_affine_matrix(c, size, (BASE, BASE))
    r = T.warp_rgb(rgb, M, (BASE, BASE))
    d, v = T.warp_depth(dep, M, (BASE, BASE)) if dep is not None else (None, None)
    return r, d, v, M


def encode(r, d, v):
    jr = cv2.imencode(".jpg", cv2.cvtColor(r, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    if d is None:
        return jr, None
    q = np.where(v, np.clip(d * 254 + 1, 1, 255), 0).astype(np.uint8)        # 0 = invalid (outside image)
    return jr, cv2.imencode(".png", q)[1].tobytes()


def bg_boxes(H, W, boxes, n, rng, lo=0.2, hi=0.5, tries=40):
    out = []
    for _ in range(n):
        for _ in range(tries):
            s = rng.uniform(lo, hi) * min(H, W); x = rng.uniform(0, W - s); y = rng.uniform(0, H - s)
            ok = True
            for b in boxes:
                ix = max(0, min(x + s, b[0] + b[2]) - max(x, b[0])); iy = max(0, min(y + s, b[1] + b[3]) - max(y, b[1]))
                if ix * iy > 0.02 * s * s:
                    ok = False; break
            if ok:
                out.append([x, y, s, s]); break
    return out


def assign_groups(units, weight, seed=SEED):
    keys = sorted(units)
    if len(keys) < 3:
        return {k: "train" for k in keys}, f"only {len(keys)} group(s) -> all train"
    names = ["train", "val", "test"]; tot = sum(weight[k] for k in keys); best = None; rng = random.Random(seed)
    for c in itertools.product(range(3), repeat=len(keys)):
        if min(Counter(c).get(i, 0) for i in range(3)) == 0:
            continue
        cost = sum((sum(weight[k] for k, ci in zip(keys, c) if ci == i) / tot - TARGET[n]) ** 2 for i, n in enumerate(names)) + 1e-9 * rng.random()
        if best is None or cost < best[0]:
            best = (cost, c)
    return {k: names[ci] for k, ci in zip(keys, best[1])}, f"exhaustive group assignment ({len(keys)} groups), cost {best[0]:.4f}"


class Owl:
    def __init__(self):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.p = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        self.m = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").cuda().eval()
        self.q = ["a photo of an animal"]

    @torch.no_grad()
    def __call__(self, rgb, thr=0.1):
        H, W = rgb.shape[:2]
        inp = self.p(text=[self.q], images=rgb, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            o = self.m(**inp)
        S = max(H, W)          # OWLv2 pads to square: boxes are relative to the padded square
        r = self.p.post_process_object_detection(o, threshold=thr, target_sizes=torch.tensor([[S, S]], device="cuda"))[0]
        bx = r["boxes"].float().cpu().numpy(); sc = r["scores"].float().cpu().numpy()
        bx[:, [0, 2]] = bx[:, [0, 2]].clip(0, W); bx[:, [1, 3]] = bx[:, [1, 3]].clip(0, H)
        return [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]), float(s)] for b, s in zip(bx, sc) if b[2] > b[0] + 4 and b[3] > b[1] + 4]


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    depth = Depth()
    samples = defaultdict(list)          # split -> list of dict
    stats = {"created": time.strftime("%FT%T"), "seed": SEED}

    def add(split, src, rgb, dep, box, label, meta, kpts=None):
        r, d, v, M = base_crop(rgb, dep, box)
        jr, jd = encode(r, d, v)
        s = {"src": src, "rgb": jr, "depth": jd, "label": fine_id(label), "label_name": label, "box_px": float(np.sqrt(box[2] * box[3])), **meta}
        if kpts is not None:
            k = np.array(kpts, float).reshape(17, 3); xy = T.affine_points(k[:, :2], M)
            s["kpts"] = np.concatenate([xy, k[:, 2:3]], 1).astype(np.float32)
        samples[split].append(s)

    # ------------------------------------------------------------------ AP-10K (official split)
    ap_root = ROOT / "datasets/ap10k/ap-10k"
    for sp in ("train", "val", "test"):
        d = json.load(open(ap_root / f"annotations/ap10k-{sp}-split1.json"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        for im in d["images"]:
            if im["id"] not in anns:
                continue
            bgr = cv2.imread(str(ap_root / "data" / im["file_name"]))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); dep = depth(rgb)
            for a in anns[im["id"]]:
                lab = AP10K_MAP.get(cats[a["category_id"]], "Other Animal")
                add(sp, "ap10k", rgb, dep, a["bbox"], lab, {"image_id": im["id"], "group": f"ap10k/img{im['id']}", "species_raw": cats[a["category_id"]],
                                                             "n_vis_kpts": a["num_keypoints"]}, a["keypoints"])
            if rng.random() < 0.35:
                for b in bg_boxes(im["height"], im["width"], [a["bbox"] for a in anns[im["id"]]], 1, rng):
                    add(sp, "ap10k_bg", rgb, dep, b, "Background", {"image_id": im["id"], "group": f"ap10k/img{im['id']}", "species_raw": "background"})
        print("ap10k", sp, len(samples[sp]), f"{time.time() - t0:.0f}s", flush=True)
    # ------------------------------------------------------------------ NESTLER (split by video group BEFORE frame sampling)
    vids = []
    for p in sorted((ROOT / "datasets/nestler/raw").rglob("*.mp4")):
        sp_raw = p.parent.name
        if sp_raw not in NESTLER_MAP:
            continue
        sc = scan_video(p, keyframe_every_s=1.0)
        vids.append({"path": p, "species_raw": sp_raw, "label": NESTLER_MAP[sp_raw], "vid": f"nestler/{sp_raw}/{p.name}", "scan": sc,
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    # near-duplicate videos (pHash keyframes) -> same group
    ph = {v["vid"]: [phash(k) for k in v["scan"]["keyframes"]] for v in vids}
    parent = {v["vid"]: v["vid"] for v in vids}
    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    dup_pairs = []
    for a, b in itertools.combinations(vids, 2):
        m = sum(min(hamming(x, y) for y in ph[b["vid"]]) <= 8 for x in ph[a["vid"]]) if ph[b["vid"]] else 0
        if a["sha256"] == b["sha256"] or m >= 2:
            parent[find(a["vid"])] = find(b["vid"]); dup_pairs.append({"a": a["vid"], "b": b["vid"], "matched_keyframes": int(m), "sha_equal": a["sha256"] == b["sha256"]})
    groups = {v["vid"]: "G:" + find(v["vid"]) for v in vids}
    split_of = {}; notes = {}
    for lab in sorted({v["label"] for v in vids}):
        gs = {groups[v["vid"]] for v in vids if v["label"] == lab}
        w = Counter(); [w.update({groups[v["vid"]]: v["scan"]["duration_s"]}) for v in vids if v["label"] == lab]
        a, note = assign_groups(gs, w); split_of.update(a); notes[lab] = note
    owl = Owl(); n_nf = 0
    for v in vids:
        sp = split_of[groups[v["vid"]]]; sc = v["scan"]
        want = set()
        for s, e in shots_from_cuts(sc["frames_decoded"], sc["cuts"]):
            nxt = sc["timestamps"][s]
            for i in range(s, e):
                if sc["timestamps"][i] >= nxt - 1e-6:
                    want.add(i); nxt = sc["timestamps"][i] + 0.5           # 2 fps
        cap = cv2.VideoCapture(str(v["path"])); i = 0; kept = 0; nodet = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in want:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); det = owl(rgb)
                strong = [b for b in det if b[4] >= 0.2]
                meta = {"video": v["vid"], "frame": i, "t_s": sc["timestamps"][i], "group": groups[v["vid"]], "species_raw": v["species_raw"]}
                dep = depth(rgb)
                if strong:
                    b = max(strong, key=lambda b: b[4])
                    add(sp, "nestler", rgb, dep, b[:4], v["label"], dict(meta, owl_score=b[4], box_source="OWLv2 (automatic)")); kept += 1
                else:
                    nodet += 1
                if rng.random() < 0.5:
                    for bb in bg_boxes(rgb.shape[0], rgb.shape[1], [b[:4] for b in det if b[4] >= 0.05], 1, rng):
                        add(sp, "nestler_bg", rgb, dep, bb, "Background", dict(meta, species_raw="background"))
            i += 1
        cap.release(); v["kept"] = kept; v["no_detection"] = nodet; n_nf += kept
        print("nestler", v["vid"], sp, "kept", kept, "nodet", nodet, flush=True)
    # ------------------------------------------------------------------ WildBox drone TEST (GT boxes)
    idx = json.load(open(ROOT / "outputs/v2/wildbox_rhino_track_index.json"))
    wb = ROOT / "datasets/wildbox"
    frames = defaultdict(list)           # (file_path) -> [(bbox, species, track key)]
    for t in idx["train"] + idx["val"]:
        for r in t["frames"]:
            frames[r["file_path"]].append((r["bbox"], "rhino", t["key"], t["video"]))
    nonr = json.load(open(wb / "download_manifest_nonrhino_test.json"))["videos"]
    for sp_ in ("train", "val"):
        d = json.load(open(wb / f"WildBox_{sp_}.json"))
        keep = {f"{v['group']}/{v['video']}/" for v in nonr}
        cats = {c["id"]: c["name"] for c in d["categories"]}
        ims = {im["id"]: im for im in d["images"] if any(im["file_path"].startswith(k) for k in keep)}
        for a in d["annotations"]:
            if a["image_id"] in ims:
                fp = ims[a["image_id"]]["file_path"]; parts = fp.split("/")
                frames[fp].append((a["bbox"], cats[a["category_id"]], f"{parts[1]}/{parts[2]}/t{a['track_id']}", parts[1]))
    by_seg = defaultdict(list)
    for fp in frames:
        by_seg[fp.rsplit("/", 1)[0]].append(fp)
    drone = []
    for seg, fps in sorted(by_seg.items()):
        fps = sorted(fps)
        for fp in fps[::10]:                                             # 1 frame per second (10 Hz annotations)
            rgb = cv2.cvtColor(cv2.imread(str(wb / fp)), cv2.COLOR_BGR2RGB); dep = depth(rgb)
            for b, spc, key, video in frames[fp]:
                r, d_, v_, M = base_crop(rgb, dep, b); jr, jd = encode(r, d_, v_)
                drone.append({"src": "wildbox", "rgb": jr, "depth": jd, "label": fine_id(WILDBOX_MAP[spc]), "label_name": WILDBOX_MAP[spc],
                              "species_raw": spc, "box_px": float(np.sqrt(b[2] * b[3])), "file_path": fp, "track": key, "video": video, "group": f"wildbox/{video}"})
            for bb in bg_boxes(rgb.shape[0], rgb.shape[1], [x[0] for x in frames[fp]], 1, rng, 0.05, 0.25):
                r, d_, v_, M = base_crop(rgb, dep, bb); jr, jd = encode(r, d_, v_)
                drone.append({"src": "wildbox_bg", "rgb": jr, "depth": jd, "label": fine_id("Background"), "label_name": "Background", "species_raw": "background",
                              "box_px": float(bb[2]), "file_path": fp, "track": None, "video": fp.split("/")[1], "group": f"wildbox/{fp.split('/')[1]}"})
        print("wildbox", seg, len(drone), f"{time.time() - t0:.0f}s", flush=True)
    # ------------------------------------------------------------------ duplicate audit (pHash) between sources
    def ph_img(jpg):
        return phash(cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    pool = []
    for sp in ("train", "val", "test"):
        for s in samples[sp]:
            if s["src"] in ("ap10k", "nestler"):
                pool.append((sp, s["src"], s.get("group"), ph_img(s["rgb"])))
    for s in drone[::5]:
        if s["src"] == "wildbox":
            pool.append(("drone_test", "wildbox", s["group"], ph_img(s["rgb"])))
    Hm = np.stack([p[3] for p in pool]).astype(np.uint8)
    cross = []
    for i in range(len(pool)):
        dd = (Hm[i + 1:] != Hm[i]).sum(1)
        for j in np.nonzero(dd <= 6)[0] + i + 1:
            a, b = pool[i], pool[j]
            if a[2] != b[2] and (a[0] != b[0] or a[1] != b[1]):
                cross.append({"a": [a[0], a[1], a[2]], "b": [b[0], b[1], b[2]], "hamming": int(dd[j - i - 1])})
    # ------------------------------------------------------------------ save
    for sp in ("train", "val", "test"):
        pickle.dump(samples[sp], open(OUT / f"close_{sp}.pkl", "wb"))
    pickle.dump(drone, open(OUT / "drone_test.pkl", "wb"))
    def summ(L):
        return {"n": len(L), "by_label": dict(Counter(s["label_name"] for s in L)), "by_source": dict(Counter(s["src"] for s in L)),
                "groups": len({s.get("group") for s in L})}
    stats.update({sp: summ(samples[sp]) for sp in ("train", "val", "test")})
    stats["drone_test"] = summ(drone)
    stats["drone_test"]["videos"] = dict(Counter(s["video"] for s in drone if s["src"] == "wildbox"))
    stats["nestler_videos"] = [{k: (v[k] if k != "scan" else {kk: vv for kk, vv in v["scan"].items() if kk not in ("timestamps", "keyframes", "key_ts")}) for k in v if k != "path"}
                               | {"path": str(v["path"].relative_to(ROOT)), "split": split_of[groups[v["vid"]]]} for v in vids]
    stats["nestler_split_notes"] = notes
    json.dump(stats, open(MAN / "dataset_statistics.json", "w"), indent=1, default=str)
    json.dump({"nestler_video_groups": groups, "nestler_group_split": split_of, "nestler_near_duplicate_pairs": dup_pairs,
               "ap10k": "official split-1, one group per image", "wildbox": "TEST ONLY (zero-shot drone evaluation)"}, open(MAN / "group_mapping.json", "w"), indent=1)
    json.dump({"method": "64-bit DCT pHash on base crops; pairs with Hamming <= 6 across different groups AND different split/source",
               "n_compared": len(pool), "cross_pairs": cross}, open(MAN / "duplicate_audit.json", "w"), indent=1)
    for sp in ("train", "val", "test"):
        json.dump([{k: v for k, v in s.items() if k not in ("rgb", "depth", "kpts")} for s in samples[sp]], open(MAN / f"{sp}.json", "w"))
    json.dump([{k: v for k, v in s.items() if k not in ("rgb", "depth")} for s in drone], open(MAN / "drone_test.json", "w"))
    lic = [{"dataset": "AP-10K", "license": "CC-BY-4.0", "source": "https://github.com/AlexTheBad/AP-10K", "citation": "Yu et al., AP-10K, NeurIPS 2021 D&B"},
           {"dataset": "NESTLER Wild Animal Recognition Video Dataset", "license": "CC-BY-4.0", "source": "https://zenodo.org/records/17036940", "doi": "10.5281/zenodo.17036940",
            "creator": "NESTLER consortium (EU Horizon GA 101060762)"},
           {"dataset": "WildBox", "license": "CC-BY-4.0", "source": "https://huggingface.co/datasets/3DOMFBK/WildBox", "citation": "Shukla et al., NeurIPS 2026 D&B, arXiv:2606.21309", "use": "test only"},
           {"dataset": "Wikimedia Commons (Category:Videos_of_Rhinocerotidae)", "status": "NOT USED - downloads blocked by HTTP 429; per-file licences recorded in datasets/wikimedia_rhino/license_registry_wikimedia.json"}]
    json.dump(lic, open(MAN / "license_registry.json", "w"), indent=1)
    hs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(MAN.glob("*.json")) if p.name != "MANIFEST_SHA256.json"}
    hs.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.pkl"))})
    json.dump(hs, open(MAN / "MANIFEST_SHA256.json", "w"), indent=1)
    print(json.dumps({k: stats[k] for k in ("train", "val", "test", "drone_test")}, indent=1))
    print("nestler notes", notes, "dup pairs", dup_pairs[:10], "cross-source near-dups", len(cross)); print("elapsed", time.time() - t0)


if __name__ == "__main__":
    main()
