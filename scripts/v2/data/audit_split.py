"""RhinoViT V2 data audit, cross-source duplicate detection, grouping, splitting and manifests.

Run once BEFORE any windowing / augmentation / training. Deterministic (seed 2026)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import glob, hashlib, itertools, json, random, re, time
from collections import Counter, defaultdict
from datetime import datetime

import cv2
import numpy as np
import torch

from src.data.ap10k_dataset import load_rhino_split
from src.data.wildbox_protocols import assign_sessions, video_time
from src.v2.spatial import SpatialEncoderV2, load_v1
from src.v2.video_io import hamming, phash, scan_video, shots_from_cuts

ROOT = Path(__file__).resolve().parents[3]
MAN = ROOT / "datasets/manifests"; MAN.mkdir(parents=True, exist_ok=True)
SEED = 2026
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def letterbox(img, s=224):
    h, w = img.shape[:2]; k = s / max(h, w)
    r = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    out = np.zeros((s, s, 3), np.uint8); y0 = (s - r.shape[0]) // 2; x0 = (s - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def best_v1_baseline():
    best = max(sorted((ROOT / "checkpoints/baseline").glob("seed*/summary.json")), key=lambda p: json.load(open(p))["best_val_AP"])
    return best.parent / "best.pth", json.load(open(best))


def assign_groups(groups, weights, n_min=None, seed=SEED):
    """Exhaustive (<=13 groups) search assigning whole groups to train/val/test minimising
    the squared deviation from 70/15/15 averaged over the given weight vectors."""
    keys = sorted(groups)
    if len(keys) < 3:
        return {k: "train" for k in keys}, "too few groups -> all train"
    rng = random.Random(seed); best = None
    combos = itertools.product(range(3), repeat=len(keys)) if len(keys) <= 13 else None
    names = ["train", "val", "test"]
    tot = [sum(w[k] for k in keys) for w in weights]
    for c in combos:
        if min(Counter(c).get(i, 0) for i in range(3)) == 0:
            continue
        cost = 0.0
        for w, T in zip(weights, tot):
            for i, n in enumerate(names):
                cost += (sum(w[k] for k, ci in zip(keys, c) if ci == i) / T - TARGET[n]) ** 2
        cost += 1e-9 * rng.random()
        if best is None or cost < best[0]:
            best = (cost, c)
    return {k: names[ci] for k, ci in zip(keys, best[1])}, f"exhaustive search over {3 ** len(keys)} assignments, cost {best[0]:.5f}"


def main():
    t0 = time.time()
    audit = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED}
    # ------------------------------------------------------------ WildBox (reuse audited index)
    idx = json.load(open(ROOT / "outputs/v2/wildbox_rhino_track_index.json"))
    wb_tracks = idx["train"] + idx["val"]
    wb_videos = sorted({t["video"] for t in wb_tracks})
    official = {t["video"]: t["split"] for t in wb_tracks}
    sess = assign_sessions(wb_videos); day = {v: str(video_time(v).date()) for v in wb_videos}
    wb_group = {v: f"wildbox/day{day[v]}" for v in wb_videos}           # strict recording group (day)
    # ------------------------------------------------------------ ground-view videos
    ground = []
    for p in sorted((ROOT / "datasets/nestler/raw").rglob("*.mp4")):
        ground.append({"dataset": "nestler", "path": p, "license": "CC-BY-4.0", "author": "NESTLER consortium",
                       "source_page": "https://zenodo.org/records/17036940", "original_url": "https://zenodo.org/records/17036940/files/Rhinoceros.zip",
                       "attribution": "NESTLER Wild Animal Recognition Video Dataset, doi:10.5281/zenodo.17036940 (CC BY 4.0)", "date": None})
    reg_w = json.load(open(ROOT / "datasets/wikimedia_rhino/license_registry_wikimedia.json"))
    for r in reg_w:
        if r["accepted"] and r.get("sha1_verified"):
            ground.append({"dataset": "wikimedia_rhino", "path": ROOT / "datasets/wikimedia_rhino" / r["local_file"], "license": r["license"],
                           "author": r["author"], "source_page": r["source_page"], "original_url": r["original_url"],
                           "attribution": f"{r['original_file_name']} by {r['author']}, {r['license']}, via Wikimedia Commons ({r['source_page']})",
                           "date": (r["date_original"] or "")[:10] or None, "description": r["original_description"]})
    for g in ground:
        g["video_id"] = f"{g['dataset']}/{g['path'].name}"
        g["sha256"] = sha256(g["path"])
        sc = scan_video(g["path"])
        g["scan"] = sc
        print("scanned", g["video_id"], sc.get("frames_decoded"), sc.get("fps_meta"), sc.get("resolutions"), len(sc.get("cuts", [])), flush=True)
    # ------------------------------------------------------------ keyframes for duplicate audit
    keys = []          # (unit_id, dataset, t, rgb320x180)
    for g in ground:
        for t, k in zip(g["scan"]["key_ts"], g["scan"]["keyframes"]):
            keys.append((g["video_id"], g["dataset"], t, k))
    for t in wb_tracks:
        if t["track_id"] != min(tt["track_id"] for tt in wb_tracks if tt["video"] == t["video"] and tt["segment"] == t["segment"]):
            continue
        for r in t["frames"][::20]:
            im = cv2.cvtColor(cv2.imread(str(ROOT / "datasets/wildbox" / r["file_path"])), cv2.COLOR_BGR2RGB)
            keys.append((f"wildbox/{t['video']}", "wildbox", r["frame"] / 60.0, cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)))
    ap_imgs = []
    for sp in ("train", "val", "test"):
        ims, anns, _ = load_rhino_split(ROOT / "datasets/ap10k/ap-10k", sp, 1)
        for iid, im in ims.items():
            p = ROOT / "datasets/ap10k/ap-10k/data" / im["file_name"]
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            keys.append((f"ap10k/{im['file_name']}", "ap10k", 0.0, img)); ap_imgs.append((sp, p))
    print("keyframes", len(keys), Counter(k[1] for k in keys), flush=True)
    H = [phash(k[3]) for k in keys]
    ckpt, v1sum = best_v1_baseline()
    v1, _, wrep = load_v1(ckpt)
    enc = SpatialEncoderV2(v1).cuda().eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(keys), 64):
            x = torch.from_numpy(np.stack([letterbox(k[3]) for k in keys[i:i + 64]])).cuda()
            feats.append(torch.nn.functional.normalize(enc(enc.normalize(x))["cls"], dim=-1).cpu())
    F = torch.cat(feats).numpy()
    unit = [k[0] for k in keys]; ds = [k[1] for k in keys]
    Hm = np.stack(H).astype(np.uint8)
    ham = (Hm[:, None, :] != Hm[None, :, :]).sum(-1)
    cos = F @ F.T
    pairs = defaultdict(lambda: {"phash_le10": 0, "cos_ge_0.93": 0, "both": 0, "min_ham": 64, "max_cos": -1.0})
    n = len(keys)
    for i in range(n):
        for j in range(i + 1, n):
            if unit[i] == unit[j]:
                continue
            if ds[i] == ds[j] == "ap10k":
                continue
            a, b = (unit[i], unit[j]) if unit[i] < unit[j] else (unit[j], unit[i])
            h, c = int(ham[i, j]), float(cos[i, j])
            if h <= 10 or c >= 0.93:
                P = pairs[(a, b)]
                P["phash_le10"] += h <= 10; P["cos_ge_0.93"] += c >= 0.93; P["both"] += (h <= 10 and c >= 0.93)
                P["min_ham"] = min(P["min_ham"], h); P["max_cos"] = max(P["max_cos"], c)
    nkeys = Counter(unit)
    dup_pairs = []
    for (a, b), P in pairs.items():
        frac = P["both"] / max(1, min(nkeys[a], nkeys[b]))
        status = "duplicate" if (P["both"] >= 3 or frac >= 0.3) else ("uncertain" if P["both"] >= 1 or P["min_ham"] <= 6 else "dissimilar_candidate")
        dup_pairs.append({"a": a, "b": b, **P, "matched_frac_of_shorter": frac, "status": status})
    # file-level SHA-256
    sha_groups = defaultdict(list)
    for g in ground:
        sha_groups[g["sha256"]].append(g["video_id"])
    for sp, p in ap_imgs:
        pass
    sha_dups = [v for v in sha_groups.values() if len(v) > 1]
    # ------------------------------------------------------------ group ids (union-find)
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b, why):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb; reasons.append({"a": a, "b": b, "reason": why})
    reasons = []
    for g in ground:
        find(g["video_id"])
    for v in sha_dups:
        for x in v[1:]:
            union(v[0], x, "identical SHA-256")
    for d in dup_pairs:
        if d["status"] in ("duplicate", "uncertain") and not d["a"].startswith("ap10k") and not d["b"].startswith("ap10k"):
            union(d["a"], d["b"], f"near-duplicate content ({d['status']}): {d['both']} keyframe matches")
    nest = [g["video_id"] for g in ground if g["dataset"] == "nestler"]
    for x in nest[1:]:
        union(nest[0], x, "same NESTLER source archive (Rwanda/Uganda footage; same recording batch cannot be excluded)")
    wk = [g for g in ground if g["dataset"] == "wikimedia_rhino"]
    for a, b in itertools.combinations(wk, 2):
        if a["author"] and a["author"] == b["author"] and (a["date"] == b["date"] or not a["date"] or not b["date"]):
            union(a["video_id"], b["video_id"], f"same author ({a['author'][:40]}) and same/unknown recording date -> probable same recording group")
    gid = {}
    for g in ground:
        r = find(g["video_id"]); gid.setdefault(r, f"{g['dataset']}/G{len([1 for x in gid if x.startswith(g['dataset'])]) if False else len(gid):02d}")
    ground_group = {g["video_id"]: gid[find(g["video_id"])] for g in ground}
    # ------------------------------------------------------------ splits
    tracks_per_day = Counter(); frames_per_day = Counter()
    for t in wb_tracks:
        tracks_per_day[wb_group[t["video"]]] += 1; frames_per_day[wb_group[t["video"]]] += t["n"]
    wbB, wbB_note = assign_groups(set(wb_group.values()), [tracks_per_day, frames_per_day])
    wbA = {}
    for v in wb_videos:
        if official[v] == "train":
            wbA[v] = "train"
        else:
            wbA[v] = "test" if sess[v] == sess["DJI_20250218175311_0031_D"] else "val"
    splits_ground, notes_ground = {}, {}
    for dsn in ("nestler", "wikimedia_rhino"):
        gs = {ground_group[g["video_id"]] for g in ground if g["dataset"] == dsn}
        dur = Counter()
        for g in ground:
            if g["dataset"] == dsn:
                dur[ground_group[g["video_id"]]] += g["scan"]["duration_s"]
        cnt = Counter(ground_group[g["video_id"]] for g in ground if g["dataset"] == dsn)
        a, note = assign_groups(gs, [dur, cnt])
        splits_ground.update(a); notes_ground[dsn] = note
    # ------------------------------------------------------------ manifests
    lic_reg = [{"dataset": "wildbox", "license": "CC-BY-4.0", "source": "https://huggingface.co/datasets/3DOMFBK/WildBox", "revision": json.load(open(ROOT / "datasets/wildbox/download_manifest.json"))["revision"],
                "citation": "Shukla et al., WildBox, NeurIPS 2026 D&B, arXiv:2606.21309", "attribution_required": True},
               {"dataset": "ap10k", "license": "UNVERIFIED - see official AP-10K repository terms (research use)", "source": "https://github.com/AlexTheBad/AP-10K",
                "citation": "Yu et al., AP-10K, NeurIPS 2021 D&B"}]
    for g in ground:
        lic_reg.append({"dataset": g["dataset"], "video_id": g["video_id"], "original_file_name": g["path"].name, "original_url": g["original_url"],
                        "source_page": g["source_page"], "author": g["author"], "license": g["license"], "attribution": g["attribution"],
                        "sha256": g["sha256"]})
    records = []
    for t in wb_tracks:
        fr = [r["frame"] for r in t["frames"]]
        base = {"dataset": "wildbox", "original_video_id": t["video"], "segment": t["segment"], "track_id": t["track_id"],
                "recording_session": f"wildbox/session{sess[t['video']]:02d}", "original_file_path": f"datasets/wildbox/{t['group']}/{t['video']}/{t['segment']}",
                "frame_numbers_native": fr, "frame_timestamps_s": [(f - fr[0]) / 60.0 for f in fr], "frame_rate_annotated_hz": 10.0,
                "native_fps_inferred": 60.0, "camera_parameters": "per-frame K, [R|t] (cameras.json) + calib P2", "geometry_annotation": "bbox2d, cuboid3d, R_cam, track_id",
                "behaviour_annotation": "none", "license": "CC-BY-4.0", "duplicate_group": None}
        recA = dict(base, recording_group_id=f"wildbox/session{sess[t['video']]:02d}", split=wbA[t["video"]], protocol="A_official")
        recB = dict(base, recording_group_id=wb_group[t["video"]], split=wbB[wb_group[t["video"]]], protocol="B_recording_group")
        records.append(recB); t["_A"] = recA
    for g in ground:
        sc = g["scan"]; sh = shots_from_cuts(sc["frames_decoded"], sc["cuts"])
        for si, (s, e) in enumerate(sh):
            ts = sc["timestamps"][s:e]
            records.append({"dataset": g["dataset"], "original_video_id": g["video_id"], "shot_id": si, "frame_range": [s, e],
                            "recording_group_id": ground_group[g["video_id"]], "original_file_path": str(g["path"].relative_to(ROOT)),
                            "split": splits_ground[ground_group[g["video_id"]]], "track_id": None, "frame_timestamps_s": [ts[0], ts[-1]],
                            "n_frames": e - s, "frame_rate": sc["fps_meta"], "camera_parameters": "unavailable",
                            "geometry_annotation": "none", "behaviour_annotation": "none (automatic candidates pending human review)",
                            "license": g["license"], "duplicate_group": ground_group[g["video_id"]]})
    for sp in ("train", "val", "test"):
        ims, anns, _ = load_rhino_split(ROOT / "datasets/ap10k/ap-10k", sp, 1)
        for iid, im in ims.items():
            records.append({"dataset": "ap10k", "original_video_id": None, "image_id": iid, "original_file_path": f"datasets/ap10k/ap-10k/data/{im['file_name']}",
                            "recording_group_id": f"ap10k/image{iid}", "split": sp, "frame_timestamps_s": None, "frame_rate": None,
                            "camera_parameters": "unavailable", "geometry_annotation": "bbox + 17 keypoints", "behaviour_annotation": "none",
                            "license": "UNVERIFIED (AP-10K terms)", "duplicate_group": None, "note": "used to train/select RhinoViT V1"})
    for sp in ("train", "val", "test"):
        json.dump([r for r in records if r["split"] == sp], open(MAN / f"{sp}.json", "w"), indent=0)
    json.dump({"protocol": "A_official", "rule": "official WildBox train -> train; official val split by recording session: session of 0031/0032 -> test, other val sessions -> val. NOTE: test shares recording sessions with train (known leakage); not a cross-scene test.",
               "video_split": wbA, "records": [t["_A"] for t in wb_tracks]}, open(MAN / "wildbox_official_splits.json", "w"), indent=0)
    json.dump({"protocol": "B_recording_group", "grouping": "recording DATE (strictest available proxy for flight mission / rhino group)", "note": wbB_note,
               "group_split": wbB, "video_group": wb_group, "video_split": {v: wbB[wb_group[v]] for v in wb_videos}, "sessions": {v: sess[v] for v in wb_videos}},
              open(MAN / "wildbox_group_splits.json", "w"), indent=1)
    json.dump({"wildbox": {v: {"group": wb_group[v], "session": sess[v], "day": day[v]} for v in wb_videos},
               "ground": {g["video_id"]: ground_group[g["video_id"]] for g in ground}, "union_reasons": reasons,
               "ap10k": "one group per image (no video provenance available)"}, open(MAN / "group_mapping.json", "w"), indent=1)
    json.dump({"method": {"sha256": "file level", "phash": "64-bit DCT pHash on keyframes (ground videos 1/s, WildBox every 2 s of one track per segment, all 200 AP-10K rhino images)",
                          "feature": "cosine of V1 spatial-encoder CLS (DINO ViT-S/16) on letterboxed keyframes", "rule": ">=3 keyframes with pHash<=10 AND cos>=0.93, or >=30% of shorter unit -> duplicate; 1-2 -> uncertain (grouped conservatively)"},
               "sha256_duplicate_sets": sha_dups, "n_keyframes": dict(Counter(ds)), "pairs": sorted(dup_pairs, key=lambda d: -d["both"]),
               "cross_dataset_pairs_flagged": [d for d in dup_pairs if d["a"].split("/")[0] != d["b"].split("/")[0] and d["status"] != "dissimilar_candidate"]},
              open(MAN / "duplicate_audit.json", "w"), indent=1, default=str)
    cd = {"CD1_drone_to_ground": {"train": "WildBox protocol-B train", "val": "WildBox protocol-B val", "test": "NESTLER + Wikimedia test splits",
                                  "valid_tasks": ["self-supervised masked-feature prediction loss (representation transfer)"], "invalid": "no shared supervised labels -> no accuracy"},
          "CD2_ground_to_drone": {"train": "NESTLER + Wikimedia train", "val": "NESTLER + Wikimedia val", "test": "WildBox protocol-B test", "valid_tasks": ["masked-feature prediction loss"]},
          "CD3_joint_to_independent_scenes": {"train": "all train splits", "val": "all val", "test": "all test (group-disjoint)"},
          "CD4_zoo_vs_wild": "QUALITATIVE ONLY: environment tags are automatic (CLIP) and unreviewed",
          "isolation_rule": "test units of a CD experiment are excluded from every training stage of that experiment (SSL included)"}
    json.dump(cd, open(MAN / "cross_domain_splits.json", "w"), indent=1)
    json.dump(lic_reg, open(MAN / "license_registry.json", "w"), indent=1)
    # statistics
    stats = {}
    for sp in ("train", "val", "test"):
        R = [r for r in records if r["split"] == sp]
        st = {}
        for dsn in ("wildbox", "nestler", "wikimedia_rhino", "ap10k"):
            rr = [r for r in R if r["dataset"] == dsn]
            if dsn == "wildbox":
                st[dsn] = {"videos": len({r["original_video_id"] for r in rr}), "recording_groups": len({r["recording_group_id"] for r in rr}),
                           "sessions": len({r["recording_session"] for r in rr}), "tracks": len(rr), "frames": sum(len(r["frame_numbers_native"]) for r in rr),
                           "duration_s_annotated": sum(len(r["frame_numbers_native"]) for r in rr) / 10.0, "behaviour_labels": "none", "viewpoint": "aerial (drone)"}
            elif dsn == "ap10k":
                st[dsn] = {"images": len(rr), "viewpoint": "ground (still images)"}
            else:
                vids = {r["original_video_id"] for r in rr}
                st[dsn] = {"videos": len(vids), "recording_groups": len({r["recording_group_id"] for r in rr}), "sequences(shots)": len(rr),
                           "frames": sum(r["n_frames"] for r in rr), "duration_s": sum(g["scan"]["duration_s"] for g in ground if g["video_id"] in vids),
                           "behaviour_labels": "none (candidates pending review)", "viewpoint": "ground"}
        stats[sp] = st
    stats["notes"] = {"wildbox_protocol_B": wbB_note, "ground": notes_ground}
    stats["ground_video_audit"] = [{k: (v if k != "scan" else {kk: vv for kk, vv in v.items() if kk not in ("timestamps", "keyframes", "key_ts")})
                                    for k, v in g.items() if k != "path"} | {"path": str(g["path"].relative_to(ROOT))} for g in ground]
    stats["spatial_encoder_weight_transfer"] = wrep
    stats["v1_checkpoint_used"] = {"path": str(ckpt.relative_to(ROOT)), "summary": v1sum,
                                   "v1_training_data": "AP-10K split-1 train (140 img); selected on AP-10K val; AP-10K test used once for V1 final evaluation"}
    json.dump(stats, open(MAN / "dataset_statistics.json", "w"), indent=1, default=str)
    # per-video timestamps for the ground videos (needed for timestamp-aware sampling)
    json.dump({g["video_id"]: {"timestamps": g["scan"]["timestamps"], "cuts": g["scan"]["cuts"], "fps_meta": g["scan"]["fps_meta"]} for g in ground},
              open(MAN / "ground_video_timestamps.json", "w"))
    # manifest hashes
    hs = {p.name: sha256(p) for p in sorted(MAN.glob("*.json")) if p.name != "MANIFEST_SHA256.json"}
    json.dump({"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "sha256": hs}, open(MAN / "MANIFEST_SHA256.json", "w"), indent=1)
    print(json.dumps({sp: stats[sp] for sp in ("train", "val", "test")}, indent=1))
    print("WildBox B:", wbB, wbB_note); print("ground groups:", ground_group, notes_ground)
    print("flagged cross-dataset pairs:", [d for d in dup_pairs if d["status"] != "dissimilar_candidate"][:20])
    print("elapsed", time.time() - t0)


if __name__ == "__main__":
    main()
