"""Audit Animal Kingdom Action Recognition metadata (public AR_metadata.xlsx).

The xlsx lists every AR clip (video_id, official split, multi-label action ids and
(animal, action) pairs). Videos/frames and the Charades-style annotation CSVs are
NOT public: they require the official request form. Duration / fps therefore
cannot be measured until the user obtains the data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ast
import json
from collections import Counter, defaultdict

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
X = ROOT / "datasets/animal_kingdom/public_metadata/AR_metadata.xlsx"
OUT = ROOT / "outputs/v2/animal_kingdom"
LARGE_HERBIVORE_SUBCLASSES = ["Rhinoceros", "Elephant", "Hippopotamus", "Giraffe", "Zebra", "Horse", "Tapir",
                              "Cow / Buffalo / Bison", "Deer / Antelope / Caribou / Moose", "Goat / Sheep / Ibex",
                              "Alpaca / Camel"]
# target behaviour -> REAL Animal Kingdom labels (curated by reading the 139 official
# action names + descriptions; a proposed grouping, not an official taxonomy)
TARGET_LABELS = {
    "Feeding": ["Eating", "Drinking", "Biting"],
    "Walking": ["Walking", "Moving"],
    "Running": ["Running", "Fleeing", "Chasing", "Escaping"],
    "Resting": ["Resting", "Sleeping", "Keeping still", "Lying down", "Lying on its side", "Sitting", "Standing"],
    "Head Movement": ["Shaking head", "Doing a neck raise", "Rubbing its head", "Turning around", "Having a flehmen response"],
    "Environmental Interaction": ["Digging", "Rolling", "Swimming", "Exploring", "Washing", "Manipulating object", "Leaning"],
    "Vigilance / alert-related (extra)": ["Attending", "Sensing", "Standing in alert", "Startled"],
}


def parse_pairs(cell):
    """Normalise list_animal_action cells to [(animal, action), ...]. Some cells are
    double-encoded (a list holding the string repr of a list) - decoded recursively."""
    def walk(v):
        if isinstance(v, str):
            return walk(ast.literal_eval(v))
        if isinstance(v, tuple) and len(v) == 2 and all(isinstance(t, str) for t in v):
            return [(v[0].strip(), v[1].strip())]
        if isinstance(v, (list, tuple)):
            out = []
            for p in v:
                out += walk(p)
            return out
        raise ValueError(f"unparseable {v!r} in {cell!r}")
    return walk(str(cell))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x = pd.ExcelFile(X)
    ar, an, act = x.parse("AR"), x.parse("Animal"), x.parse("Action")
    rep_nan = act[act.Label.isna()].to_dict("records")
    act = act.dropna(subset=["Label"]).assign(Label=lambda d: d.Label.astype(int))
    canon = {a.lower(): a for a in act.Action}                       # case-insensitive canonical names
    act.to_csv(OUT / "action_classes_140.csv", index=False)
    sub = dict(zip(an.Animal, an["Sub-Class"]))
    raw_types = Counter("double_encoded" if any(isinstance(e, str) for e in ast.literal_eval(str(c))) else "plain"
                        for c in ar.list_animal_action)
    ar["pairs"] = ar.list_animal_action.map(parse_pairs)
    unknown_actions = Counter(b for ps in ar.pairs for _, b in ps if b.lower() not in canon)
    case_variants = Counter(b for ps in ar.pairs for _, b in ps if b.lower() in canon and b != canon[b.lower()])
    ar["pairs"] = ar.pairs.map(lambda ps: [(a, canon.get(b.lower(), b)) for a, b in ps])
    ar["label_ids"] = ar["labels"].astype(str).map(lambda s: [int(v) for v in s.split(",") if v.strip() != ""])
    unknown = Counter(a for ps in ar.pairs for a, _ in ps if a not in sub)
    rep = {"n_clips": len(ar), "official_split_counts": ar.type.value_counts().to_dict(), "n_action_classes": int(act.Label.nunique()),
           "action_categories": act.Category.value_counts().to_dict(),
           "animals_in_pairs_without_subclass_entry": len(unknown),
           "raw_cell_python_types": dict(raw_types), "action_sheet_rows_without_label": rep_nan,
           "pair_action_names_not_in_action_sheet": dict(unknown_actions.most_common(20)),
           "pair_action_case_variants_normalised": sum(case_variants.values())}
    # consistency: action ids vs action names in pairs
    name2id = dict(zip(act.Action, act.Label))
    mism = sum(set(name2id.get(b, -1) for _, b in ps) != set(ids) for ps, ids in zip(ar.pairs, ar.label_ids))
    rep["clips_where_pair_actions_differ_from_label_ids"] = int(mism)
    # rhino clips
    is_rh = lambda a: sub.get(a) == "Rhinoceros"
    rh = ar[ar.pairs.map(lambda ps: any(is_rh(a) for a, _ in ps))].copy()
    rh["rhino_species"] = rh.pairs.map(lambda ps: sorted({a for a, _ in ps if is_rh(a)}))
    rh["rhino_actions"] = rh.pairs.map(lambda ps: sorted({b for a, b in ps if is_rh(a)}))
    rh["other_animals"] = rh.pairs.map(lambda ps: sorted({a for a, _ in ps if not is_rh(a)}))
    rh[["video_id", "type", "labels", "rhino_species", "rhino_actions", "other_animals", "list_animal_action"]].to_csv(OUT / "rhino_clips.csv", index=False)
    rep["rhino"] = {"n_clips": len(rh), "split": rh.type.value_counts().to_dict(),
                    "species_clip_counts": dict(Counter(s for l in rh.rhino_species for s in l)),
                    "clips_with_other_species": int((rh.other_animals.map(len) > 0).sum()),
                    "labels_per_clip": rh.rhino_actions.map(len).describe().round(2).to_dict()}
    ac = defaultdict(Counter)
    for _, r in rh.iterrows():
        for b in r.rhino_actions:
            ac[b][r.type] += 1
    rd = pd.DataFrame([{"action": b, "label_id": name2id.get(b), "category": dict(zip(act.Action, act.Category)).get(b),
                        "train": c.get("train", 0), "test": c.get("test", 0), "total": sum(c.values())} for b, c in ac.items()]).sort_values("total", ascending=False)
    rd.to_csv(OUT / "rhino_action_distribution.csv", index=False)
    rep["rhino"]["n_distinct_actions"] = len(rd)
    # large herbivores (transfer-learning pool)
    lh_rows = []
    for _, r in ar.iterrows():
        sc = {sub.get(a) for a, _ in r.pairs}
        for s in sc & set(LARGE_HERBIVORE_SUBCLASSES):
            lh_rows.append({"video_id": r.video_id, "split": r.type, "subclass": s,
                            "actions": sorted({b for a, b in r.pairs if sub.get(a) == s})})
    LH = pd.DataFrame(lh_rows)
    LH.to_csv(OUT / "large_herbivore_clips.csv", index=False)
    rep["large_herbivores"] = {"subclasses": LARGE_HERBIVORE_SUBCLASSES, "n_unique_clips": int(LH.video_id.nunique()),
                               "clips_per_subclass": LH.groupby("subclass").video_id.nunique().sort_values(ascending=False).to_dict(),
                               "split": LH.drop_duplicates("video_id").split.value_counts().to_dict()}
    la = Counter(b for l in LH.actions for b in l)
    lad = pd.DataFrame([{"action": b, "category": dict(zip(act.Action, act.Category)).get(b), "clips": n} for b, n in la.most_common()])
    lad.to_csv(OUT / "large_herbivore_action_distribution.csv", index=False)
    # target behaviours -> real labels
    cat = dict(zip(act.Action, act.Category)); desc = dict(zip(act.Action, act.Description))
    tm = []
    for tgt, labels in TARGET_LABELS.items():
        for lab in labels:
            assert lab in name2id, f"{lab} is not an official AK action"
            r_ = rd[rd.action == lab] if len(rd) else rd
            tm.append({"target": tgt, "real_label": lab, "label_id": int(name2id[lab]), "category": cat[lab],
                       "description": desc[lab], "rhino_train": int(r_.train.sum()), "rhino_test": int(r_.test.sum()),
                       "large_herbivore_clips": int(la.get(lab, 0)),
                       "large_herbivore_train": int(sum(lab in l for l, sp in zip(LH.actions, LH.split) if sp == "train")),
                       "large_herbivore_test": int(sum(lab in l for l, sp in zip(LH.actions, LH.split) if sp == "test"))})
    TM = pd.DataFrame(tm); TM.to_csv(OUT / "target_behaviour_label_candidates.csv", index=False)
    json.dump(rep, open(OUT / "ak_summary.json", "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))
    print(rd.to_string())
    print(TM[["target", "real_label", "category", "rhino_train", "rhino_test", "large_herbivore_train", "large_herbivore_test"]].to_string())
    print(lad.head(40).to_string())


if __name__ == "__main__":
    main()
