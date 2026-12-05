# RhinoViT V3 - data split and contamination audit

Generated 2026-11-26T18:07:32.

## Splits

- WildBox: DA split of the earlier domain-adaptation study, by capture session (flight day / flight), decided a priori from metadata:
  rhino flight days {"train": ["20250217", "20250218"], "val": ["20250225"], "test": ["20250224", "20250228", "20250303", "20250304", "20250305", "20250312"]}. DA-val / DA-test are evaluated on every 5th annotated frame per segment (1 frame/s).
- AP-10K: official split 1 (train / val / test).

## Checks

- File overlap between sets (must be 0 between different splits): `{"wb_train&wb_val": 0, "wb_test&wb_train": 0, "wb_test&wb_val": 0, "ap_train&wb_train": 0, "ap_train&wb_val": 0, "ap_train&wb_test": 0, "ap_train&ap_val": 0, "ap_val&wb_train": 0, "ap_val&wb_val": 0, "ap_val&wb_test": 0, "ap_test&wb_train": 0, "ap_test&wb_val": 0, "ap_test&wb_test": 0, "ap_test&ap_train": 0, "ap_test&ap_val": 0}`
- WildBox video overlap: `{"train&val": [], "train&test": [], "val&test": []}`
- AP-10K image-id overlap: `{"train&val": 0, "train&test": 0, "val&test": 0}`
- AP-10K near-duplicate pairs across splits found by the existing pHash audit: `{"method": "64-bit DCT pHash on base crops; pairs with Hamming <= 6 across different groups AND different split/source", "pairs_by_split": {"train-val": 14, "test-train": 24, "test-val": 2}, "action": "reported only; test images are not removed or changed"}`
- Copy of model.py: `{"original": "model.py", "copy": "rhinovit_v3/rhinovit_v1_model.py", "sha256_original": "c4a0ec6a8cafba9a5c2560b42f6882972c4f0d3b1ec38c3491bab0ccd5f6d78c", "sha256_copy": "c4a0ec6a8cafba9a5c2560b42f6882972c4f0d3b1ec38c3491bab0ccd5f6d78c", "identical": true}`

## Excluded data

- **NESTLER**: bounding boxes were produced automatically by OWLv2 (scripts/crossview/prepare.py, box_source='OWLv2 (automatic)') - using them would be OWLv2 pseudo-labels
- **African-Wildlife (datasets/images, labels)**: never used to train RhinoViT (only mentioned as future work in the V1 report)
- **Wikimedia rhino videos / Animal Kingdom**: no bounding boxes
- **WildBox videos outside the DA split**: 26727 frames, not used
- **23 unfamiliar videos (69 verified frames, 90 GT targets)**: frozen; not present on this machine; the loader only accepts videos listed in the DA split
- **OWLv2 pseudo-labels**: none generated

## DA split rule (verbatim from da_split.json)

```
OPTIONAL drone domain-adaptation (DA) experiment - data split. Reported SEPARATELY from the zero-shot study.

Split by capture session (flight day / flight), decided a priori from video metadata only:
  rhino videos (already cropped in cache/crossview/drone_test.pkl, 1 frame/s):
      DA-train : flight days 2025-02-17, 2025-02-18
      DA-val   : flight day  2025-02-25
      DA-test  : flight days 2025-02-24, 2025-02-28, 2025-03-03, 2025-03-04, 2025-03-05, 2025-03-12
  non-rhino videos:
      DA-test  : the 9 official-VAL non-rhino videos already in drone_test.pkl (unchanged)
      DA-train / DA-val : official-TRAIN non-rhino videos downloaded for this experiment (fetch job 301),
                 chosen so that elephants (elep2, 2024-06-26) and giraffes (gira1, 2024-01-18) come from flight days
                 that do NOT occur in DA-test; zebras (zebr3 morning flights 08:47-08:55, 2025-08-02) share the DAY
                 (not the flight) with two DA-test zebra videos (12:05, 12:55) - flagged in the report;
                 gazelles are NOT used for DA training (all train gazelle flights are minutes apart from the test flight),
                 so drone Antelope in DA-test is a species never seen from the drone during adaptation.
Crops are built exactly like drone_test (GT boxes, 1.5x square crop, 224 px, Depth Anything V2 Small, 1 bg crop/frame).
Writes cache/crossview/da_{train,val,test}.pkl and datasets/manifests_crossview/da_split.json.

```
