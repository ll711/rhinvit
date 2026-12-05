# RhinoViT V3-CvT-D - data source and isolation audit

Generated 2026-11-27T13:32:36. Result: **PASS**

- Original V3 code used (read only): `rhinovit_v3.py` sha256 `618c68029ba8715ce74d27b3047d1a83c6af712c81fb844a7bc5768be7a5fb49`
- Manifests (copied from `rhinovit_v3/data/manifests`, byte-identical):

  - `ap_test.json` sha256 `bf4f0da89e0f0b6f6a028b3d0b3d79289f22ae598c3e291c79173fd0f17f92ec` identical=True
  - `ap_train.json` sha256 `27baa7f4c5d28af5918fddf4010f6093c2e9a2d3f7b12da58716b4961447ba91` identical=True
  - `ap_val.json` sha256 `74d56ca3ecb0f057d9c81dec9b35c9fe00cf93f21ae4cbe6412a83694814870b` identical=True
  - `index.json` sha256 `502120f18a4d9b081346c303217433913fcbf6c975f69bba53fbeab22c818e67` identical=True
  - `wb_test.json` sha256 `7d4995881b247b7e2f72c2e4df029e9e6816216e28dd3aca59e3f678eb8a5168` identical=True
  - `wb_train.json` sha256 `9a5a9faae8300ecb3493f4de60b12d7fedfaff4e049cd988119865f37754c246` identical=True
  - `wb_val.json` sha256 `153eff6cdf0a0e32a35c9aed6b4b74acb88c8e5d533d1b790bfb63b4f7dade58` identical=True

| set | images | boxes |
|---|---|---|
| wb_train | 15760 | 50295 |
| wb_val | 693 | 1748 |
| wb_test | 2766 | 11802 |
| ap_train | 7023 | 9122 |
| ap_val | 995 | 1272 |
| ap_test | 1997 | 2634 |

- Image files: 29234 (11.35 GiB), missing 0; per-file SHA-256 in `experiments/v3_cvt_depth_comparison/data/file_sha256.csv` (sha256 of the list `9f96afd99491f92112e6702a193fbecff7d951d0333299f4a3e2676962884f7e`)
- Files outside wildbox/ or ap10k/ap-10k/data/: 0; WildBox videos outside the DA split: 0
- File overlap between splits: `{"wb_train&wb_val": 0, "wb_test&wb_train": 0, "wb_test&wb_val": 0, "ap_train&ap_val": 0, "ap_test&ap_train": 0, "ap_test&ap_val": 0}`
- Video overlap: `{"wb_train&wb_val": [], "wb_train&wb_test": [], "wb_val&wb_test": []}`
- AP-10K image-id overlap: `{"ap_train&ap_val": 0, "ap_train&ap_test": 0, "ap_val&ap_test": 0}`

Datasets folder inventory:

- `LICENSE.txt`: NOT USED
- `_archives`: NOT USED
- `african-wildlife.yaml`: NOT USED
- `animal_kingdom`: NOT USED
- `ap10k`: split 1 only
- `images`: NOT USED
- `labels`: NOT USED
- `manifests_crossview`: da_split.json only (DA split definition; no images)
- `nestler`: NOT USED
- `wikimedia_rhino`: NOT USED
- `wildbox`: DA split videos only

RTX 4060 blind test set:

- the 23 unfamiliar videos / 69 frames / 90 targets live on the RTX 4060 machine and are not on this machine
- never opened by this script: every image read comes from the six copied V3 manifests; no path above is referenced in the code
- Paths on this machine whose name mentions 4060 / unfamiliar (listed for transparency, never read):

  - `rhinovit_rtx4060_package.zip`
  - `deployments/rhinovit_rtx4060_package.json`
  - `deployments/rhinovit_rtx4060_package.zip`
