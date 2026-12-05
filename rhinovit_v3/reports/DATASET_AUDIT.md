# RhinoViT V3 - dataset audit

Generated 2026-11-26T18:07:32 from the manifests in `rhinovit_v3/data/manifests/`.

| set | images | boxes | images w/o boxes | boxes/img mean / max | sqrt(area) px p10/p50/p90 | <32 px | missing files | labels |
|---|---|---|---|---|---|---|---|---|
| wb_train | 15760 | 50295 | 0 | 3.19 / 12 | [81.1, 161.5, 378.5] | 0.003 | 0 | {"Elephant": 4784, "Giraffe": 2433, "Rhinoceros": 31064, "Zebra": 12014} |
| wb_val | 693 | 1748 | 0 | 2.52 / 12 | [117.0, 191.9, 348.5] | 0.000 | 0 | {"Elephant": 36, "Giraffe": 174, "Rhinoceros": 1069, "Zebra": 469} |
| wb_test | 2766 | 11802 | 0 | 4.27 / 13 | [70.4, 165.9, 310.4] | 0.009 | 0 | {"Antelope": 3218, "Elephant": 3424, "Giraffe": 22, "Rhinoceros": 1924, "Zebra": 3214} |
| ap_train | 7023 | 9122 | 0 | 1.30 / 13 | [151.0, 401.0, 745.6] | 0.000 | 0 | {"Antelope": 298, "Buffalo": 208, "Cattle": 228, "Elephant": 193, "Giraffe": 210, "Hippopotamus": 233, "Horse": 187, "Other Animal": 7091, "Rhinoceros": 179, "Zebra": 295} |
| ap_val | 995 | 1272 | 0 | 1.28 / 8 | [168.9, 417.1, 747.9] | 0.002 | 0 | {"Antelope": 35, "Buffalo": 25, "Cattle": 31, "Elephant": 36, "Giraffe": 31, "Hippopotamus": 29, "Horse": 30, "Other Animal": 993, "Rhinoceros": 26, "Zebra": 36} |
| ap_test | 1997 | 2634 | 0 | 1.32 / 24 | [152.8, 404.6, 747.0] | 0.000 | 0 | {"Antelope": 75, "Buffalo": 74, "Cattle": 64, "Elephant": 64, "Giraffe": 72, "Hippopotamus": 63, "Horse": 59, "Other Animal": 2027, "Rhinoceros": 57, "Zebra": 79} |

WildBox sets: videos, truncation and visibility

- **wb_train** (13 videos): truncation {"0": 1.0, "(0,0.3]": 0.0, ">0.3": 0.0}; visibility values ['1.0']; raw species {"elephant": 4784, "giraffe": 2433, "plains_zebra": 12014, "rhino": 31064}
- **wb_val** (6 videos): truncation {"0": 1.0, "(0,0.3]": 0.0, ">0.3": 0.0}; visibility values ['1.0']; raw species {"elephant": 36, "giraffe": 174, "plains_zebra": 469, "rhino": 1069}
- **wb_test** (18 videos): truncation {"0": 1.0, "(0,0.3]": 0.0, ">0.3": 0.0}; visibility values ['1.0']; raw species {"elephant": 3424, "gazelle": 3218, "giraffe": 22, "grevys_zebra": 690, "plains_zebra": 2524, "rhino": 1924}

- AP-10K boxes with visible keypoints: train 9122, val 1272, test 2634
- The RhinoViT crop caches (cache/crossview/*.pkl) are 224 px crops and cannot train a full-image detector; full images with human boxes exist for WildBox (all DA-split frames extracted) and AP-10K (all split-1 images on disk).
- Occlusion: WildBox visibility is 1.0 for every box -> no valid occlusion annotation; recall is reported by truncation instead
