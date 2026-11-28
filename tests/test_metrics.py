import numpy as np

from conftest import DATA
from src.data.ap10k_dataset import AP10KRhinoDataset
from src.data.transforms import generate_heatmaps
from src.engine import evaluate_predictions
from src.metrics.decode import crop_to_image, decode_heatmaps, heatmap_to_input


def test_decode_subpixel():
    kp = np.array([[100.3, 57.8], [10.0, 200.0]])
    hm, w = generate_heatmaps(kp, np.ones(2), 224, 56, 2.0)
    c, m = decode_heatmaps(hm[None])
    p = heatmap_to_input(c[0], 224, 56)
    assert np.abs(p - kp).max() < 2.0          # < 0.5 heatmap px
    assert (m > 0.9).all()


def test_evaluation_metric_gt_is_perfect():
    ds = AP10KRhinoDataset(DATA, "val", train=False, preload=False)
    preds = {a["id"]: np.array(a["keypoints"], float).reshape(17, 3)[:, :2] for a in ds.coco_gt["annotations"]}
    scores = {k: np.ones(17) for k in preds}
    stats, per_inst, pk, _ = evaluate_predictions(ds, preds, scores)
    assert abs(stats["AP"] - 1.0) < 1e-6 and abs(stats["AR"] - 1.0) < 1e-6
    noisy = {k: v + np.random.RandomState(0).randn(*v.shape) * 25 for k, v in preds.items()}
    s2, _, _, _ = evaluate_predictions(ds, noisy, scores)
    assert s2["AP"] < stats["AP"]


def test_roundtrip_heatmap_to_image():
    ds = AP10KRhinoDataset(DATA, "val", train=False, preload=False)
    errs = []
    for i in range(len(ds)):
        it = ds[i]
        a = ds.instances[i]
        c, _ = decode_heatmaps(it["heatmap"].numpy()[None])
        p = crop_to_image(heatmap_to_input(c[0], 224, 56), it["M"].numpy())
        g = np.array(a["keypoints"], float).reshape(17, 3)
        m = it["target_weight"].numpy() > 0
        scale = max(a["bbox"][2], a["bbox"][3]) * 1.25 / 224
        errs += list(np.linalg.norm(p[m] - g[m, :2], axis=1) / scale)
    assert np.max(errs) < 2.5   # < ~half a heatmap pixel in crop pixels
