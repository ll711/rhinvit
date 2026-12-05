"""Object-level species confusion, including unmatched detections and annotations."""
from pathlib import Path

import numpy as np

from core import MODEL_IDS, RESULTS, ROOT, csv_write, digest, read, v3, write


SPECIES = tuple(s for s in v3.FINE if s != "Background")
ROWS = (*SPECIES, "Background")
COLUMNS = (*SPECIES, "Unknown", "Missed")
DATASETS = {"wb": "WildBox DA-test", "ap": "AP-10K split-1 test"}


def confusion(items, predictions, score_threshold, unknown_threshold):
    row_index = {name: i for i, name in enumerate(ROWS)}
    column_index = {name: i for i, name in enumerate(COLUMNS)}
    model_to_col = np.array([column_index.get(name, column_index["Unknown"]) for name in v3.FINE])
    counts = np.zeros((len(ROWS), len(COLUMNS)), dtype=np.int64)
    for truth, pred in zip(items, predictions, strict=True):
        keep = pred["scores"] >= score_threshold
        probabilities = pred["probs"][keep]
        matched, index, _, used = v3._match(pred["boxes"][keep], pred["scores"][keep], v3.gt_xyxy(truth))
        actual = np.array([row_index[box["label"]] for box in truth["boxes"]], dtype=np.int64)
        assigned = model_to_col[probabilities.argmax(axis=1)]
        assigned[probabilities.max(axis=1) < unknown_threshold] = column_index["Unknown"]
        observed = np.full(len(assigned), row_index["Background"], dtype=np.int64)
        observed[matched] = actual[index[matched]]
        np.add.at(counts, (observed, assigned), 1)
        np.add.at(counts[:, column_index["Missed"]], actual[~used], 1)
    return counts


def matrix_rows(matrix):
    return [{"actual_species": label, **dict(zip(COLUMNS, row.tolist()))} for label, row in zip(ROWS, matrix)]


def verify_counts(counts, metrics):
    outcome = {"tp": int(counts[:-1, :-1].sum()), "fp": int(counts[-1, :-1].sum()), "fn": int(counts[:-1, -1].sum())}
    expected = {key: metrics["operating_point"][key] for key in outcome}
    if outcome != expected or counts[-1, -1] or outcome["tp"] + outcome["fn"] != metrics["boxes"]:
        raise ValueError(f"Matrix totals {outcome} disagree with held-out evaluation {expected}")
    return outcome


def export(accuracy):
    cases = []
    dest = RESULTS / "confusion"
    for group, title in DATASETS.items():
        items = v3.manifest(f"{group}_test")
        manifest_hash = digest(v3.MAN / f"{group}_test.json")
        for model in MODEL_IDS:
            result = accuracy.get(model, {})
            if group not in result:
                continue
            directory = RESULTS / "accuracy" / model
            values = result[group]
            cutoffs = read(directory / "operating_points.json")
            score, unknown = cutoffs["thresholds"][group], cutoffs["unknown_threshold"]
            operating = values["operating_point"]
            if (manifest_hash != values["manifest_sha256"] or cutoffs["checkpoint_sha256"] != result["sha256"]
                    or (score, unknown) != (operating["threshold"], operating["unknown_threshold"])):
                raise ValueError(f"Inconsistent saved evidence for {model}/{group}")
            prediction_path = directory / f"{group}_pred.npz"
            counts = confusion(items, v3.load_preds(prediction_path), score, unknown)
            totals = verify_counts(counts, values)
            support = counts.sum(axis=1, keepdims=True)
            percentages = 100 * np.divide(counts, support, out=np.zeros_like(counts, dtype=float), where=support != 0)
            count_path = dest / f"{model}_{group}_counts.csv"
            percentage_path = dest / f"{model}_{group}_percent_of_actual_row.csv"
            csv_write(count_path, matrix_rows(counts))
            csv_write(percentage_path, matrix_rows(percentages.round(3)))
            rhino = counts[ROWS.index("Rhinoceros")]
            correct = int(rhino[COLUMNS.index("Rhinoceros")])
            classified = {"correct_rhino": correct, "unknown": int(rhino[-2]),
                          "other_species": int(rhino[:len(SPECIES)].sum()) - correct, "missed": int(rhino[-1])}
            cases.append({"model": model, "split": group, "dataset": title, "images": len(items),
                          "checkpoint_sha256": result["sha256"], "manifest_sha256": manifest_hash,
                          "predictions_sha256": digest(prediction_path), "score_threshold": score,
                          "unknown_threshold": unknown, "iou_threshold": 0.5, "rows": ROWS, "columns": COLUMNS,
                          "counts": counts, **totals, "rhino_outcomes": classified,
                          "counts_csv": count_path.relative_to(ROOT).as_posix(),
                          "row_pct_csv": percentage_path.relative_to(ROOT).as_posix()})
    write(dest / "index.json", cases)
    return cases


def plot(cases, figure_dir: Path):
    from matplotlib import colors, pyplot as plt

    names = {"Rhinoceros":"Rhino", "Hippopotamus":"Hippo", "Other Animal":"Other animal"}
    figure_dir.mkdir(exist_ok=True)
    for case in (record for record in cases if record["model"] == "D"):
        counts = case["counts"]
        keep = counts.sum(axis=1) != 0
        subset = counts[keep]
        row_names = [f"{names.get(name,name)} ({row.sum():,})" for row, name in zip(subset, np.array(ROWS)[keep])]
        rates = 100 * subset / subset.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(12.8, 2.35+0.55*len(row_names)), layout="constrained")
        image = ax.imshow(rates, cmap="YlGnBu", norm=colors.PowerNorm(gamma=0.65,vmin=0,vmax=100), aspect="auto")
        ax.set_xticks(range(len(COLUMNS)), [names.get(name,name) for name in COLUMNS], rotation=39, ha="right")
        ax.set_yticks(range(len(row_names)), row_names)
        ax.set(xlabel="Predicted species or detection outcome", ylabel="Reference species and count")
        ax.set_title(f"Model D species confusion · {case['dataset']}", loc="left", fontweight="bold", pad=13)
        for (i,j), value in np.ndenumerate(subset):
            if value:
                color = "white" if rates[i,j]>=46 else "#17374a"
                ax.text(j,i,f"{value:,}", ha="center",va="center",fontsize=8,color=color)
        ax.axvline(len(COLUMNS)-2.5, color="white", lw=1.65)
        if keep[-1]:
            ax.axhline(len(row_names)-1.5,color="white",lw=1.65)
        fig.colorbar(image,ax=ax,label="Percent of reference row",shrink=0.88)
        fig.savefig(figure_dir / f"confusion_D_{case['split']}.png", dpi=170,facecolor="white")
        plt.close(fig)

    grids = [(s, [case for case in cases if case["split"]==s]) for s in DATASETS]
    if not any(group for _,group in grids):
        return
    fig, axs = plt.subplots(1,len(grids),figsize=(12.2,4.7),layout="constrained")
    for ax,(group,records) in zip(axs,grids):
        labels = [rec["model"] for rec in records]
        order = range(len(labels))
        bottom = np.zeros(len(labels))
        for field, label, color in (("correct_rhino","Correct rhino","#0d756e"),("unknown","Unknown","#f0b453"),
                                    ("other_species","Other species","#ad675d"),("missed","Missed","#b9cbd3")):
            fraction = np.array([100*c["rhino_outcomes"][field]/max(sum(c["rhino_outcomes"].values()),1) for c in records])
            ax.barh(order,fraction,left=bottom,color=color,label=label)
            bottom += fraction
        ax.set_yticks(order,labels)
        ax.invert_yaxis()
        ax.set(xlim=(0,100),xlabel="Percent of annotated rhinos")
        ax.set_title(DATASETS[group],loc="left",fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
    axs[-1].legend(frameon=False,loc="lower center",bbox_to_anchor=(0.5,-0.32),ncol=2)
    fig.savefig(figure_dir / "confusion_rhino_outcomes.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    accuracy = {name: read(path) for name in MODEL_IDS
                if (path := RESULTS / "accuracy" / name / "full_test.json").exists()}
    cases = export(accuracy)
    plot(cases, ROOT / "figures")
    print(f"Verified {len(cases)} species confusion matrices against independent detection metrics", flush=True)
