"""Create per-run figures and cross-project tables from saved results only."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from dataset import read_json, read_rows

SETS = {"food101": "Food-101 (6 classes)", "imagenette": "Imagenette (10 classes)"}
MODELS = {"cnn": "5-layer CNN", "resnet18": "ResNet-18"}
INK = "#1b314b"
BLUE = "#255fa7"
TEAL = "#087d77"
ORANGE = "#c15623"
GRAY = "#576d82"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#c2d0dc",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "savefig.dpi": 175,
})


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finish(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.23)
    plt.close(fig)


def curves(directory, title, selected):
    runs = read_json(directory / "history.json")
    epochs = [row["epoch"] for row in runs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    fig.suptitle(f"{title}    |    Selected epoch {selected}", weight="bold", fontsize=14)
    for ax, field, metric in zip(axes, ("accuracy", "loss"), ("Accuracy", "Cross-entropy")):
        ax.set_title(metric, loc="left", fontsize=11, pad=10)
        ax.grid(axis="y", color="#dde5ed", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axvline(selected, color=GRAY, ls="--", lw=1.2)
        for split, color, label in [("train", BLUE, "Train"), ("val", ORANGE, "Validation")]:
            values = [row[split + "_" + field] for row in runs]
            ax.plot(epochs, values, label=label, color=color, lw=2)
            if split == "val":
                ax.scatter(selected, values[selected - 1], color=color, zorder=4, s=35)
        ax.set_xlabel("Epoch")
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
        if field == "accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0, 1.03)
        else:
            ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc="best")
    finish(fig, directory / "training_curves.png")


def confusion(directory, title, key, scores, names):
    mat = np.asarray(scores["confusion"])
    n = len(names)
    fig, ax = plt.subplots(figsize=(7.8, 7.2), layout="constrained")
    palette = LinearSegmentedColormap.from_list("pj3", ["#f1f6fa", "#69bbbd", "#125778"])
    ax.imshow(mat, cmap=palette, vmin=0, vmax=mat.max())
    ax.set_xticks(range(n), names, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), names)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=9)
    ax.set_title(
        f"{title}\nTest accuracy {scores['accuracy']:.2%}    |    Macro F1 {scores['macro_f1']:.4f}",
        fontsize=12, linespacing=1.65, pad=15,
    )
    ax.set_xlabel("Predicted label", labelpad=10)
    ax.set_ylabel("True label", labelpad=10)
    for i, row in enumerate(mat):
        for j, count in enumerate(row):
            ax.text(
                j, i, str(count), ha="center", va="center", fontsize=10,
                weight="bold" if i == j else "normal",
                color="white" if count > 0.68 * mat.max() else INK,
            )
    finish(fig, directory / f"confusion_{key}.png")
    save_table(directory / f"confusion_{key}.csv", [
        {"true_label": name, **dict(zip(names, row))}
        for name, row in zip(names, mat)
    ])
    return [
        {
            "method": key,
            "label": label,
            "n": int(mat[i].sum()),
            "correct": int(mat[i, i]),
            "precision": mat[i, i] / max(1, mat[:, i].sum()),
            "recall": mat[i, i] / mat[i].sum(),
            "f1": 2 * mat[i, i] / (mat[i].sum() + mat[:, i].sum()),
        }
        for i, label in enumerate(names)
    ]


def overview(results, summary):
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.1), layout="constrained")
    fig.suptitle("Official test accuracy by method", fontsize=15, weight="bold")
    colors = [GRAY, GRAY, GRAY, GRAY, BLUE, BLUE, TEAL, TEAL]
    names = [
        "HSV", "SIFT BoVW", "Spatial HSV + SIFT", "Full fusion",
        "CNN", "CNN + SVM", "ResNet-18", "ResNet-18 + SVM",
    ]
    for ax, (dataset, title) in zip(axes, SETS.items()):
        group = [
            row for row in summary
            if row["dataset"] == dataset
            and (row["project"] == "PJ3" or row["classifier"] == "RBF SVM")
        ]
        scores = [float(row["accuracy_pct"]) for row in group]
        bars = ax.barh(names, scores, color=colors, height=0.64)
        ax.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=9)
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="x", color="#dde5ed", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.axhline(3.5, color="#b3c1cc", lw=0.9)
    finish(fig, results / "comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    results = parser.parse_args().results
    pj2 = read_rows(Path(__file__).with_name("pj2.csv"))
    summary = []
    deltas = []
    for dataset, label in SETS.items():
        for item in pj2:
            if item["dataset"] == dataset:
                if item["correct"]:
                    exact = 100 * int(item["correct"]) / int(item["n"])
                    assert round(exact, 2) == float(item["accuracy_pct"])
                summary.append({"project": "PJ2", **item})
        references = [row for row in summary if row["dataset"] == dataset
                      and row["classifier"] == "RBF SVM"]
        for model, backbone in MODELS.items():
            directory = results / model / dataset
            cfg = read_json(directory / "metrics.json")
            title = f"{label}   /   {backbone}"
            curves(directory, title, cfg["best_epoch"])
            per_class = []
            for key, classifier in [(model, "End-to-end"), ("frozen_svm", "Linear SVM")]:
                scores = cfg[key]
                per_class.extend(confusion(
                    directory, title + "   /   " + classifier, key, scores, cfg["class_order"]
                ))
                summary.append({
                    "project": "PJ3",
                    "dataset": dataset,
                    "features": backbone,
                    "classifier": classifier,
                    "accuracy_pct": f"{100 * scores['accuracy']:.6f}",
                    "macro_f1": f"{scores['macro_f1']:.6f}",
                    "correct": scores["correct"],
                    "n": scores["n"],
                    "table": "",
                })
                for ref in references:
                    baseline = float(ref["accuracy_pct"])
                    if ref["correct"]:
                        baseline = 100 * int(ref["correct"]) / int(ref["n"])
                    deltas.append({
                        "dataset": dataset,
                        "backbone": backbone,
                        "classifier": classifier,
                        "pj2_rbf_features": ref["features"],
                        "accuracy_delta_pp": f"{100 * scores['accuracy'] - baseline:+.4f}",
                        "correct_delta": scores["correct"] - int(ref["correct"])
                        if ref["correct"] else "",
                        "macro_f1_delta": f"{scores['macro_f1'] - float(ref['macro_f1']):+.4f}"
                        if ref["macro_f1"] else "",
                    })
            save_table(directory / "per_class.csv", per_class)
    save_table(results / "comparison.csv", summary)
    save_table(results / "vs_pj2.csv", deltas)
    overview(results, summary)


if __name__ == "__main__":
    main()
