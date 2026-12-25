"""Figures 3 and 4. All comparisons use paired predictions on the test split."""
import csv
from shutil import copyfile

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .data import D, NAMES, T, Dataset
from .table import draw_table

SETS = {"food101": "Food-101 (6 classes)", "imagenette": "Imagenette"}
PAIRS = [("T7", "T4"), ("D5", "D2"), ("D5", "D4")]
STYLE = {"font.family": "sans-serif", "font.size": 10, "pdf.fonttype": 42,
         "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
         "svg.fonttype": "none", "svg.hashsalt": "pj4"}


def save(fig, stem):
    for ext in (".svg", ".pdf", ".png"):
        fig.savefig(stem.with_suffix(ext), dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_predictions(data, out):
    """Use manifest row IDs, even when a CSV has been sorted for inspection."""
    ids = np.flatnonzero(data.split == "test")
    tables = {}
    for method in T + D:
        path = out / "results" / data.name / method / "test.csv"
        with path.open(encoding="utf-8-sig") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["row"]))
        for i, row in zip(ids, rows, strict=True):
            if (int(row["row"]), row["path"], row["true"]) != (i, data.rel[i], data.classes[data.y[i]]):
                raise ValueError(f"{path}: manifest mismatch at row {i}")
        tables[method] = rows
    return tables


def recall_rows(data, tables):
    truth = np.array([r["true"] for r in tables["T1"]])
    correct = {m: np.array([r["pred"] for r in rows]) == truth for m, rows in tables.items()}
    for label, name in zip(data.classes, NAMES[data.name]):
        mask = truth == label
        n = int(mask.sum())
        row = dict(dataset=data.name, label=label, name=name, n=n)
        for m, hit in correct.items():
            row[f"{m}_correct"] = int(hit[mask].sum())
            row[f"{m}_recall"] = row[f"{m}_correct"] / n
        for new, old in PAIRS:
            row[f"{new}_minus_{old}_pp"] = 100 * (row[f"{new}_correct"] - row[f"{old}_correct"]) / n
        yield row


def heatmap(rows, folder):
    values = np.array([[r[f"{a}_minus_{b}_pp"] for a, b in PAIRS] for r in rows])
    limit = max(2, 2 * np.ceil(np.abs(values).max() / 2))
    cmap = LinearSegmentedColormap.from_list("change", ["#b84b16", "#fcfbf7", "#145ab0"])
    fig = plt.figure(figsize=(10.8, 4.9))
    fig.text(.5, .96, "Change in test recall by class (percentage points)", ha="center", fontsize=13)
    for x, (key, title) in zip([.16, .665], SETS.items()):
        idx = [i for i, r in enumerate(rows) if r["dataset"] == key]
        height = len(idx) * .074
        ax = fig.add_axes([x, .79 - height, .32, height])
        mesh = ax.pcolormesh(values[idx], cmap=cmap, vmin=-limit, vmax=limit,
                             edgecolors="white", linewidth=.8)
        ax.invert_yaxis()
        ax.set_title(title, pad=9, fontsize=11)
        ax.set_xticks(np.arange(3) + .5, [f"{a} − {b}" for a, b in PAIRS])
        ax.set_yticks(np.arange(len(idx)) + .5, [f"{rows[i]['name']} ({rows[i]['n']})" for i in idx])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(values[idx]):
            color = "white" if abs(value) > .72 * limit else "black"
            ax.text(j + .5, i + .5, f"{value:+.1f}" if value else "0",
                    ha="center", va="center", color=color)
    bar = fig.colorbar(mesh, cax=fig.add_axes([.075, .249, .395, .024]),
                       orientation="horizontal", ticks=np.linspace(-limit, limit, 5))
    bar.outline.set_visible(False)
    fig.text(.272, .117, "T4  Five features      T7  Rank fusion", ha="center")
    fig.text(.272, .054, "D2  Mean      D4  Product      D5  Both", ha="center")
    save(fig, folder / "fig3")


def show_image(ax, rgb, box):
    image = ax.inset_axes(box)
    image.imshow(rgb)
    image.set_axis_off()


def rank_panel(ax, rgb, rows, names):
    show_image(ax, rgb, [0, .31, .344, .56])
    for i, (key, value) in enumerate([("True", rows["T7"]["true"]), ("T4", rows["T4"]["pred"]),
                                       ("T7", rows["T7"]["pred"])]):
        ax.text(.01, .223 - i * .09, key)
        ax.text(.095, .223 - i * .09, names[value])
    columns = [.39, .66, .74, .82, .94]
    for x, text in zip(columns, ["Class", "G", "L", "T4", "T7 cost"]):
        ax.text(x, .807, text, ha="left" if x == columns[0] else "center")
    ax.hlines([.775, .015], .38, 1, lw=.8, color="black")
    step = .76 / len(names)
    for j, (label, name) in enumerate(names.items()):
        y = .775 - (j + .5) * step
        if label == rows["T7"]["pred"]:
            ax.axhspan(y - step / 2, y + step / 2, xmin=.38, color="#deecfa", lw=0)
        ax.text(columns[0], y, name, va="center")
        for x, m in zip(columns[1:4], ["T1", "T2", "T4"]):
            ax.text(x, y, f"{float(rows[m][f'r_{j}']):g}", ha="center", va="center")
        ax.text(columns[4], y, f"{float(rows['T7'][f's_{j}']):.3f}", ha="center", va="center")


def response_panel(ax, rgb, rows, names, maps):
    """Each map has its own scale. Color the channel RMS, never a class score."""
    for x, label in zip([.16, .5, .84], ["Input", "D5 mean RMS", "D5 product RMS"]):
        ax.text(x, .805, label, ha="center")
    show_image(ax, rgb, [0, .239, .32, .52])
    ax.text(.16, .15, "True   " + names[rows["D5"]["true"]], ha="center")
    cmap = plt.get_cmap("magma")
    for x, response in zip([.5, .84], maps):
        lo, hi = response.min(), response.max()
        scaled = (response - lo) / max(hi - lo, 1e-8)
        heat = cv2.resize(scaled, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        overlay = .44 * rgb / 255 + .56 * cmap(heat)[..., :3]
        show_image(ax, overlay, [x - .16, .239, .32, .52])
        bar = ax.inset_axes([x - .062, .16, .124, .027])
        bar.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap)
        bar.set_axis_off()
        ax.text(x - .072, .15, f"{lo:.2f}", ha="right")
        ax.text(x + .072, .15, f"{hi:.2f}")
    for x, m in zip([.16, .5, .84], ["D2", "D4", "D5"]):
        ax.text(x, .022, f"{m}   {names[rows[m]['pred']]}", ha="center")


def cases(data, tables, out):
    folder = out / "figures" / "cases"
    folder.mkdir(exist_ok=True)
    names = dict(zip(data.classes, NAMES[data.name]))
    order = np.random.default_rng(42).permutation(len(tables["T1"]))
    with np.load(out / "features" / data.name / "deep/D5/features.npz") as cache:
        a, b = cache["A_rms"], cache["B_rms"]
        np.testing.assert_array_equal(cache["row"], np.arange(len(data.y)))
    fig = plt.figure(figsize=(11.2, 7.4))
    fig.text(.5, .967, f"{SETS[data.name]}   /   Test images", ha="center", fontsize=13)
    fig.text(.5, .916, "T4 → T7     T7 picks the lowest cost from the ranks of color (G), SIFT (L) and five features (T4).",
             ha="center", fontsize=11)
    fig.text(.5, .454, "D4 → D5     Mean (D2), product (D4) and both (D5). The two maps come from the same D5 pass.",
             ha="center", fontsize=11)
    for y, old, new in [(.5, "T4", "T7"), (.035, "D4", "D5")]:
        for x, change in [(.015, "Corrected"), (.525, "New error")]:
            ax = fig.add_axes([x, y, .46, .39], xlim=(0, 1), ylim=(0, 1))
            ax.set_axis_off()
            # First match in a fixed shuffle, without looking at confidence or images.
            matches = [i for i in order if tables[old][i]["pred"] != tables[new][i]["pred"]
                       and tables[new if change == "Corrected" else old][i]["pred"] == tables[old][i]["true"]]
            item = dict(dataset=data.name, before=old, after=new, change=change, n=len(matches),
                        row="", path="", true="", old_pred="", new_pred="", image="", scores="", maps="")
            title = f"{change}   (n = {len(matches)})"
            if not matches:
                # Keep the zero count in the index and label the unchanged control separately.
                yield item
                correct = change == "Corrected"
                control = "Both correct" if correct else "Same error"
                matches = [i for i in order if tables[old][i]["pred"] == tables[new][i]["pred"]
                           and (tables[old][i]["pred"] == tables[old][i]["true"]) == correct]
                item = dict(item, change=control, n=len(matches))
                title = f"{change}   0     /     {control}   {len(matches):,}"
            ax.text(.5, .933, title, ha="center", fontsize=11)
            if matches:
                rows = {m: table[matches[0]] for m, table in tables.items()}
                i = int(rows[new]["row"])
                src = data.paths[i]
                stem = f"{data.name}_{new}_{i}"
                item.update(row=i, path=data.rel[i], true=rows[new]["true"], old_pred=rows[old]["pred"],
                            new_pred=rows[new]["pred"], image=stem + src.suffix, scores=stem + ".csv")
                copyfile(src, folder / item["image"])
                # Keep the original row schema, including rank columns where available.
                write_rows(folder / item["scores"], [dict(r, method=m) for m, r in rows.items()])
                rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
                if new == "T7":
                    rank_panel(ax, rgb, rows, names)
                else:
                    item["maps"] = stem + ".npz"
                    np.savez(folder / item["maps"], row=i, A_rms=a[i], B_rms=b[i])
                    response_panel(ax, rgb, rows, names, [a[i], b[i]])
            yield item
    save(fig, folder.parent / f"fig4_{data.name}")


@mpl.rc_context(STYLE)
def draw(out, images=None):
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    summary = out / "results" / "summary"
    summary.mkdir(exist_ok=True, parents=True)
    recalls, index = [], []
    for key in SETS:
        data = Dataset(key, images, root=out)
        tables = read_predictions(data, out)
        recalls.extend(recall_rows(data, tables))
        if images is not None:
            index.extend(cases(data, tables, out))
    write_rows(summary / "recall.csv", recalls)
    heatmap(recalls, folder)
    draw_table(out)
    if index:
        write_rows(folder / "cases" / "index.csv", index)
