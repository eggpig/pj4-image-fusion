"""Split D5's winning logit margin into mean, product and bias contributions."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from torch.nn import functional as F

from . import refine
from .data import COUNTS, NAMES, ROOT, Dataset
from .deep import normalize_pixels, read_image
from .evaluate import read_csv, write_csv
from .models import Classifier, pool
from .plots import SETS, STYLE


def batch(data, start, size, stats):
    rgb = np.stack([read_image(path) for path in data.paths[start:start + size]])
    return rgb, normalize_pixels(torch.from_numpy(rgb).to(stats.device), stats)


def replay_views(data, idx, model, stats, size):
    """Refined D5 saved only the averaged h. Reconstruct both views on the test split."""
    first = idx[0] // size * size
    parts = []
    for start in range(first, idx[-1] + 1, size):
        _, pixels = batch(data, start, size, stats)
        views = []
        for view in (pixels, pixels.flip(3)):
            extras = {}
            model(view, extras)
            views.append(torch.stack([extras[k] for k in ("a", "b", "h")]))
        parts.append(torch.stack(views).cpu())
    return torch.cat(parts, dim=2)[:, :, idx - first].unbind(1)


def spatial(data, row, model, stats, size, v, scale, target):
    """Divide each cell by both view-specific norms, then align before averaging."""
    start = row // size * size
    rgb, pixels = batch(data, start, size, stats)
    maps = []
    for flipped, denom in enumerate(scale):
        mid = model.body(pixels.flip(3) if flipped else pixels)
        x = model.middle(mid)
        y = F.interpolate(model.deep(model.layer4(mid)), x.shape[-2:], mode="bilinear", align_corners=False)
        x, y = x[row - start].cpu(), y[row - start].cpu()
        paths = torch.stack(((x + y) / 2, x * y))
        norms = pool(paths).norm(dim=1).clamp_min(1e-8)
        cells = (paths * v[:, None, None]).sum(1) / (denom * norms[:, None, None] * x[0].numel())
        maps.append(cells.flip(-1) if flipped else cells)
    cells = torch.stack(maps).mean(0)
    error = (cells.sum((1, 2)) - target).abs().max().item()
    torch.testing.assert_close(cells.sum((1, 2)), target, atol=1e-4, rtol=0)
    return rgb[row - start], cells.numpy(), error


@mpl.rc_context(STYLE)
def draw(data, records, images, maps, stem):
    """One scale for both paths and both examples within a dataset."""
    names = dict(zip(data.classes, NAMES[data.name]))
    colors = LinearSegmentedColormap.from_list("signed", ["#bc4d17", "#fcfbf7", "#145ab0"])
    limit = max(float(np.abs(maps).max()), 1e-6)
    fig, axes = plt.subplots(2, 4, figsize=(10, 6), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    fig.subplots_adjust(top=.84, bottom=.17, left=.02, right=.98, wspace=.10, hspace=.30)
    n = maps.shape[-1] ** 2
    title = "D5" if n == 64 else "Refined D5 (two views)"
    fig.suptitle(f"{SETS[data.name]}     {title} decision margin by location", fontsize=14, y=.975)
    fig.text(.5, .90, f"Sum of {n} mean cells + sum of {n} product cells + bias = winner score − runner-up score",
             ha="center", fontsize=11)
    for row, image, values, (photo, avg, prod, text) in zip(records, images, maps, axes):
        photo.imshow(image)
        photo.set_title("True   " + names[row["true"]], fontsize=11)
        for ax, grid, key in zip((avg, prod), values, ("mean", "product")):
            mesh = ax.pcolormesh(grid, cmap=colors, vmin=-limit, vmax=limit)
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.set_title(f"{key.title()}   {row[key]:+.3f}", fontsize=11)
        for ax in (photo, avg, prod, text):
            ax.set_axis_off()
        correct = row["winner"] == row["true"]
        text.text(0, .93, f"{'Correct' if correct else 'Incorrect'}    /    row {row['row']}", fontsize=11)
        for i, (key, value) in enumerate([("Winner", names[row["winner"]]), ("Runner-up", names[row["runner"]]),
                                          ("Bias", f"{row['bias']:+.3f}"), ("Margin", f"{row['margin']:.3f}")]):
            text.text(0, .72 - .19 * i, key)
            text.text(.99, .72 - .19 * i, value, ha="right")
    bar = fig.colorbar(mesh, cax=fig.add_axes([.30, .084, .40, .023]), orientation="horizontal",
                       ticks=np.linspace(-limit, limit, 5), format="%.3f")
    bar.outline.set_visible(False)
    fig.text(.275, .085, "Supports runner-up", ha="right")
    fig.text(.725, .085, "Supports winner")
    for ext in [".png", ".pdf"]:
        fig.savefig(stem.with_suffix(ext), dpi=300, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


@torch.inference_mode()
def explain(data, out, device, extension=None, base=ROOT):
    ds = data.name
    if extension is None:
        folder = base / "results" / ds / "D5"
        weights = base / "models" / ds / "deep/D5"
        features = base / "features" / ds / "deep/D5"
        config = json.loads((folder / "config.json").read_text())
        stats = [config["mean"], config["std"]]
        size, gain = config["batch_size"], 1.
        model = Classifier("D5", len(data.classes))
    else:
        folder = extension / "results" / ds / "D5_s42"
        weights = features = extension / "models" / ds / "D5_s42"
        config = json.loads((weights / "training.json").read_text())
        assert config["scale"] == refine.SCALE
        stats = config["stats"]
        size, gain = 128, refine.SCALE  # refine.predict uses batches of 128 at inference.
        model = refine.network("D5", len(data.classes), "cpu")
    model.load_state_dict(torch.load(weights / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    rows = read_csv(folder / "test.csv")
    idx = np.flatnonzero(data.split == "test")
    assert [r["path"] for r in rows] == [data.rel[i] for i in idx]
    stats = torch.tensor(stats, device=device if hasattr(data, "paths") else "cpu")
    with np.load(features / "features.npz") as f:
        np.testing.assert_array_equal(f["row"][idx], idx)
        h = torch.from_numpy(f["h"][idx])
        if extension is None:
            a, b = (torch.from_numpy(f[k][idx])[None] for k in ("a", "b"))
        else:
            model.to(device, memory_format=torch.channels_last)
            a, b, views = replay_views(data, idx, model, stats, size)
            torch.testing.assert_close(views.mean(0), h, rtol=0, atol=1e-5)
            model.cpu()
    torch.testing.assert_close(h, F.normalize(a + b, dim=-1, eps=1e-8).mean(0), rtol=0, atol=1e-5)
    scores = torch.tensor([[float(r[f"s_{j}"]) for j in range(len(data.classes))] for r in rows])
    torch.testing.assert_close(model.fc(h) * gain, scores, rtol=0, atol=1e-5)
    rank = scores.argsort(dim=1, descending=True, stable=True)
    win, runner = rank[:, 0], rank[:, 1]
    first, second = scores.gather(1, rank[:, :2]).unbind(1)
    margin = first - second
    # The classifier acts on the mean of normalized views. Count its bias once.
    v = (model.fc.weight[win] - model.fc.weight[runner]) * gain
    bias = (model.fc.bias[win] - model.fc.bias[runner]) * gain
    scale = (a + b).norm(dim=-1).clamp_min(1e-8)
    terms = torch.stack([(v * path).sum(-1) / scale for path in (a, b)], dim=-1).mean(0)
    error = (terms.sum(1) + bias - margin).abs()
    torch.testing.assert_close(terms.sum(1) + bias, margin, atol=1e-5, rtol=0)

    labels = np.array(data.classes)
    records = [dict(dataset=ds, row=i, path=data.rel[i], true=labels[data.y[i]], winner=labels[win[j]],
                    runner=labels[runner[j]], mean=float(terms[j, 0]), product=float(terms[j, 1]),
                    bias=float(bias[j]), margin=float(margin[j]), error=float(error[j]))
               for j, i in enumerate(idx)]
    correct = win.numpy() == data.y[idx]
    result = dict(dataset=ds, n=len(idx), accuracy=correct.mean(), max_margin_error=float(error.max()),
                  opposing_paths=int((terms.prod(1) < 0).sum()))
    # Hold the backbone and linear head fixed. Re-normalize after removing one path.
    for key, kept in [("no_mean", b), ("no_product", a)]:
        masked = F.normalize(kept, dim=-1, eps=1e-8).mean(0)
        pred = (model.fc(masked) * gain).argmax(1).numpy()
        hit = pred == data.y[idx]
        changed = pred != win.numpy()
        result.update({key + "_accuracy": hit.mean(), key + "_flips": int(changed.sum()),
                       key + "_flip_rate": changed.mean(),
                       key + "_fixed": int((hit & ~correct).sum()), key + "_broken": int((~hit & correct).sum())})
        for record, label in zip(records, labels[pred]):
            record[key] = label
    write_csv(out / f"{ds}.csv", records)
    if hasattr(data, "paths"):
        order = np.random.default_rng(42).permutation(len(idx))
        selected = [order[correct[order] == flag][0] for flag in (True, False)]
        model.to(device, memory_format=torch.channels_last)
        images, maps, errors = zip(*(spatial(data, idx[j], model, stats, size, v[j], scale[:, j], terms[j])
                                      for j in selected))
        result["max_cell_sum_error"] = max(errors)
        stem = out / "private" / f"margin_{ds}"
        stem.parent.mkdir(exist_ok=True)
        maps = np.stack(maps)
        np.savez(stem.with_suffix(".npz"), row=idx[selected], mean=maps[:, 0],
                 product=maps[:, 1], bias=bias[selected].numpy(), margin=margin[selected].numpy())
        draw(data, [records[j] for j in selected], images, maps, stem)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Original images for spatial maps and refined D5")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--refined", action="store_true", help="Explain the two-view D5_s42")
    parser.add_argument("--extension", type=Path, default=ROOT / "extension")
    parser.add_argument("--base", type=Path, default=ROOT, help="Output of run_full.py")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.refined and not args.data:
        parser.error("--refined requires --data to recover both views")
    if args.out is None:
        args.out = args.extension / "attribution"
        if args.refined:
            args.out /= "refined"
    results = [explain(Dataset(ds, args.data), args.out, args.device,
                       args.extension if args.refined else None, args.base) for ds in COUNTS]
    write_csv(args.out / "summary.csv", results)
