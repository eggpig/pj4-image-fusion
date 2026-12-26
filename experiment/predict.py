"""Shared score computation. Callers choose one split and supply the frozen recipe."""

import hashlib
import json

import numpy as np
import torch

from src.combine import weighted
from src.data import D, REFINE_SEEDS
from src.evaluate import read_csv
from src.refine import SCALE, network

from .train import ROOT, SPLITS, load, rows, views


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def labels(ds):
    return sorted({r["label"] for r in rows(ds, "train")})


def old_branches(ds, part):
    """Read only the eleven scratch-model score tables for this partition."""
    items = rows(ds, part)
    classes = labels(ds)

    manifest = {r["path"]: r["sha256"] for r in read_csv(ROOT / "MANIFEST.csv")}

    def matrix(folder, name):
        file = folder / "results" / ds / name / f"{part}.csv"
        assert digest(file) == manifest[file.relative_to(ROOT).as_posix()]
        table = read_csv(file)
        assert [(r["path"], r["true"]) for r in table] == [(r["path"], r["label"]) for r in items]
        return np.array([[float(r[f"s_{i}"]) for i in range(len(classes))] for r in table])

    z = {name: matrix(ROOT, name) for name in D}
    for name in ["D1", "D5"]:
        z[name + "_avg"] = np.mean(
            [matrix(ROOT / "extension", f"{name}_s{s}") for s in REFINE_SEEDS], axis=0
        )
    return z


def model_files(folder):
    return {
        f"{s}/{f}": digest(folder / str(s) / f)
        for s in REFINE_SEEDS
        for f in ["history.json", "best.pt"]
    }


def components(mode):
    if mode == "old":
        return {}
    if mode in ("160", "192", "224"):
        return {mode: 1.0}
    weights = {"160": 1 / 3, "192": 1 / 3, "224": 1 / 3}
    if mode == "multi":
        return weights
    assert mode in ("center", "five")
    weights = {k: v / 2 for k, v in weights.items()}
    weights["center"] = 0.5 if mode == "center" else 0.1
    if mode == "five":
        weights["corners"] = 0.4
    return weights


def combine(old, scores, rule):
    """Average over seeds; weights on the available views sum to one."""
    if rule["mode"] == "old":
        return old
    new = weighted(scores, components(rule["mode"]))
    a = rule["old_share"]
    if not a:
        return new
    return a * old / rule["old_std"] + (1 - a) * new / rule["new_std"]


@torch.no_grad()
def representation(model, x, stats, view):
    if view == "center":
        return views(model, x, stats, 160, 184 / 224)
    if view == "corners":
        return (
            sum(
                views(model, x[:, i : i + 184, j : j + 184], stats, 160)
                for i in (0, 40)
                for j in (0, 40)
            )
            / 4
        )
    return views(model, x, stats, int(view))


@torch.inference_mode()
def extract(ds, part, folder, data, modes):
    """Cache features by split. No other partition is used for inference."""
    classes = labels(ds)
    x, truth = load(data, ds, part, classes)
    vectors = {mode: [] for mode in modes}
    scores = {mode: [] for mode in modes}
    for seed in REFINE_SEEDS:
        src = folder / str(seed)
        meta = json.loads((src / "history.json").read_text())
        assert (meta["seed"], meta["dataset"], meta["split_sha256"]) == (seed, ds, SPLITS[ds])
        stats = torch.tensor(meta["stats"], device="cuda")
        net = network("D5", len(classes), "cuda")
        net.load_state_dict(torch.load(src / "best.pt", weights_only=True, map_location="cpu"))
        net.eval()
        for name in modes:
            h = representation(net, x, stats, name)
            vectors[name].append(h.cpu().numpy())
            scores[name].append((SCALE * net.fc(h)).double().cpu().numpy())
        if part == "val":
            best = meta["history"][meta["selected"] - 1]
            size = str(best["size"])
            if size in scores:
                logits = torch.tensor(scores[size][-1], device="cuda", dtype=torch.float32)
            else:
                logits = SCALE * net.fc(representation(net, x, stats, size))
            assert int(logits.argmax(1).eq(truth).sum()) == best["correct"]
            nll = torch.nn.functional.cross_entropy(logits, truth).item()
            assert abs(nll - best["nll"]) < 1e-5
        print(ds, part, seed, list(modes), flush=True)
    np.savez(folder / f"{part}_features.npz", **vectors)
    return {m: np.array(arr) for m, arr in scores.items()}
