"""Choose one recipe per dataset using validation only, then seal both choices together."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from src.combine import calibrate, weighted
from src.data import REFINE_SEEDS

from .predict import combine, components, digest, extract, labels, model_files, old_branches
from .train import EPOCHS, ROOT, SPLITS, rows, save

NAMES = {
    "old": "原 DeepAvg",
    "160": "整图 160",
    "192": "整图 192",
    "224": "整图 224",
    "multi": "多尺度",
    "center": "多尺度＋中心",
    "five": "多尺度＋五裁切",
}
GRID = [(key, 0.0) for key in NAMES] + [(m, a) for m in ("multi", "five") for a in (0.25, 0.5)]


def assess(z, y):
    def loss(k):
        return float(-log_softmax(z * k, axis=1)[np.arange(len(y)), y].mean())

    fit = minimize_scalar(loss, method="bounded", bounds=(0.1, 10.0))
    assert fit.success and np.isfinite(z).all()
    return dict(correct=int(sum(z.argmax(1) == y)), nll=fit.fun, scale=fit.x)


def choose(ds, logits):
    names = labels(ds)
    y = np.array([names.index(r["label"]) for r in rows(ds, "val")])
    baseline = old_branches(ds, "val")
    weights = calibrate(baseline, y)
    old = weighted(baseline, weights)
    scores = {key: z.mean(0) for key, z in logits.items()}

    def std(z):
        return float((z - z.mean(axis=1, keepdims=True)).std())

    candidates = []
    for mode, share in GRID:
        name = NAMES[mode]
        if share:
            name += f"＋旧{share:.0%}"
        rule = dict(name=name, mode=mode, old_share=share)
        if share:
            rule.update(old_std=std(old), new_std=std(weighted(scores, components(mode))))
        candidates.append(rule | assess(combine(old, scores, rule), y))
    winner = max(candidates, key=lambda r: (r["correct"], -r["nll"]))
    return dict(selected=winner, baseline_weights=weights, candidates=candidates)


def checkpoints(ds, folder):
    summary = []
    for seed in REFINE_SEEDS:
        h = json.loads((folder / str(seed) / "history.json").read_text())
        assert (ds, seed, SPLITS[ds]) == (h["dataset"], h["seed"], h["split_sha256"])
        assert [r["epoch"] for r in h["history"]] == list(range(1, EPOCHS + 1))
        best = max(h["history"], key=lambda r: (r["correct"], -r["nll"]))
        assert h["selected"] == best["epoch"]
        summary.append(dict(seed=seed, **best))
    return summary


def sources():
    return {
        name: digest(ROOT / name)
        for name in (
            "experiment/train.py",
            "experiment/select.py",
            "experiment/predict.py",
            "experiment/PROTOCOL.md",
            "experiment/evaluate.py",
            "src/data.py",
            "src/deep.py",
            "src/evaluate.py",
            "src/refine.py",
            "run_extension.py",
            "src/models.py",
            "src/combine.py",
        )
    }


def freeze(data, out):
    lock = out / "locked.json"
    if lock.exists() or (out / "summary.json").exists():
        raise FileExistsError("Use a new run directory for a new experiment.")
    records = {}
    for ds in SPLITS:
        folder = out / ds
        chosen = checkpoints(ds, folder)
        logits = extract(ds, "val", folder, data, components("five"))
        np.savez_compressed(folder / "validation.npz", **logits)
        records[ds] = choose(ds, logits) | dict(
            checkpoints=chosen,
            models=model_files(folder),
            validation_sha256=digest(folder / "validation.npz"),
        )
        print(ds, records[ds]["selected"], flush=True)
    save(lock, dict(splits=SPLITS, source=sources(), datasets=records))
    print("Locked", digest(lock))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    freeze(args.data, args.out)
