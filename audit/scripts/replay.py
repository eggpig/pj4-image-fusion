"""Independent 64-bit solve, calibration, shuffled-label controls and cache provenance."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from src.transfer import model_for

from blind import encode


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def recheck(net, root, ds, key, records, raw):
    """Compare non-bit-identical vectors again with the exact archived batch shape."""
    old = np.load(f"extension/transfer/{ds}/{key}.npz")["x"]
    fresh = np.load(root / ds / (key + ".npy"))
    assert len(fresh) == len(old) == len(records)
    changed = np.where((old != fresh).any(1))[0]
    record = np.load(root / ds / (key + "_check.npz"))
    order = record["order"]
    bucket = np.zeros(len(records), int)
    counts = [sum(r["split"] == s for r in records) for s in ("train", "val", "test")]
    for ids in np.split(order, np.cumsum(counts)[:-1]):
        if len(ids) % 64:
            bucket[ids[-(len(ids) % 64) :]] = len(ids) % 64
    bucket[bucket == 0] = 64
    orig = np.full(len(records), 64)
    if len(records) % 64:
        orig[-(len(records) % 64) :] = len(records) % 64
    same_shape = int((bucket[changed] == orig[changed]).sum())
    size = 336 if key == "dino" else 224

    def read(i):
        im = cv2.imread(str(raw / records[i]["path"]))
        return cv2.resize(
            cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_CUBIC
        )

    mismatches = 0
    for start in sorted(set((changed // 64) * 64)):
        imgids = range(start, min(start + 64, len(records)))
        result = encode(net, [read(i) for i in imgids], key == "dino")
        mismatches += int((result != old[start : start + len(result)]).any(1).sum())
    return dict(
        samples=len(old),
        different_after_shuffle=len(changed),
        different_with_same_shape=same_shape,
        min_cosine=float(record["cos"].min()),
        max_abs_difference=float(record["maximum"].max()),
        different_replaying_original_batches=mismatches,
    )


def heads(x, y, classes):
    """Labels y and centering inputs restricted to train. Validation and test are queries only."""
    n = len(y)
    z = x.astype("float64")
    z -= z[:n].mean(axis=0)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    t = z[:n]
    target = np.eye(classes)[y]
    right = np.hstack([target] + [np.random.default_rng(s).permutation(target) for s in range(5)])

    def kernel(a):
        k = a @ t.T
        k -= 1.0
        k *= 2
        return np.exp(k, out=k)

    g = kernel(t)
    g.flat[:: n + 1] += 0.25
    factor = cho_factor(g, overwrite_a=True)
    w = cho_solve(factor, right)
    del factor, g
    k = kernel(z[n:])
    return np.stack(np.hsplit(k @ w, 6)), y[k.argmax(1)]


def fit(x, y):
    """Scale is estimated only on the validation rows passed in here."""
    centered = x - x.mean(axis=1, keepdims=True)
    scales = centered.std(axis=(0, 1))
    a = centered / scales
    target = np.eye(a.shape[1])[y]

    def value(w):
        pred = a @ w
        nll = -np.mean(log_softmax(pred, 1)[np.arange(len(y)), y])
        grad = ((softmax(pred, 1) - target)[:, :, None] * a).sum((0, 1)) / len(y)
        return nll + 0.001 * (w @ w), grad + 0.002 * w

    r = minimize(
        value, np.ones(2), jac=True, method="SLSQP", bounds=[(0, None)] * 2, options={"ftol": 1e-12}
    )
    assert r.success
    return r.x / scales


def audit(ds, folder):
    base = Path("extension/analysis") / ds
    entries = rows(f"splits/{ds}/split.csv")
    train = [r for r in entries if r["split"] == "train"]
    val = [r for r in entries if r["split"] == "val"]
    labels = sorted({r["label"] for r in train})

    def target(part):
        return np.array([labels.index(r["label"]) for r in part])

    n, v = len(train), len(val)
    keys = ["dino", "siglip"]
    scores = {}
    info = {}
    for key in keys:
        f = np.load(folder / ds / (key + ".npy"))
        sets, near = heads(f, target(train), len(labels))
        scores[key] = sets[0]
        info[key] = (sets[1:, v:].argmax(-1), near[v:])
    combined = np.stack([scores[k] for k in keys], axis=2)
    w = fit(combined[:v], target(val))
    scores["MeanTransfer"] = combined.mean(axis=2)
    scores["Transfer"] = combined @ w
    frozen = {m: z[v:].argmax(1) for m, z in scores.items()}
    # No test target or previously published prediction is consulted before this point.
    test = entries[n + v :]
    truth = target(test)
    old = rows(base / "predictions.csv")
    assert [r["path"] for r in old] == [r["path"] for r in test]
    out = dict(validation_weights=w.tolist(), predictions={})
    for k, pred in frozen.items():
        o = np.array([labels.index(r[k]) for r in old])
        out["predictions"][k] = dict(
            correct=int(sum(pred == truth)), total=len(test), changed_predictions=int(sum(pred != o))
        )
    for k, (shuffled, near) in info.items():
        out[k] = dict(
            shuffled_accuracy=np.mean(shuffled == truth, axis=1).tolist(),
            nearest_correct=int(sum(near == truth)),
        )
    print(ds, json.dumps(out), flush=True)
    (folder / ds / "independent.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--check", choices=["dino", "siglip"])
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.check:
        key = args.check
        model = model_for(key, args.weights)
    for ds, folder in [("food101", "food-101"), ("imagenette", "imagenette2-320")]:
        if args.check:
            data = args.data / folder
            if ds == "food101" and not data.exists():
                data = args.data / "food-101-coursework-6classes"
            result = recheck(model, args.out, ds, key, rows(f"splits/{ds}/split.csv"), data)
            print(ds, key, result, flush=True)
            (args.out / ds / (key + "_recheck.json")).write_text(json.dumps(result, indent=2))
        else:
            audit(ds, args.out)
