"""Sensitivity only. Remove earlier-split candidates before refitting the frozen transfer heads."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from replay import fit
from source_check import read, save


def predict(x, t, v, q, labels, num_classes):
    z = x.astype(np.float64)
    z -= z[t].mean(0)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    ref = z[t]

    def kernel(a):
        d = a @ ref.T
        d -= 1
        d *= 2
        return np.exp(d, out=d)

    g = kernel(ref)
    g.flat[:: len(g) + 1] += 0.25
    w = solve(g, np.eye(num_classes)[labels], assume_a="pos")
    return kernel(z[np.r_[v, q]]) @ w


def audit(ds, out):
    meta = read(f"splits/{ds}/split.csv")
    pairs = read(out / "centered" / f"{ds}_pairs.csv")
    classes = sorted({r["label"] for r in meta if r["split"] == "train"})

    def targets(ix):
        return np.array([classes.index(meta[j]["label"]) for j in ix])

    reports = []
    for mode in ["full", "pixels", "geometry40", "candidates"]:
        removed = {
            int(r["j"])
            for r in pairs
            if mode == "candidates"
            or int(r["same_pixels"])
            or (mode == "geometry40" and int(r["inliers"]) >= 40)
        }
        if mode == "full":
            removed = set()
        assert all(meta[j]["split"] != "test" for j in removed)

        def ids(group):
            return np.array(
                [j for j, r in enumerate(meta) if r["split"] == group and j not in removed]
            )

        t, v, q = map(ids, ("train", "val", "test"))
        assert len(set(targets(t))) == len(set(targets(v))) == len(classes)
        names = ["dino", "siglip"]
        s = {
            name: predict(np.load(out / ds / (name + ".npy")), t, v, q, targets(t), len(classes))
            for name in names
        }
        both = np.stack(list(s.values()), axis=-1)
        w = fit(both[: len(v)], targets(v))
        s["MeanTransfer"] = both.mean(-1)
        s["Transfer"] = both @ w
        test_scores = {name: x[len(v) :] for name, x in s.items()}
        if mode == "full":
            reference = test_scores
        fixed = {name: x.argmax(1) for name, x in test_scores.items()}
        y = targets(q)
        orig = read(f"extension/analysis/{ds}/predictions.csv")
        assert [meta[j]["path"] for j in q] == [r["path"] for r in orig]
        for name, p in fixed.items():
            k = int((p == y).sum())
            delta = np.abs(test_scores[name] - reference[name])
            if mode == "candidates":
                assert np.max(delta) > 0 and np.all(delta.max(1) > 0)
            reports.append(
                dict(
                    dataset=ds,
                    exclude=mode,
                    train=len(t),
                    val=len(v),
                    test=len(q),
                    method=name,
                    changed=sum(classes[j] != r[name] for j, r in zip(p, orig)),
                    mean_abs_score_change=delta.mean(),
                    max_abs_score_change=delta.max(),
                    correct=k,
                    accuracy=k / len(q),
                )
            )
        print(reports[-1], flush=True)
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    save(out / "pruned_refit.csv", [r for ds in ("food101", "imagenette") for r in audit(ds, out)])
