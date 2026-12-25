"""Replay classifiers on saved features. No image files or GPU required."""
import argparse
import json
from pathlib import Path

import numpy as np

from src import deep, traditional
from src.data import COUNTS, D, T, ROOT, Dataset
from src.evaluate import read_csv, save_metrics
from src.mgr import BRANCHES


def check_scores(source, data, method, scores):
    folder = source / "results" / data.name / method
    error = 0.
    for split in ("val", "test"):
        rows = read_csv(folder / f"{split}.csv")
        idx = np.flatnonzero(data.split == split)
        assert [r["path"] for r in rows] == [data.rel[i] for i in idx]
        assert [r["true"] for r in rows] == [data.classes[data.y[i]] for i in idx]
        assert [r["pred"] for r in rows] == [data.classes[i] for i in scores[idx].argmax(1)]
        expected = np.array([[float(r[f"s_{i}"]) for i in range(len(data.classes))] for r in rows])
        if method in BRANCHES:
            expected *= -1
        diff = float(np.max(np.abs(expected - scores[idx])))
        error = max(error, diff)
        np.testing.assert_allclose(scores[idx], expected, rtol=0, atol=1e-5 if method in D else 1e-8)
    return error


def replay(source, out, names, ids):
    out.mkdir(parents=True, exist_ok=False)
    errors = {}
    for name in names:
        data = Dataset(name, root=source)
        data.write_index(out)
        for group, module in [(T, traditional), (D, deep)]:
            selected = [m for m in group if m in ids]
            if not selected:
                continue
            for method, scores in module.cached(source, name, selected):
                errors[f"{name}/{method}"] = check_scores(source, data, method, scores)
                measured = save_metrics(data, out, method, scores)
                saved = source / "results" / name / method / "metrics.json"
                assert measured == json.loads(saved.read_text()), saved
    (out / "max_abs_error.json").write_text(json.dumps(errors, indent=2) + "\n")
    print(f"Verified {len(errors)} runs. Largest absolute score difference: {max(errors.values()):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("replay"), help="A new directory")
    parser.add_argument("--dataset", choices=COUNTS)
    parser.add_argument("--ids", nargs="+", choices=T + D, default=T + D)
    args = parser.parse_args()
    replay(args.source, args.out, [args.dataset] if args.dataset else COUNTS, args.ids)
