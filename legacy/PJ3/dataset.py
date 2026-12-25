"""Load the course split and verify it against the archived CNN experiments."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import project3 as pj

BASE = Path(__file__).resolve().parent / "results" / "cnn"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_split(data_dir, dataset):
    archive = BASE / dataset
    cfg = read_json(archive / "metrics.json")
    root = data_dir / pj.DATASETS[dataset][1]
    names, splits = pj.get_split(root, dataset)
    if names != cfg["class_order"]:
        raise ValueError("Class names or ordering differ from the CNN archive")
    expected = read_rows(archive / "split.csv")
    actual = [
        dict(split=subset, path=path, label=names[y])
        for subset, rows in splits.items()
        for path, y in rows
    ]
    if actual != expected:
        raise ValueError("A path, label, split or row order differs from the archive")
    if not all((root / row["path"]).is_file() for row in actual):
        raise ValueError("Missing image")
    counts = {}
    for idx, label in enumerate(names):
        row = {
            key: sum(y == idx for _, y in entries)
            for key, entries in splits.items()
        }
        if row["val"] != round((row["train"] + row["val"]) * 0.10):
            raise ValueError(f"Invalid validation count for {label}")
        counts[label] = row
    return root, names, splits, counts


def prepare(data_dir, dataset):
    cv2.setNumThreads(1)
    root, names, splits, counts = check_split(data_dir, dataset)
    data = pj.materialize_split(root, splits)
    print(dataset, "verified", {k: len(v) for k, v in splits.items()})
    return names, splits, counts, data


def predict_svm(path, vectors):
    with np.load(path) as state:
        # Preserve the StandardScaler transform dtype of the input.
        x = vectors.copy()
        x -= state["mean"]
        x /= state["scale"]
        scores = x @ state["weights"].T + state["bias"]
        return state["classes"][scores.argmax(axis=1)]


def verify_predictions(directory, model_name, names, splits, net, svm):
    rows = read_rows(directory / "predictions.csv")
    cfg = read_json(directory / "metrics.json")
    if len(rows) != len(splits["test"]) or len(net) != len(rows) or len(svm) != len(rows):
        raise ValueError("Prediction count mismatch")
    y = np.array([y for _, y in splits["test"]])
    for row, (path, label) in zip(rows, splits["test"]):
        if (row["path"], row["true_label"]) != (path, names[label]):
            raise ValueError(f"Incorrect prediction order or ground truth at {path}")
    for method, pred in [(model_name, net), ("frozen_svm", svm)]:
        expected = np.array([names.index(row[method]) for row in rows])
        n_diff = int(np.count_nonzero(expected != pred))
        print(method, "prediction mismatches", n_diff, "/", len(expected))
        if n_diff:
            raise ValueError(f"Predictions differ for {method}")
        recalc = pj.metrics(y, pred, names)
        for key, value in recalc.items():
            np.testing.assert_allclose(value, cfg[method][key], rtol=0, atol=1e-12)


def replay_cnn(dataset, data_dir, out):
    names, splits, counts, data = prepare(data_dir, dataset)
    archive = BASE / dataset
    checkpoint = archive / "cnn.npz"
    model = pj.CNN(np.random.default_rng(pj.SEED), len(names))
    model.load(checkpoint)
    with np.load(checkpoint) as state:
        mean, std = state["mean"], state["std"]
    x = data["train"][0]
    np.testing.assert_allclose(x.mean((0, 1, 2)) / 255, mean, atol=1e-7)
    np.testing.assert_allclose(x.std((0, 1, 2)) / 255, std, atol=1e-7)
    features = {}
    for key, (images, labels) in data.items():
        pred, features[key], _ = pj.evaluate(model, images, labels, 32, mean, std)
        print(key, features[key].shape)
        if key == "test":
            svm = predict_svm(archive / "svm.npz", features[key])
            verify_predictions(archive, "cnn", names, splits, pred, svm)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "features.npz", **features)
    pj.save_json(out / "verification.json", {
        "split_rows_match": True,
        "counts_by_class": counts,
        "train_normalization_matches": True,
        "test_predictions_match": ["cnn", "frozen_svm"],
        "replayed": len(splits["test"]),
        "metrics_match": True,
    })


if __name__ == "__main__":
    parser = pj.argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=pj.DATASETS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("replayed"))
    args = parser.parse_args()
    with pj.threadpool_limits(limits=3):
        replay_cnn(args.dataset, args.data, args.output / args.dataset)
