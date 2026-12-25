"""Reload both classifiers, replay each split, and audit archived test scores."""
import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import dataset as ds
import gpu
import project3 as pj
import train_gpu


def audit(directory, name, dataset, names, splits, data, counts):
    config = ds.read_json(directory / "metrics.json")
    history = ds.read_json(directory / "history.json")
    best = max(history, key=lambda r: (r["val_accuracy"], -r["val_loss"]))
    assert len(history) == config["epochs"]
    assert best["epoch"] == config["best_epoch"]
    assert config["class_order"] == names
    assert config["counts"] == {s: len(rows) for s, rows in splits.items()}
    assert ds.read_rows(directory / "split.csv") == ds.read_rows(
        ds.BASE / dataset / "split.csv"
    )
    cv = config["svm_validation"]
    assert config["svm_c"] == float(max(cv, key=lambda c: (cv[c], -float(c))))
    checkpoint = directory / f"{name}.npz"
    if name == "cnn":
        cls, evaluate = pj.CNN, pj.evaluate
    else:
        cls, evaluate = gpu.ResNet18, train_gpu.evaluate
    model = cls(np.random.default_rng(pj.SEED), len(names))
    model.load(checkpoint)
    with np.load(checkpoint) as weights:
        mean, std = weights["mean"], weights["std"]
    train = data["train"][0]
    np.testing.assert_allclose(train.mean((0, 1, 2)) / 255, mean, atol=1e-7)
    np.testing.assert_allclose(train.std((0, 1, 2)) / 255, std, atol=1e-7)
    batch = config["batch_size"]
    report = {
        "dataset": dataset,
        "model": name,
        "counts_by_class": counts,
        "selection_verified": True,
        "train_normalization_verified": True,
        "replay": {},
    }
    all_rows = []
    with np.load(directory / "features.npz") as saved:
        for key, pair in data.items():
            x, y = pair
            args = (x, y) if name == "cnn" else (pair,)
            net, vec, _ = evaluate(model, *args, batch, mean, std)
            assert vec.shape == (len(y), config["feature_size"])
            assert np.isfinite(vec).all()
            np.testing.assert_allclose(vec, saved[key], atol=2e-5, rtol=1e-5)
            svm = ds.predict_svm(directory / "svm.npz", vec)
            report["replay"][key] = {
                "count": len(y),
                "max_feature_difference": float(np.abs(vec - saved[key]).max()),
                name: float(np.mean(net == y)),
                "frozen_svm": float(np.mean(svm == y)),
            }
            if key == "val":
                assert np.mean(net == y) == config[name + "_val_accuracy"]
                assert np.mean(svm == y) == config["svm_val_accuracy"]
            if key == "test":
                ds.verify_predictions(directory, name, names, splits, net, svm)
                report["test_prediction_mismatches"] = {name: 0, "frozen_svm": 0}
                report["metrics_verified"] = True
                if name == "resnet18":
                    cpu = pj.ResNet18(np.random.default_rng(42), len(names))
                    cpu.load(checkpoint)
                    logits, features = cpu.forward(pj.normalize(x[:8], mean, std))
                    np.testing.assert_allclose(features, vec[:8], atol=0.001, rtol=0.001)
                    np.testing.assert_array_equal(logits.argmax(1), net[:8])
                    report["numpy_checkpoint_replay_count"] = 8
            all_rows.extend(
                (key, path, names[truth], names[p], names[q])
                for (path, truth), p, q in zip(splits[key], net, svm)
            )
    with (directory / "predictions_all.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "path", "true_label", name, "frozen_svm"])
        writer.writerows(all_rows)
    pj.save_json(directory / "replay.json", report)
    print(dataset, name, "verified", len(all_rows), "images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=pj.DATASETS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(train_gpu.device_info())
    names, splits, counts, data = ds.prepare(args.data, args.dataset)
    for name in ("cnn", "resnet18"):
        audit(
            args.results / name / args.dataset, name, args.dataset,
            names, splits, data, counts,
        )


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
