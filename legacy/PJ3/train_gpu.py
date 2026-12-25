"""Train the original ResNet-18 on one CUDA GPU and fit a frozen-feature SVM."""
import argparse
import csv
import json
import platform
import shutil
import time
import warnings
from pathlib import Path

import cupy as cp
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import dataset as ds
import gpu
import project3 as pj


def device_info():
    count = cp.cuda.runtime.getDeviceCount()
    if count != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to a single GPU before running")
    device = cp.cuda.runtime.getDeviceProperties(0)
    return {
        "name": device["name"].decode(),
        "pci_bus": int(device["pciBusID"]),
        "visible_devices": count,
        "python": platform.python_version(),
        "cupy": cp.__version__,
        "numpy": np.__version__,
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
    }


def evaluate(model, pair, batch, mean, std):
    images, labels = pair
    features, predictions = [], []
    total = 0.0
    for start in range(0, len(labels), batch):
        x = pj.normalize(images[start:start + batch], mean, std)
        y = cp.asarray(labels[start:start + batch])
        logits, vectors = model.forward(cp.asarray(x), training=False)
        loss, _ = gpu.cross_entropy(logits, y)
        predictions.append(logits.argmax(axis=1))
        features.append(vectors)
        total += float(loss) * len(y)
    return (
        cp.concatenate(predictions).get(),
        cp.concatenate(features).get(),
        total / len(labels),
    )


def fit_network(model, data, rng, batch, epochs, checkpoint, mean, std):
    images, labels = data["train"]
    optimizer = gpu.AdamW()
    best = (-1, -np.inf)
    history = []
    for epoch in range(1, epochs + 1):
        start_time = time.monotonic()
        order = rng.permutation(len(labels))
        phase = np.pi * (epoch - 1) / max(1, epochs - 1)
        rate = 0.0015 * (0.2 + 0.8 * (1 + np.cos(phase)) / 2)
        correct = 0
        train_loss = 0.0
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            x = pj.normalize(pj.augment(images[idx], rng), mean, std)
            y = cp.asarray(labels[idx])
            logits, _ = model.forward(cp.asarray(x), training=True)
            loss, grad = gpu.cross_entropy(logits, y)
            if not np.isfinite(float(loss)):
                raise FloatingPointError("Non-finite cross entropy")
            optimizer.step(model.backward(grad), rate)
            train_loss += float(loss) * len(y)
            correct += int((logits.argmax(axis=1) == y).sum())
        pred, _, val_loss = evaluate(model, data["val"], batch, mean, std)
        truth = data["val"][1]
        val_correct = int(np.sum(pred == truth))
        if not np.isfinite(val_loss):
            raise FloatingPointError("Non-finite validation loss")
        record = {
            "epoch": epoch,
            "learning_rate": float(rate),
            "train_loss": train_loss / len(labels),
            "train_accuracy": correct / len(labels),
            "val_loss": val_loss,
            "val_accuracy": val_correct / len(truth),
            "seconds": round(time.monotonic() - start_time, 3),
        }
        history.append(record)
        if (val_correct, -val_loss) > best:
            best = val_correct, -val_loss
            selected = record
            model.save(checkpoint, mean, std)
        pj.save_json(checkpoint.parent / "history.json", history)
        print(json.dumps(record), flush=True)
    model.load(checkpoint)
    return selected


def fit_svm(train, y, val, val_y, out):
    candidates = []
    for c in (0.001, 0.01, 0.1, 1.0):
        svm = make_pipeline(
            StandardScaler(),
            LinearSVC(C=c, dual=False, random_state=pj.SEED, max_iter=5000),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            svm.fit(train, y)
        score = float(svm.score(val, val_y))
        print("Validation SVM", c, score)
        candidates.append((score, c, svm))
    score, best_c, classifier = max(candidates, key=lambda row: (row[0], -row[1]))
    np.savez_compressed(
        out / "svm.npz",
        mean=classifier[0].mean_,
        scale=classifier[0].scale_,
        weights=classifier[1].coef_,
        bias=classifier[1].intercept_,
        classes=classifier[1].classes_,
    )
    return classifier, {
        "svm_c": best_c,
        "svm_val_accuracy": score,
        "svm_validation": {str(c): s for s, c, _ in candidates},
    }


def run(args):
    info = device_info()
    print(info)
    out = args.output / args.dataset
    out.mkdir(exist_ok=False, parents=True)
    names, splits, counts, data = ds.prepare(args.data, args.dataset)
    shutil.copyfile(ds.BASE / args.dataset / "split.csv", out / "split.csv")
    images, labels = data["train"]
    mean = (images.mean(axis=(0, 1, 2)) / 255).astype(np.float32)
    std = (images.std(axis=(0, 1, 2)) / 255).astype(np.float32)
    rng = np.random.default_rng(pj.SEED)
    model = gpu.ResNet18(rng, len(names))
    batch = args.batch_size
    selected = fit_network(
        model, data, rng, batch, args.epochs, out / "resnet18.npz", mean, std
    )
    _, train, _ = evaluate(model, data["train"], batch, mean, std)
    val_pred, val, _ = evaluate(model, data["val"], batch, mean, std)
    val_y = data["val"][1]
    if np.mean(val_pred == val_y) != selected["val_accuracy"]:
        raise ValueError("Checkpoint validation failed")
    classifier, selection = fit_svm(train, labels, val, val_y, out)
    # Both choices are final before the first test-set inference.
    net, test, test_loss = evaluate(model, data["test"], batch, mean, std)
    test_y = data["test"][1]
    svm = classifier.predict(test)
    np.savez_compressed(out / "features.npz", train=train, val=val, test=test)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("path", "true_label", "resnet18", "frozen_svm"))
        writer.writerows(
            (path, names[y], names[p], names[q])
            for (path, y), p, q in zip(splits["test"], net, svm)
        )
    metrics = {
        "dataset": args.dataset,
        "model": "resnet18",
        "device": info,
        "seed": pj.SEED,
        "class_order": names,
        "counts": {k: len(v) for k, v in splits.items()},
        "counts_by_class": counts,
        "batch_size": batch,
        "image_size": pj.IMAGE_SIZE,
        "epochs": args.epochs,
        "best_epoch": selected["epoch"],
        "feature_size": int(train.shape[1]),
        "resnet18_val_accuracy": selected["val_accuracy"],
        "resnet18_test_loss": test_loss,
        "resnet18": pj.metrics(test_y, net, names),
        **selection,
        "frozen_svm": pj.metrics(test_y, svm, names),
    }
    pj.save_json(out / "metrics.json", metrics)
    ds.verify_predictions(
        out, "resnet18", names, splits, net, ds.predict_svm(out / "svm.npz", test)
    )
    print("Test", metrics["resnet18"]["accuracy"], metrics["frozen_svm"]["accuracy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=pj.DATASETS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reproduced/resnet18"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) <= 0:
        parser.error("epochs and batch size must be positive")
    with threadpool_limits(limits=3):
        run(args)
