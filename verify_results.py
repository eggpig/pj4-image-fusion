"""Verify the archive, fusion rules and cached predictions. Optional image check."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from run_cached import replay
from src import deep, mgr, traditional
from src.data import COUNTS, D, ROOT, T, Dataset
from src.evaluate import read_csv
from src.summary import summarize
from src.models import Classifier, normalize, pool


def integrity():
    for row in read_csv(ROOT / "MANIFEST.csv"):
        path = ROOT / row["path"]
        assert path.stat().st_size == int(row["bytes"]), path
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"], path


@torch.inference_mode()
def operators():
    torch.manual_seed(42)
    x, y = torch.randn(2, 2, 128, 8, 8)
    a, b = normalize(pool((x + y) / 2)), normalize(pool(x * y))
    model = Classifier("D3", 6).eval()
    for param in model.aff.parameters():
        param.zero_()
    torch.testing.assert_close(model.aff(x, y), (x + y) / 2)
    for method, answer in zip(D, (pool(y), a, pool((x + y) / 2), b, a + b)):
        model.method = method
        torch.testing.assert_close(model.fuse(x, y, None), answer)


def check_traditional(data):
    n = COUNTS[data.name][0]
    folder = ROOT / "models" / data.name
    folds = np.zeros(n, int)
    for fold, (_, held) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42)
                                     .split(data.y[:n], data.y[:n]), 1):
        folds[held] = fold
    rows = read_csv(folder / "mgr/oof.csv")
    assert [r["path"] for r in rows] == data.rel[:n]
    assert [r["label"] for r in rows] == [data.classes[i] for i in data.y[:n]]
    np.testing.assert_array_equal([int(r["fold"]) for r in rows], folds)
    oof = {m: np.array([[float(r[m + "_" + c]) for c in data.classes] for r in rows]) for m in T[:4]}
    for name, branches in mgr.BRANCHES.items():
        model = json.loads((folder / "mgr" / (name + ".json")).read_text())
        assert model["branches"] == branches and min(model["weights"]) >= 0
        assert all(np.isfinite(oof[m]).all() for m in branches)
        singles = [int(len(group) == 1) for group in model["subsets"]]
        np.testing.assert_equal(mgr.cost(oof, dict(model, weights=singles)),
                                sum(mgr.ranks(oof[m]) for m in branches))
        refit = mgr.fit(name, oof, data.y[:n])
        assert refit["subsets"] == model["subsets"]
        np.testing.assert_allclose(refit["weights"], model["weights"], atol=1e-5)
    path = ROOT / "features" / data.name
    for model, dim in [("cnn", 384), ("resnet18", 512)]:
        with np.load(path / "archive" / f"pj3_{model}.npz") as archive:
            for split, size in zip(("train", "val", "test"), COUNTS[data.name]):
                assert archive[split].shape == (size, dim)
    info = json.loads((folder / "traditional/fit.json").read_text())
    with np.load(path / "archive/pj2.npz") as archive:
        for key, dim in info["dimensions"].items():
            assert archive[key].shape == (len(data.y), dim)
    with np.load(path / "traditional/train.npz") as archive:
        blocks = {key: archive[key][:12] for key in archive.files}
    for method, (c, weights) in traditional.recipes(data.name, T).items():
        x = np.hstack([np.sqrt(w) * blocks[k].astype(float) for k, w in weights.items()])
        fit, query = np.arange(8), np.arange(8, 12)
        kernel, gamma = traditional.kernel(blocks, weights, fit, query)
        dist = ((x[query, None] - x[fit]) ** 2).sum(axis=2)
        np.testing.assert_allclose(kernel, np.exp(-dist / (x.shape[1] * x[fit].var())), atol=1e-12, rtol=0)
        with np.load(folder / "traditional" / (method + ".npz")) as svm:
            assert svm["C"] == c and svm["gamma"] > 0
            np.testing.assert_equal(svm["fit"], np.arange(n))


@torch.inference_mode()
def check_deep(data, from_images):
    path = ROOT / "features" / data.name
    for method in D:
        cfg = ROOT / "results" / data.name / method
        config = json.loads((cfg / "config.json").read_text())
        history = json.loads((cfg / "history.json").read_text())
        assert len(history) == config["epochs"] == 24
        selected = max(history, key=lambda r: (r["val_accuracy"], -r["val_loss"]))
        assert selected["epoch"] == config["best_epoch"]
        with np.load(path / "deep" / method / "features.npz") as f:
            np.testing.assert_array_equal(f["row"], np.arange(len(data.y)))
            h = torch.from_numpy(f["h"])
            assert h.shape == (len(data.y), 128)
            if method == "D5":
                torch.testing.assert_close(h, normalize(torch.from_numpy(f["a"] + f["b"])))
            if from_images:
                # Replay the original mini-batches on the training backend. Different
                # convolution backends can give different results even in eval mode.
                device = torch.device(config["device"])
                model = Classifier(method, len(data.classes)).eval()
                weights = ROOT / "models" / data.name / "deep" / method / "best.pt"
                model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
                model.to(device, memory_format=torch.channels_last)
                stats = torch.tensor([config["mean"], config["std"]], device=device)
                size = config["batch_size"]
                err = 0.
                for split in ("train", "val", "test"):
                    start = np.flatnonzero(data.split == split)[0] // size * size
                    idx = slice(start, start + size)
                    rgb = np.stack([deep.read_image(p) for p in data.paths[idx]])
                    pixels = deep.normalize_pixels(torch.from_numpy(rgb).to(device), stats)
                    vectors = {}
                    scores = model(pixels, vectors)
                    cached = model.fc(h[idx].to(device))
                    torch.testing.assert_close(scores, cached, atol=1e-5, rtol=1e-5)
                    for key, v in vectors.items():
                        ref = torch.from_numpy(f[key][idx])
                        torch.testing.assert_close(v.cpu(), ref, atol=1e-5, rtol=1e-5)
                        err = max(err, float((v.cpu() - ref).abs().max()))
                print(data.name, method, "image replay max vector error", err)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Also check three batches on the original training backend")
    args = parser.parse_args()
    integrity()
    operators()
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "check"
        replay(ROOT, dest, COUNTS, T + D)
        for name in COUNTS:
            data = Dataset(name, args.data)
            check_traditional(data)
            check_deep(data, args.data is not None)
            # Rebuild tables from replayed predictions and the original run metadata.
            for method in D:
                config = Path("results") / name / method / "config.json"
                copyfile(ROOT / config, dest / config)
            for method in mgr.BRANCHES:
                config = Path("models") / name / "mgr" / f"{method}.json"
                (dest / config).parent.mkdir(parents=True, exist_ok=True)
                copyfile(ROOT / config, dest / config)
            for method in T + D:
                for file in ("per_class.csv", "val_counts.csv", "test_counts.csv",
                             "val_recall.csv", "test_recall.csv"):
                    path = Path("results") / name / method / file
                    assert read_csv(ROOT / path) == read_csv(dest / path), path
        summarize(dest)
        for table in (dest / "results/summary").glob("*.csv"):
            assert table.read_bytes() == (ROOT / "results/summary" / table.name).read_bytes(), table
    for row in read_csv(ROOT / "results/summary/paired_changes.csv"):
        a, b, c, d = (int(row[k]) for k in ("both_correct", "fixed", "broken", "both_wrong"))
        assert a + b + c + d == COUNTS[row["dataset"]][-1] and b - c == int(row["net"])
    print("Passed: integrity, split, out-of-fold ranks, kernels, fusion, predictions and metrics.")


if __name__ == "__main__":
    main()
