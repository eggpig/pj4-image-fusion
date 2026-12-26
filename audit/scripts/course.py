"""Re-read the raw images and re-run 22 course checkpoints. No backbone fitting."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from src import deep, refine
from src.combine import calibrate, traditional, weighted
from src.data import COUNTS, REFINE_SEEDS, D, Dataset
from src.models import Classifier

from source_check import read, save


@torch.inference_mode()
def check(ds, data):
    db = Dataset(ds, data)
    n, v, k = COUNTS[ds]
    device = torch.device("cuda")
    pixels, _, stats = deep.prepare(db, device)
    order = np.random.default_rng(404).permutation(v + k)
    inputs = pixels[n:][torch.as_tensor(order, device=device)]
    scores = {}
    checks = []
    tags = D + [f"{m}_s{s}" for m in ("D1", "D5") for s in REFINE_SEEDS]
    for tag in tags:
        new = tag not in D
        base = Path("extension" if new else ".")
        result = base / "results" / ds / tag
        if new:
            folder = base / "models" / ds / tag
            config = json.loads((folder / "training.json").read_text())
            history = config["history"]
            epoch = config["selected"]
            expected = config["stats"]
            model = refine.network(tag.split("_")[0], len(db.classes), device)
        else:
            folder = base / "models" / ds / "deep" / tag
            config = json.loads((result / "config.json").read_text())
            history = json.loads((result / "history.json").read_text())
            assert config["pretrained"] is False
            epoch = config["best_epoch"]
            expected = [config["mean"], config["std"]]
            model = Classifier(tag, len(db.classes)).to(device, memory_format=torch.channels_last)
        assert len(history) == config["epochs"]
        assert epoch == max(history, key=lambda row: (row["val_accuracy"], -row["val_loss"]))["epoch"]
        np.testing.assert_allclose(stats.cpu().numpy(), expected, atol=1e-7)
        model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        if new:
            raw = refine.predict(model, inputs, stats)[0]
        else:
            raw = torch.cat([model(deep.normalize_pixels(batch, stats)) for batch in inputs.split(32)])
        z = raw.cpu().numpy()[np.argsort(order)].astype(float)
        scores[tag] = z
        old = read(result / "val.csv") + read(result / "test.csv")
        assert [r["path"] for r in old] == db.rel[n:]
        matrix = np.array([[float(r[f"s_{j}"]) for j in range(len(db.classes))] for r in old])
        checks.append(
            dict(
                dataset=ds,
                method=tag,
                selected_epoch=epoch,
                rows=v + k,
                max_abs_diff=float(np.max(abs(z - matrix))),
                changed=int(sum(z.argmax(1) != matrix.argmax(1))),
            )
        )
        print(checks[-1], flush=True)
    for m in ("D1", "D5"):
        scores[m + "_avg"] = np.mean([scores[f"{m}_s{s}"] for s in REFINE_SEEDS], 0)
    # Use archived SVM scores and training OOF rows only for the hand-crafted branch.
    scores["T8"] = traditional(db, Path("."))[0]
    old = read(Path("extension/analysis") / ds / "predictions.csv")
    for name in ("DeepAvg", "CourseAvg"):
        names = D + ["D1_avg", "D5_avg"] + (["T8"] if name == "CourseAvg" else [])
        w = calibrate({m: scores[m] for m in names}, db.y[n : n + v])
        scores[name] = weighted(scores, w)
    for name in ("D5_avg", "DeepAvg", "CourseAvg"):
        y = scores[name][v:].argmax(1)
        checks.append(
            dict(
                dataset=ds,
                method=name,
                selected_epoch="",
                rows=k,
                max_abs_diff="",
                changed=sum(db.classes[j] != r[name] for j, r in zip(y, old)),
            )
        )
        print(checks[-1], flush=True)
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    save(args.out / "course_replay.csv", [r for ds in COUNTS for r in check(ds, args.data)])
