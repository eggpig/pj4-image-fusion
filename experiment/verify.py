"""Reproduce model selection, all test decisions and paired statistics from small public files."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.combine import weighted
from src.data import REFINE_SEEDS
from src.evaluate import read_csv

from .evaluate import stats, validate_lock
from .predict import combine, components, old_branches
from .train import ROOT, SCALE, SPLITS


def check_features(folder, part, logits, modes):
    """Optional release check. Apply the saved linear heads to cached hidden features."""
    import torch

    if not modes:
        return
    with np.load(folder / (part + "_features.npz")) as features:
        for i, seed in enumerate(REFINE_SEEDS):
            state = torch.load(folder / str(seed) / "best.pt", map_location="cpu", weights_only=True)
            for view in modes:
                raw = features[view][i] @ state["fc.weight"].numpy().T + state["fc.bias"].numpy()
                np.testing.assert_allclose(SCALE * raw, logits[view][i], atol=3e-5, rtol=1e-5)


def verify(out, full=False):
    summary = json.loads((out / "summary.json").read_text())
    config = validate_lock(out, summary["lock_sha256"], weights=full)
    for ds, ref in zip(SPLITS, summary["datasets"], strict=True):
        cfg, folder = config[ds], out / ds
        rule = cfg["selected"]
        old = weighted(old_branches(ds, "test"), cfg["baseline_weights"])
        with np.load(folder / "test.npz") as logits:
            modes = components(rule["mode"])
            assert set(logits.files) == set(modes) | {"DeepAvg", "selected"}
            scores = {k: logits[k].mean(0) for k in modes}
            np.testing.assert_allclose(old, logits["DeepAvg"], atol=1e-10)
            np.testing.assert_allclose(combine(old, scores, rule), logits["selected"], atol=1e-10)
            if full:
                check_features(folder, "test", logits, modes)
                with np.load(folder / "validation.npz") as val:
                    check_features(folder, "val", val, components("five"))
        result, rows = stats(ds, cfg, out)
        for a, b in zip(rows, read_csv(folder / "predictions.csv"), strict=True):
            assert {k: str(v) for k, v in a.items()} == b
        for key in ["fixed", "broken", "test_sha256", "classes", "without_candidates", "total"]:
            assert ref[key] == result[key]
        for key in ["baseline", "selected"]:
            assert ref[key]["correct"] == result[key]["correct"]
            np.testing.assert_allclose(ref[key]["macro_f1"], result[key]["macro_f1"])
        assert ref["selected"]["name"] == rule["name"] and ref["candidates"] == cfg["candidates"]
        np.testing.assert_allclose(ref["ci"], result["ci"])
        np.testing.assert_allclose(ref["p"], result["p"])
        print(ds, rule["name"], result["selected"]["correct"], "/", result["total"], "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiment/results")
    parser.add_argument("--full", action="store_true", help="Also verify weights and hidden features.")
    args = parser.parse_args()
    verify(args.out, args.full)
