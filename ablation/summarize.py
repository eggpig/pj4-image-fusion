"""Replay all validation comparisons from saved logits. No images or GPU required."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment.predict import old_branches
from experiment.train import EPOCHS, ROOT, SIZES, SPLITS, rows
from src.combine import weighted
from src.data import REFINE_SEEDS
from src.evaluate import write_csv

from .train import ARMS, VIEWS

V3_LOCK = "9a7f493ce2d2e1cde8142f55971366f71fb9ac4a66abf456ae798ff31798c59d"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(folder, ds, arm, seed, y):
    meta = json.loads((folder / "run.json").read_text())
    assert (ds, arm, seed) == (meta["dataset"], meta["arm"], meta["seed"])
    assert meta["code_sha256"] == digest(Path(__file__).with_name("train.py"))
    assert meta["split_sha256"] == SPLITS[ds]
    assert meta["val_sha256"] == digest(folder / "val.npz")
    history = meta["history"]
    assert [r["epoch"] for r in history] == list(range(1, EPOCHS + 1))
    assert [r["size"] for r in history] == [ARMS[arm][0] or s for s in SIZES]
    with np.load(folder / "val.npz") as f:
        data = {k: z.astype(float) for k, z in f.items()}
    assert len(data) == 2 * (len(VIEWS) + 1)
    assert all(z.shape == (len(y), max(y) + 1) and np.isfinite(z).all() for z in data.values())
    for kind in ("raw", "ema"):
        best = max(history, key=lambda h: (h[kind]["correct"], -h[kind]["nll"]))
        assert best["epoch"] == meta["selected"][kind]
        for suffix, record in [("192", best), ("last", history[-1])]:
            z = data[kind + "_" + suffix]
            assert (z.argmax(1) == y).sum() == record[kind]["correct"]
            nll = (np.logaddexp.reduce(z, axis=1) - z[np.arange(len(y)), y]).mean()
            assert abs(nll - record[kind]["nll"]) < 1e-5
    return data, meta


def frozen(ds, root, y):
    assert digest(root / "locked.json") == V3_LOCK
    cfg = json.loads((root / "locked.json").read_text())["datasets"][ds]
    file = root / ds / "validation.npz"
    assert digest(file) == cfg["validation_sha256"]
    with np.load(file) as val:
        views = {s: val[s] for s in ("160", "192", "224")}
    views["multi"] = sum(views.values()) / 3
    assert cfg["selected"]["old_share"] == 0
    choice = cfg["selected"]["mode"]
    for name, z in views.items():
        entry = next(r for r in cfg["candidates"] if r["mode"] == name and not r["old_share"])
        assert (z.mean(0).argmax(1) == y).sum() == entry["correct"]
    old = old_branches(ds, "val")
    deep = weighted(old, cfg["baseline_weights"])
    assert (deep.argmax(1) == y).sum() == cfg["candidates"][0]["correct"]
    return views, choice, old["D5_avg"], deep


def compare(changes, y):
    """Resample images in each true class, retaining the paired three-seed outcomes."""
    rng = np.random.default_rng(42)
    sums = np.zeros(10000)
    for label in np.unique(y):
        vals, counts = np.unique(changes[y == label], return_counts=True)
        sums += rng.multinomial(counts.sum(), counts / counts.sum(), len(sums)) @ vals
    return np.percentile(sums * 100 / len(y), [2.5, 97.5])


def accuracies(z, y):
    pred = z.argmax(-1)
    return (pred == y).mean(axis=-1) * 100


def inference(ds, source, views, y):
    table = []
    for name, z in views.items():
        individual = accuracies(z, y)
        ensemble = z.mean(0).argmax(1)
        total = int((ensemble == y).sum())
        full = 100 * total / len(y)
        table.append(
            dict(
                dataset=ds,
                source=source,
                view=name,
                **{f"seed_{s}": n for s, n in zip(REFINE_SEEDS, individual, strict=True)},
                mean_single=individual.mean(),
                ensemble=full,
                correct=total,
                total=len(y),
                gain_pp=full - individual.mean(),
            )
        )
    return table


def summarize(base, archive, out, archive_only=False):
    tables = {
        k: [] for k in ("runs", "effects", "training", "inference", "stages", "paired", "trajectory")
    }
    for ds in SPLITS:
        val = rows(ds, "val")
        labels = sorted({r["label"] for r in rows(ds, "train")})
        y = np.array([labels.index(r["label"]) for r in val])
        assert len({r["path"] for r in val}) == len(y)
        views, choice, old_d5, deep = frozen(ds, archive, y)
        tables["inference"] += inference(ds, "v3", views, y)
        if archive_only:
            continue
        seen, scores = {}, {}
        for arm in ARMS:
            records, times, histories = [], [], []
            for seed in REFINE_SEEDS:
                z, meta = read_run(base / ds / arm / str(seed), ds, arm, seed, y)
                order = meta["order_sha256"]
                assert seen.setdefault(seed, order) == order
                seconds = meta["history"][-1]["seconds"]
                times.append(seconds)
                records.append(z)
                histories.append(meta["history"])
                tables["runs"].append(
                    dict(
                        dataset=ds,
                        arm=arm,
                        seed=seed,
                        seconds=seconds,
                        order_sha256=order,
                        **{f"epoch_{k}": v for k, v in meta["selected"].items()},
                        **{k: int((v.argmax(1) == y).sum()) for k, v in z.items()},
                        total=len(y),
                    )
                )
            if arm == "full":
                for epoch, triplet in enumerate(zip(*histories, strict=True), 1):
                    raw, ema = [
                        np.mean([r[kind]["correct"] for r in triplet]) * 100 / len(y)
                        for kind in ("raw", "ema")
                    ]
                    tables["trajectory"].append(
                        dict(
                            dataset=ds,
                            epoch=epoch,
                            train_size=SIZES[epoch - 1],
                            raw=raw,
                            ema=ema,
                            gain_pp=ema - raw,
                        )
                    )
            scores[arm] = {k: np.stack([r[k] for r in records]) for k in records[0]}
            for k in ("ema_192", "raw_192", "ema_last", "raw_last"):
                z = scores[arm][k]
                single = accuracies(z, y)
                tables["training"].append(
                    dict(
                        dataset=ds,
                        arm=arm,
                        weights=k,
                        seconds=np.mean(times),
                        **{f"seed_{s}": n for s, n in zip(REFINE_SEEDS, single, strict=True)},
                        mean_single=single.mean(),
                        sd=single.std(ddof=1),
                        ensemble=accuracies(z.mean(0), y),
                    )
                )
        assert len(set(seen.values())) == len(REFINE_SEEDS)
        rerun = {str(k): scores["full"][f"ema_{k}"] for k in VIEWS}
        rerun["multi"] = sum(rerun[k] for k in ("160", "192", "224")) / 3
        tables["inference"] += inference(ds, "repeat", rerun, y)

        def hits(arm, key="ema_192"):
            return (scores[arm][key].argmax(2) == y).astype(float)

        def effect(name, before, after):
            change = after - before
            per_seed = change.mean(1) * 100
            lo, hi = compare(change.mean(0), y)
            tables["effects"].append(
                dict(
                    dataset=ds,
                    effect=name,
                    before=before.mean() * 100,
                    after=after.mean() * 100,
                    **{f"seed_{s}": n for s, n in zip(REFINE_SEEDS, per_seed, strict=True)},
                    gain_pp=per_seed.mean(),
                    sd=per_seed.std(ddof=1),
                    low=lo,
                    high=hi,
                )
            )

        for arm in ("fixed128", "fixed160", "fixed192", "previous", "plain"):
            effect(arm + "_to_full", hits(arm), hits("full"))
        effect("fixed128_native", hits("fixed128", "ema_128"), hits("full", "ema_128"))
        effect("fixed128_end", hits("fixed128", "ema_last"), hits("full", "ema_last"))
        effect("fixed192_end", hits("fixed192", "ema_last"), hits("full", "ema_last"))
        effect("previous_end", hits("previous", "ema_last"), hits("full", "ema_last"))
        effect("ema", hits("full", "raw_192"), hits("full"))
        effect("ema_last", hits("full", "raw_last"), hits("full", "ema_last"))
        a, b, c, d = map(hits, ("previous128", "previous", "fixed128", "full"))
        effect("resolution_old", a, b)
        effect("augmentation_128", a, c)
        effect("resolution_average", (a + c) / 2, (b + d) / 2)
        effect("augmentation_average", (a + b) / 2, (c + d) / 2)
        effect("interaction", c - a, d - b)

        # A descriptive chain of validation accuracies. Only adjacent matched links isolate a factor.
        stages = [
            ("v2_DeepAvg", accuracies(deep, y)),
            ("v2_D5_ensemble", accuracies(old_d5, y)),
            ("control128_old_native", accuracies(scores["previous128"]["ema_128"].mean(0), y)),
            ("control128_old_ensemble", accuracies(scores["previous128"]["ema_192"].mean(0), y)),
            ("progressive_old_ensemble", accuracies(scores["previous"]["ema_192"].mean(0), y)),
            ("progressive_new_ensemble", accuracies(rerun["192"].mean(0), y)),
            ("v3_192", accuracies(views["192"].mean(0), y)),
            ("v3_selected", accuracies(views[choice].mean(0), y)),
        ]
        prev = stages[0][1]
        for name, value in stages:
            tables["stages"].append(
                dict(
                    dataset=ds,
                    stage=name,
                    correct=round(value * len(y) / 100),
                    total=len(y),
                    accuracy=value,
                    delta_pp=value - prev,
                )
            )
            prev = value
        for name, left, right in [
            ("v3_192_to_multi", views["192"], views["multi"]),
            ("v3_224_to_multi", views["224"], views["multi"]),
            ("v3_192_to_224", views["192"], views["224"]),
            ("repeat_192_to_multi", rerun["192"], rerun["multi"]),
            ("repeat_224_to_multi", rerun["224"], rerun["multi"]),
        ]:
            first, second = [z.mean(0).argmax(1) == y for z in (left, right)]
            fixed, broken = int((~first & second).sum()), int((first & ~second).sum())
            tables["paired"].append(
                dict(
                    dataset=ds,
                    comparison=name,
                    fixed=fixed,
                    broken=broken,
                    total=len(y),
                    gain_pp=100 * (fixed - broken) / len(y),
                )
            )
    for name, data in tables.items():
        if data:
            write_csv(out / (name + ".csv"), data)
            print(name, len(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=ROOT / "ablation/results")
    cli.add_argument("--v3", type=Path, default=ROOT / "experiment/results")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--archive-only", action="store_true", help="Check frozen inference without new runs"
    )
    args = cli.parse_args()
    summarize(args.runs, args.v3, args.out, args.archive_only)
