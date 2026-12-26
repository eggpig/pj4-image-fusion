"""Rescore frozen predictions on pre-defined flags. All masks use image/source data only."""

import argparse
from collections import Counter
from math import sqrt
from pathlib import Path

from source_check import read, save


def wilson(k, n):
    p, z = k / n, 1.959964
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - w), min(1, c + w)


def masks(ds, out, test):
    folder = out / "centered"
    pairs = read(folder / f"{ds}_pairs.csv")
    aligned = read(out / f"{ds}_align.csv")
    files = read(folder / f"{ds}_files.csv")
    assert [(r["split"], r["path"]) for r in files] == [
        (r["split"], r["path"]) for r in read(f"splits/{ds}/split.csv")
    ]
    counts = Counter((r["first"], r["second"]) for r in pairs)
    print(ds, "screened pairs", counts)
    # Compute exact cross-set intersections independently, including dimensions.
    for fields in [("raw",), ("w", "h", "pixels")]:

        def signatures(part):
            return {tuple(r[f] for f in fields) for r in files if r["split"] == part}

        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            overlap = signatures(a) & signatures(b)
            print(ds, a, b, fields[-1], len(overlap))
    test_pairs = [r for r in pairs if r["second"] == "test"]
    candidates = {r["path"] for r in test_pairs}
    exact = {r["path"] for r in test_pairs if int(r["same_pixels"])}
    strong = exact | {
        r["path"]
        for r in aligned
        if r["second"] == "test"
        and int(r["inliers"]) >= 20
        and float(r["coverage"]) >= 0.5
        and float(r["corr"]) >= 0.90
        and float(r["detail"]) >= 0.85
    }
    geometric = strong | {r["path"] for r in test_pairs if int(r["inliers"]) >= 40}
    all_paths = {r["path"] for r in test}
    assert exact <= strong <= geometric <= candidates <= all_paths
    groups = {
        "full": all_paths,
        "minus_pixels": all_paths - exact,
        "minus_strong": all_paths - strong,
        "minus_geometry40": all_paths - geometric,
        "minus_candidates": all_paths - candidates,
    }
    lookup = {}
    if ds == "imagenette":
        lookup = {r["path"]: r for r in read(out / "source_ids.csv") if r["split"] == "test"}
        assert set(lookup) == all_paths
        linked = {p for p, r in lookup.items() if r["fall11_index"]}
        val = {p for p, r in lookup.items() if int(r["ilsvrc_val"])}
        close = {
            p
            for p in linked
            if float(lookup[p]["mean_rgb_abs_diff"]) < 2
            and float(lookup[p]["aspect_ratio_rel_diff"]) < 0.01
        }
        groups.update(
            fall11_match=linked,
            fall11_stats_close=close,
            fall11_no_match=all_paths - linked,
            ilsvrc_train_only=all_paths - linked - val,
            ilsvrc_val=val,
            ilsvrc_val_no_match_no_candidate=val - linked - candidates,
        )
    flags = []
    for r in test:
        p = r["path"]
        src = lookup.get(p, {})
        flags.append(
            dict(
                dataset=ds,
                path=p,
                true=r["true"],
                pixels=int(p in exact),
                strong=int(p in strong),
                geometry40=int(p in geometric),
                candidate=int(p in candidates),
                ilsvrc_original=src.get("ilsvrc_original", ""),
                fall11_index=src.get("fall11_index", ""),
                ilsvrc_val=src.get("ilsvrc_val", ""),
                **{
                    m: r[m]
                    for m in (
                        "D5_avg",
                        "DeepAvg",
                        "CourseAvg",
                        "dino",
                        "siglip",
                        "MeanTransfer",
                        "Transfer",
                    )
                },
            )
        )
    return groups, flags


def audit(out):
    base = Path("extension/analysis")
    stored = {(r["dataset"], r["method"]): r for r in read(base / "summary.csv")}
    flags, scores, classes = [], [], []
    for ds in ("food101", "imagenette"):
        test = read(base / ds / "predictions.csv")
        assert [(r["path"], r["true"]) for r in test] == [
            (r["path"], r["label"]) for r in read(f"splits/{ds}/split.csv") if r["split"] == "test"
        ]
        groups, per_image = masks(ds, out, test)
        flags.extend(per_image)
        for name, paths in groups.items():
            selected = [r for r in test if r["path"] in paths]
            n = len(selected)
            if not n:
                continue
            counts = Counter(r["true"] for r in selected)
            classes.extend(
                dict(dataset=ds, subset=name, label=c, count=k) for c, k in sorted(counts.items())
            )
            for method in list(test[0])[2:]:
                k = sum(r[method] == r["true"] for r in selected)
                if name == "full":
                    s = stored[ds, method]
                    assert (int(s["correct"]), int(s["total"])) == (k, n)
                    assert abs(float(s["accuracy"]) - k / n) < 1e-10
                lo, hi = wilson(k, n)
                scores.append(
                    dict(
                        dataset=ds,
                        subset=name,
                        method=method,
                        correct=k,
                        total=n,
                        accuracy=k / n,
                        wilson_low=lo,
                        wilson_high=hi,
                    )
                )
            print(
                ds,
                name,
                n,
                *(
                    f"{s['method']}={s['correct']}"
                    for s in scores
                    if s["dataset"] == ds
                    and s["subset"] == name
                    and s["method"] in ("D5_avg", "DeepAvg", "CourseAvg", "dino", "siglip", "Transfer")
                ),
            )
    save(out / "sensitivity.csv", scores)
    save(out / "flags.csv", flags)
    save(out / "class_counts.csv", classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args().out)
