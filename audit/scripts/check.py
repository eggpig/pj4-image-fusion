"""Recount key results from the audit tables. Standard Python only."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    scores = {(r["dataset"], r["subset"], r["method"]): r for r in read("sensitivity.csv")}
    images = read("flags.csv")
    source = {r["path"]: r for r in read("source_ids.csv") if r["split"] == "test"}
    assert len(source) == 3925
    assert Counter(r["ilsvrc_original"] for r in source.values()) == {"train": 3791, "val": 134}
    hits = [r for r in source.values() if r["fall11_index"]]
    assert len(hits) == 2649 and all(r["ilsvrc_original"] == "train" for r in hits)
    good = [
        r
        for r in hits
        if float(r["mean_rgb_abs_diff"]) < 2 and float(r["aspect_ratio_rel_diff"]) < 0.01
    ]
    print("Fall 2011 ID match / metadata agreement / total", len(hits), len(good), len(source))
    assert len(good) == 2646
    for ds, n in [("food101", 1500), ("imagenette", 3925)]:
        rows = [r for r in images if r["dataset"] == ds]
        assert len(rows) == len({r["path"] for r in rows}) == n
        if ds == "imagenette":
            assert all(r["fall11_index"] == source[r["path"]]["fall11_index"] for r in rows)
        tests = {"full": rows}
        for mask in ("pixels", "strong", "geometry40", "candidate"):
            tests["minus_" + mask + ("s" if mask == "candidate" else "")] = [
                r for r in rows if r[mask] == "0"
            ]
        if ds == "imagenette":
            tests.update(
                fall11_match=[r for r in rows if r["fall11_index"]],
                fall11_no_match=[r for r in rows if not r["fall11_index"]],
                ilsvrc_val=[r for r in rows if r["ilsvrc_val"] == "1"],
            )
        for key, subset in tests.items():
            for m in ("D5_avg", "DeepAvg", "CourseAvg", "dino", "siglip", "MeanTransfer", "Transfer"):
                correct = sum(r[m] == r["true"] for r in subset)
                s = scores[ds, key, m]
                assert (correct, len(subset)) == (int(s["correct"]), int(s["total"]))
                assert abs(correct / len(subset) - float(s["accuracy"])) < 1e-10
            if key in ("full", "minus_candidates"):

                def acc(m):
                    return 100 * float(scores[ds, key, m]["accuracy"])

                changes = [acc("D5_s" + seed) - acc("D1_s" + seed) for seed in ("42", "7", "2026")]
                print(
                    ds,
                    key,
                    len(subset),
                    f"DeepAvg {acc('DeepAvg'):.2f}%, Transfer {acc('Transfer'):.2f}%,",
                    f"D5-D1 {mean(changes):+.2f} ± {stdev(changes):.2f} pp",
                )
        replay = json.loads((ROOT / ds / "independent.json").read_text())
        for m, r in replay["predictions"].items():
            assert r["changed_predictions"] == 0 and r["correct"] == int(
                scores[ds, "full", m]["correct"]
            )
        for name in ("dino", "siglip"):
            check = json.loads((ROOT / ds / (name + "_recheck.json")).read_text())
            assert check["different_replaying_original_batches"] == 0
            print(ds, name, "shuffled", f"{100 * mean(replay[name]['shuffled_accuracy']):.2f}%")
    course = read("course_replay.csv")
    assert len(course) == 28 and all(int(r["changed"]) == 0 for r in course)
    filtered = [r for r in read("pruned_refit.csv") if r["exclude"] == "candidates"]
    assert len(filtered) == 8
    for r in filtered:
        s = scores[r["dataset"], "full", r["method"]]
        assert (r["test"], r["correct"]) == (s["total"], s["correct"])
        assert r["changed"] == "0" and float(r["mean_abs_score_change"]) > 0
    print("OK")


if __name__ == "__main__":
    main()
