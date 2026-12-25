"""Report tables computed from the same per-image files as the figures."""
import json

import numpy as np

from .data import COUNTS, D, T, Dataset
from .evaluate import read_csv, write_csv

SOURCES = ["G", "L", "G + L", "五块特征", "G + L", "G + L + E₂", "G + L + E₅"]
OPERATORS = ["末层", "跨层平均", "AFF 注意力", "逐位置乘积", "平均 + 逐位置乘积"]
EVENT = np.array(["both_wrong", "fixed", "broken", "both_correct"])


def choose(metrics, group):
    """Compare validation metrics only, with macro F1 as the tiebreaker."""
    def key(method):
        val = metrics[method]["val"]
        return val["accuracy"], val["macro_f1"]
    return max(group, key=key)


def test_predictions(data, results):
    idx = np.flatnonzero(data.split == "test")
    paths = [data.rel[i] for i in idx]
    truth = np.array(data.classes)[data.y[idx]]
    pred = {}
    for method in T + D:
        rows = read_csv(results / method / "test.csv")
        assert [r["path"] for r in rows] == paths
        assert np.array_equal([r["true"] for r in rows], truth)
        pred[method] = np.array([r["pred"] for r in rows])
    return paths, truth, pred


def compare(data, results, chosen, records):
    paths, truth, pred = test_predictions(data, results)
    correct = {m: p == truth for m, p in pred.items()}
    same = pred["T1"] == pred["T2"]
    changes = {}
    for old, new in [("T4", "T7"), ("T6", "T7"), ("D2", "D5"), ("D4", "D5"), chosen]:
        status = EVENT[2 * correct[old] + correct[new]]
        key = "selected_change" if (old, new) == chosen else f"{old}_to_{new}"
        changes[key] = status
        counts = {k: int((status == k).sum()) for k in ("both_correct", "fixed", "broken", "both_wrong")}
        net = counts["fixed"] - counts["broken"]
        assert net == int(correct[new].sum()) - int(correct[old].sum())
        records["paired_changes"].append(dict(dataset=data.name, before=old, after=new,
                                               **counts, net=net, delta_pp=100 * net / len(paths)))
    for i, path in enumerate(paths):
        records["pairs"].append(dict(dataset=data.name, path=path, true=truth[i], agree=int(same[i]),
                                     selected_traditional=chosen[0], selected_deep=chosen[1],
                                     **{m: p[i] for m, p in pred.items()},
                                     **{k: v[i] for k, v in changes.items()}))
    for label, mask in [("agree", same), ("disagree", ~same)]:
        both_wrong = mask & ~correct["T1"] & ~correct["T2"]
        saved = both_wrong & correct["T4"]
        records["agreement"].append(dict(
            dataset=data.name, group=label, total=mask.sum(), both_wrong=both_wrong.sum(),
            T4_recovered=saved.sum(), T7_retained=(saved & correct["T7"]).sum(),
            T4_to_T7_broken=(mask & correct["T4"] & ~correct["T7"]).sum()))
    for left in EVENT:
        for right in EVENT:
            mask = (changes["T4_to_T7"] == left) & (changes["D4_to_D5"] == right)
            records["overlap"].append(dict(dataset=data.name, T4_to_T7=left, D4_to_D5=right,
                                           count=mask.sum(), example=paths[mask.argmax()] if mask.any() else ""))


def summarize(out):
    base = out / "results"
    rows = {key: [] for key in ("step1", "step2", "paired_changes", "pairs", "agreement",
                                  "overlap", "selection", "scores", "training", "weights", "counts")}
    tables = {m: {} for m in T + D}
    params = {m: {} for m in D}
    for name in COUNTS:
        folder = base / name
        metrics = {m: json.loads((folder / m / "metrics.json").read_text()) for m in T + D}
        chosen = tuple(choose(metrics, group) for group in (T, D))
        data = Dataset(name, root=out)
        compare(data, folder, chosen, rows)
        for i, label in enumerate(data.classes):
            counts = {split: int(((data.y == i) & (data.split == split)).sum())
                      for split in ("train", "val", "test")}
            rows["counts"].append(dict(dataset=name, label=label, **counts))
        for method in T[4:]:
            model = json.loads((out / "models" / name / "mgr" / f"{method}.json").read_text())
            for subset, weight in zip(model["subsets"], model["weights"], strict=True):
                rows["weights"].append(dict(dataset=name, id=method, subset="+".join(subset), weight=weight))
        for m, result in metrics.items():
            for split, values in result.items():
                rows["scores"].append(dict(dataset=name, id=m, split=split, **values))
            for key in ("accuracy", "macro_f1"):
                tables[m][name + "_" + key] = result["test"][key]
            if m in chosen:
                rows["selection"].append(dict(dataset=name, id=m, **result["val"]))
            if m in D:
                cfg = json.loads((folder / m / "config.json").read_text())
                params[m][name + "_parameters"] = cfg["parameters"]
                keys = ("parameters", "best_epoch", "val_accuracy", "val_loss",
                        "train_seconds", "inference_ms_per_image", "hardware")
                rows["training"].append(dict(dataset=name, id=m, **{k: cfg[k] for k in keys}))
    for i, m in enumerate(T):
        stage = "单特征" if i < 2 else "早期融合（PJ2 重建）" if i < 4 else "后期融合"
        rows["step1"].append(dict(id=m, features=SOURCES[i], stage=stage,
                                  classifier="SVM" if i < 4 else "MGR", **tables[m]))
    for m, op in zip(D, OPERATORS):
        rows["step2"].append(dict(id=m, middle="否" if m == "D1" else "是",
                                  operator=op, **params[m], **tables[m]))
    for key, values in rows.items():
        write_csv(base / "summary" / (key + ".csv"), values)
