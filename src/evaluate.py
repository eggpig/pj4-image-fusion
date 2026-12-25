"""Validation and test predictions in split.csv order. Ties go to the first class."""
import csv
import json

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .mgr import BRANCHES, ranks


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_metrics(data, out, method, scores):
    """The shared model API maximizes scores. Export the positive MGR cost J."""
    folder = out / "results" / data.name / method
    labels = data.classes
    ids = np.arange(len(labels))
    kind = "cost" if method in BRANCHES else ("ovr" if method.startswith("T") else "logit")
    summary, classes = {}, []
    if scores.shape != (len(data.y), len(labels)) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores for {method}")
    for split in ("val", "test"):
        idx = np.flatnonzero(data.split == split)
        y, s = data.y[idx], scores[idx].astype(float)
        best = s.argmax(axis=1)
        ties = (s == s.max(axis=1, keepdims=True)).sum(axis=1) > 1
        p, r, f, n = precision_recall_fscore_support(y, best, labels=ids, zero_division=0)
        cm = confusion_matrix(y, best, labels=ids)
        summary[split] = dict(correct=int(cm.trace()), total=len(y), accuracy=float((best == y).mean()),
                              macro_f1=float(f.mean()), ties=int(ties.sum()))
        for j, label in enumerate(labels):
            classes.append(dict(split=split, label=label, count=n[j], correct=cm[j, j],
                                precision=p[j], recall=r[j], f1=f[j]))
        for suffix, matrix in [("counts", cm), ("recall", cm / n[:, None])]:
            write_csv(folder / f"{split}_{suffix}.csv",
                      [dict(true=label, **dict(zip(labels, row))) for label, row in zip(labels, matrix)])
        values = -s if kind == "cost" else s
        order = ranks(s) if kind == "ovr" else None
        rows = []
        for i, row in enumerate(idx):
            entry = dict(dataset=data.name, split=split, row=row, path=data.rel[row], experiment_id=method,
                         true=labels[y[i]], pred=labels[best[i]], tie=int(ties[i]), score_type=kind)
            entry.update({f"s_{j}": value for j, value in enumerate(values[i])})
            if order is not None:
                entry.update({f"r_{j}": value for j, value in enumerate(order[i])})
            rows.append(entry)
        write_csv(folder / f"{split}.csv", rows)
    write_csv(folder / "per_class.csv", classes)
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    a = summary["test"]
    print(f"{data.name:10} {method}  {a['correct']}/{a['total']}  "
          f"accuracy {a['accuracy']:.2%}  macro F1 {a['macro_f1']:.4f}", flush=True)
    return summary
