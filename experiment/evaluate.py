"""Score only the locked rule and DeepAvg. Both datasets must be locked before this step."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_extension import measure, paired
from src.combine import weighted
from src.data import COUNTS
from src.evaluate import read_csv, write_csv

from .predict import combine, components, digest, extract, labels, model_files, old_branches
from .report import render
from .select import checkpoints, choose, sources
from .train import ROOT, SPLITS, rows, save

TITLES = {"food101": "Food-101 六类", "imagenette": "Imagenette"}
CLASSES = {
    "food101": ["寿司", "塔可", "章鱼烧", "提拉米苏", "金枪鱼塔塔", "华夫饼"],
    "imagenette": [
        "丁鱥",
        "英国史宾格犬",
        "录音机",
        "链锯",
        "教堂",
        "圆号",
        "垃圾车",
        "加油机",
        "高尔夫球",
        "降落伞",
    ],
}
METHOD = (
    "保留双路径网络，用相加和逐位置相乘融合中层、末层特征。输入边长从 128 像素开始，"
    "再提高到 160、192 像素，三阶段各 40、28、12 轮。最后 10 轮停用 CutMix。"
    "每个视角加入水平翻转，再对 42、7、2026 三个种子的分数等权平均。"
)
RULE = (
    "每个种子用验证集选轮次。比较三个整图尺寸、多尺度均值、加入中心或五处裁切的结果，"
    "以及与旧基线的组合。“旧”后数字为统一分数尺度后 DeepAvg 的占比。验证判对数多者入选，"
    "并列时选校准后交叉熵较低者。"
)


def validate_lock(out, sha, weights=True):
    path = out / "locked.json"
    if digest(path) != sha:
        raise ValueError("Expected the pre-test lock digest.")
    lock = json.loads(path.read_text())
    assert lock["splits"] == SPLITS and lock["source"] == sources()
    for ds in SPLITS:
        cfg, folder = lock["datasets"][ds], out / ds
        assert digest(folder / "validation.npz") == cfg["validation_sha256"]
        if weights:
            assert cfg["models"] == model_files(folder)
        assert checkpoints(ds, folder) == cfg["checkpoints"]
        with np.load(folder / "validation.npz") as val:
            replay = choose(ds, val)
        assert cfg["selected"] in cfg["candidates"]
        assert replay["selected"]["name"] == cfg["selected"]["name"]
        assert replay["baseline_weights"].keys() == cfg["baseline_weights"].keys()
        for key, value in replay["baseline_weights"].items():
            np.testing.assert_allclose(value, cfg["baseline_weights"][key], atol=5e-5)
        for a, b in zip(replay["candidates"], cfg["candidates"], strict=True):
            assert (a["name"], a["correct"]) == (b["name"], b["correct"])
            assert (a["mode"], a["old_share"]) == (b["mode"], b["old_share"])
            for key in ("nll", "scale", "old_std", "new_std"):
                if key in a:
                    np.testing.assert_allclose(a[key], b[key], atol=5e-5)
    return lock["datasets"]


def predict_test(ds, cfg, out, data):
    folder = out / ds
    rule = cfg["selected"]
    modes = components(rule["mode"])
    scores = extract(ds, "test", folder, data, modes) if modes else {}
    # Only the selected view groups are used on the held-out images.
    baseline = weighted(old_branches(ds, "test"), cfg["baseline_weights"])
    new = combine(baseline, {k: v.mean(0) for k, v in scores.items()}, rule)
    np.savez_compressed(folder / "test.npz", DeepAvg=baseline, selected=new, **scores)


def stats(ds, cfg, out):
    folder = out / ds
    n, v, t = COUNTS[ds]
    names = labels(ds)
    records = rows(ds, "test")
    y = np.array([names.index(r["label"]) for r in records])
    with np.load(folder / "test.npz") as data:
        scores = {m: data[m] for m in ("DeepAvg", "selected")}
    assert all(z.shape == (t, len(names)) and np.isfinite(z).all() for z in scores.values())
    old, new = [z.argmax(1) for z in scores.values()]
    assert int(sum(old == y)) == {"food101": 1274, "imagenette": 3563}[ds]
    diff = paired(ds, y, scores, "DeepAvg", "selected")

    def metrics(key):
        m = measure(y, scores[key])
        return dict(correct=m["correct"], macro_f1=float(m["macro_f1"]))

    categories = []
    for i, title in enumerate(CLASSES[ds]):
        mask = y == i
        categories.append(
            dict(
                name=title,
                total=int(mask.sum()),
                old=int(sum(old[mask] == i)),
                new=int(sum(new[mask] == i)),
            )
        )
    # Fixed prior-audit flags are used for a diagnostic recount after freezing predictions.
    flags = [r for r in read_csv(ROOT / "audit/results/flags.csv") if r["dataset"] == ds]
    assert [r["path"] for r in flags] == [r["path"] for r in records]
    assert [names[i] for i in old] == [r["DeepAvg"] for r in flags]
    keep = np.array([r["candidate"] == "0" for r in flags])
    audit = dict(
        total=int(sum(keep)), old=int(sum(old[keep] == y[keep])), new=int(sum(new[keep] == y[keep]))
    )
    predictions = [
        dict(path=r["path"], true=r["label"], DeepAvg=names[a], selected=names[b], candidate=int(not k))
        for r, a, b, k in zip(records, old, new, keep)
    ]
    summary = dict(
        name=TITLES[ds],
        train=n,
        val=v,
        total=t,
        baseline=metrics("DeepAvg"),
        selected=metrics("selected") | dict(name=cfg["selected"]["name"]),
        fixed=diff["fixed"],
        broken=diff["broken"],
        ci=[diff["low"], diff["high"]],
        p=diff["mcnemar_p"],
        candidates=cfg["candidates"],
        classes=categories,
        without_candidates=audit,
        test_sha256=digest(folder / "test.npz"),
    )
    return summary, predictions


def evaluate(out, data, sha):
    config = validate_lock(out, sha)
    if any((out / ds / "test.npz").exists() for ds in SPLITS):
        raise FileExistsError("Test predictions already exist. Use experiment.verify for replay.")
    for ds in SPLITS:
        predict_test(ds, config[ds], out, data)
    summarize(out, sha, config)


def summarize(out, sha, config):
    summary = dict(lock_sha256=sha, method=METHOD, rule=RULE, datasets=[])
    for ds in SPLITS:
        row, preds = stats(ds, config[ds], out)
        summary["datasets"].append(row)
        write_csv(out / ds / "predictions.csv", preds)
        print(ds, row["baseline"], row["selected"], row["fixed"], row["broken"], row["ci"], row["p"])
    save(out / "summary.json", summary)
    (out / "report.html").write_text(render(summary), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    evaluate(args.out, args.data, args.sha256)
