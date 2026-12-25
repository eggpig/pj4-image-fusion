"""T1–T4 加权 RBF 核，T5–T7 共享三折折外预测。"""

import csv
from itertools import combinations
import json
import os
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from . import features, mgr

WORKERS = int(os.getenv("PJ4_WORKERS", min(8, os.cpu_count() or 1)))
FIVE = {
    "food101": (4, dict(hsv=.25, sparse_bow=.20, hog=.20, center_color=.25, lbp=.10)),
    "imagenette": (16, dict(hsv=.55, sparse_bow=.10, dense_bow=.15, hog=.10, dense_vlad=.10)),
}


def recipes(dataset, ids):
    params = {"T1": (16, {"hsv": 1}), "T2": (16, {"sparse_bow": 1}),
              "T3": (16, {"hsv": .65, "sparse_bow": .35}), "T4": FIVE[dataset]}
    needed = {key for name in ids for key in mgr.BRANCHES.get(name, [name])}
    return {key: params[key] for key in sorted(needed)}


def kernel(blocks, weights, fit, query, gamma=None):
    """逐块累加平方距离，以训练矩阵的一、二阶矩求 1/(d·Var)。"""
    d = first = second = 0
    dist = np.zeros((len(query), len(fit)))
    for key, w in weights.items():
        x = blocks[key][fit].astype(float)
        norm = np.einsum("ij,ij->i", x, x)
        first += np.sqrt(w) * x.sum(axis=1).mean()
        second += w * norm.mean()
        d += x.shape[1]
        for i in range(0, len(query), 1024):
            batch = slice(i, i + 1024)
            y = blocks[key][query[batch]].astype(float)
            delta = y @ x.T
            delta *= -2
            delta += norm
            delta += np.einsum("ij,ij->i", y, y)[:, None]
            dist[batch] += w * delta
    if gamma is None:
        gamma = 1 / (second - first**2 / d)
    np.maximum(dist, 0, out=dist)
    dist *= -gamma
    return np.exp(dist, out=dist), float(gamma)


def pair_weights(svm):
    """把 libsvm 的压缩系数展开成每个一对一分类器一列，按训练行索引。"""
    bounds = np.r_[0, np.cumsum(svm.n_support_)]
    alpha = np.zeros((svm.shape_fit_[0], len(svm.intercept_)))
    for k, (i, j) in enumerate(combinations(svm.classes_, 2)):
        for cls, row in ((i, j - 1), (j, i)):
            col = slice(bounds[cls], bounds[cls+1])
            alpha[svm.support_[col], k] = svm.dual_coef_[row, col]
    return alpha


def decision(matrix, alpha, bias, classes):
    """复算 sklearn OVR 分数，票数优先，用有界置信度打破平票。"""
    margins = matrix @ alpha + bias
    votes = np.zeros((len(matrix), len(classes)))
    confidence = np.zeros_like(votes)
    for k, (i, j) in enumerate(combinations(classes, 2)):
        margin = margins[:, k]
        votes[:, i] += margin >= 0
        votes[:, j] += margin < 0
        confidence[:, i] += margin
        confidence[:, j] -= margin
    return votes + confidence / (3 * (np.abs(confidence) + 1))


def fit_svm(blocks, y, params, fit, query, log, output=None):
    scores = {}
    for name, (c, weights) in params.items():
        start = perf_counter()
        matrix, gamma = kernel(blocks, weights, fit, fit)
        np.fill_diagonal(matrix, 1)
        svm = SVC(C=c, kernel="precomputed", decision_function_shape="ovr").fit(matrix, y[fit])
        del matrix
        trained = perf_counter()
        matrix, _ = kernel(blocks, weights, fit, query, gamma)
        scores[name] = svm.decision_function(matrix)
        entry = dict(C=c, weights=weights, gamma=gamma, support=svm.n_support_.tolist(),
                     train_seconds=trained - start, score_seconds=perf_counter() - trained)
        if output is not None:
            alpha = pair_weights(svm)
            check = decision(matrix, alpha, svm.intercept_, svm.classes_)
            np.testing.assert_allclose(check, scores[name], atol=1e-10, rtol=0)
            entry["max_replay_error"] = float(np.max(np.abs(check - scores[name])))
            np.savez_compressed(output / f"{name}.npz", alpha=alpha, bias=svm.intercept_,
                                classes=svm.classes_, fit=fit, gamma=gamma, C=c)
        del matrix
        log[name] = entry
        print(f"{name} fit + score: {perf_counter()-start:.1f}s", flush=True)
    return scores


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_oof(data, out, folds, scores):
    with (out / "splits" / data.name / "folds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "fold"])
        writer.writerows((i, data.rel[i], k) for i, k in enumerate(folds))
    with (out / "models" / data.name / "mgr" / "oof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "label", "fold"] +
                        [f"{key}_{cls}" for key in scores for cls in data.classes])
        for i, fold in enumerate(folds):
            writer.writerow([i, data.rel[i], data.classes[data.y[i]], fold,
                             *np.concatenate([s[i] for s in scores.values()])])


def predictions(ids, scores, models, n_train):
    for name in ids:
        # MGR 代价越小越好。统一接口返回负代价，以 argmax 选类。
        logits = -mgr.cost(scores, models[name]) if name in models else scores[name]
        yield name, np.pad(logits, ((n_train, 0), (0, 0)))


def train(data, out, ids):
    """按清单中 train、val、test 的行序训练。测试集不参与任何拟合。"""
    base = out / "models" / data.name
    path = out / "features" / data.name
    encoders = out / "encoders" / data.name
    for directory in (base / "traditional", base / "mgr", path / "traditional",
                      path / "archive", encoders, out / "splits" / data.name):
        directory.mkdir(parents=True, exist_ok=True)
    n = int(np.sum(data.split == "train"))
    total = len(data.y)
    y = data.y[:n]
    params = recipes(data.name, ids)
    models = {}
    log = dict(classes=list(data.classes), train_rows=n, seed=features.SEED, workers=WORKERS,
               encoder=dict(version=1, dtype="float32", sample_caps=[16, 32], batch_size=4096,
                            n_init=3, row_order="split.csv"), folds=[], final={})
    start = perf_counter()
    with threadpool_limits(limits=WORKERS):
        fixed, sparse, cells, dense = features.extract(data.paths, data.name == "food101", WORKERS)
        log["extraction_seconds"] = perf_counter() - start

        def build(fit, count, record):
            tick = perf_counter()
            centers = features.fit_centers(sparse, dense, fit)
            blocks = fixed | features.encode(sparse, cells, dense, centers, count)
            record.update(train_rows=len(fit), encoder_seconds=perf_counter() - tick)
            return blocks, centers

        if set(ids) & mgr.BRANCHES.keys():
            splitter = StratifiedKFold(3, shuffle=True, random_state=features.SEED)
            oof = {key: np.full((n, len(data.classes)), np.nan) for key in params}
            folds = np.zeros(n, dtype=int)
            for k, (fit, held) in enumerate(splitter.split(y, y), 1):
                print(f"{data.name} OOF {k}/3", flush=True)
                folds[held] = k
                record = dict(fold=k, held_rows=len(held))
                blocks, _ = build(fit, n, record)
                for key, arr in fit_svm(blocks, y, params, fit, held, record).items():
                    oof[key][held] = arr
                del blocks
                log["folds"].append(record)
                save_json(base / "traditional" / "fit.json", log)
            save_oof(data, out, folds, oof)
            for name in ids:
                if name in mgr.BRANCHES:
                    models[name] = mgr.fit(name, oof, y)
                    save_json(base / "mgr" / f"{name}.json", models[name])

        print(f"{data.name} final", flush=True)
        blocks, centers = build(np.arange(n), total, log["final"])
        np.savez(encoders / "centers.npz", **centers)
        log["dimensions"] = {k: x.shape[1] for k, x in blocks.items()}
        for split in ("train", "val", "test"):
            np.savez_compressed(path / "traditional" / f"{split}.npz",
                                **{k: x[data.split == split] for k, x in blocks.items()})
        scores = fit_svm(blocks, y, params, np.arange(n), np.arange(n, total),
                         log["final"], base / "traditional")
        del blocks
        log["elapsed_seconds"] = perf_counter() - start
        save_json(base / "traditional" / "fit.json", log)

        # PJ2 补交缓存单独拟合；全局 L1 直方图由空间块的整图部分反推。
        if "T4" in params:
            record = {"fit": "train+val", "order": "split.csv", "version": "PJ2 rebuilt"}
            blocks, centers = build(np.flatnonzero(data.split != "test"), total, record)
            blocks["global_hsv"] = 2 * blocks["hsv"][:, :256] ** 2
            blocks["sift_bow"] = 2 * blocks["sparse_bow"][:, :256] ** 2
            np.savez(path / "archive" / "pj2_centers.npz", **centers)
            np.savez_compressed(path / "archive" / "pj2.npz", **blocks)
            save_json(path / "archive" / "pj2.json", record)
    yield from predictions(ids, scores, models, n)


def cached(out, dataset, ids):
    base = out / "models" / dataset
    path = out / "features" / dataset / "traditional"
    info = json.loads((base / "traditional" / "fit.json").read_text())
    n = info["train_rows"]
    scores = {}
    models = {key: json.loads((base / "mgr" / f"{key}.json").read_text())
              for key in ids if key in mgr.BRANCHES}
    parts = []
    for split in ("train", "val", "test"):
        with np.load(path / f"{split}.npz") as file:
            parts.append(dict(file))
    blocks = {key: np.vstack([part[key] for part in parts]) for key in parts[0]}
    del parts
    query = np.arange(n, len(blocks["hsv"]))
    for name in recipes(dataset, ids):
        with np.load(base / "traditional" / f"{name}.npz") as model:
            weights = info["final"][name]["weights"]
            matrix, _ = kernel(blocks, weights, model["fit"], query, float(model["gamma"]))
            scores[name] = decision(matrix, model["alpha"], model["bias"], model["classes"])
            del matrix
    yield from predictions(ids, scores, models, n)
