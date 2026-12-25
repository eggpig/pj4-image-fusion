"""Fit shared nonnegative logit scales on a designated calibration split."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax

from .data import COUNTS, D, T
from .evaluate import read_csv, write_csv


def logits(data, root, method):
    """Load validation then test scores in split order. Reject swapped or missing rows."""
    p = root / 'results' / data.name / method
    rows = read_csv(p / 'val.csv') + read_csv(p / 'test.csv')
    n = COUNTS[data.name][0]
    assert [r['path'] for r in rows] == data.rel[n:]
    assert [r['true'] for r in rows] == [data.classes[i] for i in data.y[n:]]
    return np.array([[float(r[f's_{i}']) for i in range(len(data.classes))] for r in rows])


def calibrate(branches, truth):
    """Penalized multiclass NLL. Only the first len(truth) rows may set scales."""
    x = np.stack([s[:len(truth)] for s in branches.values()], axis=2).astype(float)
    x -= x.mean(axis=1, keepdims=True)
    scale = np.maximum(x.std(axis=(0, 1)), 1e-8)
    x /= scale
    target = np.eye(x.shape[1])[truth]
    penalty = .002

    def objective(w):
        z = np.einsum("ijk,k->ij", x, w)
        loss = -(log_softmax(z, axis=1) * target).sum() / len(truth)
        grad = np.einsum("ij,ijk->k", softmax(z, axis=1) - target, x) / len(truth)
        return loss + penalty * np.dot(w, w) / 2, grad + penalty * w

    fit = minimize(objective, np.zeros(len(branches)), method="L-BFGS-B", jac=True,
                   bounds=[(0, None)] * len(branches), options={"gtol": 1e-9, "ftol": 1e-12})
    if not fit.success:
        raise ValueError(fit.message)
    return dict(zip(branches, (fit.x / scale).tolist()))


def svm_features(scores):
    # sklearn's OVR score s = votes + t/(3*(1+|t|)). Restore the summed pairwise margin t.
    result = {}
    for m, s in scores.items():
        delta = s - np.rint(s)
        result[m] = s
        result[m + '_margin'] = 3 * delta / (1 - 3 * np.abs(delta))
    return result


def weighted(scores, weights):
    return sum(scores[branch] * w for branch, w in weights.items())


def traditional(data, base):
    rows = read_csv(base / 'models' / data.name / 'mgr/oof.csv')
    n = COUNTS[data.name][0]
    assert [r['path'] for r in rows] == data.rel[:n]
    oof = {m: np.array([[float(r[m + '_' + c]) for c in data.classes] for r in rows]) for m in T[:4]}
    weights = calibrate(svm_features(oof), data.y[:n])
    values = svm_features({m: logits(data, base, m) for m in T[:4]})
    return weighted(values, weights), weights


def explain(data, scores, weights, dest):
    """Export signed contributions for every test image, relative to its runner-up."""
    n, v, k = COUNTS[data.name]
    z = weighted(scores, weights)[-k:]
    first, second = np.argsort(-z, kind='stable')[:, :2].T
    idx = np.arange(k)
    gap = z[idx, first] - z[idx, second]
    terms = {}
    for m, w in weights.items():
        s = scores[m][-k:]
        terms[m] = w * (s[idx, first] - s[idx, second])
    np.testing.assert_allclose(sum(terms.values()), gap, atol=1e-10, rtol=0)
    write_csv(dest, [dict(path=data.rel[n + v + i], winner=data.classes[first[i]],
                          runner=data.classes[second[i]], margin=gap[i],
                          **{m: t[i] for m, t in terms.items()}) for i in idx])


def course(data, out, seeds, base):
    n, v, _ = COUNTS[data.name]
    scores = {m: logits(data, base, m) for m in D}
    scores['T8'], oof = traditional(data, base)
    models = {'T8': oof}
    scores['Mean5'] = np.mean([scores[m] for m in D], axis=0)

    def fuse(tag, names):
        w = calibrate({m: scores[m] for m in names}, data.y[n:n+v])
        scores[tag] = weighted(scores, w)
        models[tag] = w
        explain(data, scores, w, out / 'evidence' / data.name / f'{tag}.csv')
        if 'T8' in w:
            # Hold all remaining scales fixed, in contrast to a refitted deep-only model.
            scores[tag + '_dropT8'] = scores[tag] - w['T8'] * scores['T8']

    fuse('Cal5', D)
    fuse('BaseMix', D + ['T8'])
    if seeds:
        rules = ['D1', 'D5']
        for rule in rules:
            tags = [f'{rule}_s{seed}' for seed in seeds]
            for tag in tags:
                scores[tag] = logits(data, out, tag)
            if len(seeds) > 1:
                scores[rule + '_avg'] = np.mean([scores[m] for m in tags], axis=0)
        dense = [f'{rule}_s{seeds[0]}' for rule in rules]
        fuse('DenseMix', dense)
        fuse('DeepMix', D + dense)
        fuse('Course', D + dense + ['T8'])
        if len(seeds) > 1:
            averaged = [rule + '_avg' for rule in rules]
            fuse('DeepAvg', D + averaged)
            fuse('CourseAvg', D + averaged + ['T8'])
    return scores, models


def ridge(features, queries, labels):
    """Centered unit vectors, class prototypes and an RBF kernel ridge head."""
    from scipy.linalg import solve
    center = features.mean(axis=0)

    def embed(x):
        x = x - center
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    train, query = embed(features), embed(queries)
    prototypes = labels.T @ train
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)

    def kernel(a):
        z = a @ train.T
        return np.exp(2 * (z - 1), out=z)

    gram = kernel(train)
    gram.flat[::len(train)+1] += .25
    coef = solve(gram, labels, assume_a='pos')
    del gram
    return train, query, prototypes, kernel(query), coef


def transfer(data, out, scores, models, keys):
    """Cosine prototypes and kernel ridge on the same frozen image features."""
    n, v, _ = COUNTS[data.name]
    labels = np.eye(len(data.classes), dtype='float32')[data.y[:n]]
    for key in keys:
        with np.load(out / 'transfer' / data.name / f'{key}.npz') as archive:
            np.testing.assert_equal(archive['row'], np.arange(len(data.y)))
            x = archive['x'].astype(np.float32)
        train, query, prototypes, support, coef = ridge(x[:n], x[n:], labels)
        scores[key + '_prototype'] = query @ prototypes.T
        scores[key] = (support @ coef).astype(np.float64)
        neighbors = support[v:].argmax(axis=1)
        write_csv(out / 'evidence' / data.name / f'{key}_nearest.csv', [
            dict(path=data.rel[n+v+i], neighbor=data.rel[j], label=data.classes[data.y[j]],
                 similarity=float(query[v+i] @ train[j]))
            for i, j in enumerate(neighbors)])
        del support
    if len(keys) == 2:
        scores['MeanTransfer'] = np.mean([scores[m] for m in keys], axis=0)
        for tag, names in [('Transfer', keys), ('All', keys + ['Course'])]:
            if not all(m in scores for m in names):
                continue
            w = calibrate({m: scores[m] for m in names}, data.y[n:n+v])
            models[tag] = w
            scores[tag] = weighted(scores, w)
            explain(data, scores, w, out / 'evidence' / data.name / f'{tag}.csv')
