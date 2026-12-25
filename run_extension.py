"""Compare frozen predictions, controlled scratch models and transfer on the PJ3 split."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax, log_softmax
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from src.combine import course, logits, transfer
from src.data import COUNTS, ROOT, REFINE_SEEDS, Dataset
from src.evaluate import read_csv, write_csv

PAIRS = [('T4', 'T8'), ('Mean5', 'Cal5'), ('Cal5', 'BaseMix'), ('Mean5', 'BaseMix'), ('D5', 'BaseMix'),
         ('D5', 'D5_s42'), ('D5_s42', 'DenseMix'),
         ('DenseMix', 'DeepMix'), ('DeepMix', 'Course'), ('BaseMix', 'Course'), ('D5_s42', 'Course'),
         ('T4', 'Course'), ('D4', 'Course'),
         ('D1_avg', 'D5_avg'), ('D5_s42', 'D5_avg'), ('D5_avg', 'DeepAvg'),
         ('DeepAvg', 'CourseAvg'), ('Course', 'CourseAvg'),
         ('T4', 'CourseAvg'), ('D4', 'CourseAvg'), ('D5_avg', 'CourseAvg'),
         ('BaseMix_dropT8', 'BaseMix'), ('Course_dropT8', 'Course'),
         ('CourseAvg_dropT8', 'CourseAvg'),
         ('siglip', 'Transfer'), ('dino', 'Transfer'), ('Transfer', 'All')]


def paired(name, y, scores, before, after):
    """Sample within true classes, retaining the pairing of the two predictions."""
    old, new = (scores[m].argmax(1) == y for m in (before, after))
    delta = new.astype(int) - old
    fixed, broken = int((delta == 1).sum()), int((delta == -1).sum())
    rng = np.random.default_rng(42)
    # Multinomial resampling of (-1, 0, 1) is equivalent to resampling rows.
    samples = np.zeros(10000)
    for label in np.unique(y):
        counts = np.bincount(delta[y == label] + 1, minlength=3)
        draws = rng.multinomial(counts.sum(), counts / counts.sum(), size=len(samples))
        samples += draws[:, 2] - draws[:, 0]
    lo, hi = np.percentile(samples * 100 / len(y), [2.5, 97.5])
    p = binomtest(fixed, fixed + broken).pvalue if fixed + broken else 1.
    return dict(dataset=name, before=before, after=after, fixed=fixed, broken=broken,
                net=fixed-broken, delta_pp=delta.mean()*100, low=lo, high=hi, mcnemar_p=p)


def measure(y, z):
    pred = z.argmax(axis=1)
    hit = pred == y
    conf = softmax(z, axis=1).max(axis=1)
    bucket = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs((hit[mask] - conf[mask]).sum()) for mask in (bucket == i for i in range(10)))
    return dict(correct=int(hit.sum()), total=len(y), accuracy=hit.mean(),
                macro_f1=f1_score(y, pred, average='macro'),
                nll=-log_softmax(z, axis=1)[np.arange(len(y)), y].mean(), ece=ece/len(y))


def evaluate(out, seeds, encoders, base=ROOT):
    rows, comparisons, classes, sensitivity = [], [], [], []
    for name, (n, v, k) in COUNTS.items():
        data = Dataset(name)
        z, models = course(data, out, seeds, base)
        z['T4'] = logits(data, base, 'T4')
        if encoders:
            transfer(data, out, z, models, encoders)
        z = {m: x[v:] for m, x in z.items()}
        y = data.y[-k:]
        masks = {}
        distance = out / 'analysis' / (name + '_distance.csv')
        if distance.exists():
            checks = read_csv(distance)
            assert [r["path"] for r in checks] == data.rel[-k:]
            masks['exclude_pixel_matches'] = np.array([not r['exact'] for r in checks])
            masks['exclude_similar'] = np.array([int(r['min_hamming']) > 4 and not r['exact'] for r in checks])
        for m, x in z.items():
            assert x.shape == (k, len(data.classes)) and np.isfinite(x).all()
            metric = measure(y, x)
            rows.append(dict(dataset=name, method=m, **metric))
            for rule, mask in masks.items():
                sensitivity.append(dict(dataset=name, method=m, rule=rule, **measure(y[mask], x[mask])))
            print(name, m, metric['correct'], f"{metric['accuracy']:.2%}", flush=True)
            for i, label in enumerate(data.classes):
                mask = y == i
                classes.append(dict(dataset=name, method=m, label=label, n=int(mask.sum()),
                                    recall=(x[mask].argmax(1) == i).mean()))
        for a, b in PAIRS + [(f'D1_s{s}', f'D5_s{s}') for s in seeds]:
            if a in z and b in z:
                comparisons.append(paired(name, y, z, a, b))
        dest = out / 'analysis' / name
        dest.mkdir(exist_ok=True, parents=True)
        (dest / 'weights.json').write_text(json.dumps(models, indent=2) + '\n')
        np.savez_compressed(dest / 'scores.npz', **z)
        write_csv(dest / 'predictions.csv', [dict(path=path, true=data.classes[y[i]],
                  **{m: data.classes[x[i].argmax()] for m, x in z.items()})
                  for i, path in enumerate(data.rel[n+v:])])
    if sensitivity:
        write_csv(out / 'analysis/sensitivity.csv', sensitivity)
    for fn, table in [('summary', rows), ('paired', comparisons), ('recall', classes)]:
        write_csv(out / 'analysis' / f'{fn}.csv', table)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=ROOT, help='Output of run_full.py')
    p.add_argument('--out', type=Path, default=ROOT / 'extension')
    p.add_argument('--seeds', nargs='*', type=int, default=REFINE_SEEDS)
    p.add_argument('--encoders', nargs='*', choices=['dino', 'siglip'], default=['dino', 'siglip'])
    args = p.parse_args()
    evaluate(args.out, args.seeds, args.encoders, args.base)
