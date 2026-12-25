"""Audit train/test duplicates, label shuffling and sensitivity to label counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve

from .combine import ridge
from .data import ROOT, Dataset, COUNTS
from .evaluate import write_csv


def fingerprint(path):
    file = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(file, dtype=np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = np.packbits(small[:, 1:] > small[:, :-1]).view(np.uint64).item()
    return hashlib.sha256(file).digest(), (image.shape, hashlib.sha256(image).digest()), dhash


def duplicate_audit(data, out):
    n, val, k = COUNTS[data.name]
    with ThreadPoolExecutor(max_workers=6) as pool:
        files, pixels, dhash = zip(*pool.map(fingerprint, data.paths))
    info = dict(dataset=data.name, train=n, val=val, test=k)
    for name, items in [('files', files), ('pixels', pixels)]:
        for group, part in [('train', items[:n]), ('val', items[n:n+val])]:
            common = set(part)
            info[group + '_test_' + name] = sum(i in common for i in items[-k:])
    # dHash is a screen for similar layouts; it cannot prove that two images are duplicates.
    codes = np.array(dhash, dtype=np.uint64)
    nearest = np.concatenate([np.bitwise_count(batch[:, None] ^ codes[:n]).argmin(axis=1)
                              for batch in np.array_split(codes[-k:], 32)])
    dist = np.bitwise_count(codes[-k:] ^ codes[nearest])
    matches = {key: path for key, path in zip(pixels[:n+val], data.rel[:n+val])}
    info['dhash_le4'] = int((dist <= 4).sum())
    write_csv(out / f'{data.name}_distance.csv',
              [dict(path=data.rel[n+val+i], min_hamming=dist[i], nearest=data.rel[nearest[i]],
                    exact=matches.get(pixels[n+val+i], '')) for i in range(k)])
    return info


def probe(data, out, keys):
    n, _, k = COUNTS[data.name]
    y = data.y[:n]
    labels = np.eye(len(data.classes), dtype=np.float32)[y]
    truth = data.y[-k:]
    feats = {}
    for key in keys:
        with np.load(out / 'transfer' / data.name / (key + '.npz')) as f:
            np.testing.assert_array_equal(f['row'], np.arange(len(data.y)))
            feats[key] = f['x'].astype('float32')
    with np.load(out / 'analysis' / data.name / 'scores.npz') as f:
        full = {m: f[m] for m in keys}
    rows = []
    for key, x in feats.items():
        # Independent float64 solve, reordered test inputs and five shuffled-label controls.
        perm = np.random.default_rng(2026).permutation(k)
        all_targets = np.hstack([labels] + [np.random.default_rng(seed).permutation(labels)
                                            for seed in range(5)])
        a = x[:n].astype(float)
        b = x[-k:][perm].astype(float)
        b -= a.mean(0)
        a -= a.mean(0)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        gram = np.exp(2 * (a @ a.T - 1))
        gram.flat[::n + 1] += .25
        weights = solve(gram, all_targets, assume_a='pos', overwrite_a=True)
        predictions = np.exp(2 * (b @ a.T - 1)) @ weights
        true, *shuffled = np.hsplit(predictions[np.argsort(perm)], 6)
        equal = (true.argmax(1) == full[key].argmax(1)).mean()
        error = abs(true - full[key]).max()
        print(data.name, key, 'double precision prediction agreement', equal, 'max error', error, flush=True)
        for seed, pred in enumerate(shuffled):
            rows.append(dict(dataset=data.name, model=key, seed=seed,
                             shuffled_accuracy=(pred.argmax(1) == truth).mean(), agreement=equal,
                             max_abs_error=error))
    return feats, rows


def few_shot(data, feats):
    """Nested, class-balanced subsets. No validation labels or test-time fitting."""
    n, _, k = COUNTS[data.name]
    truth = data.y[-k:]
    ids = [np.flatnonzero(data.y[:n] == c) for c in range(len(data.classes))]
    for seed in range(5):
        rng = np.random.default_rng(seed)
        ordered = [rng.permutation(group) for group in ids]
        for shots in (1, 4, 16, 64):
            fit = np.concatenate([group[:shots] for group in ordered])
            y = np.eye(len(ids), dtype='float32')[data.y[fit]]
            scores = {}
            for m, x in feats.items():
                _, _, _, matrix, alpha = ridge(x[fit], x[-k:], y)
                scores[m] = matrix @ alpha
            if len(feats) > 1:
                scores['MeanTransfer'] = np.mean(list(scores.values()), axis=0)
            for m, s in scores.items():
                yield dict(dataset=data.name, model=m, shots=shots, seed=seed,
                           correct=int((s.argmax(1) == truth).sum()), total=k)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'extension')
    parser.add_argument('--encoders', nargs='*', default=['dino', 'siglip'])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    dest = args.out / 'analysis'
    dest.mkdir(exist_ok=True, parents=True)
    if args.data:
        write_csv(dest / 'duplicates.csv', [duplicate_audit(Dataset(ds, args.data), dest) for ds in COUNTS])
    if args.encoders:
        controls, curves = [], []
        for ds in COUNTS:
            dataset = Dataset(ds)
            features, records = probe(dataset, args.out, args.encoders)
            controls.extend(records)
            curves.extend(few_shot(dataset, features))
        write_csv(dest / 'controls.csv', controls)
        write_csv(dest / 'shots.csv', curves)
