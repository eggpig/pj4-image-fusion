"""Replay the new classifier heads from features. Compare every held-out decision."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from src.data import Dataset, ROOT, COUNTS, REFINE_SEEDS
from src.evaluate import read_csv
from src.combine import logits
from src.refine import network
from run_extension import evaluate


def check_refined(out, data, seed):
    n = COUNTS[data.name][0]
    for rule in ['D1', 'D5']:
        tag = f'{rule}_s{seed}'
        saved = out / 'models' / data.name / tag
        config = json.loads((saved / 'training.json').read_text())
        assert config['seed'] == seed and len(config['history']) == 40
        selected = max(config['history'], key=lambda r: (r['val_accuracy'], -r['val_loss']))
        assert selected['epoch'] == config['selected']
        state = torch.load(saved / 'best.pt', map_location='cpu', weights_only=True)
        model = network(rule, len(data.classes), torch.device('cpu'))
        model.load_state_dict(state)
        with np.load(saved / 'features.npz') as features:
            np.testing.assert_array_equal(features['row'], np.arange(len(data.y)))
            h = torch.from_numpy(features['h'][n:])
        z = F.linear(h, state['fc.weight'], state['fc.bias']).numpy() * config['scale']
        expected = logits(data, out, tag)
        np.testing.assert_allclose(z, expected, atol=1e-5, rtol=1e-5)
        np.testing.assert_equal(z.argmax(1), expected.argmax(1))
        print(data.name, tag, 'max absolute error', np.abs(z-expected).max())


def main():
    src = ROOT / 'extension'
    with TemporaryDirectory() as directory:
        dst = Path(directory)
        for name in ('transfer', 'results'):
            (dst / name).symlink_to(src / name, target_is_directory=True)
        evaluate(dst, REFINE_SEEDS, ['dino', 'siglip'])
        for ds in COUNTS:
            data = Dataset(ds)
            for seed in REFINE_SEEDS:
                check_refined(src, data, seed)
            path = Path('analysis') / ds
            assert read_csv(src / path / 'predictions.csv') == read_csv(dst / path / 'predictions.csv')
            with np.load(src / path / 'scores.npz') as old, np.load(dst / path / 'scores.npz') as new:
                assert set(old.files) == set(new.files)
                for m in old.files:
                    np.testing.assert_allclose(old[m], new[m], atol=2e-4, rtol=1e-4)
                for subdir, tag in [('', 'D5'), ('refined', 'D5_s42')]:
                    rows = read_csv(src / 'attribution' / subdir / f'{ds}.csv')
                    assert [r['path'] for r in rows] == data.rel[-COUNTS[ds][-1]:]
                    gap = np.sort(old[tag], axis=1)[:, -2:]
                    terms = [sum(float(r[k]) for k in ('mean', 'product', 'bias')) for r in rows]
                    np.testing.assert_allclose(terms, gap[:, 1] - gap[:, 0], atol=1e-5, rtol=0)
        assert read_csv(src / 'analysis/paired.csv') == read_csv(dst / 'analysis/paired.csv')
    print('Passed: refined heads, kernel heads, calibrated fusion, predictions, paired tests and margins.')


if __name__ == '__main__':
    main()
