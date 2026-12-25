"""Paper figures from the paired tests and five nested label draws."""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator

from .data import ROOT, REFINE_SEEDS
from .evaluate import read_csv, write_csv
from .plots import STYLE, SETS, save

BLUE, ORANGE, VIOLET = "#1666ac", "#b74e19", "#59498a"
TESTS = [
    ("D5", "D5_s42", "Upgrade grid and training"),
    ("D1_s42", "D5_s42", "Last layer → dual path"),
    ("D5_s42", "D5_avg", "One run → mean of three"),
    ("D1_avg", "D5_avg", "Last → dual, three runs each"),
    ("Cal5", "BaseMix", "Add T8 to original networks"),
    ("DeepMix", "Course", "Add T8 after refinement"),
    ("DeepAvg", "CourseAvg", "Add T8 after averaging"),
]


@mpl.rc_context(STYLE)
def forest(base, dest):
    pairs = {(r['dataset'], r['before'], r['after']): r for r in read_csv(base / 'paired.csv')}
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.45))
    fig.subplots_adjust(left=.274, right=.975, wspace=.22, top=.80, bottom=.16)
    fig.suptitle("Which change improves test accuracy?", fontsize=14, y=.99)
    bound = max(abs(float(pairs[name, a, b][k])) for a, b, _ in TESTS
                for name in SETS for k in ('low','high'))
    right = 5 * np.ceil(bound/5)
    for ax, (name, title) in zip(axs, SETS.items()):
        ax.set_xlim(-5, right + 4)
        ax.set_ylim(6.6, -.6)
        ax.set_yticks(range(len(TESTS)), [row[2] for row in TESTS] if ax is axs[0] else [])
        ax.tick_params(axis='y', length=0)
        ax.set_title(title, fontsize=11, pad=10)
        ax.axvline(0, c='black', lw=.8, zorder=0)
        for y in [1.5, 3.5]:
            ax.axhline(y, lw=.7, c='#ced5df')
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        for i, (a,b,_) in enumerate(TESTS):
            row = pairs[name,a,b]
            d, lo, hi = [float(row[k]) for k in ('delta_pp','low','high')]
            color = BLUE if d >= 0 else ORANGE
            ax.plot([lo,hi],[i,i], color=color, lw=1.5)
            ax.plot(d,i,'o',markersize=6,color=color,markeredgecolor="white",markeredgewidth=.6)
            ax.text(right+3.7, i, f"{d:+.2f}", va='center', ha='right')
    fig.text(.51,.023,"T8 = handcrafted features     •     Gain in percentage points     •     Paired 95% intervals     •     No pretraining",
             ha='center', fontsize=10)
    save(fig,dest/'paired')


def seed_summary(base):
    rows = read_csv(base / 'summary.csv')
    acc = {(r['dataset'], r['method']): float(r['accuracy']) * 100 for r in rows}
    records = []
    for name in SETS:
        for seed in REFINE_SEEDS:
            a, b = (acc[name, f'{m}_s{seed}'] for m in ('D1','D5'))
            records.append(dict(dataset=name, seed=seed, last_pct=a, dual_pct=b, gain_pp=b-a))
    write_csv(base / 'seeds.csv', records)


@mpl.rc_context(STYLE)
def score_table(base, dest):
    """Only compare maxima within a block with the same access to external data."""
    scores = {(r['dataset'], r['method']): r for r in read_csv(base / 'summary.csv')}
    groups = [
        ('From scratch', [
            ('T4', 'Five handcrafted features'), ('D4', 'Cross-layer product'),
            ('D5', 'Two paths'), ('BaseMix', 'Original networks + T8'),
            ('D1_s42', 'Refined last layer'), ('D5_s42', 'Refined dual path'),
            ('DeepMix', 'Deep models only'), ('Course', 'DeepMix + T8'),
            ('D1_avg', 'Last layer, three runs'), ('D5_avg', 'Dual path, three runs'),
            ('DeepAvg', 'Deep models, three runs'), ('CourseAvg', 'DeepAvg + T8')]),
        ('Pretrained', [('dino', 'DINOv2 + kernel ridge'), ('siglip', 'SigLIP 2 + kernel ridge'),
                        ('Transfer', 'Calibrated pair'), ('All', 'Pair + Course')])]
    fig, ax = plt.subplots(figsize=(10.1, 6.3))
    ax.set(xlim=(0, 100), ylim=(19.5, -1))
    ax.axis('off')
    ax.hlines(-.95, 0, 100, linewidth=1.4, color='k')
    for x, name in zip([64, 88], SETS.values()):
        ax.text(x, -.26, name, ha='center')
        ax.text(x-6, .81, 'Accuracy', ha='center')
        ax.text(x+6, .81, 'Macro F1', ha='center')
    for x, col in zip([1, 16, 30], ['Training', 'ID', 'Classifier']):
        ax.text(x, .81, col)
    ax.hlines(1.2, 0, 100, linewidth=.65, color='k')
    y = 2.03
    for title, models in groups:
        ax.text(1, y, title)
        for key, name in models:
            ax.text(16, y, key)
            ax.text(30, y, name)
            for ds, x in zip(SETS, [64, 88]):
                for off, field, fmt in [(-6, 'accuracy', '.2%'), (6, 'macro_f1', '.4f')]:
                    val = float(scores[ds, key][field])
                    best = max(float(scores[ds, m][field]) for m, _ in models)
                    ax.text(x+off, y, format(val, fmt), ha='center',
                            fontweight='bold' if val == best else 'normal')
            y += 1
        ax.hlines(y-.54, 0, 100, linewidth=1.4 if title == 'Pretrained' else .65, color='k')
        y += .4
    ax.text(0, 19.03, 'Test sets. Bold marks the best value per block. T8 combines the four handcrafted SVM classifiers.',
            fontsize=9)
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    save(fig, dest / 'scores')


@mpl.rc_context(STYLE)
def paths(root, dest):
    """Positive bars measure the loss of accuracy when a path is muted at inference."""
    tables = [read_csv(root / sub / 'summary.csv') for sub in ('', 'refined')]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.85), sharey=True)
    fig.subplots_adjust(left=.148, right=.977, wspace=.13, top=.75, bottom=.27)
    fig.suptitle('Which path matters more to the trained classifier?', y=.985, fontsize=14)
    for ax, (ds, name) in zip(axes, SETS.items()):
        for j, rows in enumerate(tables):
            row = next(r for r in rows if r['dataset'] == ds)
            for dy, key, color in [(-.18, 'mean', BLUE), (.18, 'product', ORANGE)]:
                drop = 100 * (float(row['accuracy']) - float(row[f'no_{key}_accuracy']))
                ax.barh(j + dy, drop, height=.30, color=color, label='Remove ' + key if j == 0 else None)
                ax.text(drop + .33, j + dy, f'{drop:.2f}', va='center')
        ax.set_title(name, fontsize=11, pad=9)
        ax.set_xlim(0, 22)
        ax.set_ylim(1.57, -.57)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_yticks([0, 1], ['D5  (8 × 8)', 'Refined D5\n(16 × 16)'])
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e4e8ef', linewidth=.65)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(.5, .073))
    fig.text(.5, .035, 'Test accuracy lost in percentage points. Classifier weights frozen. Remaining path renormalized.',
             ha='center', fontsize=10)
    save(fig, dest / 'paths')


@mpl.rc_context(STYLE)
def curves(base, dest):
    raw = read_csv(base / 'shots.csv')
    shots = [1,4,16,64]
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.55))
    fig.subplots_adjust(left=.08, right=.98, wspace=.19, top=.80, bottom=.25)
    fig.suptitle("How many labeled examples does each class need?", y=.98, fontsize=14)
    records = []
    for ax, (ds, name) in zip(axs, SETS.items()):
        for m, label, color, shape in [('dino','DINOv2',BLUE,'o'),('siglip','SigLIP 2',ORANGE,'s'),
                                       ('MeanTransfer','Mean of both',VIOLET,'^')]:
            y = []
            for count in shots:
                values = [100*int(r['correct'])/int(r['total']) for r in raw if r['dataset']==ds
                          and r['model']==m and int(r['shots'])==count]
                assert len(values) == 5
                y.append(values)
                records.append(dict(dataset=ds, model=m, shots=count, mean_pct=np.mean(values),
                                    sd_pp=np.std(values,ddof=1)))
            avg, sd = np.mean(y,1), np.std(y,1,ddof=1)
            x = np.arange(len(shots))
            ax.plot(x, avg, marker=shape, color=color, lw=1.6, label=label, ms=6, mfc='white', mew=1.4)
            ax.fill_between(x,avg-sd,avg+sd, color=color, alpha=.10, lw=0)
        ax.set_title(name, fontsize=11)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', color='#e4e8ef', linewidth=.65)
        ax.set_ylim(top=101)
        ax.set_xticks(np.arange(4), shots)
        ax.set_xlabel("Training images per class")
    axs[0].set_ylabel("Test accuracy (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(.5,.051))
    fig.text(.5,.015,'Frozen image encoders and kernel ridge heads. Shading shows one SD across five draws.',
             ha='center',fontsize=10)
    write_csv(base / 'learning_curve.csv',records)
    save(fig,dest/'labels')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=ROOT / 'extension')
    out = cli.parse_args().out
    dest = out / 'figures'
    dest.mkdir(exist_ok=True,parents=True)
    paths(out/'attribution', dest)
    seed_summary(out/'analysis')
    score_table(out/'analysis', dest)
    forest(out/'analysis',dest)
    curves(out/'analysis',dest)
