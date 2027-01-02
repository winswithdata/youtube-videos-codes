"""Independent Gaussian tests with a known mixture of nulls and real effects.
Run with Python 3, NumPy, SciPy and Matplotlib.
Benjamini & Hochberg (1995): https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
All results are simulated, with a fixed random seed.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

OUT = Path(__file__).parent / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15,
                     'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, GRAY = '#24638a', '#b45c29', '#747b83'
rng = np.random.default_rng(2027)
alpha, m, n_real, repetitions = .05, 100, 20, 10000
truth = np.arange(m) < n_real
ranks = np.arange(1, m + 1)

# Each z statistic has unit variance and a known mean.
def experiment(effect):
    z = rng.normal(size=(repetitions, m)) + effect * truth
    return 2 * norm.sf(np.abs(z))

# Step-up procedure: all sorted p-values through the last crossing.
def bh(p):
    ordered = np.sort(p, axis=1)
    passes = ordered <= alpha * ranks / m
    k = np.max(np.where(passes, ranks, 0), axis=1)
    return p <= (alpha * k / m)[:, None]

def summarize(rejected):
    false = (rejected & ~truth).sum(axis=1)
    real = (rejected & truth).sum(axis=1)
    total = false + real
    fwer = np.mean(false > 0)
    fdr = np.mean(false / np.maximum(total, 1))
    power = np.mean(real / n_real)
    return np.array([fwer, fdr, power])

p = experiment(3)
methods = [p <= alpha, p <= alpha / m, bh(p)]
metrics = np.array([summarize(r) for r in methods])
assert np.all(methods[1] <= methods[2])
labels = ['Unadjusted', 'Bonferroni', 'BH']
print('FWER, FDR, power:')
for name, row in zip(labels, metrics):
    print(name, np.round(row, 4))

# Sensitivity: hold the number of tests fixed, vary effect strength.
effects = np.array([1, 2, 3, 4, 5])
sensitivity = []
for effect in effects:
    q = experiment(effect)
    sensitivity.append([summarize(q <= alpha),
                        summarize(q <= alpha / m), summarize(bh(q))])
sensitivity = np.array(sensitivity)
print('BH FDR across effect sizes:', np.round(sensitivity[:, 2, 1], 4))

# Exact familywise probability under mutually independent true nulls.
counts = np.arange(1, 101)
prob = 1 - (1 - alpha) ** counts
print('All-null probability of at least one false discovery:', prob[-1])

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=125, facecolor='white')
    plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2), layout='constrained')
for a, k in zip(ax, [0, 2]):
    r = methods[k]
    f = (r & ~truth).sum(axis=1)
    a.hist(f, bins=np.arange(-.5, 17.5), color=[ORANGE, BLUE][k == 2],
           weights=np.ones(repetitions) / repetitions, rwidth=.85)
    a.set(xlim=(-.5, 16.5), ylim=(0, 1), xlabel='False discoveries per experiment',
          ylabel='Fraction of experiments', title=labels[k])
    a.text(.97, .91, f'Any false: {metrics[k,0]:.1%}',
           transform=a.transAxes, ha='right', fontweight='bold')
save(fig, 'contrast')
fig, ax = plt.subplots(figsize=(11, 5.2), layout='constrained')
ax.plot(counts, prob, lw=3, color=ORANGE)
ax.scatter([1, 20, 100], prob[[0, 19, 99]], color=BLUE, s=70)
for i in [0, 19, 99]:
    ax.annotate(f'{prob[i]:.1%}', (counts[i], prob[i]), xytext=(9, 15) if i == 0 else (-7, -22),
                textcoords='offset points', ha='left' if i == 0 else 'right')
ax.set(xlabel='Independent tests, all null', ylabel='P(at least one false positive)',
       ylim=(0, 1.06), xlim=(0, 103), title='The cost of repeated opportunities for chance')
save(fig, 'allnull')
# A reproducible example from the first simulated experiment.
example = np.argsort(p[0])
ordered = p[0, example]
k = np.where(ordered <= alpha * ranks / m)[0]
last = k[-1] + 1 if len(k) else 0
fig, ax = plt.subplots(figsize=(11.8, 5.2), layout='constrained')
ax.scatter(ranks[truth[example]], ordered[truth[example]], c=BLUE, s=28, zorder=3, label='Real effect')
ax.scatter(ranks[~truth[example]], ordered[~truth[example]], c=ORANGE, s=28, zorder=3, label='True null')
ax.plot(ranks, alpha * ranks / m, color='#222222', lw=2, label='BH threshold')
ax.axhline(alpha / m, color=GRAY, ls='--', label='Bonferroni threshold')
ax.axhline(alpha, color=ORANGE, ls=':', label='Unadjusted threshold')
if last:
    ax.axvline(last, color=BLUE, alpha=.55, lw=2)
    ax.annotate(f'Last BH crossing: rank {last}', (last, ordered[last-1]),
                xytext=(last+12, .002), arrowprops={'arrowstyle':'-'})
ax.set(xlabel='Sorted p-value rank', ylabel='p-value (log scale)', yscale='log',
       ylim=(max(1e-9, ordered.min()/2), 1.2), title='One experiment: three rejection rules')
ax.legend(loc='lower right', fontsize=12)
save(fig, 'rank')
fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2), layout='constrained')
for a, i, title in [(ax[0], 1, 'Expected false discovery proportion'),
                     (ax[1], 2, 'Mean share of real effects detected')]:
    vals = metrics[:, i]
    a.bar(labels, vals, color=[ORANGE, GRAY, BLUE], width=.58)
    for j, v in enumerate(vals):
        a.text(j, v+.025, f'{v:.1%}', ha='center', fontweight='bold')
    a.set(ylim=(0, 1), title=title)
    a.set_ylabel('Proportion')
ax[0].axhline(alpha, color='#333333', ls='--', lw=1.5)
save(fig, 'tradeoff')
fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2), layout='constrained')
for a, i, title in [(ax[0], 1, 'False discovery rate'), (ax[1], 2, 'Power')]:
    for j, color in enumerate([ORANGE, GRAY, BLUE]):
        a.plot(effects, sensitivity[:, j, i], marker='o', label=labels[j], color=color, lw=2.5)
    a.set(xlabel='True effect in standard errors', ylabel='Proportion', title=title, ylim=(0,1))
ax[0].axhline(alpha, color='black', ls='--', lw=1)
ax[1].legend(loc='lower right')
save(fig, 'sensitivity')
