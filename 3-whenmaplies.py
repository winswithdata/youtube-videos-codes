"""Spatial aggregation experiment. Controlled household simulation.
Run: python analysis.py  |  Requires numpy, pandas, matplotlib.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

OUT = Path(__file__).parent / 'figures'
OUT.mkdir(exist_ok=True)

# Generate a city with a shared spatial effect and opposing household effects.
rng = np.random.default_rng(42)
x, y = rng.uniform(0, 12, (2, 12000))
area = np.sin(1.5 * x) + np.cos(1.4 * y) + 0.09 * (x + y - 12)
area = (area - area.mean()) / area.std()
u = rng.uniform(-np.sqrt(3), np.sqrt(3), len(x))
noise = rng.normal(size=len(x))

households = pd.DataFrame({
    'x': x, 'y': y,
    'income': 80 + 10 * area + 17 * u,
    'commute': 45 + 7 * area - 9 * u + 3 * noise,
})

# Change the internal boundaries while keeping the study area fixed.
def aggregate(size, dx=0, dy=0):
    cuts = np.arange(size, 12, size)
    zones = households.assign(
        col=np.searchsorted(cuts + dx, households.x),
        row=np.searchsorted(cuts + dy, households.y),
    )
    return zones.groupby(['col', 'row']).agg(
        income=('income', 'mean'), commute=('commute', 'mean'),
        n=('x', 'size'),
    ).reset_index()


def correlation(data):
    return data.income.corr(data.commute)


# Sweep seven scales and 81 boundary configurations per scale.
sizes = [0.125, 0.25, 0.5, 1, 2, 3, 4]
results = []
for size in sizes:
    offsets = np.linspace(-0.45 * size, 0.45 * size, 9)
    for dx in offsets:
        for dy in offsets:
            zones = aggregate(size, dx, dy)
            assert zones.n.sum() == len(households)
            results.append((size, dx, dy, len(zones), correlation(zones)))

sweep = pd.DataFrame(results, columns=['size', 'dx', 'dy', 'n_zones', 'r'])
summary = sweep.groupby('size').r.agg(['min', 'median', 'max'])
base = aggregate(1)
print(f'Households: {len(households):,}')
print(f'Household correlation: {correlation(households):+.3f}')
print(f'1 km zones: {len(base)} | correlation: {correlation(base):+.3f}')
print(f'Boundary configurations: {len(sweep)}')
print(summary.round(3).to_string())

# Figures use identical scales where comparisons require them.
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 17,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelsize': 18, 'axes.titlesize': 20})
blue = '#24638a'
orange = '#b45c29'


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=145, facecolor='white')
    plt.close(fig)


def scatter(ax, data, label, color, alpha, marker_size):
    ax.scatter(data.income, data.commute, s=marker_size, alpha=alpha,
               color=color, edgecolors='none')
    m, b = np.polyfit(data.income, data.commute, 1)
    xx = np.array([data.income.min(), data.income.max()])
    ax.plot(xx, m * xx + b, color='#252525', lw=2.5)
    ax.set(title=f'{label}  |  r = {correlation(data):+.2f}',
           xlabel='Income ($ thousands)', ylabel='Commute (minutes)')
    ax.set_xlim(20, 140)
    ax.set_ylim(5, 85)


fig, ax = plt.subplots(1, 2, figsize=(12.5, 6.2), layout='constrained')
scatter(ax[0], households, '12,000 households', blue, 0.13, 8)
scatter(ax[1], base, '144 zones', orange, 0.85, 40)
save(fig, 'correlation')

fig, ax = plt.subplots(1, 2, figsize=(12.5, 6.2), layout='constrained')
for a, variable, label, cmap in zip(ax, ['income', 'commute'],
                                    ['Income ($ thousands)', 'Commute (minutes)'],
                                    ['viridis', 'magma']):
    dots = a.scatter(x, y, c=households[variable], s=4, cmap=cmap,
                     linewidths=0, alpha=0.8)
    a.set(title=label, xlim=(0, 12), ylim=(0, 12), aspect='equal',
          xlabel='km', ylabel='km')
    fig.colorbar(dots, ax=a, shrink=0.78)
save(fig, 'points')


def draw_zones(ax, zones, size, dx, dy, variable, norm, cmap):
    xedges = np.r_[0, np.arange(size, 12, size) + dx, 12]
    yedges = np.r_[0, np.arange(size, 12, size) + dy, 12]
    for row in zones.itertuples():
        i, j = row.col, row.row
        ax.add_patch(Rectangle((xedges[i], yedges[j]),
                     xedges[i+1]-xedges[i], yedges[j+1]-yedges[j],
                     facecolor=plt.get_cmap(cmap)(norm(getattr(row, variable))),
                     edgecolor='white', linewidth=0.4))
    ax.set(xlim=(0, 12), ylim=(0, 12), aspect='equal', xlabel='km', ylabel='km')


fig, ax = plt.subplots(1, 2, figsize=(12.5, 6.2), layout='constrained')
for a, variable, label, cmap in zip(ax, ['income', 'commute'],
                                    ['Mean income ($ thousands)', 'Mean commute (minutes)'],
                                    ['viridis', 'magma']):
    norm = Normalize(base[variable].min(), base[variable].max())
    draw_zones(a, base, 1, 0, 0, variable, norm, cmap)
    a.set_title(label)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=a, shrink=0.78)
save(fig, 'zones')

fig, ax = plt.subplots(figsize=(12.5, 6.2), layout='constrained')
for size, group in sweep.groupby('size'):
    ax.scatter(np.full(len(group), size), group.r, color=blue, alpha=0.16, s=35)
ax.plot(summary.index, summary['median'], 'o-', color=blue, lw=2.5,
        label='Median across boundary configurations')
ax.axhline(correlation(households), color=orange, linestyle='--', lw=2.2,
           label='Household-level correlation')
ax.axhline(0, color='0.65', lw=1)
ax.set(xscale='log', xticks=sizes, xticklabels=[str(s) for s in sizes],
       ylim=(-0.55, 1.06), xlabel='Nominal grid width (km)', ylabel='Pearson correlation')
ax.legend(loc='upper left', frameon=False, fontsize=15)
save(fig, 'sensitivity')

# Compare two arrangements with nine occupied zones each.
subset = sweep[sweep['size'] == 4]
lo, hi = subset.loc[subset.r.idxmin()], subset.loc[subset.r.idxmax()]
a, b = aggregate(4, lo.dx, lo.dy), aggregate(4, hi.dx, hi.dy)
norm = Normalize(min(a.commute.min(), b.commute.min()), max(a.commute.max(), b.commute.max()))
fig, ax = plt.subplots(1, 2, figsize=(12.5, 6.2), layout='constrained')
for axis, row, data in [(ax[0], lo, a), (ax[1], hi, b)]:
    draw_zones(axis, data, 4, row.dx, row.dy, 'commute', norm, 'magma')
    axis.set_title(f'9 zones  |  r = {row.r:+.2f}')
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='magma'), ax=ax, shrink=0.78,
             label='Mean commute (minutes)')
save(fig, 'boundaries')

# Remove each 1 km zone mean to examine the within-zone relationship.
keys = [np.floor(households.x), np.floor(households.y)]
values = households[['income', 'commute']]
within = values - values.groupby(keys).transform('mean')
fig, ax = plt.subplots(figsize=(12.5, 6.2), layout='constrained')
ax.scatter(within.income, within.commute, s=8, alpha=0.15, color=blue, edgecolors='none')
m, b = np.polyfit(within.income, within.commute, 1)
xx = np.array([within.income.min(), within.income.max()])
ax.plot(xx, m * xx + b, color='#252525', lw=2.5)
ax.set(title=f'After subtracting each 1 km zone mean  |  r = {correlation(within):+.2f}',
       xlabel='Income minus zone mean ($ thousands)',
       ylabel='Commute minus zone mean (minutes)')
save(fig, 'within')
