"""Empirical Bayes small-area rate estimation with simulated counts.
Run with Python 3, NumPy, SciPy and Matplotlib.
Reference: https://pro.arcgis.com/en/pro-app/3.3/tool-reference/spatial-statistics/how-rates-works.htm
The geography and events are simulated, not actual disease data.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
from scipy.optimize import minimize

OUT = Path(__file__).parent / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15,
                     'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE = '#24638a', '#b45c29'
rng = np.random.default_rng(2028)
n = 400
# Exposure is in thousands of person-years. The risk is events per thousand.
exposure = np.exp(rng.uniform(np.log(.15), np.log(30), n))
truth = rng.gamma(shape=8, scale=1, size=n)
counts = rng.poisson(exposure * truth)
raw = counts / exposure

# Fit the prior from the observed counts, integrating out each latent risk.
def fit_prior(counts, exposure):
    def nll(theta):
        a, b = np.exp(theta)
        logp = gammaln(counts + a) - gammaln(a) - gammaln(counts + 1)
        logp += a * np.log(b / (b + exposure))
        logp += counts * np.log(exposure / (b + exposure))
        return -logp.sum()
    fit = minimize(nll, np.log([8., 1.]), method='L-BFGS-B',
                   bounds=[(-4, 9), (-7, 8)])
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.exp(fit.x)

a, b = fit_prior(counts, exposure)
prior_mean = a / b
weight = exposure / (exposure + b)
smoothed = (counts + a) / (exposure + b)
assert np.allclose(smoothed, weight * raw + (1 - weight) * prior_mean)
print('Fitted shape, rate, mean:', a, b, prior_mean)
print('RMSE raw, smoothed:', np.sqrt(np.mean((raw-truth)**2)),
      np.sqrt(np.mean((smoothed-truth)**2)))
spot = int(np.argmax(raw))
print('Largest raw rate: cell', spot, 'exposure', exposure[spot],
      'count', counts[spot], 'raw', raw[spot], 'smoothed', smoothed[spot], 'truth', truth[spot])

# Repeat the full estimation on new populations, not merely new counts.
repetitions = 250
bins = np.array([0, .5, 2, 10, np.inf])
errors = np.zeros((repetitions, 2, len(bins)-1))
for i in range(repetitions):
    t = rng.gamma(8, 1, size=n)
    c = rng.poisson(exposure * t)
    aa, bb = fit_prior(c, exposure)
    estimates = [c / exposure, (c + aa) / (exposure + bb)]
    for j, est in enumerate(estimates):
        for k in range(len(bins)-1):
            keep = (exposure >= bins[k]) & (exposure < bins[k+1])
            errors[i, j, k] = np.mean((est[keep]-t[keep])**2)
print('Repeated RMSE by exposure:', np.round(np.sqrt(errors.mean(axis=0)), 2))

# Stress test: a localized elevated-risk cluster violates the common prior.
cluster = np.zeros((20, 20), dtype=bool)
cluster[6:10, 7:11] = True
cluster = cluster.ravel()
cluster_bias = []
for i in range(repetitions):
    t = rng.gamma(8, 1, size=n) + 12 * cluster
    c = rng.poisson(exposure * t)
    aa, bb = fit_prior(c, exposure)
    est = (c + aa) / (exposure + bb)
    low = cluster & (exposure < 2)
    cluster_bias.append([(c[low]/exposure[low]-t[low]).mean(),
                         (est[low]-t[low]).mean()])
cluster_bias = np.array(cluster_bias)
print('Cluster mean error, raw and smoothed:', cluster_bias.mean(axis=0))

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=125, facecolor='white')
    plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2), layout='constrained')
for aax, values, title in zip(ax, [raw, smoothed], ['Raw event rate', 'Empirical Bayes rate']):
    im = aax.imshow(values.reshape(20,20), cmap='YlOrRd', vmin=0, vmax=25)
    aax.set(title=title, xticks=[], yticks=[])
    aax.scatter(spot % 20, spot // 20, facecolors='none', edgecolors='#222222', s=110, lw=2)
fig.colorbar(im, ax=ax, label='Events per 1,000 person-years (25+ saturated)', shrink=.84)
save(fig, 'contrast')
fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2), layout='constrained')
ax[0].scatter(exposure, raw, c=ORANGE, alpha=.5, s=22)
ax[0].scatter(exposure[spot], raw[spot], facecolors='none', edgecolors='black', s=140, lw=2)
ax[0].axhline(prior_mean, color=BLUE, lw=2)
ax[0].set(xscale='log', xlabel='Exposure (thousand person-years)', ylabel='Observed event rate',
          title='Small denominators, volatile rates')
ax[1].scatter(exposure, weight, c=BLUE, s=20, alpha=.7)
ax[1].set(xscale='log', xlabel='Exposure (thousand person-years)', ylabel='Weight on observed rate',
          ylim=(0,1.05), title='More exposure earns more weight')
save(fig, 'weights')
fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2), layout='constrained')
for aax, values, title in zip(ax, [raw, smoothed], ['Raw estimate vs known risk', 'Bayes estimate vs known risk']):
    aax.scatter(truth, values, color=BLUE if title.startswith('Bayes') else ORANGE, alpha=.45, s=25)
    aax.plot([0, max(raw.max(),truth.max())], [0, max(raw.max(),truth.max())], color='#555555', ls='--')
    aax.set(xlabel='Known simulated risk', ylabel='Estimated rate', title=title,
            xlim=(0, max(raw.max(),truth.max())), ylim=(0, max(raw.max(),truth.max())))
save(fig, 'truth')
fig, ax = plt.subplots(figsize=(11.8, 5.2), layout='constrained')
x = np.arange(4)
for j, (label,color) in enumerate([('Raw',ORANGE),('Empirical Bayes',BLUE)]):
    vals = np.sqrt(errors.mean(axis=0)[j])
    ax.bar(x+(j-.5)*.36, vals, width=.36, color=color, label=label)
    for xx,v in zip(x+(j-.5)*.36,vals):
        ax.text(xx,v+.10,f'{v:.1f}',ha='center',fontsize=13)
ax.set(xticks=x, xticklabels=['Under 0.5','0.5 to 2','2 to 10','10 or more'],
       xlabel='Exposure (thousand person-years)', ylabel='RMSE', title='250 simulated populations: estimation error')
ax.legend()
save(fig, 'error')
fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2), layout='constrained')
ax[0].imshow(cluster.reshape(20,20), cmap='Oranges', vmin=0,vmax=1)
ax[0].set(title='Simulated elevated-risk cluster', xticks=[],yticks=[])
ax[1].boxplot([cluster_bias[:,0],cluster_bias[:,1]], labels=['Raw','Empirical Bayes'], showfliers=False)
ax[1].axhline(0,color='#555555',ls='--')
ax[1].set(ylabel='Mean error in low-exposure cluster cells', title='A common prior can hide a real hotspot')
save(fig, 'cluster')
