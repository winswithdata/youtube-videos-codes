"""Collider selection experiment. All applicants and admission decisions are simulated.
Source: Hernán and Monge (2023), BMJ 381:p1135, doi:10.1136/bmj.p1135.
Run: python analysis.py. Requires numpy and matplotlib.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

OUT = Path(__file__).parent / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':17,'axes.titlesize':19})
BLUE, ORANGE = '#24638a', '#b45c29'
rng = np.random.default_rng(42)
n = 24000
exam, portfolio, noise, residual = rng.normal(size=(4,n))
score = exam + portfolio + 0.5 * noise
admitted = score >= np.quantile(score, 0.8)
# Performance depends on the exam and an independent shock.
performance = exam + residual

def slope(x, y):
    return np.polyfit(x, y, 1)[0]

full_r = np.corrcoef(exam, portfolio)[0,1]
selected_r = np.corrcoef(exam[admitted], portfolio[admitted])[0,1]
full_b = slope(portfolio, performance)
selected_b = slope(portfolio[admitted], performance[admitted])
# Exam is observed in this controlled example.
X = np.column_stack([np.ones(admitted.sum()),
                     portfolio[admitted], exam[admitted]])
adjusted_b = np.linalg.lstsq(X, performance[admitted], rcond=None)[0][1]

# Compare five admission rates over 250 independent applicant pools.
rates = [0.05, 0.10, 0.20, 0.50, 1.00]
results = np.empty((250, len(rates)))
for i in range(len(results)):
    a, p, e = rng.normal(size=(3,5000))
    s = a + p + 0.5 * e
    for j, rate in enumerate(rates):
        keep = s >= np.quantile(s, 1-rate)
        results[i,j] = np.corrcoef(a[keep], p[keep])[0,1]
# We can also vary how strongly the selection rule depends on both traits.
noise_levels = np.array([0, 0.5, 1, 2, 4])
noise_results = []
for scale in noise_levels:
    s = exam + portfolio + scale * noise
    keep = s >= np.quantile(s, .8)
    noise_results.append(np.corrcoef(exam[keep],portfolio[keep])[0,1])

assert admitted.sum() == 4800
print('Population correlation:', round(full_r,3))
print('Admitted correlation:', round(selected_r,3))
print('Portfolio coefficient, all:', round(full_b,3))
print('Portfolio coefficient, admitted:', round(selected_b,3))
print('Admitted, adjusted for exam:', round(adjusted_b,3))
print('Median correlation across rates:', np.round(np.median(results,axis=0),3))
print('Correlation by selection noise:', np.round(noise_results,3))

def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=125,facecolor='white'); plt.close(fig)

def points(ax,x,y,title,color):
    ax.scatter(x,y,s=7,alpha=.15,c=color,edgecolors='none')
    m,b=np.polyfit(x,y,1); xx=np.array([-3.8,3.8]);ax.plot(xx,m*xx+b,c='#262626',lw=2.5)
    ax.set(title=title,xlabel='Portfolio score (SD)',ylabel='Exam score (SD)',xlim=(-3.8,3.8),ylim=(-3.8,3.8));ax.set_aspect('equal')
fig,ax=plt.subplots(1,2,figsize=(12.5,5.6),layout='constrained')
points(ax[0],portfolio,exam,f'All applicants · r = {full_r:+.2f}',BLUE)
points(ax[1],portfolio[admitted],exam[admitted],f'Admitted top 20% · r = {selected_r:+.2f}',ORANGE)
save(fig,'contrast')
fig,ax=plt.subplots(figsize=(10.8,5.4),layout='constrained')
idx=np.arange(n)[::3]; ax.scatter(portfolio[idx],exam[idx],s=9,c=np.where(admitted[idx],ORANGE,'#c0c5cb'),alpha=.5,edgecolors='none')
xx=np.array([-3.8,3.8]);q=np.quantile(score,.8); ax.plot(xx,q-xx,'k--',lw=2,label='Approximate admission boundary (noise = 0)')
ax.set(xlabel='Portfolio score (SD)',ylabel='Exam score (SD)',title='Selection favors applicants with a high combined score',xlim=(-3.8,3.8),ylim=(-3.8,3.8)); ax.legend(loc='lower left');save(fig,'selection')
fig,ax=plt.subplots(figsize=(11.8,5.4),layout='constrained');ax.set(xlim=(0,12),ylim=(0,6));ax.axis('off')
for x,y,label,col in [(2,4.7,'Exam score',BLUE),(10,4.7,'Portfolio score',ORANGE),(6,2.7,'Admission', '#6c6760'),(2,.8,'Later performance',BLUE)]:
    ax.text(x,y,label,ha='center',va='center',fontsize=21,color=col,bbox=dict(boxstyle='round,pad=.5',fc='white',ec=col,lw=2))
for a,b in [((2.9,4.3),(5.35,3.1)),((9.1,4.3),(6.65,3.1)),((2,4.25),(2,1.35))]:
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=22,lw=2,color='#444444'))
ax.text(6,1.65,'Condition on admission',ha='center',color=ORANGE,fontsize=17)
save(fig,'dag')
fig,ax=plt.subplots(figsize=(11,5.1),layout='constrained');names=['All applicants','Admitted only','Admitted + exam control'];vals=[full_b,selected_b,adjusted_b];bars=ax.barh(names,vals,color=[BLUE,ORANGE,'#75988b']);ax.axvline(0,c='black',lw=1);ax.invert_yaxis();ax.set(xlim=(-.8,.15),xlabel='OLS coefficient on portfolio score',title='Estimating the portfolio–performance relationship');ax.bar_label(bars,labels=[f'{v:+.2f}' for v in vals],padding=5,fontsize=18);save(fig,'regression')
fig,ax=plt.subplots(figsize=(11,5.1),layout='constrained');bp=ax.boxplot(results,positions=np.arange(5),widths=.55,patch_artist=True,showfliers=False);[p.set_facecolor('#93c1d6') for p in bp['boxes']];ax.axhline(0,c='black',ls='--');ax.set(xticks=np.arange(5),xticklabels=['5%','10%','20%','50%','100%'],xlabel='Fraction admitted',ylabel='Exam–portfolio correlation',title='250 independent applicant pools per admission rate');save(fig,'rates')
fig,ax=plt.subplots(figsize=(11,5.1),layout='constrained');ax.plot(noise_levels,noise_results,'o-',color=ORANGE,lw=3,ms=9);ax.axhline(0,c='black',ls='--');ax.set(xlabel='SD of random admission component',ylabel='Correlation among admitted',title='A noisier selection rule weakens the induced association');save(fig,'noise')
