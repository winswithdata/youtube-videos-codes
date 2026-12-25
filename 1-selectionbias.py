"""Survey response bias and interval coverage. Controlled Monte Carlo experiment.
Background: Meng (2018), Annals of Applied Statistics 12(2), doi:10.1214/18-AOAS1161SF.
Run: python analysis.py. Requires numpy and matplotlib.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT=Path(__file__).parent/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':17,'axes.titlesize':19})
BLUE,ORANGE='#24638a','#b45c29'
rng=np.random.default_rng(84)
truth=0.50
response_yes,response_no=.65,.55
# Conditional prevalence among people who respond.
respondent_p=truth*response_yes/(truth*response_yes+(1-truth)*response_no)
sizes=np.array([100,300,1000,3000,10000,30000])
reps=20000

def wilson(count,n):
    p=count/n;z=1.95996398454
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-radius,center+radius

def correct(p):
    # Invert the selection mechanism, assuming both response rates are known.
    return (p/response_yes)/(p/response_yes+(1-p)/response_no)

estimates=[];coverage=np.empty((len(sizes),3));rmse=np.empty((len(sizes),3))
for i,n in enumerate(sizes):
    # Independent respondent samples of fixed size, from the conditional population.
    count=rng.binomial(n,respondent_p,size=reps)
    random_count=rng.binomial(n,truth,size=reps)
    lo,hi=wilson(count,n)
    rl,rh=wilson(random_count,n)
    raw=count/n; adjusted=correct(raw)
    estimates.append(raw)
    coverage[i]=[np.mean((rl<=truth)&(truth<=rh)),
                 np.mean((lo<=truth)&(truth<=hi)),
                 np.mean((correct(lo)<=truth)&(truth<=correct(hi)))]
    rmse[i]=[np.sqrt(np.mean((random_count/n-truth)**2)),
             np.sqrt(np.mean((raw-truth)**2)),
             np.sqrt(np.mean((adjusted-truth)**2))]
print('Respondent prevalence:',respondent_p)
print('Coverage rows, random / biased / corrected:',np.round(coverage,3))
print('RMSE rows:',np.round(rmse,4))

def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=125,facecolor='white');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(12.5,5.3),layout='constrained')
for a,i in zip(ax,[0,4]):
    a.hist(estimates[i],bins=np.arange(.32,.73,.005 if i==0 else .0015),density=True,color=ORANGE,alpha=.8);a.axvline(truth,c=BLUE,ls='--',lw=3,label='Population truth');a.axvline(respondent_p,c='#222222',lw=2,label='Respondent prevalence');a.set(title=f'{sizes[i]:,} respondents',xlabel='Estimated proportion answering yes',ylabel='Density',xlim=(.32,.72));a.legend(fontsize=11)
save(fig,'contrast')
fig,ax=plt.subplots(figsize=(11.5,5.1),layout='constrained');x=np.arange(2);ax.bar(x-.18,[truth,1-truth],width=.36,color=BLUE,label='Population share');ax.bar(x+.18,[respondent_p,1-respondent_p],width=.36,color=ORANGE,label='Share among respondents');ax.set(xticks=x,xticklabels=['Yes','No'],ylim=(0,.75),ylabel='Share',title='Response probabilities: 65% for yes, 55% for no');ax.legend();save(fig,'mechanism')
fig,ax=plt.subplots(figsize=(11,5.1),layout='constrained');ax.plot(sizes,coverage[:,0],'o-',c=BLUE,lw=3,label='Random sample');ax.plot(sizes,coverage[:,1],'o-',c=ORANGE,lw=3,label='Biased respondents');ax.plot(sizes,coverage[:,2],'o--',c='#487f63',lw=2.5,label='Known-rate correction');ax.axhline(.95,c='#444',ls=':');ax.set(xscale='log',xlabel='Respondents per repeated sample',ylabel='Fraction of intervals containing true 50%',title='20,000 repeated 95% Wilson intervals per sample size',ylim=(-.03,1.04),xticks=sizes,xticklabels=[f'{v:,}' for v in sizes]);ax.legend();save(fig,'coverage')
fig,ax=plt.subplots(figsize=(11,5.1),layout='constrained')
for k,c,label in [(0,BLUE,'Random sample'),(1,ORANGE,'Biased respondents'),(2,'#487f63','Known-rate correction')]:
    ax.plot(sizes,rmse[:,k],'o-',c=c,label=label,lw=2.7)
ax.axhline(respondent_p-truth,c='#555',ls=':',label='Systematic bias');ax.set(xscale='log',xlabel='Respondents',ylabel='Root mean squared error',title='More responses reduce variance while bias persists',xticks=sizes,xticklabels=[f'{v:,}' for v in sizes]);ax.legend();save(fig,'rmse')
fig,ax=plt.subplots(figsize=(11.3,5.0),layout='constrained');ax.axis('off');ax.text(.5,.75,r'$p_R=\frac{p\pi_1}{p\pi_1+(1-p)\pi_0}$',ha='center',fontsize=38,transform=ax.transAxes);ax.text(.5,.45,r'$p=\frac{p_R/\pi_1}{p_R/\pi_1+(1-p_R)/\pi_0}$',ha='center',fontsize=34,transform=ax.transAxes);ax.text(.5,.15,'Response rates must be known or credibly estimated',ha='center',fontsize=21,transform=ax.transAxes);save(fig,'correction')
