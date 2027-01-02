"""Spatial validation with identical sample sizes and a known simulated field.
Source: Roberts et al. (2017), Ecography, doi:10.1111/ecog.02881.
Run: python analysis.py. Requires numpy, scipy, scikit-learn, matplotlib.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
import matplotlib.pyplot as plt

OUT=Path(__file__).parent/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':17,'axes.titlesize':19})
BLUE,ORANGE='#24638a','#b45c29'
rng=np.random.default_rng(73)
side=50
row,col=np.indices((side,side))
xy=np.column_stack((col.ravel(),row.ravel()))
# Equal-size folds: random mixing versus five contiguous vertical strips.
spatial_fold=xy[:,0]//10
random_fold=np.tile(np.arange(5),500)
rng.shuffle(random_fold)

def field(sigma):
    z=gaussian_filter(rng.normal(size=(side,side)),sigma=sigma)
    z=(z-z.mean())/z.std()
    return z.ravel()+rng.normal(0,.2,len(xy))

def validate(z,fold):
    prediction=np.empty(len(z)); nearest=np.empty(len(z))
    for k in range(5):
        test=fold==k
        train=~test
        assert test.sum()==500 and train.sum()==2000
        model=KNeighborsRegressor(n_neighbors=8,weights='distance')
        model.fit(xy[train],z[train])
        prediction[test]=model.predict(xy[test])
        nn=NearestNeighbors(n_neighbors=1).fit(xy[train])
        nearest[test]=nn.kneighbors(xy[test])[0].ravel()
    return np.sqrt(np.mean((prediction-z)**2)),nearest,prediction

z=field(3)
r,rd,rp=validate(z,random_fold)
b,bd,bp=validate(z,spatial_fold)
# Same model, same sample size and same realized field in each comparison.
scales=[0,1,3,5]
results=np.empty((len(scales),40,2))
for j,sigma in enumerate(scales):
    for i in range(40):
        z_i=field(sigma)
        fold_i=rng.permutation(random_fold)
        results[j,i,0]=validate(z_i,fold_i)[0]
        results[j,i,1]=validate(z_i,spatial_fold)[0]
print('Random and spatial RMSE:',round(r,3),round(b,3))
print('Median nearest training distances:',np.median(rd),np.median(bd))
print('Median RMSE by spatial smoothing scale:',np.round(np.median(results,axis=1),3))


def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=125,facecolor='white');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(12.5,5.4),layout='constrained')
for a,fold,title in zip(ax,[random_fold,spatial_fold],[f'Random folds · RMSE {r:.2f}',f'Spatial folds · RMSE {b:.2f}']):
    a.imshow((fold==2).reshape(side,side),origin='lower',cmap=plt.matplotlib.colors.ListedColormap([BLUE,ORANGE]),interpolation='nearest');a.set(title=title,xlabel='Grid column',ylabel='Grid row')
fig.legend(handles=[plt.matplotlib.patches.Patch(color=BLUE,label='Training'),plt.matplotlib.patches.Patch(color=ORANGE,label='Held out')],loc='outside lower center',ncol=2)
save(fig,'folds')
fig,ax=plt.subplots(1,2,figsize=(12.5,5.4),layout='constrained')
for a,v,title in zip(ax,[z,rp],['Simulated spatial field','Random-fold predictions']):
    im=a.imshow(v.reshape(side,side),origin='lower',cmap='viridis',vmin=-2.5,vmax=2.5);a.set(title=title,xlabel='Grid column',ylabel='Grid row')
fig.colorbar(im,ax=ax,label='Standardized value');save(fig,'field')
fig,ax=plt.subplots(1,2,figsize=(12.5,5.4),layout='constrained')
for a,v,title in zip(ax,[abs(z-rp),abs(z-bp)],[f'Random · RMSE {r:.2f}',f'Spatial blocks · RMSE {b:.2f}']):
    im=a.imshow(v.reshape(side,side),origin='lower',cmap='magma',vmin=0,vmax=2.5);a.set(title=title,xlabel='Grid column',ylabel='Grid row')
fig.colorbar(im,ax=ax,label='Absolute prediction error');save(fig,'errors')
fig,ax=plt.subplots(figsize=(11,5.1),layout='constrained')
for d,c,label in [(rd,BLUE,'Random folds'),(bd,ORANGE,'Spatial folds')]:
    x=np.sort(d); ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=label,c=c,lw=2.8)
ax.set(xlabel='Distance to nearest training observation (grid cells)',ylabel='Cumulative fraction of test observations',title='Spatial holdout changes the prediction distance');ax.legend();save(fig,'distance')
fig,ax=plt.subplots(figsize=(11,5.2),layout='constrained')
for k,c,label in [(0,BLUE,'Random'),(1,ORANGE,'Spatial')]:
    med=np.median(results[:,:,k],axis=1);lo,hi=np.quantile(results[:,:,k],[.1,.9],axis=1);ax.plot(scales,med,'o-',c=c,label=label,lw=2.7,ms=8);ax.fill_between(scales,lo,hi,color=c,alpha=.15)
ax.set(xlabel='Gaussian smoothing parameter (grid cells)',ylabel='Out-of-fold RMSE',title='40 independent fields at each spatial smoothing level',xticks=scales);ax.legend();save(fig,'sweep')
