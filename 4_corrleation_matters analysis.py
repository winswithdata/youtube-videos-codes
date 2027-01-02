"""Exact finite constructed datasets for Pearson correlation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
ART = ROOT / "assets"
FIG.mkdir(exist_ok=True)
ART.mkdir(exist_ok=True)
BG, WHITE = "#232729", "#F5EEE2"
GOLD, BLUE, RED = "#F1CD81", "#9CD3EA", "#F2A499"
plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":16,
    "figure.facecolor":BG, "axes.facecolor":BG,
    "axes.labelcolor":WHITE, "text.color":WHITE,
    "xtick.color":WHITE, "ytick.color":WHITE,
    "axes.edgecolor":"#747A7B", "axes.spines.top":False,
    "axes.spines.right":False, "savefig.facecolor":BG,
})

def pearson(a,b):
    a, b = a-np.mean(a), b-np.mean(b)
    return np.dot(a,b)/np.sqrt(np.dot(a,a)*np.dot(b,b))

x = np.array([-2.,-1.,1.,2.])
y = np.array([-2.,1.,-1.,2.])
r = pearson(x,y)
products = x*y
assert np.allclose(products,[4,-1,-1,4])
assert np.isclose(r,.6)
assert np.isclose(pearson(x,-y),-.6)
assert np.isclose(pearson(x,x),1)
assert np.isclose(pearson(x,-x),-1)
assert np.isclose(pearson(y,x),r)
assert np.isclose(pearson(x,1000*y+20),r)
assert np.isclose(pearson(x,y),np.corrcoef(x,y)[0,1])
slope = np.polyfit(x,y,1)[0]
scaled_slope = np.polyfit(x,1000*y,1)[0]
assert np.isclose(slope,.6) and np.isclose(scaled_slope,600)
u = np.arange(-3.,4.)
v = u**2
ru = pearson(u,v)
half = u>=0
rh = pearson(u[half],v[half])
assert np.isclose(ru,0)
assert np.isclose(rh,15/np.sqrt(5*49))
assert np.isclose(pearson(u[u<=0],v[u<=0]),-rh)
assert np.allclose(v,u**2)
exercise_x = np.array([-2., -1., 1., 2.])
exercise_y = exercise_x**2
assert np.isclose(pearson(exercise_x,exercise_y),0)
assert np.isclose(pearson(exercise_x[2:],exercise_y[2:]),1)
print("Practice: all four r=0, two positive X points r=1.")
print(f"Centred products: {products.tolist()}, sum={products.sum():.0f}, r={r:.4f}")
print(f"Unit conversion: slopes {slope:.4f}, {scaled_slope:.4f}, both r={r:.4f}")
print(f"U-shape: r={ru:.4f}, right half r={rh:.6f}, left {-rh:.6f}")

def save(fig,name):
    fig.savefig(FIG/f"{name}.png",dpi=120)
    plt.close(fig)

def canvas(mobile=False):
    fig = plt.figure(figsize=(8,5.5) if mobile else (12,5.2))
    ax = fig.add_axes([.13,.17,.81,.65])
    return fig,ax

def note(fig,title,mobile=False):
    fig.text(.10,.92,title,fontsize=23 if mobile else 26,weight="bold")
    fig.text(.94,.045,"Constructed data (illustrative)",ha="right",fontsize=11)

def focus(ax,a,b):
    h,w = ax.figure.canvas.get_width_height()[::-1]
    xx,yy = ax.transData.transform((a,b))
    return [round(xx/w,3),round(1-yy/h,3)]

def uplot(name, mobile=False, restricted=False):
    fig,ax=canvas(mobile)
    # A deterministic relationship is represented exactly by seven observations.
    t=np.linspace(-3,3,201)
    ax.plot(t,t*t,color=GOLD,lw=2.5,alpha=.8)
    ax.scatter(u,v,s=110,color=BLUE if not restricted else "#737B7E",zorder=4)
    if restricted:
        ax.scatter(u[half],v[half],s=125,color=RED,zorder=5)
        a,b=np.polyfit(u[half],v[half],1)
        ax.plot([0,3],[b,a*3+b],color=RED,ls="--",lw=2)
        ax.text(-2.9,8.0,f"Right half: r = {rh:.2f}",color=RED,fontsize=20)
    else:
        ax.axhline(v.mean(),color=RED,ls="--",lw=2)
        ax.text(-2.9,8.0,"All seven: r = 0",color=RED,fontsize=20)
    ax.set(xlim=(-3.5,3.5),ylim=(-.6,10.3),
           xlabel="X (centred units)",ylabel="Y = X²")
    ax.set_xticks(u)
    ax.grid(alpha=.15)
    note(fig,"A perfect curve can have r = 0" if not restricted
         else "Range changes r" if mobile else "Changing the observed range changes r",mobile)
    print(name,focus(ax,3,9),focus(ax,-3,9),focus(ax,0,0))
    save(fig,name)

uplot("curve")
uplot("curve_mobile",True)
uplot("restricted",restricted=True)
uplot("restricted_mobile",True,True)

def pairplot(name,mode="products",mobile=False):
    fig,ax=canvas(mobile)
    xx,yy=x,y
    ax.axhline(0,color="#818689",lw=1.4)
    ax.axvline(0,color="#818689",lw=1.4)
    if mode=="products":
        ax.fill_between([0,2.6],0,2.6,color=BLUE,alpha=.10)
        ax.fill_between([-2.6,0],-2.6,0,color=BLUE,alpha=.10)
        ax.fill_between([-2.6,0],0,2.6,color=RED,alpha=.10)
        ax.fill_between([0,2.6],-2.6,0,color=RED,alpha=.10)
    for a,b,p in zip(xx,yy,products):
        col=BLUE if p>0 else RED
        ax.scatter(a,b,color=col,s=125,zorder=5)
        ax.annotate(f"{p:+.0f}",(a,b),xytext=(9,8),
                    textcoords="offset points",color=col,fontsize=18)
    ax.set(xlim=(-2.7,2.7),ylim=(-2.7,2.7),
           xlabel="X minus its mean",ylabel="Y minus its mean")
    ax.set_xticks([-2,-1,0,1,2])
    ax.set_yticks([-2,-1,0,1,2])
    ax.grid(alpha=.09)
    note(fig,"Products of paired deviations",mobile)
    ax.text(-2.55,2.35,"Blue: same sign    Salmon: opposite sign",
            fontsize=14)
    print(name,focus(ax,2,2),focus(ax,-1,1),focus(ax,1,-1))
    save(fig,name)

pairplot("products")
pairplot("products_mobile",mobile=True)
fig,ax=canvas()
ax.axis("off")
note(fig,"From signed products to a unit-free coefficient")
ax.text(.05,.75,"Sum of paired products:  4 − 1 − 1 + 4 = 6",
        transform=ax.transAxes,fontsize=24,color=BLUE)
ax.text(.05,.49,"Sum of squared X deviations = 10",transform=ax.transAxes,fontsize=23)
ax.text(.05,.30,"Sum of squared Y deviations = 10",transform=ax.transAxes,fontsize=23)
ax.text(.05,.02,r"$r = \frac{6}{\sqrt{10\times10}} = 0.60$",
        transform=ax.transAxes,fontsize=29,color=GOLD)
save(fig,"normalize")

def panels(name,kind):
    fig,axs=plt.subplots(1,2,figsize=(12,5.2))
    fig.subplots_adjust(left=.10,right=.96,bottom=.18,top=.80,wspace=.34)
    if kind=="units":
        sets=[(y,"Y in thousands",.6),(1000*y,"Y in units",600)]
        title="Changing units leaves Pearson r unchanged"
        for ax,(yy,lab,b) in zip(axs,sets):
            ax.scatter(x,yy,s=110,color=BLUE)
            ax.plot([-2,2],[-2*b,2*b],color=GOLD,ls="--",lw=2)
            ax.set(xlabel="X (units)",ylabel=lab,title=f"r = 0.60, slope = {b:g}")
            ax.grid(alpha=.12)
    else:
        title="Direction and strength of linear association"
        for ax,yy,rr in zip(axs,[y,-y],[r,-r]):
            ax.scatter(x,yy,s=110,color=BLUE if rr>0 else RED)
            ax.plot([-2,2],[-2*rr,2*rr],color=GOLD,ls="--",lw=2)
            ax.set(xlabel="X (units)",ylabel="Y (units)",title=f"r = {rr:+.2f}",
                   xlim=(-2.7,2.7),ylim=(-2.7,2.7))
            ax.grid(alpha=.12)
    note(fig,title)
    save(fig,name)

panels("direction","direction")
panels("units","units")
# Thumbnail artwork layers, no baked-in headline or background.
fig,ax=plt.subplots(figsize=(8,5),facecolor="none")
ax.set_facecolor("none")
t=np.linspace(-3,3,201)
ax.plot(t,t*t,color=GOLD,lw=5)
ax.scatter(u,v,color=BLUE,s=145,zorder=4)
ax.axhline(v.mean(),color=RED,lw=3,ls="--")
ax.text(0,8.7,"r = 0",ha="center",color=RED,fontsize=29,weight="bold")
ax.set(xlim=(-3.5,3.5),ylim=(-.5,10))
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
fig.savefig(ART/"thumbnail_analytical.png",dpi=180,transparent=True)
plt.close(fig)

# Original symbolic illustration: opposite moments balanced on a fulcrum.
# It depicts signed cancellation conceptually, not actual measured values.
fig,ax=plt.subplots(figsize=(8,5),facecolor="none")
ax.set_xlim(-4.2,4.2)
ax.set_ylim(-1.7,2.9)
ax.axis("off")
ax.plot([-3.55,3.55],[0,0],lw=7,color=GOLD,solid_capstyle="round")
ax.fill([-0.65,0,.65],[-1.3,0,-1.3],color=GOLD,alpha=.85)
for px,col,sign in [(-2.65,BLUE,"+"),(2.65,RED,"−")]:
    for j in range(2):
        ax.add_patch(Circle((px,.55+j*.92),.44,facecolor=col,edgecolor=BG,lw=2))
        ax.text(px,.55+j*.92,sign,color=BG,fontsize=32,ha="center",va="center",weight="bold")
ax.plot([-3.4,3.4],[-1.4,-1.4],color=WHITE,alpha=.25,lw=2)
fig.savefig(ART/"thumbnail_conceptual.png",dpi=180,transparent=True)
plt.close(fig)
