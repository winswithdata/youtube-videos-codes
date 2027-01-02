"""Cross-validation of two delivery-time predictors on simulated orders."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle
ROOT = Path(__file__).resolve().parent
FIG, ART = ROOT/"figures", ROOT/"assets"
FIG.mkdir(exist_ok=True)
ART.mkdir(exist_ok=True)
BG, WHITE, GOLD, BLUE, RED = "#232729", "#F5EEE2", "#F1CD81", "#9CD3EA", "#F2A499"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":16,
    "figure.facecolor":BG,"axes.facecolor":BG,"axes.labelcolor":WHITE,
    "text.color":WHITE,"xtick.color":WHITE,"ytick.color":WHITE,
    "axes.edgecolor":"#747A7B","axes.spines.top":False,
    "axes.spines.right":False,"savefig.facecolor":BG})
rng = np.random.default_rng(37)
x = rng.uniform(1, 12, 50)
y = np.round(12 + 3*x + rng.normal(0, 5, 50), 1)
orders = np.arange(len(x))
folds = np.random.default_rng(19).permutation(orders).reshape(5, 10)

def predict(train, distances, method):
    if method == "line":
        return np.polyval(np.polyfit(x[train], y[train], 1), distances)
    nearest = np.abs(distances[:, None] - x[train]).argmin(axis=1)
    return y[train][nearest]

def mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))

def cross_validate(method):
    errors = []
    for held in folds:
        train = np.setdiff1d(orders, held)
        predictions = predict(train, x[held], method)
        errors.append(mae(y[held], predictions))
    return np.array(errors)

methods = ["line", "closest"]
training = np.array([mae(y, predict(orders, x, m)) for m in methods])
scores = np.array([cross_validate(m) for m in methods])
assert sorted(folds.ravel().tolist()) == orders.tolist()
assert np.allclose(training, [3.89063778, 0])
assert np.allclose(scores.mean(axis=1), [4.16102071, 5.982])
for m, t, s in zip(methods, training, scores):
    print(m, "past:", t, "fold errors:", s, "mean:", s.mean())
held = folds[0]
train = np.setdiff1d(orders, held)
p = predict(train, x[held], "line")
for idx, pred in zip(held, p):
    print(f"Fold A: {idx} distance {x[idx]:.2f}, actual {y[idx]:.1f}, line {pred:.1f}, error {abs(y[idx]-pred):.1f}")
example = held[0]
example_pred = p[0]
assert round(abs(y[example]-example_pred),1) == 9.2

def canvas(title, mobile=False, axis=True):
    fig = plt.figure(figsize=(8,5.5) if mobile else (12,5.2))
    ax = fig.add_axes([.14,.19,.81,.63] if axis else [.05,.12,.90,.70])
    fig.text(.07,.92,title,fontsize=23 if mobile else 26,weight="bold")
    fig.text(.96,.025,"Simulated delivery orders",ha="right",fontsize=11)
    if not axis: ax.set_axis_off()
    return fig, ax

def save(fig,name,mobile=False):
    fig.savefig(FIG / (name+("_mobile" if mobile else "")+".png"),dpi=120)
    plt.close(fig)

def model_plot(name, title, visible, method=None, hidden=None, mobile=False):
    fig,ax=canvas(title,mobile)
    ax.scatter(x[visible],y[visible],s=45,c=BLUE,alpha=.9,label="Known orders",zorder=3)
    grid=np.linspace(1,12,700)
    if method:
        ax.plot(grid,predict(visible,grid,method),color=GOLD,lw=2.6,
                label="Straight line" if method=="line" else "Closest past order")
    if hidden is not None:
        ax.scatter(x[hidden],y[hidden],marker="D",s=48,c=RED,label="Held-out orders",zorder=4)
    ax.set(xlim=(.8,12.2),ylim=(5,58),xlabel="Distance (km)",ylabel="Delivery time (min)")
    ax.grid(alpha=.13)
    ax.legend(loc="upper left",frameon=False,fontsize=12 if mobile else 14)
    save(fig,name,mobile)

def comparison(mobile=False):
    fig,ax=canvas("Average prediction error (minutes)",mobile)
    xpos=np.arange(2); w=.31
    for i,(label,color) in enumerate([("Straight line",BLUE),("Closest past order",RED)]):
        vals=[training[i],scores[i].mean()]
        bars=ax.bar(xpos+(i-.5)*w,vals,w,color=color,label=label)
        for bar,val in zip(bars,vals):
            ax.text(bar.get_x()+w/2,val+.13,f"{val:.1f}",ha="center",color=color,weight="bold",fontsize=18)
        if i==1: ax.plot([xpos[0]+w*.3,xpos[0]+w*.7],[.04,.04],color=RED,lw=3)
    ax.set(xticks=xpos,xticklabels=["Past orders","Held-out orders"],ylim=(0,8.1),ylabel="Mean absolute error (min)")
    ax.grid(axis="y",alpha=.15)
    ax.legend(loc="upper left",frameon=False,fontsize=12 if mobile else 14)
    save(fig,"comparison",mobile)

def single_order(mobile=False):
    fig, ax=canvas("One held-out delivery", mobile, False)
    ax.set(xlim=(0,10),ylim=(0,6))
    ax.text(5,5.25,"Distance: 6.0 km",ha="center",fontsize=20,color=WHITE)
    for xx, name, val, col in [(2.5,"PREDICTED",example_pred,BLUE),(7.5,"ACTUAL",y[example],RED)]:
        ax.text(xx,3.8,name,ha="center",fontsize=14,color=col,weight="bold")
        ax.text(xx,2.6,f"{val:.1f}",ha="center",fontsize=43,weight="bold",color=col)
        ax.text(xx,1.9,"minutes",ha="center",fontsize=15)
    ax.annotate("",xy=(6.2,1.05),xytext=(3.8,1.05),arrowprops=dict(arrowstyle="<->",color=GOLD,lw=2.5))
    ax.text(5,.35,"Absolute error: 9.2 min",ha="center",color=GOLD,fontsize=21,weight="bold")
    save(fig,"single_order",mobile)

def rotation(name, rows, mobile=False):
    fig,ax=canvas("Which orders are held out?",mobile,False)
    ax.set(xlim=(0,10),ylim=(0,7.3))
    for j in range(5):
        ax.text(2.25+j*1.45,6.7,chr(65+j),ha="center",fontsize=17,weight="bold")
    for i in range(rows):
        yy=5.9-i*.9
        ax.text(.8,yy,f"Run {i+1}",ha="center",va="center",fontsize=13)
        for j in range(5):
            col=RED if j==i else BLUE
            xx=2.25+j*1.45
            ax.add_patch(FancyBboxPatch((xx-.61,yy-.28),1.22,.56,boxstyle="round,pad=.05",facecolor=col,edgecolor="none",alpha=.92))
            ax.text(xx,yy,"10",ha="center",va="center",color=BG,fontsize=14,weight="bold")
    ax.text(2.4,.7,"40 to train",color=BLUE,ha="center",fontsize=16,weight="bold")
    ax.text(7.4,.7,"10 to validate",color=RED,ha="center",fontsize=16,weight="bold")
    save(fig,name,mobile)

def fold_results(mobile=False):
    fig,ax=canvas("Error on each held-out group",mobile,False)
    ax.set(xlim=(0,10),ylim=(0,7.6))
    for xx,label,col in [(1,"Group",WHITE),(4,"Straight line",BLUE),(8,"Closest order",RED)]:
        ax.text(xx,7.0,label,ha="center",weight="bold",color=col,fontsize=17 if not mobile else 14)
    for i in range(5):
        yy=6.1-i*.88
        ax.text(1,yy,chr(65+i),ha="center",fontsize=18)
        ax.text(4,yy,f"{scores[0,i]:.1f}",ha="center",color=BLUE,fontsize=19)
        ax.text(8,yy,f"{scores[1,i]:.1f}",ha="center",color=RED,fontsize=19)
    ax.plot([.5,9.4],[1.8,1.8],color=GOLD,lw=1.4)
    for xx,label,col in [(1,"Mean",GOLD),(4,f"{scores[0].mean():.1f}",BLUE),(8,f"{scores[1].mean():.1f}",RED)]:
        ax.text(xx,.9,label,ha="center",color=col,fontsize=21,weight="bold")
    save(fig,"fold_results",mobile)

for mobile in [False,True]:
    model_plot("orders","50 completed deliveries",orders,mobile=mobile)
    model_plot("line","A straight-line estimate",orders,"line",mobile=mobile)
    model_plot("closest","Copy the closest known delivery",orders,"closest",mobile=mobile)
    model_plot("held_out","Fit on 40 orders, predict 10",train,"line",held,mobile=mobile)
    comparison(mobile)
    single_order(mobile)
    rotation("split",1,mobile)
    rotation("rotation",5,mobile)
    fold_results(mobile)

# Transparent art layers for the existing editable chalkboard thumbnail.
def art_canvas():
    fig=plt.figure(figsize=(12,7.5),facecolor="none")
    ax=fig.add_axes([.035,.045,.93,.91],facecolor="none")
    ax.set(xlim=(0,12),ylim=(0,7.5)); ax.set_axis_off()
    return fig,ax

def art_save(fig,name):
    fig.savefig(ART/(name+".png"),dpi=120,transparent=True)
    plt.close(fig)

fig,ax=art_canvas()
# Exactly the two evaluated errors for the memorizing predictor.
ax.plot([.9,11.1],[1.75,1.75],color=GOLD,lw=3,solid_capstyle="round")
ax.plot([1.5,4.7],[1.8,1.8],color=BLUE,lw=13,solid_capstyle="round")
ax.add_patch(FancyBboxPatch((7.4,1.75),2.9,3.75,boxstyle="round,pad=.06,rounding_size=.16",facecolor=RED,edgecolor="none"))
ax.text(3.1,2.25,"0",ha="center",color=BLUE,fontsize=87,weight="bold")
ax.text(8.85,5.85,"6.0",ha="center",color=RED,fontsize=80,weight="bold")
ax.text(3.1,.95,"PAST ORDERS",ha="center",color=WHITE,fontsize=24,weight="bold")
ax.text(8.85,.95,"HELD OUT",ha="center",color=WHITE,fontsize=24,weight="bold")
ax.text(6,.19,"Average error in minutes",ha="center",color=GOLD,fontsize=20)
art_save(fig,"thumbnail_analytical")

fig,ax=art_canvas()
# Two stylized delivery paths. This is a metaphor, not geographical data.
def pin(cx,cy,c):
    ax.add_patch(Circle((cx,cy+.40),.65,facecolor=c,edgecolor=BG,lw=3,zorder=4))
    ax.fill([cx-.49,cx+.49,cx],[cy+.08,cy+.08,cy-.88],color=c,zorder=3)
    ax.add_patch(Circle((cx,cy+.40),.23,facecolor=BG,edgecolor="none",zorder=5))
ax.plot([1.05,3.25,3.25,5.15],[2.2,2.2,5.25,5.25],color=BLUE,lw=11,solid_capstyle="round",solid_joinstyle="round")
ax.plot([1.05,5.25,5.25,8.0,8.0,10.7],[2.2,2.2,1.1,1.1,4.5,4.5],color=RED,lw=8,ls=(0,(2.1,1.25)),solid_joinstyle="round")
ax.add_patch(Circle((1.05,2.2),.42,facecolor=GOLD,edgecolor=BG,lw=2,zorder=6))
pin(5.15,5.75,BLUE); pin(10.7,5.0,RED)
ax.plot([6.05,6.38,7.06],[6.14,5.77,6.54],color=BLUE,lw=8,solid_capstyle="round",solid_joinstyle="round")
ax.text(9.28,6.2,"?",color=RED,fontsize=88,ha="center",va="center",weight="bold")
ax.text(3.4,.15,"KNOWN",color=BLUE,ha="center",fontsize=28,weight="bold")
ax.text(9.4,.15,"NEW",color=RED,ha="center",fontsize=28,weight="bold")
art_save(fig,"thumbnail_conceptual")

def judgement():
    fig,ax=canvas("A five-minute error in either direction",False,False)
    ax.set(xlim=(0,10),ylim=(0,6))
    ax.plot([1.25,8.75],[2.8,2.8],color=WHITE,lw=2)
    for xx,v,lab,col in [(2,"25","Actual: early",BLUE),(5,"30","Promised",GOLD),(8,"35","Actual: late",RED)]:
        ax.scatter(xx,2.8,s=200,color=col,zorder=3)
        ax.text(xx,3.35,v+" min",ha="center",color=col,fontsize=24,weight="bold")
        ax.text(xx,2.1,lab,ha="center",color=col,fontsize=17)
    ax.annotate("",(5,4.6),(2,4.6),arrowprops=dict(arrowstyle="<->",color=BLUE,lw=2))
    ax.annotate("",(8,4.6),(5,4.6),arrowprops=dict(arrowstyle="<->",color=RED,lw=2))
    ax.text(3.5,4.95,"5 min",ha="center",color=BLUE,fontsize=17)
    ax.text(6.5,4.95,"5 min",ha="center",color=RED,fontsize=17)
    ax.text(5,.5,"Same absolute error; possibly different cost",ha="center",color=GOLD,fontsize=20)
    save(fig,"metric")

def deployment():
    fig,ax=canvas("Choose a test that matches the prediction task",False,False)
    ax.set(xlim=(0,10),ylim=(0,6))
    for yy,task,test in [(4.95,"Similar orders","Random groups"),(3.05,"Next month","Later period"),(1.15,"New neighbourhood","Entire neighbourhood")]:
        ax.text(.3,yy,task,va="center",color=WHITE,fontsize=22)
        ax.annotate("",(5.1,yy),(4.0,yy),arrowprops=dict(arrowstyle="->",color=GOLD,lw=2))
        ax.text(5.4,yy,test,va="center",color=BLUE,fontsize=22,weight="bold")
    save(fig,"deployment")

def final_fit():
    fig,ax=canvas("From comparison to deployment",False,False)
    ax.set(xlim=(0,10),ylim=(0,6))
    for xx,title,detail,col in [(1.65,"COMPARE","5 folds",BLUE),(5,"REFIT","All 50 orders",GOLD),(8.35,"FINAL TEST","Fresh orders",RED)]:
        ax.add_patch(FancyBboxPatch((xx-1.48,1.65),2.96,2.65,boxstyle="round,pad=.06",facecolor=BG,edgecolor=col,lw=2))
        ax.text(xx,3.4,title,ha="center",color=col,weight="bold",fontsize=18)
        ax.text(xx,2.45,detail,ha="center",color=WHITE,fontsize=17)
    for xx in [3.25,6.6]:
        ax.annotate("",(xx+.18,3),(xx-.18,3),arrowprops=dict(arrowstyle="->",color=WHITE,lw=2))
    save(fig,"final_fit")

judgement()
deployment()
final_fit()
