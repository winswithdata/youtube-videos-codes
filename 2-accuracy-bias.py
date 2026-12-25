"""Illustrative repeated-sampling experiment with a known population target."""
from pathlib import Path
import math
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
    "font.family": "DejaVu Sans", "font.size": 16,
    "figure.facecolor": BG, "axes.facecolor": BG,
    "axes.labelcolor": WHITE, "text.color": WHITE,
    "xtick.color": WHITE, "ytick.color": WHITE,
    "axes.edgecolor": "#747A7B", "axes.spines.top": False,
    "axes.spines.right": False, "savefig.facecolor": BG,
})
target = 50
sigma = 20
offset = 5
rng = np.random.default_rng(20261219)
# Under independent normal sampling, the sample mean is exactly normal.
# Direct draws from that distribution avoid allocating full sample matrices.
cases = {
    "A": (0, 25), "B": (offset, 400),
    "C": (offset, 25), "D": (0, 400)
}
stats = {}
for name, (bias, n) in cases.items():
    se = sigma / np.sqrt(n)
    mse = bias**2 + se**2
    samples = target + bias + se * rng.standard_normal(100_000)
    empirical_bias = np.mean(samples - target)
    empirical_se = np.std(samples, ddof=0)
    empirical_mse = np.mean((samples - target)**2)
    assert abs(empirical_bias - bias) < 0.06
    assert abs(empirical_se - se) < 0.06
    assert abs(empirical_mse - mse) < 0.45
    stats[name] = (bias, se, mse)
    print(f"{name}: n={n}, bias={bias}, SE={se:.2f}, "
          f"RMSE={np.sqrt(mse):.4f}; simulated bias={empirical_bias:.4f}, "
          f"SE={empirical_se:.4f}, MSE={empirical_mse:.4f}")
assert stats["A"] == (0, 4, 16)
assert stats["B"] == (5, 1, 26)
assert stats["C"] == (5, 4, 41)
assert stats["D"] == (0, 1, 1)
assert 0**2+3**2 == 9
assert 2**2+1**2 == 5
print("Practice: A MSE=9, B MSE=5, choose B under squared loss.")

def density(x, centre, se):
    return np.exp(-0.5*((x-centre)/se)**2)/(se*np.sqrt(2*np.pi))

def canvas(mobile=False):
    fig = plt.figure(figsize=(8, 5.5) if mobile else (12, 5.2))
    ax = fig.add_axes([.12, .17, .84, .66])
    return fig, ax

def save(fig, name, folder=FIG):
    fig.savefig(folder / f"{name}.png", dpi=120)
    plt.close(fig)

def focus(ax, x, y):
    a, b = ax.transData.transform((x,y))
    w, h = ax.figure.canvas.get_width_height()
    return [round(a/w, 3), round(1-b/h, 3)]

def distribution(name, keys, title, mobile=False):
    fig, ax = canvas(mobile)
    x = np.linspace(33, 67, 700)
    ax.axvline(target, color=GOLD, lw=2, ls="--")
    for key, colour, label in keys:
        bias, se, _ = stats[key]
        y = density(x, target+bias, se)
        ax.plot(x, y, color=colour, lw=3, label=label)
        ax.fill_between(x, y, color=colour, alpha=.18)
        ax.axvline(target+bias, color=colour, lw=1.4, alpha=.75)
    ax.set(xlim=(33,67), ylim=(0,.44),
           xlabel="Estimated population mean (minutes)",
           ylabel="Probability density")
    ax.set_xticks([35,40,45,50,55,60,65])
    ax.set_yticks([0,.1,.2,.3,.4])
    ax.grid(alpha=.13)
    fig.text(.12,.92,title,fontsize=23 if mobile else 26,weight="bold")
    ax.text(50,.415,"Truth: 50",color=GOLD,ha="center",fontsize=15)
    ax.legend(loc="upper left",bbox_to_anchor=(0,.89),frameon=False,labelcolor=WHITE,fontsize=14)
    fig.text(.96,.025,"Exact sampling model (hypothetical)",ha="right",
             fontsize=11,color=WHITE)
    print(name, "focus truth", focus(ax,50,.30),
          "bias centre",focus(ax,55,.37))
    save(fig,name)

distribution("two_estimators", [
    ("A", BLUE, "A: 25, no offset"),
    ("B", RED, "B: 400, +5 min offset")],
    "Two procedures estimate the same mean")
distribution("more_data", [
    ("C", BLUE, "25 readings"), ("B", RED, "400 readings")],
    "More readings of the biased procedure")
distribution("more_data_mobile", [
    ("C", BLUE, "25 readings"), ("B", RED, "400 readings")],
    "Same +5 minute offset", True)
distribution("corrected", [
    ("B", RED, "Before calibration"), ("D", BLUE, "After calibration")],
    "Removing a known constant offset")
distribution("corrected_mobile", [
    ("B", RED, "Before calibration"), ("D", BLUE, "After calibration")],
    "Calibrate the offset", True)

fig, ax = canvas()
labels = ["A: n=25, no offset", "B: n=400, +5 min"]
variance = [16,1]
bias_sq = [0,25]
ax.barh([1,0], variance,color=BLUE,height=.48,label="Variance")
ax.barh([1,0], bias_sq,left=variance,color=RED,height=.48,
        label="Squared bias")
ax.set_yticks([1,0],labels)
ax.set_xlim(0,30)
ax.set_xlabel("Mean squared error (minutes²)")
ax.set_position([.29,.17,.66,.63])
for yy,v,b in zip([1,0],variance,bias_sq):
    ax.text(v+b+.5,yy,f"{v+b}",va="center",color=WHITE,weight="bold")
ax.text(8,1,"16",va="center",ha="center",color=BG,weight="bold")
ax.text(13.5,0,"25",va="center",ha="center",color=BG,weight="bold")
ax.legend(loc="upper right",frameon=False,labelcolor=WHITE)
fig.text(.12,.92,"Typical squared error has two components",fontsize=25,
         weight="bold")
fig.text(.29,.84,"MSE = variance + bias²",fontsize=20,color=GOLD)
save(fig,"error_budget")
fig, ax = canvas(True)
ax.set_position([.13,.20,.81,.58])
ax.bar([0,1],variance,color=BLUE,width=.55,label="Variance")
ax.bar([0,1],bias_sq,bottom=variance,color=RED,width=.55,label="Squared bias")
ax.set_xticks([0,1],["A: n=25","B: n=400"])
ax.set_ylim(0,32)
ax.set_ylabel("MSE (minutes²)")
for i,v,b in zip([0,1],variance,bias_sq):
    ax.text(i,v+b+.7,str(v+b),ha="center",color=WHITE,weight="bold")
    if v>4: ax.text(i,v/2,str(v),ha="center",va="center",color=BG,weight="bold")
    if b>4: ax.text(i,v+b/2,str(b),ha="center",va="center",color=BG,weight="bold")
fig.text(.10,.92,"MSE = variance + bias²",fontsize=25,weight="bold")
ax.legend(loc="upper left",frameon=False,labelcolor=WHITE,fontsize=14)
save(fig,"error_budget_mobile")
# Two editable-design artwork layers. The analytic layer is computed evidence.
x = np.linspace(34,66,700)
fig, ax = plt.subplots(figsize=(8,5),facecolor="none")
ax.set_facecolor("none")
ax.plot(x,density(x,50,4),color=BLUE,lw=5)
ax.fill_between(x,density(x,50,4),color=BLUE,alpha=.23)
ax.plot(x,density(x,55,1),color=RED,lw=5)
ax.fill_between(x,density(x,55,1),color=RED,alpha=.23)
ax.axvline(50,color=GOLD,lw=3,ls="--")
ax.text(49.6,.31,"Truth",ha="right",color=GOLD,fontsize=20,weight="bold")
ax.text(55,.415,"Biased",ha="center",color=RED,fontsize=20,weight="bold")
ax.set(xlim=(34,66),ylim=(0,.46))
ax.set_xticks([40,50,55,60])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)
fig.savefig(ART/"thumbnail_analytical.png",dpi=180,transparent=True)
plt.close(fig)

# Conceptual artwork: a misaligned sight with a tight cluster of marks.
# A symbolic diagram, not a sample from the experiment.
fig, ax = plt.subplots(figsize=(7,5),facecolor="none")
ax.set_aspect("equal")
ax.set_xlim(-2.4,2.4)
ax.set_ylim(-1.7,1.7)
ax.axis("off")
for radius in [0.32,.70,1.10,1.48]:
    ax.add_patch(Circle((0,0),radius,fill=False,edgecolor=GOLD,
                        lw=2.4,alpha=.7))
ax.plot([-.19,.19],[0,0],color=GOLD,lw=3)
ax.plot([0,0],[-.19,.19],color=GOLD,lw=3)
cluster = np.array([[.94,.60],[1.09,.66],[1.15,.53],
                    [.96,.44],[1.20,.69],[1.03,.57]])
ax.scatter(*cluster.T,s=165,color=RED,edgecolor=BG,lw=1.5,zorder=5)
ax.plot([0,1.06],[0,.58],color=WHITE,ls=":",lw=2)
fig.savefig(ART/"thumbnail_conceptual.png",dpi=180,transparent=True)
plt.close(fig)
