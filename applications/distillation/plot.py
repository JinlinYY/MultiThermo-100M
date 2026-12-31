"""Solvent selection and two-column separation from tabulated results."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Trajectory

from .paths import out, reference


def df(s):
    return pd.read_csv(data / f"{s}.csv")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--preview", action="store_true")
formats = parser.add_mutually_exclusive_group()
formats.add_argument("--178mm", dest="original", action="store_true")
formats.add_argument("--183mm", dest="wide", action="store_true")
parser.add_argument("--palette", choices=["vlag", "RdGy", "PRGn"], default="RdGy")
parser.add_argument("--out", type=Path, default=out / "figures")
parser.add_argument("--recalculated", action="store_true")
parser.add_argument("--dpi", type=int, default=232, help="Preview resolution only")
args = parser.parse_args()
data = out if args.recalculated else reference
output = args.out.resolve()
output.mkdir(parents=True, exist_ok=True)
if args.palette == "vlag":
    import seaborn as sns

    cmap = sns.color_palette("vlag", as_cmap=True)
else:
    cmap = mpl.colormaps[args.palette]


def sample(x):
    return to_hex(cmap(float(x)))


def neutral(x):
    return to_hex(mpl.colormaps["Greys"](float(x)))


def tint(col, coverage):
    # Flatten a tint on the paper background for consistent vector export.
    return to_hex(1.0 - coverage * (1.0 - np.array(to_rgb(col))))


ink = neutral(0.93)
black = neutral(0.965)
white = neutral(0)
gray = neutral(0.60)
fixture = neutral(0.61)
refline = neutral(0.49)
if args.palette == "vlag":
    main, accent, third = sample(0.015), sample(0.975), neutral(0.80)
    bar1, bar2 = sample(0.07), sample(0.78)
    mid_main, mid_accent = sample(0.24), sample(0.75)
    miss, passed, split = neutral(0.142), sample(0.232), sample(0.596)
elif args.palette == "RdGy":
    main, accent, third = sample(0.966), sample(0.113), sample(0.816)
    gray = neutral(0.48)
    bar1, bar2 = sample(0.947), sample(0.176)
    mid_main, mid_accent = tint(main, 0.47), tint(accent, 0.54)
    miss, passed, split = neutral(0.12), sample(0.735), tint(accent, 0.12)
elif args.palette == "PRGn":
    main, accent, third = sample(0.895), sample(0.135), neutral(0.83)
    bar1, bar2 = sample(0.882), sample(0.276)
    mid_main, mid_accent = sample(0.756), sample(0.239)
    miss, passed, split = neutral(0.145), sample(0.686), sample(0.372)
print(args.palette, "series", main, accent, third, "cells", miss, passed, split, "bars", bar1, bar2)
fs = 6.6
small = 6.15
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": fs,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.labelsize": fs,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "xtick.major.size": 2.05,
        "ytick.major.size": 2.05,
        "xtick.major.pad": 1.85,
        "ytick.major.pad": 1.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": ink,
        "axes.linewidth": 0.52,
        "xtick.major.width": 0.50,
        "ytick.major.width": 0.50,
        "axes.labelpad": 1.9,
        "axes.unicode_minus": True,
        "axes.grid": False,
        "legend.borderpad": 0,
        "legend.borderaxespad": 0,
        "legend.fontsize": small,
        "legend.frameon": False,
        "legend.handletextpad": 0.35,
        "legend.handlelength": 1.1,
        "legend.columnspacing": 1.15,
        "legend.labelspacing": 0.26,
        "lines.solid_capstyle": "round",
        "lines.linewidth": 0.65,
        "lines.solid_joinstyle": "round",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 6,
        "svg.fonttype": "none",
        "svg.hashsalt": "mt-fig3-compact",
        "savefig.facecolor": "white",
    }
)
compact = not (args.original or args.wide)
W, H = (165.0 if compact else 178.0), 115.0
size_factor = 183.0 / W if args.wide else 1.0
fig = plt.figure(figsize=(size_factor * W / 25.4, size_factor * H / 25.4), facecolor="white")


def text(x, y, s, size=fs, bold=False, ha="left", **kw):
    return fig.text(
        x / W,
        1 - y / H,
        s,
        ha=ha,
        va="center",
        fontsize=size,
        color=black,
        weight="bold" if bold else "normal",
        **kw,
    )


def header(x, y, tag, title):
    text(x, y, tag, 8, True)
    text(x + 3.75, y + 0.12, title, 6.88, True)


def ax(x, y, w, h, **kw):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def stroke(x, y, dx, dy, col, lw=0.74, ls="-", m=None, ms=3.35, fc=None, mew=0.67):
    fig.add_artist(
        Line2D(
            [x / W, (x + dx) / W],
            [1 - y / H, 1 - (y + dy) / H],
            lw=lw,
            color=col,
            ls=ls,
            marker=m,
            markersize=ms,
            markerfacecolor=fc or col,
            markeredgewidth=mew,
            markeredgecolor=col,
            transform=fig.transFigure,
        )
    )


def box(x, y, w, h, c):
    fig.add_artist(
        Rectangle(
            (x / W, 1 - (y + h) / H), w / W, h / H, fc=c, ec="none", transform=fig.transFigure
        )
    )


# At the same measured state points as in the main evaluation.
a0 = df("A_VLE")
a0 = a0[(a0.method == "MT-grid") & a0.interior]
b0 = df("A_entrainers")
b0 = b0[b0.method == "MT-fit"]
scr = df("main_screen")
mono = scr[scr.k == 1]
pairs = scr[scr.k == 2]
cand = mono[mono.high_bp].sort_values("alpha", ascending=False)
reg = df("regeneration_check").set_index("recipe")
designs = df("designs").sort_values("Qhot")
best = designs.iloc[0]
streams = df("streams").query("recipe=='DD50'").set_index("stream").kmolh
stages = df("trays").query("recipe=='DD50'")
slice_ = df("reflux_slice")
t = df("sensitivity")
lo = t[
    (t.recipe == "DD50")
    & t.scenario.isin(["nominal", "stress"])
    & t.scale.isin([0, 0.25, 0.5, 0.75, 1])
].sort_values("scale")
hi = df("margin_settings").query("recipe=='DD75'").sort_values("scale")
assert (len(a0), len(b0), len(mono), len(pairs), len(cand)) == (33, 22, 48, 3384, 8)
assert best.recipe == "DD50" and (best.N, best.M, best.fs, best.ff, best.fg) == (52, 20, 20, 37, 12)
assert len(stages) == 72 and len(slice_) == 15 and slice_.ok.sum() == 1
assert len(lo) == len(hi) == 5 and np.allclose(designs.Qhot, designs.Q1 + designs.Q2)
# Row 1. Pressures, target ternary VLE, single-solvent and mixture screens.
# Leave the pressure plot square so that the equality line remains at 45 degrees.
if compact:
    ax0, bx, bw, cx, cw, dx, dw = 8.80, 45.40, 29.40, 94.38, 23.55, 129.95, 33.20
else:
    ax0, bx, bw, cx, cw, dx, dw = 9.26, 48.15, 33.13, 101.62, 25.90, 139.60, 36.27
header(0.40, 1.79, "a", "Bubble pressure")
header(bx - 8.40, 1.79, "b", "Vapour–liquid equilibrium")
header(cx - (16.08 if compact else 16.82), 1.79, "c", "Single solvents")
header(dx - 8.85, 1.79, "d", "Solvent blends")
top = 5.55
ht = 24.75
a = ax(ax0, top, ht, ht)
a.plot([32, 80], [32, 80], lw=0.6, color=gray, ls=(0, (3.25, 2.3)))
for j, (system, label, col, m) in enumerate(
    [
        ("NT96", "Ternary", main, "o"),
        ("NT98", "+ MeCN", third, "s"),
        ("LH97", "+ Hexane", accent, "^"),
    ]
):
    p = a0[a0.study == system]
    a.plot(p.p, p.pred, ls="", marker=m, c=col, ms=3.17, mfc="none", mew=0.74)
    stroke(ax0 + 1.80, 7.53 + 2.67 * j, 0, 0, col, m=m, ms=3.04, fc=white, mew=0.7)
    text(ax0 + 3.38, 7.5 + 2.67 * j, label, 6.00)
a.set(
    xticks=[40, 60, 80],
    yticks=[40, 60, 80],
    xlim=(32, 80.7),
    ylim=(32, 80.7),
    xlabel="Measured (kPa)",
    ylabel="Predicted (kPa)",
)
a.text(0.965, 0.074, "318.15 K", transform=a.transAxes, ha="right", va="bottom", size=6.0)
b = ax(bx, top, bw, ht)
for i, col, m, ls in [(48, main, "o", "-"), (49, accent, "^", (0, (3, 1.6)))]:
    p = b0[b0.solvent == i].sort_values("xB")
    b.plot(p.xB, p.alpha, c=col, lw=0.94, ls=ls)
    b.plot(p.xB, p.alpha_exp, c=col, ms=3.02, marker=m, mfc="none", mew=0.72, ls="")
b.set(
    xlim=(0, 1),
    ylim=(1.0, 3.64),
    xticks=[0, 0.25, 0.5, 0.75, 1],
    xticklabels=["0", "0.25", "0.50", "0.75", "1"],
    yticks=[1, 1.5, 2, 2.5, 3, 3.5],
    yticklabels=["1", "1.5", "2", "2.5", "3", "3.5"],
    xlabel="Benzene mole fraction",
    ylabel="Relative volatility",
)
for x, m, col, label in [
    (bx + 3.35, "o", main, "DMF"),
    (bx + (15.7 if compact else 16.85), "^", accent, "DMSO"),
]:
    stroke(x - 2.33, 6.58, 4.66, 0, col, 0.80, ls="-" if m == "o" else (0, (3, 1.6)))
    stroke(x, 6.58, 0, 0, col, m=m, ms=3.07, fc=white, mew=0.7)
    text(x + 3.16, 6.58, label, 6.0)
b.text(0.51, 0.095, "353.15 K", transform=b.transAxes, ha="center", va="bottom", size=6.0)
nm = {
    15: "1-Hexanol",
    16: "Ethylene glycol",
    17: "Glycerol",
    20: "Cyclohexanone",
    30: "Diglyme",
    48: "DMF",
    49: "DMSO",
    50: "NMP",
}
split_x = cx + cw - (10.48 if compact else 11.17)
stroke(split_x, 1.92, 0, 0, accent, m="x", ms=3.65, mew=0.8)
text(split_x + 1.53, 1.92, "Split risk", 6.0)
c = ax(cx, top, cw, ht)
for j, r in enumerate(cand.itertuples()):
    col = main if r.pass_grid else accent
    c.plot([1, r.alpha], [j, j], color=mid_main if r.pass_grid else mid_accent, lw=0.68)
    c.plot(
        r.alpha,
        j,
        c=col,
        ms=3.5 if r.pass_grid else 4,
        marker="o" if r.pass_grid else "x",
        mfc=col,
        mew=0.0 if r.pass_grid else 0.92,
    )
    c.text(r.alpha + 0.068, j, f"{r.alpha:.2f}", fontsize=5.92, va="center")
c.set(
    ylim=(7.5, -0.55),
    yticks=range(8),
    yticklabels=[nm[i] for i in cand.i],
    xlim=(1, 2.375),
    xticks=[1.0, 1.5, 2.0],
    xticklabels=["1.0", "1.5", "2.0"],
    xlabel="Relative volatility",
)
c.tick_params(axis="y", length=0, labelsize=6.03, pad=2.50)
d = ax(dx, top, dw, ht)
for i, col, m, ls, key in [(50, third, "s", (0, (3.4, 1.7)), "DN"), (49, main, "o", "-", "DD")]:
    s = pairs[(pairs.i == 48) & (pairs.j == i)].sort_values("x1")
    xvals = np.r_[0, np.round(s.x1 / s.xS * 100), 100]
    al = np.r_[mono[mono.i == i].alpha.values, s.alpha.values, mono[mono.i == 48].alpha.values]
    d.plot(xvals, al, c=col, lw=0.92, ls=ls)
    for v, alpha in zip(xvals, al):
        if v == 100 and i == 50:
            continue
        name = nm[i] if v == 0 else ("DMF" if v == 100 else key + str(int(v)))
        keep = reg.loc[name, "kept"]
        d.plot(v, alpha, ms=3.75, mew=0.78, c=col, marker=m, mfc=col if keep else white, zorder=4)
d.set(
    ylim=(1.734, 2.065),
    xlim=(-4, 104),
    xticks=[0, 25, 50, 75, 100],
    yticks=[1.8, 1.9, 2.0],
    yticklabels=["1.8", "1.9", "2.0"],
    xlabel="DMF in solvent (mol%)",
    ylabel="Relative volatility",
)
d.text(99, 2.017, "DMF + DMSO", fontsize=6.1, ha="right")
d.text(0, 1.842, "DMF + NMP", fontsize=6.1, ha="left")
# Row 2. Material paths correspond to the converged flows in streams.csv.
# Move the two vessels closer together by shortening the connecting pipes.
# Keep flow coordinates in physical millimetres, including for round exchangers.
if compact:
    x1, x2, flow_w, product_x = 24.83, 71.20, 104.88, 12.95
    fcolumns = [(1, 115.20, 27.10), (2, 146.10, 17.35)]
else:
    x1, x2, flow_w, product_x = 26.88, 77.62, 113.98, 14.22
    fcolumns = [(1, 124.08, 30.70), (2, 158.05, 18.43)]
header(0.40, 41.23, "e", "Extractive distillation and solvent recovery")
text(flow_w - 4.47, 41.37, "Flow rates in kmol h", 6.18, ha="right")
text(flow_w - 4.38, 40.70, "−1", 5.15)
header(flow_w + 1.32, 41.23, "f", "Liquid composition")
flow = ax(0, 43.6, flow_w, 31.20, frameon=False)
flow.set(xlim=(0, flow_w), ylim=(31.2, 0))
flow.axis("off")


def ftext(x, y, s, bold=False, ha="left", size=6.28):
    return flow.text(
        x,
        y,
        s,
        ha=ha,
        va="center",
        color=black,
        fontsize=size,
        fontweight="bold" if bold else "normal",
        zorder=9,
    )


def line(points, c=ink, lw=0.62, end=True):
    pts = np.asarray(points, float)
    if end:
        v = pts[-1] - pts[-2]
        v = v / np.linalg.norm(v)
        p = pts[-1].copy()
        norm = np.array([-v[1], v[0]])
        tri = [p, p - v * 1.4 + norm * 0.60, p - v * 1.4 - norm * 0.60]
        flow.add_patch(Polygon(tri, fc=c, ec="none", zorder=6))
        pts[-1] = p - v * 1.00
    flow.plot(*pts.T, c=c, lw=lw, zorder=3, solid_capstyle="round", solid_joinstyle="round")


def exch(x, y, c, vert=False, r=1.55):
    flow.add_patch(Circle((x, y), r, fc="white", ec=ink, lw=0.62, zorder=5))
    a = r * np.array([-0.87, -0.40, 0.40, 0.87])
    b = r * np.array([0.34, -0.57, 0.57, -0.34])
    if vert:
        a, b = b, a
    flow.plot(a + x, b + y, c=c, lw=0.74, zorder=6)


def junction(x, y, c=ink):
    flow.add_patch(Circle((x, y), 0.35, fc=c, ec="none", zorder=7))


def vessel(x, k, n, rr, p, qh, qc, xp, rate):
    w = 2.44
    flow.add_patch(
        FancyBboxPatch(
            (x - w, 5.35),
            2 * w,
            18.14,
            boxstyle="round,pad=0,rounding_size=2.15",
            lw=0.74,
            ec=ink,
            fc=white,
            zorder=4,
        )
    )
    fds = [(11.52, best.fs), (17.50, best.ff)] if k == 1 else [(15.61, best.fg)]
    for j, y0 in enumerate(np.arange(7.3, 22.7, 1.52)):
        if min(abs(y0 - yy) for yy, _ in fds) < 1.42:
            continue
        flow.plot(
            [x - w + 0.04 + 0.92 * (j % 2), x + w - 0.04 - 0.92 * (1 - j % 2)],
            [y0, y0],
            c=fixture,
            lw=0.55,
            zorder=5,
        )
    for yy, nn in fds:
        ftext(x, yy, f"{int(nn)}", True, ha="center", size=6.0)
    line([(x, 5.35), (x, 2.28), (x + product_x - 0.77, 2.28)], main if k == 1 else accent, 0.79)
    exch(x + 5.8, 2.28, main)
    reflux_x = x + (9.50 if compact else 10.30)
    junction(reflux_x, 2.28, main if k == 1 else accent)
    line([(reflux_x, 2.28), (reflux_x, 6.86), (x + w, 6.86)], main if k == 1 else accent, 0.72)
    ftext(x - 1.55, 2.28, f"{qc:.3f} MW", ha="right", size=6.12)
    ftext(x + product_x, 1.5, "Cyclohexane" if k == 1 else "Benzene", True)
    ftext(x + product_x, 4.3, f"{rate:.2f}  ({100 * xp:.2f} mol%)", size=6.09)
    ftext(x + 4.06, 10.12, ("C1" if k == 1 else "C2") + f"   {int(n)} stages", True, size=6.45)
    ftext(x + 4.06, 13.35, f"Reflux ratio {rr:.2f}")
    ftext(x + 4.06, 16.53, f"{p:g} kPa")
    line([(x, 23.49), (x, 25.95), (x + 6.75, 25.95), (x + 6.75, 19.94), (x + w, 19.94)])
    exch(x + 6.75, 22.98, accent, True)
    ftext(x + 9.37, 22.98, f"{qh:.3f} MW", size=6.28)
    junction(x, 25.95)


vessel(x1, 1, best.N, best.R, best.P, best.Q1, best.Qc1, best.Cy, streams["ED distillate"])
vessel(
    x2, 2, best.M, best.U, best.P2, best.Q2, best.Qc2, best.Bz, streams["Regenerator distillate"]
)
elbow = x2 - 15.12
valve = 49.80 if compact else 54.40
line([(x1 + 6.75, 25.95), (elbow, 25.95), (elbow, 15.61), (x2 - 2.44, 15.61)])
junction(x1 + 6.75, 25.95)
for sign in [-1, 1]:
    flow.add_patch(
        Polygon(
            [(valve, 25.95), (valve + 1.29 * sign, 24.96), (valve + 1.29 * sign, 26.94)],
            fc="white",
            ec=ink,
            lw=0.55,
            zorder=5,
        )
    )
ftext(x2 - 9.27, 13.35, f"{streams['ED bottoms']:.2f}", ha="center", size=6.16)
# Return line, pump, cooler and make-up connection.
line([(x2, 25.95), (x2, 29.4), (19.65, 29.4), (19.65, 18.92)], third, 0.78, False)
line([(19.65, 16.08), (19.65, 11.52), (x1 - 2.44, 11.52)], third, 0.78)
pump = x2 - 6.24
flow.add_patch(Circle((pump, 29.40), 1.47, fc="white", ec=ink, lw=0.6, zorder=4))
flow.add_patch(
    Polygon(
        [(pump + 0.6, 28.52), (pump + 0.6, 30.28), (pump - 1.1, 29.4)],
        fc=third,
        ec="none",
        zorder=5,
    )
)
exch(38.60, 29.40, main, r=1.45)
line([(51.8, 29.4), (47.0, 29.4)], third, 0.76)
ftext(x2 + 1.63, 29.34, f"Recycle  {streams['Recycle']:.2f}  (99.9 mol%)", size=6.10)
line([(0.93, 29.4), (19.65, 29.4)], third, 0.73)
junction(19.65, 29.4, third)
ftext(0.93, 24.71, "Make-up", True)
ftext(0.93, 27.32, f"{best.makeup:.3f}")
ftext(0.93, 6.52, "DMF + DMSO", True)
ftext(0.93, 9.38, f"{streams['Entrainer inlet']:.2f}  (1:1)")
ftext(0.93, 14.82, "Cy + Bz", True)
ftext(0.93, 19.78, "100.00  (1:1)")
# The bridge is an unconnected crossing.
flow.plot([0.93, x1 - 3.50], [17.50] * 2, color=ink, lw=0.62, zorder=5)
line([(21.65, 17.5), (x1 - 2.44, 17.5)])
flow.add_patch(
    PathPatch(
        Trajectory([[19.65, 18.92], [17.92, 18.92], [17.92, 16.08], [19.65, 16.08]], [1, 4, 4, 4]),
        lw=0.77,
        fc="none",
        ec=third,
        zorder=6,
    )
)
# Column liquid profiles and feed positions.
fx = flow_w + 29.14
for x, col, ls, s in [
    (fx, main, "-", "Cy"),
    (fx + 8.63, accent, (0, (2.5, 1.25)), "Bz"),
    (fx + 17.14, third, (0, (4, 1, 1, 1)), "Solvent"),
]:
    stroke(x, 41.25, 4.05, 0, col, 0.92, ls)
    text(x + 4.8, 41.27, s, 6.02)
for k, x, w in fcolumns:
    a = ax(x, 45.45, w, 21.76)
    s = stages[stages.tower == k]
    for v in [best.fs, best.ff] if k == 1 else [best.fg]:
        a.axvline(v, c=refline, lw=0.56, ls=(0, (2, 1.8)))
    for vals, col, ls in [
        (s.x7, main, "-"),
        (s.x6, accent, (0, (2.5, 1.25))),
        (s.x48 + s.x49, third, (0, (4, 1, 1, 1))),
    ]:
        a.plot(s.tray, vals, c=col, lw=0.98, ls=ls)
    a.set(
        xlim=(1, s.tray.max()),
        ylim=(-0.02, 1.025),
        xticks=[1, 10, 20, 30, 40, 52] if k == 1 else [1, 6, 12, 20],
        yticks=[0, 0.25, 0.50, 0.75, 1],
        yticklabels=["0", "0.25", "0.50", "0.75", "1"],
        xlabel="Stage in C" + str(k),
    )
    if k == 1:
        a.set_ylabel("Mole fraction")
    else:
        a.tick_params(axis="y", labelleft=False)
# Row 3. Operating conditions, energy and loss of product purity under stress.
if compact:
    gw, hx, hw, ix, iw = 44.70, 74.75, 34.50, 122.10, 41.15
else:
    gw, hx, hw, ix, iw = 47.36, 79.55, 39.69, 132.70, 43.54
header(0.40, 79.35, "g", "Cyclohexane purity (mol%)")
header(hx - 20.15, 79.35, "h", "Minimum reboiler duty")
header(ix - 9.65, 79.35, "i", "Sensitivity to volatility bias")
for x, c, label in [
    (8.2, miss, "Below 99%"),
    (26.0 if compact else 26.91, passed, "Pass"),
    (38.1 if compact else 39.3, split, "Split risk"),
]:
    box(x, 82.3, 3.6, 1.95, c)
    if label == "Split risk":
        stroke(x + 1.8, 83.28, 0, 0, accent, m="x", ms=3.22, mew=0.69)
    text(x + 4.43, 83.3, label, 6.14)
a = ax(8.1, 85.95, gw, 21.15)
for j, n in enumerate([44, 52, 60]):
    for k, v in enumerate(slice_[slice_.N == n].sort_values("R").itertuples()):
        risk = not v.phaseok
        shade = split if risk else (passed if v.ok else miss)
        a.add_patch(Rectangle((k - 0.5, j - 0.5), 1, 1, fc=shade, ec="white", lw=0.85))
        a.text(
            k - (0.10 if compact else 0.084) * risk,
            j,
            f"{100 * v.Cy:.2f}",
            va="center",
            ha="center",
            weight="bold" if v.ok else "normal",
            size=6.37,
        )
        if risk:
            a.plot(k + 0.335, j, "x", c=accent, ms=3.1, mew=0.72)
a.set(
    xlim=(-0.5, 4.5),
    ylim=(2.5, -0.5),
    xticks=range(5),
    xticklabels=[f"{v:.2f}" for v in sorted(slice_.R.unique())],
    yticks=[0, 1, 2],
    yticklabels=[44, 52, 60],
    xlabel="Reflux ratio in C1",
    ylabel="Stages in C1",
)
a.tick_params(length=0, pad=3.0)
for z in a.spines.values():
    z.set_visible(False)
for x, col, label in [(hx + hw - 19.94, bar1, "C1"), (hx + hw - 9.84, bar2, "C2")]:
    box(x, 78.38, 3.98, 1.98, col)
    text(x + 4.9, 79.43, label, 6.22)
tags = {
    "DD50": "DMF + DMSO (1:1)",
    "DD75": "DMF + DMSO (3:1)",
    "DMF": "DMF",
    "DN75": "DMF + NMP (3:1)",
    "DN50": "DMF + NMP (1:1)",
}
a = ax(hx, 83.56, hw, 23.54)
yy = np.arange(len(designs))
a.barh(yy, designs.Q1, height=0.59, color=bar1)
a.barh(yy, designs.Q2, height=0.59, color=bar2, left=designs.Q1)
for j, r in enumerate(designs.itertuples()):
    a.text(r.Qhot + 0.059, j, f"{r.Qhot:.3f}", ha="left", va="center", size=6.0)
a.set(
    yticks=yy,
    yticklabels=designs.recipe.map(tags),
    xlim=(0, 2.54),
    xticks=[0, 0.5, 1, 1.5, 2],
    xticklabels=["0", "0.5", "1.0", "1.5", "2.0"],
    ylim=(4.53, -0.53),
    xlabel="Reboiler duty (MW)",
)
a.tick_params(axis="y", length=0, pad=2.15, labelsize=6.07)
a = ax(ix, 83.56, iw, 23.54)
a.axhline(99, c=gray, ls=(0, (3, 1.9)), lw=0.56)
for r, col, m, style in [(lo, main, "o", "-"), (hi, accent, "s", (0, (3.8, 1.6)))]:
    a.plot(
        r.scale * 100,
        r.Cy * 100,
        c=col,
        lw=0.94,
        marker=m,
        ms=3.6,
        mew=0.42,
        mec="white",
        mfc=col,
        ls=style,
    )
a.set(
    xlim=(-4, 104),
    ylim=(86, 101.2),
    xticks=[0, 25, 50, 75, 100],
    yticks=[87, 90, 93, 96, 99],
    xlabel="Fraction of imposed bias (%)",
    ylabel="Cyclohexane (mol%)",
)
for y, c, key, m, r in [(100.82, main, "1:1", "o", lo), (104.22, accent, "3:1", "s", hi)]:
    stroke(ix + 1.85, y, 4.56, 0, c, 0.91, ls="-" if m == "o" else (0, (3.8, 1.6)))
    stroke(ix + 4.13, y, 0, 0, c, m=m, ms=3.3, mew=0.4)
    text(ix + 7.45, y, key + ", %.3f MW" % r.Qhot.iloc[0], 6.06)
a.text(99.9, 97.23, "%.2f%%" % (hi.Cy.iloc[-1] * 100), ha="right", va="center", size=6.03)
a.text(94.0, 87.06, "%.2f%%" % (lo.Cy.iloc[-1] * 100), ha="right", va="center", size=6.03)
if args.wide:
    fig.savefig(
        output / "Figure4_183mm.pdf",
        metadata={
            "Title": "Extractive distillation of cyclohexane and benzene",
            "Creator": "MultiThermo-100M",
        },
    )
else:
    fig.savefig(output / "Figure4_preview.png", dpi=args.dpi)
if not args.preview and not args.wide:
    fig.savefig(
        output / "Figure4.pdf",
        metadata={
            "Title": "Extractive distillation of cyclohexane and benzene",
            "Creator": "MultiThermo-100M",
        },
    )
    fig.savefig(output / "Figure4.svg")
    fig.savefig(output / "Figure4.png", dpi=600)
plt.close(fig)
