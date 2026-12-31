"""Data coverage, thermodynamic consistency and experimental comparisons in Figure 3."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import _mathtext, colors, font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import NullLocator

from .paths import META, REFERENCE
from .paths import OUT as RESULTS

FONT = next(
    (
        name
        for name in ("Arial", "Liberation Sans", "DejaVu Sans")
        if any(f.name == name for f in font_manager.fontManager.ttflist)
    ),
    "DejaVu Sans",
)


OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TABLES = REFERENCE


def source(name, origin="results"):
    if origin == "metadata":
        return META / name
    return TABLES / name


def table(name, origin="results"):
    return pd.read_csv(source(name + ".csv", origin))


def original(name):
    return table(name, "assessment")


W, H = 180, 170


# Sample the ColorBrewer maps shipped with Matplotlib. Keep text pure black.
def swatch(name, position):
    return colors.to_hex(mpl.colormaps[name](position))


BLACK = "#000000"
INK, GREY, LIGHT = (swatch("Greys", v) for v in (0.88, 0.57, 0.235))
LINK, GUIDE = (swatch("Greys", v) for v in (0.48, 0.39))
BAND = "#f3f9fc"
BLUE, GRAPHITE, RED = swatch("RdBu", 0.90), swatch("Greys", 0.72), swatch("RdBu", 0.12)
BLUES = mpl.colormaps["Blues"]
IQR_FILL = BLUES(0.28)
# Absolute changes in panel l are nonnegative. Use only the light portion
# of the sequential map so the black cell labels stay legible.
HEAT_MIN, HEAT_MAX = 0.035, 0.55

TICK, AXIS, LEGEND = 6.85, 7.0, 6.8
PANEL, LETTER, HEADER = 7.35, 9.0, 7.9
CELL = 6.65
SUBSCRIPT_SCALE = 0.84
MC = {2: BLUE, 3: GRAPHITE, 4: RED}
MK = {2: "o", 3: "s", 4: "^"}
ORDER = {2: "Binary", 3: "Ternary", 4: "Quaternary"}
LS = {2: "-", 3: (0, (3.6, 1.5)), 4: (0, (4, 1.4, 1, 1.4))}
GE = r"$g^{\mathrm{E}}/(RT)$"
XD = r"$x_{\mathrm{D}}$"
DELTA = r"$|\Delta\ln\gamma_i|$"
LNG = r"$\ln\gamma_i$"
LLE = r"$D_{\mathrm{LLE}}$"
TEMPS = np.arange(278.15, 359, 20)
PLATE = "Figure3"
SECTIONS = [(0, 33.55), (33.55, 63.88), (63.88, 107.16), (107.16, 138.10), (138.10, H)]
STYLE = {
    "font.family": FONT,
    "font.size": 6.95,
    "axes.labelsize": AXIS,
    "axes.labelpad": 0.62,
    "axes.edgecolor": INK,
    "axes.labelcolor": BLACK,
    "axes.linewidth": 0.52,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": BLACK,
    "lines.linewidth": 0.91,
    "lines.solid_capstyle": "round",
    "lines.markersize": 3.7,
    "xtick.labelsize": TICK,
    "ytick.labelsize": TICK,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelcolor": BLACK,
    "ytick.labelcolor": BLACK,
    "xtick.major.size": 1.8,
    "ytick.major.size": 1.8,
    "xtick.major.pad": 0.87,
    "ytick.major.pad": 0.90,
    "legend.fontsize": LEGEND,
    "legend.handlelength": 1.1,
    "legend.frameon": False,
    "legend.handletextpad": 0.27,
    "legend.columnspacing": 0.7,
    "legend.borderaxespad": 0.2,
    "legend.borderpad": 0,
    "legend.labelspacing": 0.17,
    "grid.linewidth": 0.5,
    "grid.color": LIGHT,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": FONT + ":italic",
    "mathtext.bf": FONT + ":bold",
    "mathtext.sf": FONT,
    "mathtext.default": "it",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "svg.hashsalt": "multithermo-compact",
    "path.simplify": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def frame(x, y, w, h):
    return x / W, 1 - (y + h) / H, w / W, h / H


class Sheet:
    def __init__(self):
        self.fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=200)
        self.keys = []
        self.names = []

    def box(self, name, x, y, w, h):
        axis = self.fig.add_axes(frame(x, y, w, h))
        axis.set_gid("plot-" + name)
        self.names.append(name)
        return axis

    def txt(self, x, y, s, f=LEGEND, align="left", bold=False, **more):
        return self.fig.text(
            x / W,
            1 - y / H,
            s,
            ha=align,
            va="center",
            fontsize=f,
            color=BLACK,
            weight="bold" if bold else "normal",
            **more,
        )

    def line(self, x1, y1, x2, y2, c=GREY, lw=0.55, ls="-"):
        self.fig.add_artist(
            Line2D(
                [x1 / W, x2 / W],
                [1 - y1 / H, 1 - y2 / H],
                transform=self.fig.transFigure,
                color=c,
                lw=lw,
                ls=ls,
            )
        )

    def mark(self, x, y, m, c, ms=3.65, fill=True):
        self.fig.add_artist(
            Line2D(
                [x / W],
                [1 - y / H],
                transform=self.fig.transFigure,
                marker=m,
                ms=ms,
                mec=c,
                mfc=c if fill else "white",
                mew=0.72 if not fill or m == "|" else 0,
            )
        )

    def key(self, x, y, label, mark, c, fill=True, line=None, fs=LEGEND):
        if line is not None:
            self.line(x, y, x + 4.55, y, c, 0.95, line)
            if mark:
                self.mark(x + 2.25, y, mark, c, 3.25, fill)
            x += 5.35
        else:
            self.mark(x + 0.77, y, mark, c, 3.9, fill)
            x += 2.3
        self.txt(x, y, label, fs)

    def title(self, k, x, y, s, fs=PANEL):
        self.keys.append(k)
        self.txt(x, y - 0.04, k, LETTER, bold=True, gid="key-" + k)
        self.txt(x + 3.72, y, s, fs, bold=True, gid="title-" + k)

    def band(self, y, title):
        self.fig.add_artist(
            Rectangle(
                frame(0.35, y, W - 0.7, 4.35)[:2],
                (W - 0.7) / W,
                4.35 / H,
                transform=self.fig.transFigure,
                fc=BAND,
                ec="none",
                zorder=-1,
            )
        )
        self.txt(1.25, y + 2.175, title, HEADER, bold=True)

    def save(self, args):
        assert self.keys == list("abcdefghijklmnopqrstuv")
        assert len(self.names) == len(set(self.names))
        if args.section:
            lo, hi = SECTIONS[args.section - 1]
            crop = mpl.transforms.Bbox.from_extents(0, (H - hi) / 25.4, W / 25.4, (H - lo) / 25.4)
            self.fig.savefig(args.proof, bbox_inches=crop, dpi=230)
            return
        self.fig.savefig(OUT / "Figure3_preview.png", dpi=245)
        if not args.preview:
            for ext in ["pdf", "svg", "png"]:
                self.fig.savefig(OUT / f"{PLATE}.{ext}", dpi=600)
            detailed_projections()
        plt.close(self.fig)


def no_y_spine(ax):
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2.3)


def plain(ax):
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())


def note(ax, x, y, label, ha="left", va="top", size=LEGEND, **kw):
    ax.text(x, y, label, transform=ax.transAxes, color=BLACK, ha=ha, va=va, fontsize=size, **kw)


def detailed_projections():
    """Keep all 84 spatial positions available in the guide for panel a."""
    data = table("layers")
    fig, ax = plt.subplots(figsize=(180 / 25.4, 32 / 25.4))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 180), ylim=(32, 0))
    ax.set_axis_off()
    for j, (xd, group) in enumerate(data.groupby("xD")):
        x = 13.35 + 25.55 * j
        v = np.array([[x - 10.2, 24], [x + 10.2, 24], [x, 24 - 10.2 * np.sqrt(3)]])
        ax.add_patch(Polygon(v, fc="none", ec=GREY, lw=0.72))
        for i in range(3):
            z = 0.5 * v[i] + 0.5 * np.delete(v, i, axis=0)
            ax.plot(*z.T, lw=0.53, c=LIGHT, zorder=0)
        for included, g in group.groupby("before"):
            xy = g[["xA", "xB", "xC"]].to_numpy() @ v
            ax.scatter(
                *xy.T,
                marker="s" if included else "o",
                color=BLUE if included else RED,
                s=10.8 if included else 8.9,
                linewidth=0,
                zorder=4,
            )
        ax.text(x, 2.65, XD + f" = {xd:.1f}", ha="center", va="center", fontsize=7.75)
        ax.text(
            x,
            28.72,
            f"{int(group.before.sum())} / {len(group)}",
            ha="center",
            va="center",
            color=BLACK,
            fontsize=7.75,
        )
        if j == 0:
            for k, pos, offset in zip("ABC", v, [(-1.55, 0), (1.55, 0), (2.9, 0.8)]):
                ax.text(*(pos + offset), k, ha="center", va="center", color=BLACK)
    fig.savefig(OUT / "projection_layers.svg")
    plt.close(fig)


def chemistry(p):
    """Map each projected mother point, then count unique child nodes."""
    scan = pd.read_json(source("scan.json", "assessment"), precise_float=True)
    counts = json.loads(source("counts.json").read_text())
    mol = original("molecules").sort_values("molecule_id")
    assert counts["total"] == scan.rows.sum() == 107647125
    ns = scan[scan["T"] == 298.15].set_index("n").systems
    assert (len(mol), int(ns.loc[[2, 3, 4]].sum()), scan["T"].nunique()) == (50, 251125, 5)
    p.band(0.22, "MultiThermo-100M")
    for x, txt in [
        (42.5, "50 compounds"),
        (78.65, "251,125 mixtures"),
        (117.0, "5 temperatures"),
        (151.0, "107,647,125 states"),
    ]:
        p.txt(x, 2.39, txt, 7.65, bold=True)
    y = 7.45
    p.title("a", 0.65, y, "Ternary projections")
    p.key(29.25, y, "Base", "s", BLUE)
    p.key(38.88, y, "Added", "o", RED)
    lab = table("layers")
    assert len(lab) == 84 and lab.before.sum() == 6 and set(lab[lab.before == 1].xD) == {0.5}
    np.testing.assert_allclose(lab[["xA", "xB", "xC"]].sum(axis=1), 1)
    layers = lab.groupby("xD").before.agg(["sum", "size"])
    left = p.box("a-projections", 1.25, 10.2, 22.8, 16.52)
    points = np.arange(7)
    left.bar(points, layers["sum"], color=BLUE, width=0.77)
    left.bar(points, layers["size"] - layers["sum"], bottom=layers["sum"], color=RED, width=0.77)
    for t, total in zip(points, layers["size"]):
        left.text(t, total + 0.65, str(total), color=BLACK, fontsize=6.6, ha="center", va="bottom")
    left.set(
        xlim=(-0.59, 6.59),
        ylim=(0, 34),
        xticks=points,
        xticklabels=["0.1", "", "0.3", "", "0.5", "", "0.7"],
        yticks=[],
        xlabel="Removed fraction, " + XD,
    )
    no_y_spine(left)
    wt = pd.read_parquet(source("compositions.parquet", "metadata")).query("n_components==3")
    weights = np.stack(wt.weights)
    vv = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    xy = weights / weights.sum(1)[:, None] @ vv
    assert len(wt) == 109 and wt.is_base.sum() == 36
    grid = p.box("a-grid", 25.12, 9.75, 24.4, 18.88)
    for i in range(3):
        for t in [0.25, 0.5, 0.75]:
            z = t * vv[i] + (1 - t) * np.delete(vv, i, axis=0)
            grid.plot(*z.T, lw=0.48, c=LIGHT, zorder=0)
    grid.plot(*vv[[0, 1, 2, 0]].T, color=INK, lw=0.6)
    for isbase, m, col in [(True, "s", BLUE), (False, "o", RED)]:
        grid.scatter(*xy[wt.is_base == isbase].T, marker=m, color=col, linewidth=0, s=3.04)
    for x, h, k in [(-0.065, 0, "A"), (1.065, 0, "B"), (0.5, 0.94, "C")]:
        grid.text(x, h, k, va="center", ha="center", fontsize=6.55, color=BLACK)
    grid.set(aspect="equal", xlim=(-0.105, 1.105), ylim=(-0.03, 0.99))
    grid.axis("off")
    p.txt(37.25, 30.68, "36 base + 73 added", 6.77, "center")
    p.title("b", 50.25, y, "Base to full grid")
    cov = table("coverage").set_index(["parent_n", "child_n"])
    b = p.box("b", 56.5, 10.65, 16.23, 16.07)
    for yy, pair in zip([2, 1, 0], [(4, 3), (4, 2), (3, 2)]):
        row = cov.loc[pair]
        rate = row.fraction * 100
        assert np.isclose(row.before / row.after, row.fraction)
        b.hlines(yy, rate, 100, lw=1.05, color=LINK)
        b.plot(rate, yy, "o", ms=3.6, mfc="white", mew=0.83, mec=BLUE)
        b.plot(100, yy, "s", ms=3.6, mew=0, color=INK, clip_on=False)
        b.text(
            (rate + 100) / 2,
            yy + 0.175,
            f"{rate:.1f}%",
            va="bottom",
            ha="center",
            color=BLACK,
            fontsize=6.95,
        )
    b.set(
        xlim=(0, 100),
        ylim=(-0.32, 2.81),
        yticks=[2, 1, 0],
        yticklabels=["4→3", "4→2", "3→2"],
        xticks=[0, 50, 100],
        xlabel="Matched (%)",
    )
    no_y_spine(b)
    p.title("c", 75.54, y, "Molar mass")
    c = p.box("c", 83.25, 10.6, 16.52, 16.12)
    c.hist(mol.molecular_weight, bins=np.arange(10, 181, 10), color=BLUE, rwidth=0.89)
    c.set(
        xlim=(8, 181),
        ylim=(0, 12),
        xticks=[20, 90, 160],
        yticks=[0, 4, 8, 12],
        ylabel="Compounds",
        xlabel=r"$M$ (g mol$^{-1}$)",
    )
    p.title("d", 102.2, y, "Most similar pairs")
    p.txt(146.43, y, "Tanimoto", LEGEND, "right")
    d = p.box("d", 133.55, 9.84, 12.64, 19.17)
    pairs = table("pair_similarity")
    assert len(pairs) == 1225 and pairs.tanimoto.is_monotonic_decreasing
    top = pairs.iloc[:8]
    d.hlines(range(8), 0.6, top.tanimoto, color=GRAPHITE, lw=0.9)
    d.plot(top.tanimoto, range(8), "o", color=GRAPHITE, ms=3.2, mew=0, clip_on=False)
    d.set(
        xlim=(0.6, 1.02),
        ylim=(7.55, -0.55),
        yticks=range(8),
        xticks=[0.6, 0.8, 1],
        xticklabels=["0.6", "0.8", "1"],
        yticklabels=[f"{t.compound1} / {t.compound2}" for t in top.itertuples()],
    )
    d.tick_params(axis="y", labelsize=6.45)
    d.grid(axis="x")
    no_y_spine(d)
    p.title("e", 148.3, y, "Binary, 298.15 K")
    f = p.box("e", 157.85, 10.6, 20.58, 16.12)
    comp = original("binary_composition")
    assert len(comp) == 39 and (comp["count"] == 1225).all()
    f.fill_between(comp.x, comp["25%"], comp["75%"], fc=IQR_FILL, lw=0, label="IQR")
    f.plot(comp.x, comp["50%"], color=BLUE, label="Median", lw=1.05)
    f.axhline(0, color=GREY, lw=0.52, zorder=0)
    f.set(
        xlim=(0, 1),
        xticks=[0, 0.5, 1],
        xticklabels=["0", "0.5", "1"],
        ylim=(-0.025, 0.421),
        yticks=[0, 0.15, 0.30],
        yticklabels=["0", "0.15", "0.30"],
        ylabel=GE,
        xlabel=r"Mole fraction, $x_1$",
    )
    f.legend(
        loc="upper left",
        handlelength=0.62,
        fontsize=6.5,
        labelspacing=0.04,
        ncol=2,
        columnspacing=0.32,
    )
    return scan


def temperature_axis(ax):
    ax.set(
        xlim=(267, 369),
        xticks=TEMPS,
        xticklabels=["278.15", "", "318.15", "", "358.15"],
        xlabel="Temperature (K)",
    )


def order_keys(p, y, x):
    for n, off in zip((2, 3, 4), (0, 15.2, 31.65)):
        p.key(x + off, y, ORDER[n], MK[n], MC[n], line=LS[n], fs=6.85)


def properties(p, scan):
    p.band(33.75, "Thermodynamic properties")
    order_keys(p, 35.93, 42.75)
    p.line(100.15, 35.93, 106.9, 35.93, INK, 0.95)
    p.txt(108.05, 35.93, "P5–P95", 6.9)
    p.line(123.7, 35.93, 128.27, 35.93, INK, 4.3)
    p.txt(130.4, 35.93, "IQR", 6.9)
    p.key(146.5, 35.93, "Median (f, h, i)", "o", INK, False, fs=6.9)
    y = 40.97
    p.title("f", 0.65, y, "Excess Gibbs energy, 298.15 K")
    g = p.box("f", 14.30, 43.90, 28.03, 13.34)
    g.axvline(0, ls=(0, (3, 2.2)), lw=0.55, color=GUIDE)
    for n in MC:
        lo, q1, med, q3, hi = scan.loc[(scan.n == n) & (scan["T"] == 298.15), "q"].iloc[0][1:-1]
        yy = 4 - n
        g.hlines(yy, lo, hi, color=MC[n], lw=0.88)
        g.hlines(yy, q1, q3, color=MC[n], lw=5.7)
        g.plot(med, yy, "o", ms=3.05, mew=0, color="white")
    g.set(
        yticks=[2, 1, 0],
        yticklabels=list(ORDER.values()),
        ylim=(-0.48, 2.48),
        xlim=(-0.49, 0.70),
        xticks=[-0.4, 0, 0.4],
        xlabel=GE,
    )
    no_y_spine(g)
    p.title("g", 45.4, y, "Mean excess Gibbs energy")
    h = p.box("g", 56.36, 43.9, 31.02, 13.34)
    for n, col in MC.items():
        subset = scan[scan.n == n].sort_values("T")
        h.plot(
            subset["T"], subset["mean"], marker=MK[n], color=col, mew=0, lw=0.9, ms=3.35, ls=LS[n]
        )
    h.set(ylim=(0.063, 0.155), yticks=[0.08, 0.11, 0.14], ylabel="Mean " + GE)
    temperature_axis(h)
    p.title("h", 90.2, y, "Activity coefficients")
    p.title("i", 135.5, y, "Gibbs energy of mixing")
    props = original("properties")
    for name, left, prop, scale, lab, ylim, ticks in [
        ("h", 99.46, "ln_gamma", 1, LNG, (-1.25, 1.4), [-1, 0, 1]),
        (
            "i",
            146.33,
            "gmix",
            1000,
            r"$\Delta g_{\mathrm{mix}}$ (kJ mol$^{\mathrm{-1}}$)",
            (-4.5, 0.25),
            [-4, -2, 0],
        ),
    ]:
        ax = p.box(name, left, 43.9, 32.21, 13.34)
        for n in MC:
            d = props[(props.n == n) & (props.property == prop)].sort_values("T")
            np.testing.assert_allclose(d["T"], TEMPS)
            lo, q1, med, q3, hi = d[["p05", "p25", "median", "p75", "p95"]].values.T / scale
            x = TEMPS + (n - 3) * 5.18
            ax.vlines(x, lo, hi, color=MC[n], lw=0.8)
            ax.vlines(x, q1, q3, color=MC[n], lw=3.75)
            ax.plot(x, med, "o", ms=2.05, mew=0, mfc="white")
        ax.set(ylabel=lab, ylim=ylim, yticks=ticks)
        ax.axhline(0, color=GREY, lw=0.55, zorder=0)
        temperature_axis(ax)
        if name == "i":
            ax.yaxis.set_label_coords(-0.171, 0.386)


def matched(p):
    p.band(64.05, "Addition of a fourth component")
    p.txt(47.1, 66.23, "921,200 paths", 6.95)
    p.txt(68.9, 66.23, XD, 7.0)
    for x, v, m, c in zip([75.3, 85.5, 95.7], [0.1, 0.4, 0.7], "os^", [BLUE, GRAPHITE, RED]):
        p.key(x, 66.23, str(v), m, c)
    p.key(110.5, 66.23, "Median", "o", INK, True, line="-")
    p.key(130.9, 66.23, "P90", "o", INK, False, line="--")
    p.txt(178.8, 66.23, "A : B : C = 1 : 1 : 1", 6.95, "right")
    y = 71.29
    p.title("j", 0.65, y, "Response by temperature and fraction")
    vals = table("matched/summary")
    assert len(vals) == 15 and (vals.n == 2763600).all() and vals.n.sum() == 41454000
    ax = p.box("j", 11.56, 74.45, 44.8, 25.43)
    ax.set(
        xlim=(271, 365),
        yscale="log",
        ylim=(0.029, 1.95),
        xticks=TEMPS,
        xticklabels=[f"{v:.2f}" for v in TEMPS],
        xlabel="Temperature (K)",
        yticks=[0.03, 0.1, 0.3, 1],
        yticklabels=["0.03", "0.1", "0.3", "1"],
        ylabel="Absolute change, " + DELTA,
    )
    plain(ax)
    ax.grid(axis="y", lw=0.44)
    for (xd, v), c, m in zip(vals.groupby("x_D"), [BLUE, GRAPHITE, RED], "os^", strict=True):
        s = v.sort_values("T")
        np.testing.assert_allclose(s["T"], TEMPS)
        for stat, style, face in [("median", "-", c), ("p90", (0, (2.55, 1.6)), "white")]:
            ax.plot(
                s["T"],
                s[stat],
                marker=m,
                ms=2.5 if xd < 0.7 else 2.94,
                mec=c,
                mfc=face,
                mew=0.60,
                lw=0.90,
                color=c,
                ls=style,
            )
    p.title("k", 59.85, y, "Chloroform addition, 298.15 K")
    ex = table("matched/examples").query("T==298.15")
    z = p.box("k", 68.18, 74.45, 40.4, 25.43)
    assert set(ex.component) == {"NMP", "Cyclohexane", "Methylcyclohexane"}
    for key, s in ex.groupby("component"):
        col, m, sz = {
            "NMP": (RED, "^", 3.7),
            "Cyclohexane": (GRAPHITE, "o", 3.2),
            "Methylcyclohexane": (BLUE, "s", 5.1),
        }[key]
        z.plot(
            s.x_D,
            s.delta,
            color=col,
            marker=m,
            ms=sz,
            mew=0.6,
            mfc="none" if m == "s" else col,
            ls="--" if m == "s" else "-",
            lw=0.83,
        )
    z.set(
        xlim=(-0.035, 0.76),
        ylim=(-8, 1.4),
        yticks=[0, -2, -4, -6, -8],
        xticks=[0, 0.1, 0.4, 0.7],
        xticklabels=["0", "0.1", "0.4", "0.7"],
        ylabel=r"Signed change, $\Delta\ln\gamma_i$",
        xlabel="Chloroform mole fraction",
    )
    p.key(69.85, 89.76, "Cyclohexane", "o", GRAPHITE)
    p.key(69.85, 93.48, "Methylcyclohexane", "s", BLUE, False)
    p.key(69.85, 97.2, "NMP", "^", RED)
    p.title("l", 111.92, y, "Median " + DELTA + " by added class, 298.15 K")
    cls = table("matched/classes")
    g = cls[cls["T"] == 298.15].pivot(
        index=["functional_group", "n_molecules"], columns="x_D", values="median"
    )
    g = g.sort_values(by=0.7, ascending=False)
    assert g.shape == (14, 3) and sum(g.index.get_level_values(1)) == 50
    heat = p.box("l", 111.92, 73.11, 67.48, 33.76)
    heat.set(xlim=(0, 62.8), ylim=(15.03, 0))
    heat.axis("off")
    for i, ((lab, num), row) in enumerate(g.iterrows()):
        y = 1 + i
        heat.text(0.3, y + 0.567, lab.capitalize(), va="center", fontsize=6.58)
        heat.text(16.4, y + 0.567, str(num), va="center", ha="center", fontsize=CELL, color=BLACK)
        for j, v in enumerate(row):
            cc = BLUES(HEAT_MIN + (HEAT_MAX - HEAT_MIN) * (v / 1.2) ** 0.74)
            heat.add_patch(
                Rectangle((19.25 + j * 14.51, y + 0.015), 14.30, 0.946, fc=cc, ec="none")
            )
            heat.text(
                26.4 + j * 14.51,
                y + 0.567,
                f"{v:.3f}",
                color=BLACK,
                ha="center",
                va="center",
                fontsize=CELL,
            )
    for xx, label in zip(
        [0.3, 16.4, 26.4, 40.91, 55.42], ["Class", "n", XD + " = 0.1", XD + " = 0.4", XD + " = 0.7"]
    ):
        heat.text(
            xx,
            0.443,
            label,
            ha="left" if xx == 0.3 else "center",
            va="center",
            weight="bold",
            fontsize=6.95,
        )


def consistency(p):
    p.band(107.34, "Numerical consistency and interpolation")
    order_keys(p, 109.51, 57.6)
    p.key(113.35, 109.51, "Median", "o", INK)
    p.key(127.95, 109.51, "Mean (o)", "s", INK)
    p.key(143.78, 109.51, "P95", "D", INK, False)
    p.key(155.0, 109.51, "Maximum (m)", "|", INK)
    y = 114.40
    p.title("m", 0.65, y, "Gibbs–Duhem")
    gd = original("gd")
    assert len(gd) == 13000 and gd.drop_duplicates(["T", "ids", "enriched"]).shape[0] == 6000
    o = p.box("m", 7.45, 117.20, 19.2, 13.74)
    for n, col in MC.items():
        q = gd.loc[gd.n == n, "fine"].quantile([0.5, 0.95, 1]).values
        y0 = 4 - n
        o.hlines(y0, q[0], q[-1], color=col, lw=0.9)
        for xx, mark, fc in zip(q, ["o", "D", "|"], [col, "white", col]):
            o.plot(xx, y0, mark, ms=4.5 if mark == "|" else 3.8, mec=col, mew=0.85, mfc=fc)
    o.set(
        xscale="log",
        xlim=(4.5e-7, 4.3e-5),
        ylim=(-0.5, 2.5),
        yticks=[2, 1, 0],
        yticklabels=["n = 2", "n = 3", "n = 4"],
        xticks=[1e-6, 1e-5],
        xlabel="Absolute residual",
    )
    o.grid(axis="x")
    plain(o)
    no_y_spine(o)
    p.title("n", 28.15, y, "Dilution limit")
    m = p.box("n", 39.43, 117.20, 19.35, 13.74)
    lim = table("limits_expanded")
    assert len(lim) == 4500
    for n, g in lim.groupby("n"):
        yvals = g[["r1e-2", "r1e-4", "r1e-6"]].median()
        m.plot(
            [1e-2, 1e-4, 1e-6],
            yvals,
            marker=MK[n],
            color=MC[n],
            lw=0.88,
            ms=3.67,
            mew=0.51,
            mec="white",
            ls=LS[n],
        )
    m.set(
        xscale="log",
        yscale="log",
        xlim=(2.4e-2, 4.8e-7),
        ylim=(2.5e-13, 0.028),
        xticks=[1e-2, 1e-4, 1e-6],
        yticks=[1e-3, 1e-6, 1e-9, 1e-12],
        ylabel=r"Max $|\Delta\ln\gamma_i|$",
        xlabel=r"Dilution ratio, $r$",
    )
    plain(m)
    p.title("o", 61.74, y, "Interpolation error distributions")
    vals = table("interpolation/summary").query('group=="all"').set_index(["test", "n"])
    ec = table("interpolation/ecdf")
    assert (
        vals.loc["projection"].states.sum() == 7276500
        and vals.loc["interior"].states.sum() == 15000
    )
    for left, tag, label in [(69.5, "projection", "Held-out"), (91.37, "interior", "Interior")]:
        a = p.box("o-" + tag, left, 117.20, 19.07, 13.74)
        for n, g in ec[ec.test == tag].groupby("n"):
            row = vals.loc[tag, n]
            np.testing.assert_allclose(np.interp([0.50, 0.95], g.p, g.error), [row.p50, row.p95])
            a.plot(g.error, g.p, color=MC[n], ls=LS[n], lw=0.89)
            # Use the tabulated MAE as the horizontal coordinate. Its percentile is interpolated.
            for u, prob, m, fc, mec in [
                (row.p50, 0.50, "o", MC[n], "white"),
                (row.mae, np.interp(row.mae, g.error, g.p), "s", INK, "white"),
                (row.p95, 0.95, "D", "white", MC[n]),
            ]:
                a.plot(
                    u,
                    prob,
                    m,
                    ms=2.95 if m != "D" else 2.5,
                    mfc=fc,
                    mec=mec,
                    mew=0.45 if m != "D" else 0.65,
                    zorder=5,
                )
        a.set(
            xlim=(8e-7, 0.24),
            xscale="log",
            ylim=(-0.04, 1.12),
            yticks=[0, 0.5, 1],
            yticklabels=["0", "0.5", "1"],
            xticks=[1e-6, 1e-4, 1e-2],
            xlabel="Abs. error in " + LNG,
        )
        if tag == "projection":
            a.set_ylabel("CDF")
        else:
            a.tick_params(labelleft=False)
        note(a, 0.032, 0.97, label, size=6.4)
        plain(a)
    p.title("p", 112.42, y, "Paired MAE")
    pairs = table("interpolation/paired_interior")
    r = p.box("p", 122.2, 117.20, 19.35, 13.74)
    ticks = [1e-7, 1e-5, 1e-3]
    r.set(
        xscale="log",
        yscale="log",
        xlim=(1e-8, 0.03),
        ylim=(1e-8, 0.03),
        xticks=ticks,
        yticks=ticks,
        xlabel="Base grid",
        ylabel="Final grid",
    )
    r.plot([1e-8, 0.03], [1e-8, 0.03], ls=(0, (3, 1.5)), c=GREY, lw=0.65)
    for n, g in pairs.groupby("n"):
        assert len(g) == 500 and (g.mae_base > g.mae_release).all()
        r.scatter(g.mae_base, g.mae_release, s=2.9, lw=0, c=MC[n], marker=MK[n], alpha=0.52)
        change = 100 * (1 - g.mae_release.mean() / g.mae_base.mean())
        label_y = 0.293 - 0.185 * (n - 2)
        r.plot(
            0.536, label_y, MK[n], ms=3.7, mew=0.45, mec="white", color=MC[n], transform=r.transAxes
        )
        note(r, 0.987, label_y, f"−{change:.1f}%", ha="right", va="center", size=6.45)
    plain(r)
    p.title("q", 144.5, y, "37 ternary tie lines")
    grid = table("interpolation/grid_lle_compare")
    assert len(grid) == 37 and grid.ids.nunique() == 5
    t = p.box("q", 154.23, 117.20, 24.1, 13.74)
    t.axhline(0, color=GREY, lw=0.55, ls=(0, (3, 2)), zorder=0)
    for (_, g), mark in zip(grid.groupby("ids"), ["o", "s", "^", "D", "v"], strict=True):
        t.scatter(
            g.model,
            (g.grid_helmert - g.model) * 1000,
            c=GRAPHITE,
            s=10,
            marker=mark,
            ec="white",
            lw=0.5,
        )
    t.set(
        xlim=(0, 0.61),
        ylim=(-2.45, 4.15),
        xticks=[0, 0.2, 0.4, 0.6],
        xticklabels=["0", "0.2", "0.4", "0.6"],
        yticks=[-2, 0, 2, 4],
        xlabel="Direct " + LLE,
        ylabel=r"$\Delta D_{\mathrm{LLE}}\times10^3$",
    )
    note(
        t, 0.98, 0.96, f"MAE {abs(grid.grid_helmert - grid.model).mean():.6f}", ha="right", size=6.7
    )


SOLVENT = {
    "(34, 1, 4)": ("Oct / Ac", BLUE, "o"),
    "(34, 1, 42)": ("Oct / ACN", RED, "s"),
    "(37, 1, 4)": ("Tol / Ac", BLUE, "^"),
    "(37, 1, 42)": ("Tol / ACN", RED, "D"),
}


def activities(p):
    p.band(138.3, "Experimental comparisons")
    p.txt(39.6, 140.48, "r", 7.16, bold=True)
    p.key(42.6, 140.48, "MeOH", "o", BLUE)
    p.key(53.6, 140.48, "EtOH", "^", RED)
    p.txt(65.05, 140.48, "s", 7.16, bold=True)
    p.key(68.1, 140.48, "Single (454)", "o", GREY)
    p.key(85.0, 140.48, "Mixed (42)", "D", RED)
    p.txt(102.30, 140.48, "u, v", 7.16, bold=True)
    p.key(108.55, 140.48, "COSMO-RS", "o", BLUE, line="-")
    p.key(129.1, 140.48, "UNIFAC", "s", RED, line="--")
    p.key(146.0, 140.48, "Ideal", "^", GREY, line=":")
    p.line(159.55, 140.48, 163.95, 140.48, INK, 1.55)
    p.txt(165.0, 140.48, "P5–P95 (u)", 6.77)
    y = 145.55
    p.title("r", 0.61, y, "Water activity")
    wa = original("experiments/water_activity")
    u = p.box("r", 9.56, 148.30, 14.5, 14.5)
    aw = r"$a_{\mathrm{w}}$"
    u.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
        xticklabels=["0", "0.5", "1"],
        yticklabels=["0", "0.5", "1"],
        xlabel="Measured " + aw,
        ylabel="Predicted " + aw,
    )
    u.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=0.6, color=GREY, zorder=0)
    for label, c, m in [("Methanol", BLUE, "o"), ("Ethanol", RED, "^")]:
        g = wa[wa.alcohol == label]
        u.scatter(
            g.observed,
            g.predicted,
            marker=m,
            color=c,
            s=10,
            ec="white",
            lw=0.5,
            label="MeOH" if label == "Methanol" else "EtOH",
        )
    note(u, 0.04, 0.96, f"n = {len(wa)}", size=6.55)
    idac = original("experiments/thermoml")
    assert len(wa) == 31 and len(idac) == 496 and idac.limit.all()
    p.title("s", 26.9, y, "Infinite dilution")
    lng_inf = r"$\ln\gamma_i^\infty$"
    v = p.box("s", 36.58, 148.30, 14.5, 14.5)
    ticks = [-4, 0, 4, 8, 12]
    v.set(
        xlim=(-4, 12),
        ylim=(-4, 12),
        xticks=ticks,
        yticks=ticks,
        xlabel="Measured " + lng_inf,
        ylabel="Predicted " + lng_inf,
    )
    v.tick_params(axis="y", pad=3.0)
    v.plot([-4, 12], [-4, 12], ls=(0, (3, 2)), lw=0.6, color=GREY, zorder=0)
    for n in (2, 3):
        data = idac[idac.n == n]
        assert len(data) == {2: 454, 3: 42}[n]
        if n == 2:
            v.scatter(data.exp, data.calc, c=GREY, s=4.8, alpha=0.42, lw=0)
        else:
            v.scatter(
                data.exp, data.calc, marker="D", s=6.6, c=RED, ec="white", lw=0.26, alpha=0.93
            )
    p.title("t", 54.8, y, "Mixed-solvent bias")
    p.txt(90.70, y, "Mean", 6.86, "center")
    w = p.box("t", 66.37, 148.30, 19.12, 14.5)
    w.axvline(0, color=GREY, ls=(0, (3, 2)), lw=0.62, zorder=0)
    w.axhline(1.6, color=LIGHT, lw=0.5, zorder=0)
    positions = [3.15, 2.17, 1, 0]
    for j, (key, (lab, col, m)) in enumerate(SOLVENT.items()):
        v = idac[(idac.n == 3) & (idac.ids == key)]
        err = v.error.to_numpy()
        np.testing.assert_allclose(err, v.calc - v.exp, atol=1e-14)
        row = positions[j]
        jitter = np.random.default_rng(431 + j).permutation(np.linspace(-0.256, 0.256, len(err)))
        w.scatter(err, row + jitter, s=11.8, c=col, marker=m, lw=0.5, ec="white", alpha=0.7)
        w.plot(err.mean(), row, "D", ms=4.3, mfc=BLACK, mec="white", mew=0.55, zorder=3)
        w.text(
            1.265,
            row,
            f"{err.mean():+.3f}",
            transform=w.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=6.75,
        )
    w.set(
        xlim=(-0.78, 2.47),
        xticks=[0, 1, 2],
        ylim=(-0.51, 3.67),
        yticks=positions,
        yticklabels=[v[0] for v in SOLVENT.values()],
        xlabel="Bias in " + lng_inf,
    )
    no_y_spine(w)


def phase_equilibrium(p):
    yy = 145.55
    p.title("u", 97.16, yy, "Tie-line residual distributions")
    p.title("v", 146.65, yy, "Quaternary medians")
    for n, left in [(3, 104.7), (4, 125.88)]:
        data = table(f"experiments/unifac{n}")
        assert len(data) == {3: 1923, 4: 92}[n] and data.ids.nunique() == {3: 117, 4: 5}[n]
        assert data.unifac.notna().all()
        y = p.box("u" + str(n - 2), left, 148.3, 18.05, 14.5)
        for label, c, style in [("cosmo", BLUE, "-"), ("unifac", RED, "--"), ("ideal", GREY, ":")]:
            a = np.sort(data[label])
            lo, med, hi = np.quantile(a, [0.05, 0.5, 0.95])
            xvals = np.r_[0.003, a, 11]
            probs = np.r_[0, np.arange(1, len(a) + 1) / len(a), 1]
            y.step(xvals, probs, where="post", color=c, lw=0.50, ls=style, alpha=0.64)
            (central,) = y.step(xvals, probs, where="post", color=c, lw=1.14, ls=style)
            central.set_clip_path(Rectangle((lo, 0), hi - lo, 1, transform=y.transData))
            sym, size = {"cosmo": ("o", 2.03), "unifac": ("s", 1.98), "ideal": ("^", 2.72)}[label]
            y.plot(med, 0.5, marker=sym, ms=size, mfc="white", mec=c, mew=0.57, zorder=5)
        y.set(
            xscale="log",
            xlim=(0.003, 11),
            ylim=(-0.038, 1.084),
            yticks=[0, 0.5, 1],
            yticklabels=["0", "0.5", "1"],
            xticks=[0.01, 0.1, 1, 10],
            xticklabels=["0.01", "0.1", "1", "10"],
            xlabel=LLE,
        )
        plain(y)
        if n == 3:
            y.set_ylabel("CDF")
        else:
            y.tick_params(labelleft=False)
        note(y, 0.045, 0.96, f"n = {n}\n{len(data):,}\nlines", size=6.52, linespacing=1.03)
    z = p.box("v", 158.27, 148.3, 19.58, 14.5)
    labs = []
    assert (data.n == 4).all()
    for row, ((doi, table_id), s) in enumerate(data.groupby(["doi", "block"])):
        year = "1992" if doi == "10.1021/je00006a038" else "1993"
        labs.append(f"{year}, {table_id}")
        values = s[["cosmo", "unifac"]].median()
        z.hlines(row, *values.values, color=GREY, lw=0.8)
        z.plot(values.cosmo, row, "o", color=BLUE, mew=0, ms=3.75)
        z.plot(values.unifac, row, "s", color=RED, mew=0, ms=3.65)
    assert len(labs) == 5
    z.set(
        xlim=(0, 0.31),
        xticks=[0, 0.1, 0.2, 0.3],
        xticklabels=["0", "0.1", "0.2", "0.3"],
        ylim=(4.52, -0.52),
        yticks=range(5),
        yticklabels=labs,
        xlabel="Median " + LLE,
    )
    z.grid(axis="x")
    no_y_spine(z)


def experiments(p):
    activities(p)
    phase_equilibrium(p)


def build():
    p = Sheet()
    scan = chemistry(p)
    properties(p, scan)
    matched(p)
    consistency(p)
    experiments(p)
    return p


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--section", type=int, choices=range(1, 6))
    parser.add_argument("--recalculated", action="store_true", help="Draw from recalculated tables")
    parser.add_argument("--proof", type=Path, default=OUT / "proof.png")
    global TABLES
    args = parser.parse_args()
    TABLES = RESULTS if args.recalculated else REFERENCE
    # Apply the larger index scale consistently to labels and scientific ticks.
    previous = _mathtext.SHRINK_FACTOR
    try:
        with mpl.rc_context(STYLE):
            _mathtext.SHRINK_FACTOR = SUBSCRIPT_SCALE
            plate = build()
            plate.save(args)

    finally:
        _mathtext.SHRINK_FACTOR = previous


if __name__ == "__main__":
    main()
