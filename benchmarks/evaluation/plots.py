"""Paper figures computed exclusively from released summaries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.common import RESULTS, SPLITS

FIG = RESULTS / "figures"
FIG.mkdir(exist_ok=True)
INK, BLUE, ORANGE, GREEN, PLUM = "#183344", "#276599", "#C45629", "#16806C", "#86629D"
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 13,
        "pdf.fonttype": 42,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def panel(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE4EB", lw=0.65)
    ax.tick_params(length=0, pad=5)
    ax.set_ylabel(ylabel)


def export(fig, name):
    fig.tight_layout(w_pad=2.0, pad=1.4)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def projection(tab):
    cov = pd.read_csv(SPLITS / "coverage.csv")
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.6))
    panel(ax[0], "a   Base-grid coverage", "Exact matches (%)")
    for dx, data, label, color in [
        (-0.18, cov.hits / cov.total, "Mappings", BLUE),
        (0.18, cov.complete / cov.parents, "Complete parents", GREEN),
    ]:
        bars = ax[0].bar(np.arange(3) + dx, 100 * data, 0.33, color=color, label=label)
        ax[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax[0].set_xticks(range(3), ["T → B", "Q → B", "Q → T"])
    ax[0].set_ylim(0, 78)
    ax[0].legend(frameon=False, loc="upper left", fontsize=8)
    panel(ax[1], "b   Hidden compositions", r"MAE of $g^{\mathrm{E}}/RT$")
    methods = ["nearest", "linear", "cubic", "rbf"]
    for n, color in [(2, BLUE), (3, ORANGE)]:
        values = tab.loc[[f"B1/recover{n}_{k}" for k in methods]]
        ax[1].plot(
            range(4),
            values.f,
            "o-",
            color=color,
            label="Binary" if n == 2 else "Ternary",
        )
        ax[1].scatter(range(4), values.f_p95, marker="^", color=color, s=24)
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-5, 0.12)
    ax[1].set_xticks(range(4), ["Nearest", "Linear", "Cubic", "RBF"])
    ax[1].set_ylabel(r"$g^{\mathrm{E}}/RT$ error")
    ax[1].legend(
        frameon=False,
        fontsize=8,
        loc="lower left",
        title="● Mean    ▲ P95",
        title_fontsize=8,
    )
    panel(ax[2], "c   Kohler error change", r"Linear MAE − exact MAE ($\times 10^{-4}$)")
    ax[2].axhline(0, color=INK, lw=0.85)
    for n, color in [(3, BLUE), (4, ORANGE)]:
        t = pd.read_csv(RESULTS / f"B1/parent{n}.csv").query("method=='linear'")
        pos = np.arange(2) + 0.18 * (2 * n - 7)
        ax[2].errorbar(
            pos,
            t.G * 1e4,
            yerr=np.stack([t.G - t.lo, t.hi - t.G]) * 1e4,
            fmt="o",
            capsize=4,
            color=color,
            label="Ternary" if n == 3 else "Quaternary",
        )
    ax[2].set_xlim(-0.5, 1.5)
    ax[2].set_ylim(-2.2, 0.2)
    ax[2].set_xticks([0, 1], ["All parents", "Missing ≥1 pair"])
    ax[2].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.89))
    export(fig, "A_projection")


def generalization(tab):
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.6))
    keys = ["kohler", "rk3", "nrtl", "sets_B", "graph_B"]
    panel(ax[0], "a   Binary source", r"System MAE of $\ln\gamma_i$")
    for n, color in [(3, BLUE), (4, ORANGE)]:
        vals = tab.loc[[f"B2/{k}_{n}" for k in keys]]
        pos = np.arange(len(vals)) + 0.18 * (2 * n - 7)
        ax[0].bar(
            pos,
            vals.ell,
            0.33,
            color=color,
            label="Ternary" if n == 3 else "Quaternary",
        )
        ax[0].errorbar(
            pos[-2:],
            vals.ell.iloc[-2:],
            yerr=vals.ell_sd.iloc[-2:],
            fmt="none",
            color=INK,
            capsize=3,
        )
    ax[0].legend(frameon=False, loc="upper left", fontsize=8)
    ax[0].set_xticks(range(5), ["Kohler", "RK3", "NRTL", "Sets", "GNN"])
    panel(ax[1], "b   Matched training budget", r"Quaternary MAE of $\ln\gamma_i$")
    vals = tab.loc[[f"B2/sets_equal{k}_4" for k in ["B", "T", "BT"]]]
    ax[1].bar(
        range(3),
        vals.ell,
        0.6,
        color=[BLUE, GREEN, ORANGE],
        yerr=vals.ell_sd,
        capsize=4,
        ecolor=INK,
    )
    ax[1].set_xticks(range(3), ["B", "T", "B + T"])
    ax[1].set_xlabel("238,875 states per source")
    panel(ax[2], "c   Temperature holdout", r"Quaternary MAE of $\ln\gamma_i$")
    for t, label, color in [
        (1, "278.15 K", BLUE),
        (2, "318.15 K", GREEN),
        (4, "358.15 K", ORANGE),
    ]:
        vals = tab.loc[
            [f"B5/order4_t{t}_{k}" for k in ("nearest", "local", "linear", "inverse", "quadratic")]
        ]
        ax[2].plot(range(5), vals.ell, "o-", label=label, color=color, markersize=4)
    ax[2].set_yscale("log")
    ax[2].set_xticks(range(5), ["Nearest", "Local", "T", "1/T", "Quad."])
    ax[2].legend(frameon=False, loc="lower left", fontsize=8)
    export(fig, "cross_order")


def efficiency(tab):
    budget = tab[tab.index.str.startswith("B3/")].copy()
    if not all(f"B3/transfer_100_{src}" in tab.index for src in ("scratch", "B", "T", "BT")):
        return
    fig, ax = plt.subplots(1, 3, figsize=(12.8, 3.6))
    panel(ax[0], "a   Initialization", r"MAE of $\ln\gamma_i$")
    for src, color in zip(("scratch", "B", "T", "BT"), (INK, BLUE, ORANGE, GREEN)):
        frame = budget.loc[
            budget.index.str.startswith("B3/transfer_") & budget.index.str.endswith("_" + src)
        ]
        scale = np.array([int(key.split("_")[1]) for key in frame.index])
        idx = scale.argsort()
        ax[0].errorbar(
            scale[idx],
            frame.ell.iloc[idx],
            yerr=frame.ell_sd.iloc[idx],
            fmt="o-",
            color=color,
            markersize=4,
            capsize=2,
            label=src,
        )
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Quaternary systems (%)")
    ax[0].legend(frameon=False, fontsize=8)
    panel(ax[1], "b   Training scale", r"MAE of $\ln\gamma_i$")
    frame = budget.loc[
        budget.index.str.startswith("B3/scale_") | (budget.index == "B3/transfer_100_scratch")
    ]
    scale = np.array([int(k.split("_")[1]) if "scale" in k else 77380800 for k in frame.index])
    idx = scale.argsort()
    ax[1].errorbar(
        scale[idx],
        frame.ell.iloc[idx],
        yerr=frame.ell_sd.iloc[idx],
        fmt="o-",
        color=BLUE,
        capsize=3,
    )
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Quaternary states")
    panel(ax[2], "c   Sampling allocation", r"MAE of $\ln\gamma_i$")
    for total, color in [(420000, BLUE), (4200000, ORANGE)]:
        keys = [f"B3/density_{total}_{m}" for m in (7, 21, 84)]
        if not all(k in budget.index for k in keys):
            plt.close(fig)
            return
        frame = budget.loc[keys]
        ax[2].errorbar(
            range(3),
            frame.ell,
            yerr=frame.ell_sd,
            fmt="o-",
            color=color,
            capsize=3,
            label=f"{total:,}",
        )
    ax[2].set_xticks(range(3), ["7", "21", "84"])
    ax[2].set_xlabel("Compositions per system")
    ax[2].legend(frameon=False, fontsize=8)
    export(fig, "B_efficiency")
