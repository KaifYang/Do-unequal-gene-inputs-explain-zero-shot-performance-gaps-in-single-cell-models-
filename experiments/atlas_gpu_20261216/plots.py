"""Vector figures for the paired contrasts, token limits and identity intervention."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd
from common import R, SEEDS, MODELS, N, SIZES, KEY, CFG
TITLE={'pbmc12':'PBMC 12K','pbmc95':'PBMC 95K','immune':'IMMUNE','tabula':'TABULA SAPIENS'}[KEY]
SCOPE=f'10 DRAWS OF {round(N*.1):,} CELLS' if CFG['draws'] else f'{N:,} CELLS' 

INK = "#172e42"
BLUE = "#225BA1"
TEAL = "#007966"
ORANGE = "#be5216"
SUB = "#456072"
GRAY = "#e0e6eb"
COLORS = {"Expression": INK, "scGPT": TEAL, "Geneformer": ORANGE}
MARKERS = {"Expression": "o", "scGPT": "s", "Geneformer": "^"}
NAMES = {"Expression": "Direct expression", "scGPT": "scGPT-human", "Geneformer": "Geneformer V1"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.edgecolor": GRAY,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlepad": 14,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
    }
)


def frame(count, title, caption, w=12, h=5.1):
    f = plt.figure(figsize=(w, h), facecolor="white")
    f.text(
        0.04,
        0.93,
        f"{TITLE}    /    FIGURE {count:02d}     •     {SCOPE}",
        color=TEAL,
        fontsize=9,
        weight="bold",
    )
    f.text(0.04, 0.845, title, fontsize=17, weight="bold")
    f.text(0.04, 0.043, caption, fontsize=9, color=SUB)
    return f


def finish(f, name):
    for ext in ("pdf", "png"):
        f.savefig(R / f"{name}.{ext}", facecolor="white", dpi=200)
    plt.close(f)


def method_legend(f, y):
    handles = [
        Line2D([0], [0], lw=2, marker=MARKERS[m], color=c, label=NAMES[m], markersize=6)
        for m, c in COLORS.items()
    ]
    f.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(0.5, y), fontsize=10)


def paired():
    d = pd.read_csv(R / "paired_contrasts.csv").query(
        "selection=='optimized' and representation=='original'"
    )
    f = frame(
        1,
        "Which method gains more from selecting 1,000 HVGs?",
        "Points average five seeds and all evaluation cohorts. D equals the expression gain minus the model gain. Diamonds show the mean across five draws.",
        h=5.35,
    )
    a, b = f.subplots(1, 2, gridspec_kw={"width_ratios": [1.23, 1]})
    f.subplots_adjust(left=0.08, right=0.96, bottom=0.225, top=0.665, wspace=0.28)
    method_legend(f, 0.763)
    a.set_title("A    AvgBIO on each gene panel", loc="left")
    b.set_title("B    Paired difference in gains", loc="left")
    for ax in (a, b):
        ax.grid(axis="y", color=GRAY, lw=0.9)
    for i, m in enumerate(COLORS):
        sub = d[d.model == (MODELS[0] if i == 0 else m)].set_index("draw").loc[SEEDS]
        key = "model" if i else "expression"
        x = np.arange(5) + 0.86 + 0.14 * i
        vals = sub[key + "_random"].to_numpy()
        core = sub[key + "_hvg"].iloc[0]
        a.hlines(core, -0.18, 5.35, color=COLORS[m], lw=1, alpha=0.62, linestyle="--")
        a.scatter([0], [core], s=55, marker=MARKERS[m], color=COLORS[m], zorder=4)
        a.scatter(x, vals, s=35, marker=MARKERS[m], color=COLORS[m], zorder=4)
        if i:
            offset = (i - 1.5) * 0.23
            b.scatter(np.arange(5) + offset, sub.D, marker=MARKERS[m], s=43, c=COLORS[m], zorder=4)
            b.errorbar(
                5.25 + offset,
                sub.D.mean(),
                yerr=sub.D.std(ddof=1),
                fmt="D",
                capsize=4,
                ms=6,
                color=COLORS[m],
                lw=1.6,
                zorder=4,
            )
    a.axvline(0.48, color=GRAY)
    a.set_xticks(range(6), ["HVGs"] + list(map(str, SEEDS)))
    a.set_ylabel("AvgBIO")
    a.set_xlabel("HVG reference and matched panel seed", labelpad=8)
    a.set_xlim(-0.35, 5.38)
    a.margins(y=0.18)
    b.axhline(0, lw=1.1, color=SUB)
    b.axvline(4.63, lw=0.9, color=GRAY)
    b.set_xticks([0, 1, 2, 3, 4, 5.25], [*map(str, SEEDS), "Mean"])
    b.set_xlabel("Paired panel seed and mean ± sample SD", labelpad=8)
    b.set_ylabel("D   (positive favors expression)")
    b.set_xlim(-0.4, 5.7)
    b.margins(y=0.17)
    finish(f, "figure1_paired")


def sweep():
    df = pd.read_csv(R / "sweep.csv")
    f = frame(
        2,
        "Cell-type separation and token use as the gene panel grows",
        "The x-axis in B counts expressed genes for direct expression and retained gene tokens for each model. CLS and padding are excluded.",
        w=12.8,
        h=5.35,
    )
    a, b, c = f.subplots(1, 3)
    f.subplots_adjust(left=0.069, right=0.97, bottom=0.225, top=0.665, wspace=0.30)
    method_legend(f, 0.763)
    for ax, title in zip(
        [a, b, c],
        ["A    Candidate genes", "B    Retained genes per cell", "C    Sampled or truncated cells"],
    ):
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.grid(axis="y", color=GRAY, lw=0.9)
    for m, color in COLORS.items():
        g = df[df.method == m].sort_values("genes")
        style = dict(color=color, marker=MARKERS[m], lw=2, ms=5)
        a.plot(g.genes, g.avg_bio, **style)
        b.plot(g.retained_p50, g.avg_bio, **style)
        if m != "Expression":
            c.plot(g.genes, g.clipped_fraction, **style)
            y = g.clipped_fraction.iloc[-1]
            c.annotate(
                f"{100 * y:.2f}%",
                (max(SIZES), y),
                xytext=(-1, 10),
                textcoords="offset points",
                ha="right",
                color=color,
                weight="bold",
            )
    a.set_ylabel("AvgBIO")
    for ax in (a, b):
        ax.set_ylim(df.avg_bio.min() - 0.05, df.avg_bio.max() + 0.055)
        ax.yaxis.set_major_locator(MaxNLocator(6))
    b.xaxis.set_major_locator(MaxNLocator(5))
    b.set_xlabel("Median retained per cell", labelpad=8)
    for ax in (a, c):
        ax.set_xticks(SIZES, [f"{k/1000:g}" for k in SIZES])
        ax.set_xlim(300, max(SIZES)+300)
        ax.set_xlabel("Candidate genes (thousands)", labelpad=8)
        ax.tick_params(axis="x", labelsize=9)
    c.set_ylim(-0.004, max(0.01,max(df.clipped_fraction)*1.4))
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    finish(f, "figure2_sweep")


def extension():
    d = pd.read_csv(R / "extensions.csv").query("selection=='optimized'")
    f = frame(
        3,
        "Do the next 1,000 HVGs help more than matched additions?",
        "Dots are the five random extensions. Diamonds are the next 1,000 HVGs. Each change uses the same top-1,000 core as the reference.",
        h=4.65,
    )
    ax = f.subplots()
    f.subplots_adjust(left=0.2, right=0.92, bottom=0.235, top=0.745)
    ax.axvline(0, color=SUB, lw=1)
    ax.grid(axis="x", color=GRAY, lw=0.8)
    for i, m in enumerate(COLORS):
        g = d[d.method == m]
        ax.scatter(
            g.random_gain, i + np.linspace(-0.19, 0.19, len(g)), color=COLORS[m], s=35, alpha=0.65
        )
        val = g.hvg_gain.iloc[0]
        ax.scatter(val, i, s=76, marker="D", color=COLORS[m], edgecolor="white", zorder=5)
        ax.annotate(
            f"{val:+.3f}",
            (val, i),
            xytext=(10, -3),
            textcoords="offset points",
            weight="bold",
            color=COLORS[m],
        )
    ax.set_yticks([0, 1, 2], [NAMES[m] for m in COLORS])
    ax.set_ylim(2.45, -0.45)
    ax.margins(x=0.18)
    ax.set_xlabel("Change in AvgBIO from the common core", labelpad=9)
    finish(f, "figure3_extensions")


if __name__ == "__main__":
    paired()
    sweep()
    extension()
