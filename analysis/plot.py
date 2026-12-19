"""Figures for the report (static PNGs).

    python -m analysis.plot curves  results/exp1_reproduce --out figures/fig1_curves.png
    python -m analysis.plot curves  results/exp2_factorial --metric weight_norm --out figures/fig_norm.png
    python -m analysis.plot strip   results/exp2_factorial --x weight_decay --out figures/fig2_factorial.png
    python -m analysis.plot line    results/exp4_fraction  --x train_frac --style weight_decay --out figures/fig4_fraction.png
    python -m analysis.plot strip   results/exp5_operations --x task --out figures/fig5_operations.png
    python -m analysis.plot heatmap results/exp5b_grokfast_hparams --x lamb --y alpha --out figures/fig6_hparams.png
    python -m analysis.plot ranked  results/exp3_tuning --out figures/fig3_tuning.png

"Steps" = steps until validation accuracy first reaches 95% (--metric to
change). Runs that never grokked are drawn as hollow triangles at the step
budget, never silently dropped. Colour always follows the method (label),
in a fixed order: baselines first.
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .common import grok_steps, label_order, load, median_or_censored  # noqa: E402

# Validated categorical palette (light surface), fixed order; text never wears series colours.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STYLES = ["-", "--", ":", "-."]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 9,
    "lines.linewidth": 1.6, "lines.markersize": 6,
})

METRIC_NAMES = {"step_val95": "steps to 95% validation accuracy",
                "step_test95": "steps to 95% test accuracy",
                "step_val99": "steps to 99% validation accuracy",
                "step_train99": "steps to 99% train accuracy (memorisation)",
                "time_val95_s": "training seconds to 95% validation accuracy"}


def value(run, key):
    keys = [k.strip() for k in key.split(",")]
    vals = [run["config"][k] for k in keys]
    return vals[0] if len(vals) == 1 else "/".join(f"{v:g}" if isinstance(v, float) else str(v) for v in vals)


def fmt_val(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def colours(labels):
    return {lab: SERIES[i % len(SERIES)] for i, lab in enumerate(label_order(labels))}


def pretty(label):
    return label.replace("__", ", ").replace("_", " ")


def save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


def budget_of(runs):
    return max(r["config"]["max_steps"] for r in runs)


# ---------------------------------------------------------------- curves

def _median_curve(runs, key):
    """Median and min/max over seeds on a common step grid. A run that stopped
    early keeps its last value (it had already generalised)."""
    longest = max(runs, key=lambda r: len(r["history"]["step"]))
    grid = np.array(longest["history"]["step"], dtype=float)
    ys = []
    for r in runs:
        s = np.array(r["history"]["step"], dtype=float)
        y = np.array(r["history"][key], dtype=float)
        ys.append(np.interp(grid, s, y, right=y[-1]))
    ys = np.vstack(ys)
    return grid, np.median(ys, 0), ys.min(0), ys.max(0)


def plot_curves(runs, args):
    groups = defaultdict(list)
    for r in runs:
        groups[r["group"]].append(r)
    if args.groups:
        groups = {g: groups[g] for g in args.groups}
    order = sorted(groups, key=lambda g: (label_order({r["label"] for r in runs}).index(groups[g][0]["label"]), g))
    if args.style:  # colour = method, line style = the --style setting
        lab_c = colours({groups[g][0]["label"] for g in order})
        svals = sorted({value(groups[g][0], args.style) for g in order}, reverse=True)
        cmap = {g: lab_c[groups[g][0]["label"]] for g in order}
        lsty = {g: STYLES[svals.index(value(groups[g][0], args.style)) % len(STYLES)] for g in order}
    else:
        cmap = {g: SERIES[i % len(SERIES)] for i, g in enumerate(order)}
        lsty = {g: "-" for g in order}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    handles = []
    for g in order:
        rs, c = groups[g], cmap[g]
        if args.metric == "acc":
            x, med, lo, hi = _median_curve(rs, "val_acc")
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(x, med, color=c, lw=1.8)
            x, med, _, _ = _median_curve(rs, "train_acc")
            ax.plot(x, med, color=c, lw=1.2, ls="--")
        else:
            x, med, lo, hi = _median_curve(rs, args.metric)
            ax.fill_between(x, lo, hi, color=c, alpha=0.12, linewidth=0)
            ax.plot(x, med, color=c, lw=1.8, ls=lsty[g])
            gs = [r["metrics"]["step_val95"] for r in rs if r["metrics"]["step_val95"]]
            if gs:  # mark the median grok step on the curve
                gx = float(np.median(gs))
                ax.plot([gx], [np.interp(gx, x, med)], "o", color=c, mec=SURFACE, mew=1.5, ms=7, zorder=5)
        handles.append(Line2D([], [], color=c, lw=2, ls=lsty[g], label=f"{pretty(g)} (n={len(rs)})"))
    ax.set_xscale("log")
    ax.set_xlabel("optimisation step")
    if args.metric == "acc":
        ax.set_ylabel("accuracy")
        ax.set_ylim(-0.02, 1.02)
        handles += [Line2D([], [], color=INK2, lw=1.8, label="validation (median, band = min-max)"),
                    Line2D([], [], color=INK2, lw=1.2, ls="--", label="train (median)")]
    else:
        ax.set_ylabel(args.metric.replace("_", " "))
        handles.append(Line2D([], [], color=INK2, marker="o", ls="", label="median grok step"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    if args.title:
        ax.set_title(args.title, loc="left")
    save(fig, args.out)


# ---------------------------------------------------------------- strip

def plot_strip(runs, args):
    metric = args.metric_steps
    labels = label_order({r["label"] for r in runs})
    cmap = colours(labels)
    xkey = args.x
    xs = sorted({value(r, xkey) for r in runs}, key=lambda v: (isinstance(v, str), v)) if xkey else [None]
    if xkey and args.xorder:
        xs = [v for v in args.xorder if v in xs] + [v for v in xs if v not in args.xorder]
    budget = budget_of(runs)
    fig, ax = plt.subplots(figsize=(max(3.6, 1.1 * len(xs) * max(1, len(labels)) * 0.75 + 1.5), 3.4))
    width = 0.8 / len(labels)
    rng = np.random.default_rng(0)
    for i, xv in enumerate(xs):
        for j, lab in enumerate(labels):
            rs = [r for r in runs if r["label"] == lab and (xkey is None or value(r, xkey) == xv)]
            if not rs:
                continue
            pos = i + (j - (len(labels) - 1) / 2) * width
            steps = grok_steps(rs, metric)
            ok = np.isfinite(steps)
            jitter = rng.uniform(-width * 0.22, width * 0.22, len(steps))
            ax.scatter(pos + jitter[ok], steps[ok], s=26, color=cmap[lab], edgecolor=SURFACE,
                       linewidth=1.0, zorder=3)
            if (~ok).any():
                ax.scatter(pos + jitter[~ok], np.full((~ok).sum(), budget), s=34, marker="^",
                           facecolor="none", edgecolor=cmap[lab], linewidth=1.3, zorder=3)
            med = median_or_censored(steps)
            if math.isfinite(med):
                ax.plot([pos - width * 0.38, pos + width * 0.38], [med, med], color=INK, lw=1.6, zorder=4)
                ax.annotate(f"{med:,.0f}", (pos + width * 0.40, med), xytext=(2, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.axhline(budget, color=INK2, lw=0.8, ls=":")
    ax.annotate(f"budget ({budget:,} steps)", (len(xs) - 0.5, budget), xytext=(0, 3),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{xkey.split(',')[-1] if xkey else ''}={fmt_val(v)}" if xkey and not isinstance(v, str)
                        else (str(v) if xkey else "") for v in xs])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(METRIC_NAMES.get(metric, metric))
    handles = [Line2D([], [], marker="o", ls="", color=cmap[lab], mec=SURFACE, label=pretty(lab)) for lab in labels]
    handles += [Line2D([], [], color=INK, lw=1.6, label="median over seeds"),
                Line2D([], [], marker="^", ls="", mfc="none", mec=INK2, label="did not grok within budget")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    if args.title:
        ax.set_title(args.title, loc="left")
    save(fig, args.out)


# ---------------------------------------------------------------- line

def plot_line(runs, args):
    metric = args.metric_steps
    labels = label_order({r["label"] for r in runs})
    cmap = colours(labels)
    styles = sorted({value(r, args.style) for r in runs}, reverse=True) if args.style else [None]
    budget = budget_of(runs)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for lab in labels:
        for si, sv in enumerate(styles):
            rs = [r for r in runs if r["label"] == lab and (sv is None or value(r, args.style) == sv)]
            if not rs:
                continue
            xs = sorted({value(r, args.x) for r in rs})
            meds, los, his, cens = [], [], [], []
            for xv in xs:
                st = grok_steps([r for r in rs if value(r, args.x) == xv], metric)
                med = median_or_censored(st)
                cens.append(not math.isfinite(med))
                meds.append(min(med, budget))
                fin = st[np.isfinite(st)]
                los.append(fin.min() if len(fin) else budget)
                his.append(fin.max() if (len(fin) == len(st)) else budget)
            xs, meds = np.array(xs, dtype=float), np.array(meds)
            ls = STYLES[si % len(STYLES)]
            ax.errorbar(xs, meds, yerr=[meds - np.array(los), np.array(his) - meds], color=cmap[lab],
                        ls=ls, lw=1.6, capsize=3, elinewidth=1.0, marker="o", ms=6, mec=SURFACE, mew=1.2)
            cens = np.array(cens)
            if cens.any():
                ax.scatter(xs[cens], meds[cens], marker="^", s=50, facecolor=SURFACE,
                           edgecolor=cmap[lab], linewidth=1.3, zorder=5)
    ax.set_yscale("log")
    ax.axhline(budget, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel(args.xlabel or args.x.replace("_", " "))
    ax.set_ylabel(METRIC_NAMES.get(metric, metric))
    handles = [Line2D([], [], color=cmap[lab], lw=2, label=pretty(lab)) for lab in labels]
    if args.style:
        handles += [Line2D([], [], color=INK2, lw=1.6, ls=STYLES[i % len(STYLES)],
                           label=f"{args.style} = {fmt_val(sv)}") for i, sv in enumerate(styles)]
    handles += [Line2D([], [], marker="^", ls="", mfc="none", mec=INK2, label="median did not grok (budget)"),
                Line2D([], [], color=INK2, lw=1.0, label="median, whiskers = min-max over seeds")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    if args.title:
        ax.set_title(args.title, loc="left")
    save(fig, args.out)


# ---------------------------------------------------------------- heatmap

def plot_heatmap(runs, args):
    metric = args.metric_steps
    labels = label_order({r["label"] for r in runs})
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    budget = budget_of(runs)
    fig, axes = plt.subplots(1, len(labels), figsize=(3.6 * len(labels) + 1.0, 3.2), squeeze=False)
    norm = LogNorm(vmin=max(10, min((r["metrics"][metric] or budget) for r in runs)), vmax=budget)
    im = None
    for ax, lab in zip(axes[0], labels):
        rs = [r for r in runs if r["label"] == lab]
        xs = sorted({value(r, args.x) for r in rs})
        ys = sorted({value(r, args.y) for r in rs})
        grid = np.full((len(ys), len(xs)), np.nan)
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                cell = [r for r in rs if value(r, args.x) == xv and value(r, args.y) == yv]
                if cell:
                    grid[i, j] = median_or_censored(grok_steps(cell, metric))
        shown = np.where(np.isfinite(grid), grid, np.nan)
        im = ax.imshow(shown, cmap=cmap, norm=norm, aspect="auto", origin="lower")
        for i in range(len(ys)):
            for j in range(len(xs)):
                v = grid[i, j]
                if np.isnan(v):
                    continue
                if math.isinf(v):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#efefef", edgecolor=SURFACE, lw=2))
                    ax.text(j, i, "no grok", ha="center", va="center", fontsize=7.5, color=INK2)
                else:
                    dark = norm(v) > 0.55
                    ax.text(j, i, f"{v:,.0f}", ha="center", va="center", fontsize=8,
                            color=SURFACE if dark else INK)
        ax.set_xticks(range(len(xs)), [fmt_val(v) for v in xs])
        ax.set_yticks(range(len(ys)), [fmt_val(v) for v in ys])
        ax.set_xlabel(args.x)
        ax.set_ylabel(args.y)
        ax.grid(False)
        ax.set_title(pretty(lab), loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9)
    cb.set_label(f"median {METRIC_NAMES.get(metric, metric)}", color=INK)
    cb.outline.set_visible(False)
    save(fig, args.out)


# ---------------------------------------------------------------- ranked

def plot_ranked(runs, args):
    """Each method's configurations sorted from best to worst (tuning curve)."""
    metric = args.metric_steps
    labels = label_order({r["label"] for r in runs})
    cmap = colours(labels)
    budget = budget_of(runs)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for lab in labels:
        groups = defaultdict(list)
        for r in runs:
            if r["label"] == lab:
                groups[r["group"]].append(r)
        meds = sorted(median_or_censored(grok_steps(rs, metric)) for rs in groups.values())
        x = np.arange(1, len(meds) + 1)
        y = np.array([min(m, budget) for m in meds])
        fin = np.isfinite(meds)
        ax.plot(x, y, color=cmap[lab], lw=1.6)
        ax.scatter(x[fin], y[fin], color=cmap[lab], s=30, edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.scatter(x[~fin], y[~fin], marker="^", s=40, facecolor=SURFACE, edgecolor=cmap[lab], linewidth=1.3, zorder=3)
        if fin.any():
            ax.annotate(f"best {y[0]:,.0f}", (1, y[0]), xytext=(-8, 0), ha="right", va="center",
                        textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(-1.2, None)
    ax.set_xticks(range(1, max(len({r['group'] for r in runs if r['label'] == lab}) for lab in labels) + 1))
    ax.set_yscale("log")
    ax.axhline(budget, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("configuration rank (best first)")
    ax.set_ylabel(f"median {METRIC_NAMES.get(metric, metric)}")
    handles = [Line2D([], [], color=cmap[lab], lw=2, marker="o", mec=SURFACE, label=pretty(lab)) for lab in labels]
    handles.append(Line2D([], [], marker="^", ls="", mfc="none", mec=INK2, label="did not grok within budget"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    if args.title:
        ax.set_title(args.title, loc="left")
    save(fig, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["curves", "strip", "line", "heatmap", "ranked"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--x", help="config key on the x axis (strip, line, heatmap); 'a,b' joins two keys")
    ap.add_argument("--y", help="config key on the y axis (heatmap)")
    ap.add_argument("--style", help="config key shown as line style (line, curves)")
    ap.add_argument("--xorder", nargs="*", help="strip: order of the x categories")
    ap.add_argument("--xlabel", help="line: x-axis label")
    ap.add_argument("--metric", default="acc", help="curves: acc | weight_norm | val_loss | ...")
    ap.add_argument("--metric-steps", default="step_val95", help="milestone for strip/line/heatmap/ranked")
    ap.add_argument("--groups", nargs="*", help="curves: only these groups")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    runs = load(args.dirs)
    {"curves": plot_curves, "strip": plot_strip, "line": plot_line,
     "heatmap": plot_heatmap, "ranked": plot_ranked}[args.kind](runs, args)


if __name__ == "__main__":
    main()
