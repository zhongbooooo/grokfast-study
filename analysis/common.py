"""Shared helpers: load result JSONs, group runs, robust statistics."""

import math
from collections import OrderedDict
from pathlib import Path

import numpy as np

from grokstudy.experiments import load_results


def load(dirs):
    """Load every result in one or more result directories."""
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    runs = []
    for d in dirs:
        rs = load_results(d)
        if not rs:
            raise SystemExit(f"no results in {d}")
        runs += rs
    return runs


def label_order(labels):
    """Baselines first, then everything else in sorted order."""
    labels = sorted(set(labels))
    return [lab for lab in labels if "baseline" in lab] + [lab for lab in labels if "baseline" not in lab]


def by_group(runs):
    groups = OrderedDict()
    for r in sorted(runs, key=lambda r: (r["group"], r["seed"])):
        groups.setdefault(r["group"], []).append(r)
    return groups


def grok_steps(runs, metric="step_val95"):
    """Grok steps with runs that never grokked as +inf."""
    return np.array([r["metrics"][metric] if r["metrics"][metric] is not None else math.inf
                     for r in runs], dtype=float)


def stable_step(run, thr=0.95, floor=0.90):
    """First evaluation with val acc >= thr after which val acc never falls
    below `floor` for the rest of the run (None if there is none). Computed
    from the stored history (every 10 steps up to 2,000, then every 100), so
    it only means something for runs that kept going after grokking."""
    h = run["history"]
    best, suffix_min = None, math.inf
    for s, v in zip(reversed(h["step"]), reversed(h["val_acc"])):
        suffix_min = min(suffix_min, v)
        if v >= thr and suffix_min >= floor:
            best = s
    return best


def stable_steps(runs):
    return np.array([s if (s := stable_step(r)) is not None else math.inf for r in runs], dtype=float)


def median_or_censored(values):
    """Median, where +inf (never grokked) counts as slower than everything."""
    v = np.sort(np.asarray(values, dtype=float))
    if len(v) == 0:
        return math.nan
    return float(np.median(v)) if np.isfinite(np.median(v)) else math.inf


def fmt_steps(v, budget=None):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if math.isinf(v):
        return f">{budget:,}" if budget else "never"
    return f"{v:,.0f}"


def paired_ratios(runs_a, runs_b, metric="step_val95"):
    """Per-seed ratio steps(A) / steps(B) for seeds where both grokked."""
    a = {r["seed"]: r["metrics"][metric] for r in runs_a}
    b = {r["seed"]: r["metrics"][metric] for r in runs_b}
    return {s: a[s] / b[s] for s in sorted(set(a) & set(b)) if a[s] and b[s]}


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return float(np.exp(np.mean(np.log(xs)))) if xs else math.nan
