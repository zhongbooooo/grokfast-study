"""Summary table of an experiment, plus paired speed-ups.

Examples:
    python -m analysis.summarize results/exp2_factorial
    python -m analysis.summarize results/exp2_factorial \
        --pair baseline__weight_decay=0 grokfast_ema__weight_decay=0 \
        --pair baseline__weight_decay=0.005 grokfast_ema__weight_decay=0.005 \
        --md tables/exp2.md

Steps are "steps until validation accuracy first reaches 95%" unless --metric
says otherwise. median_stable95 = steps until val acc reaches 95% and never
again falls below 90% for the rest of the run (meaningful for long runs such
as exp3c_stability; short runs stop 1,000 steps after grokking). Runs that never got there are counted, not dropped: the
median treats them as slower than every run that did, and mean/std use only
the runs that grokked.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .common import (by_group, fmt_steps, geomean, grok_steps, load, median_or_censored, paired_ratios,
                     stable_steps)


def table(runs, metric):
    rows = []
    for group, rs in by_group(runs).items():
        steps = grok_steps(rs, metric)
        ok = steps[np.isfinite(steps)]
        budget = max(r["config"]["max_steps"] for r in rs)

        def med(key):
            vals = [r["metrics"][key] for r in rs if r["metrics"][key] is not None]
            return float(np.median(vals)) if vals else math.nan

        min_after = [r["metrics"]["min_val_acc_after_grok"] for r in rs
                     if r["metrics"]["min_val_acc_after_grok"] is not None]
        rows.append({
            "group": group,
            "n": len(rs),
            "grokked": f"{len(ok)}/{len(rs)}",
            "median_steps": fmt_steps(median_or_censored(steps), budget),
            "mean_std_steps": f"{ok.mean():,.0f} ± {ok.std(ddof=1) if len(ok) > 1 else 0:,.0f}" if len(ok) else "-",
            "median_test95": fmt_steps(median_or_censored(grok_steps(rs, "step_test95")), budget),
            "median_train99": fmt_steps(med("step_train99")),
            "median_time_to_grok_s": f"{med('time_val95_s'):.1f}" if not math.isnan(med("time_val95_s")) else "-",
            "ms_per_step": f"{med('time_per_step_ms'):.2f}",
            "worst_val_after_grok": f"{min(min_after):.3f}" if min_after else "-",
            "median_final_val": f"{np.median([r['metrics']['final']['val_acc'] for r in rs]):.3f}",
            "median_stable95": fmt_steps(median_or_censored(stable_steps(rs)), budget),
            "diverged": sum(r["metrics"]["diverged"] for r in rs),
        })
    return rows


def to_markdown(rows):
    if not rows:
        return ""
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--metric", default="step_val95")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("SLOW", "FAST"),
                    help="report per-seed speed-up steps(SLOW)/steps(FAST)")
    ap.add_argument("--md", help="also write the table as markdown")
    ap.add_argument("--csv", help="also write the table as CSV")
    args = ap.parse_args()

    runs = load(args.dirs)
    rows = table(runs, args.metric)
    md = to_markdown(rows)
    print(md)

    groups = by_group(runs)
    pair_lines = []
    for slow, fast in args.pair:
        for g in (slow, fast):
            if g not in groups:
                raise SystemExit(f"unknown group {g!r}; groups are: {', '.join(groups)}")
        r = paired_ratios(groups[slow], groups[fast], args.metric)
        if r:
            line = (f"speed-up {slow} -> {fast}: geometric mean x{geomean(r.values()):.2f} "
                    f"(per seed: {', '.join(f'{s}: x{v:.2f}' for s, v in r.items())}; "
                    f"{len(r)} seeds where both grokked)")
        else:
            line = f"speed-up {slow} -> {fast}: no seed where both grokked"
        pair_lines.append(line)
        print(line)

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md + "\n\n" + "\n".join(f"- {line}" for line in pair_lines) + "\n")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
