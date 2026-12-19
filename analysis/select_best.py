"""Pick each method's best configuration from a tuning sweep (on VALIDATION)
and write a config that re-runs those configurations on fresh seeds.

Example:
    python -m analysis.select_best results/exp3_tuning \
        --out configs/generated/exp3_final.yaml --seeds 100 101 102 103 104

Ranking per method (label): most tuning seeds grokked, then lowest median
validation grok step, then lowest mean. The final runs are then summarised
on TEST (step_test95) so the selection and the reported number never use the
same data or the same seeds.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .common import by_group, fmt_steps, grok_steps, load, median_or_censored

DROP = {"seed", "device"}


def rank(runs):
    per_label = defaultdict(list)
    for group, rs in by_group(runs).items():
        steps = grok_steps(rs, "step_val95")
        ok = steps[np.isfinite(steps)]
        key = (-len(ok), median_or_censored(steps), ok.mean() if len(ok) else np.inf)
        per_label[rs[0]["label"]].append((key, group, rs))
    for lab in per_label:
        per_label[lab].sort(key=lambda t: t[0])
    return per_label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="+", help="one or more tuning result directories, ranked together")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="exp3_final")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--patience-steps", type=int, default=1000)
    args = ap.parse_args()

    ranked = rank(load(args.dir))
    variants = []
    for lab, items in ranked.items():
        print(f"\n{lab}: {len(items)} configurations")
        for i, (key, group, rs) in enumerate(items[:5], 1):
            print(f"  {i}. {group}  grokked {-key[0]}/{len(rs)}  median val95 {fmt_steps(key[1])}")
        best = items[0][2][0]["config"]
        params = {k: v for k, v in best.items() if k not in DROP}
        params.update(max_steps=args.max_steps, patience_steps=args.patience_steps)
        variants.append({"label": f"{lab}_tuned", **params})

    cfg = {
        "name": args.name,
        "description": f"Best configuration per method from {args.dir} (selected on validation), "
                       f"re-run on fresh seeds; report step_test95.",
        "variants": variants,
        "seeds": args.seeds,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
