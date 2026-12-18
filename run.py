"""Run a single training run from the command line.

Examples:
    python run.py                                   # official baseline (no filter, no weight decay)
    python run.py filter=ema alpha=0.98 lamb=2 weight_decay=0.005
    python run.py task=add train_frac=0.3 --out results/manual/add30.json

Any key in grokstudy.train.DEFAULTS can be set as key=value.
"""

import argparse

import yaml

from grokstudy.experiments import save_json
from grokstudy.train import run


def parse_overrides(pairs):
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"expected key=value, got {pair!r}")
        k, v = pair.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", help="key=value settings")
    ap.add_argument("--out", default=None, help="where to save the result JSON")
    ap.add_argument("--label", default="manual", help="method name used by the analysis scripts")
    args = ap.parse_args()
    result = run(parse_overrides(args.overrides), verbose=True)
    seed = result["config"]["seed"]
    result.update(label=args.label, group=args.label, seed=seed, run_id=f"{args.label}__seed={seed}")
    m = result["metrics"]
    print(f"grokked={m['grokked']}  step_val95={m['step_val95']}  step_test95={m['step_test95']}  "
          f"step_train99={m['step_train99']}  train_time={m['train_time_s']}s  "
          f"({m['time_per_step_ms']} ms/step on {result['meta']['device']})")
    if args.out:
        save_json(result, args.out)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
