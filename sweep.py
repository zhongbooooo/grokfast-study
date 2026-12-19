"""Run every run of an experiment config, in parallel, skipping finished ones.

Examples:
    python sweep.py configs/exp2_factorial.yaml --dry-run      # list the runs
    python sweep.py configs/exp2_factorial.yaml --workers 3    # run them
    python sweep.py configs/exp2_factorial.yaml --seeds 0 1 --set max_steps=5000

Results: results/<name>/<run_id>.json (one file per run). Re-running the same
command resumes where it stopped.

* Runs expected to be fast (with weight decay) start first, slow ones last.
* Every running job prints a progress line every --log-every steps.
* A run that is an exact prefix of an existing result (same training
  settings and seed; it would only stop earlier) is cut from that result
  instead of re-trained (--no-reuse turns this off). E.g. exp2 reuses exp1.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from grokstudy.experiments import expand, load_config, loose_key, reuse_prefix, save_json
from grokstudy.train import resolve_config
from run import parse_overrides


def _index(results_root: Path) -> dict:
    """Map training settings (stopping rules aside) -> result files, over every experiment."""
    idx = {}
    for p in sorted(results_root.glob("*/*.json")):
        try:
            with open(p) as f:
                idx.setdefault(loose_key(json.load(f)["config"]), []).append(p)
        except (OSError, ValueError, KeyError):
            continue
    return idx


def _find_reusable(idx, new_cfg):
    for p in idx.get(loose_key(new_cfg), []):
        with open(p) as f:
            res = reuse_prefix(json.load(f), new_cfg)
        if res is not None:
            return p, res
    return None, None


def _expected_slow(run_spec) -> bool:
    return float(run_spec["params"].get("weight_decay", 0.0)) == 0.0


def _work(job):
    run_spec, out_path, threads, log_every = job
    import torch

    from grokstudy.train import run

    if threads:
        torch.set_num_threads(threads)
    try:
        result = run(run_spec["params"], log_prefix=f"    .. {run_spec['run_id']}  ", log_every=log_every)
    except Exception:  # keep the sweep going; report the failure
        return run_spec["run_id"], None, traceback.format_exc()
    result.update({k: run_spec[k] for k in ("run_id", "group", "label", "seed")})
    save_json(result, out_path)
    return run_spec["run_id"], result["metrics"], None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override the config's seeds")
    ap.add_argument("--set", nargs="*", default=[], help="key=value applied to every run")
    ap.add_argument("--results", default="results", help="results root directory")
    ap.add_argument("--log-every", type=int, default=5000, help="progress line every N steps (0 = off)")
    ap.add_argument("--force", action="store_true", help="re-run runs that already have results")
    ap.add_argument("--no-reuse", action="store_true", help="never copy identical runs from other experiments")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runs = expand(cfg, parse_overrides(args.set), args.seeds)
    root = Path(args.results)
    out_dir = root / cfg["name"]
    todo = [r for r in runs if args.force or not (out_dir / f"{r['run_id']}.json").exists()]

    reused = 0
    if not args.no_reuse and not args.force and todo:
        idx = _index(root)
        still = []
        for r in todo:
            src, result = _find_reusable(idx, resolve_config(r["params"]))
            if result is None:
                still.append(r)
                continue
            if not args.dry_run:
                result.update({k: r[k] for k in ("run_id", "group", "label", "seed")})
                result["reused_from"] = str(src)
                save_json(result, out_dir / f"{r['run_id']}.json")
            reused += 1
        todo = still

    todo.sort(key=_expected_slow)  # stable: fast runs first, then slow ones
    print(f"{cfg['name']}: {len(runs)} runs, {len(runs) - len(todo) - reused} already done, "
          f"{reused} reused from earlier runs, {len(todo)} to run", flush=True)
    if args.dry_run:
        for r in todo:
            print("  ", r["run_id"])
        return
    if not todo:
        return

    # On CPU, split the cores between workers.
    threads = max(1, (os.cpu_count() or 1) // args.workers) if args.workers > 1 else 0
    jobs = [(r, out_dir / f"{r['run_id']}.json", threads, args.log_every) for r in todo]
    t0, failed = time.time(), 0
    ctx = mp.get_context("spawn")  # CUDA needs spawn
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futures = [pool.submit(_work, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            run_id, m, err = fut.result()
            if err:
                failed += 1
                print(f"[{i}/{len(jobs)}] FAILED {run_id}\n{err}", file=sys.stderr, flush=True)
                continue
            print(f"[{i}/{len(jobs)}] {run_id}: grokked={m['grokked']} step_val95={m['step_val95']} "
                  f"steps={m['steps_run']} ({m['runtime_s']:.0f}s, {m['time_per_step_ms']:.1f} ms/step, "
                  f"total {time.time() - t0:.0f}s)", flush=True)
    if failed:
        sys.exit(f"{failed} runs failed")


if __name__ == "__main__":
    main()
