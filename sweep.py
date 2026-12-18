"""Run every run of an experiment config, in parallel, skipping finished ones.

Examples:
    python sweep.py configs/exp2_factorial.yaml --dry-run      # list the runs
    python sweep.py configs/exp2_factorial.yaml --workers 4    # run them
    python sweep.py configs/exp2_factorial.yaml --seeds 0 1 --set max_steps=5000

Results: results/<name>/<run_id>.json (one file per run). Re-running the same
command resumes where it stopped. Several small runs fit on one GPU at once,
so --workers 3-6 is usually faster than 1.
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from grokstudy.experiments import expand, load_config, save_json
from run import parse_overrides


def _work(job):
    run_spec, out_path, threads = job
    import torch

    from grokstudy.train import run

    if threads:
        torch.set_num_threads(threads)
    try:
        result = run(run_spec["params"])
    except Exception:  # keep the sweep going; report the failure
        return run_spec["run_id"], None, traceback.format_exc()
    result.update({k: run_spec[k] for k in ("run_id", "group", "label", "seed")})
    save_json(result, out_path)
    return run_spec["run_id"], result["metrics"], None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override the config's seeds")
    ap.add_argument("--set", nargs="*", default=[], help="key=value applied to every run")
    ap.add_argument("--results", default="results", help="results root directory")
    ap.add_argument("--force", action="store_true", help="re-run runs that already have results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runs = expand(cfg, parse_overrides(args.set), args.seeds)
    out_dir = Path(args.results) / cfg["name"]
    todo = [r for r in runs if args.force or not (out_dir / f"{r['run_id']}.json").exists()]
    print(f"{cfg['name']}: {len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to run")
    if args.dry_run:
        for r in todo:
            print("  ", r["run_id"])
        return
    if not todo:
        return

    # On CPU, split the cores between workers.
    threads = max(1, (os.cpu_count() or 1) // args.workers) if args.workers > 1 else 0
    jobs = [(r, out_dir / f"{r['run_id']}.json", threads) for r in todo]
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
                  f"steps={m['steps_run']} ({m['runtime_s']:.0f}s, total {time.time() - t0:.0f}s)",
                  flush=True)
    if failed:
        sys.exit(f"{failed} runs failed")


if __name__ == "__main__":
    main()
