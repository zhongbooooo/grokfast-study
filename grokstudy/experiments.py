"""Experiment configs (YAML) -> list of runs, and result files on disk.

A config looks like::

    name: exp2_factorial
    description: ...
    base:                 # settings shared by every run
      task: mul
    variants:             # optional; one entry per method, each with a label
      - {label: baseline, filter: none}
      - {label: grokfast_ema, filter: ema, alpha: 0.98, lamb: 2.0}
    grid:                 # optional; cartesian product applied to every variant
      weight_decay: [0.0, 0.005]
    seeds: [0, 1, 2, 3, 4]

A variant may carry its own ``grid`` (used instead of the top-level one), and
a grid key may name several settings that move together, e.g.
``"optimizer,weight_decay": [[adam, 0.005], [adamw, 1.0]]``.

Each run gets a ``group`` (everything except the seed) and a ``run_id``
(group + seed). Results go to ``results/<name>/<run_id>.json``.
"""

import copy
import itertools
import json
import os
from pathlib import Path

import yaml

from .train import DEFAULTS


def _fmt(v):
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key in ("name", "seeds"):
        if key not in cfg:
            raise KeyError(f"{path}: missing '{key}'")
    return cfg


def expand(cfg: dict, overrides: dict | None = None, seeds=None) -> list[dict]:
    """Return one dict per run: {run_id, group, label, seed, params}."""
    base = dict(cfg.get("base") or {})
    variants = cfg.get("variants") or [{"label": "run"}]
    top_grid = cfg.get("grid") or {}
    seeds = list(seeds if seeds is not None else cfg["seeds"])
    runs = []
    for var in variants:
        var = dict(var)
        label = str(var.pop("label", "run"))
        grid = var.pop("grid", None) or top_grid
        keys = list(grid)
        for combo in itertools.product(*(grid[k] for k in keys)):
            point = {}
            for k, v in zip(keys, combo):
                names = [s.strip() for s in k.split(",")]
                vals = list(v) if len(names) > 1 else [v]
                if len(vals) != len(names):
                    raise ValueError(f"grid key {k!r}: expected {len(names)} values, got {v!r}")
                point.update(zip(names, vals))
            group = "__".join([label] + [f"{k}={_fmt(v)}" for k, v in point.items()])
            for seed in seeds:
                params = {**base, **var, **point, **(overrides or {}), "seed": int(seed)}
                unknown = set(params) - set(DEFAULTS)
                if unknown:
                    raise KeyError(f"unknown config keys in {cfg['name']}: {sorted(unknown)}")
                runs.append({"run_id": f"{group}__seed={seed}", "group": group,
                             "label": label, "seed": int(seed), "params": params})
    ids = [r["run_id"] for r in runs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{cfg['name']}: duplicate run ids; give each variant its own label")
    return runs


# ---------------------------------------------------------------- reuse
# A new run can be answered from an existing result when every setting that
# affects training is the same (seed included) and the new run would simply
# stop at or before the point where the existing one stopped: then the new run
# is an exact prefix of the existing one. Only the stopping settings may differ.

STOP_KEYS = {"device", "stop_acc", "patience_steps", "max_steps"}
_MILESTONES = ("step_train99", "step_val95", "step_test95", "step_val99", "step_test99")


def loose_key(cfg: dict) -> str:
    return json.dumps({k: v for k, v in cfg.items() if k not in STOP_KEYS}, sort_keys=True)


def reuse_prefix(cached: dict, new_cfg: dict):
    """Return ``cached`` cut to the run that ``new_cfg`` would have produced,
    or None if that run is not a prefix of the cached one."""
    old, m = cached["config"], cached["metrics"]
    if loose_key(old) != loose_key(new_cfg) or m.get("diverged"):
        return None
    stop = new_cfg["max_steps"]
    if new_cfg["patience_steps"] >= 0:
        if abs(new_cfg["stop_acc"] - new_cfg["grok_threshold"]) < 1e-9:
            hit = m.get("step_val95")
        elif abs(new_cfg["stop_acc"] - 0.99) < 1e-9:
            hit = m.get("step_val99")
        else:
            return None
        if hit is not None:
            e = new_cfg["eval_every"]
            stop = min(stop, -(-(hit + new_cfg["patience_steps"]) // e) * e)
    if m["steps_run"] < stop:  # the cached run ended before the new one would have
        return None
    return _truncate(cached, stop, new_cfg)


def _truncate(cached: dict, stop: int, new_cfg: dict) -> dict:
    r = copy.deepcopy(cached)
    h, m = r["history"], r["metrics"]
    keep = [i for i, s in enumerate(h["step"]) if s <= stop]
    for k in h:
        h[k] = [h[k][i] for i in keep]
    for k in _MILESTONES:
        if m.get(k) is not None and m[k] > stop:
            m[k] = None
    if m["step_val95"] is None:
        m["time_val95_s"] = None
    m["grokked"] = m["step_val95"] is not None
    m["delay_steps"] = (m["step_val95"] - m["step_train99"]
                        if m["step_val95"] is not None and m["step_train99"] is not None else None)
    if stop < cached["metrics"]["steps_run"]:
        names = [k for k in h if k not in ("step", "time_s")]
        m["final"] = {k: (h[k][-1] if h[k] else None) for k in names}
        m["max_val_acc"] = max(h["val_acc"]) if h["val_acc"] else 0.0
        after = [v for s, v in zip(h["step"], h["val_acc"])
                 if m["step_val95"] is not None and s >= m["step_val95"]]
        m["min_val_acc_after_grok"] = min(after) if after else None
        m["truncated_from_steps"] = cached["metrics"]["steps_run"]
        m["steps_run"] = stop
        m["train_time_s"] = h["time_s"][-1] if h["time_s"] else None
        m["runtime_s"] = None
    r["config"] = dict(new_cfg)
    r["reused_config"] = cached["config"]
    return r


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written result


def load_results(directory) -> list[dict]:
    out = []
    for p in sorted(Path(directory).glob("*.json")):
        with open(p) as f:
            out.append(json.load(f))
    return out
