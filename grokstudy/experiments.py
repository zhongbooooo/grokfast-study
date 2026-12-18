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
