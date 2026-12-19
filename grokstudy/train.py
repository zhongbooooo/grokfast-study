"""One training run: build data, model, optimizer and filter; train; return a
JSON-serialisable result dict.

The defaults reproduce the official Grokfast setup for algorithmic data
(``main.py`` in https://github.com/ironjr/grokfast):
x * y mod 97, 50% of equations for training, batch 512, Adam (not AdamW)
with lr 1e-3 and betas (0.9, 0.98), weight decay 0, linear warm-up over the
first 10 updates.

Speed: the whole dataset lives on the device, minibatches are index slices,
and the host only synchronises at evaluation time.
"""

import math
import platform
import time

import torch
import torch.nn.functional as F

from .data import make_splits
from .filters import build_filter
from .model import Decoder, count_params, weight_norm

DEFAULTS = dict(
    # data
    task="mul", p=97, train_frac=0.5,
    # model
    dim=128, num_layers=2, num_heads=4,
    # optimiser
    optimizer="adam",      # adam = coupled L2 weight decay (official); adamw = decoupled
    lr=1e-3, beta1=0.9, beta2=0.98, weight_decay=0.0, warmup_steps=10,
    batch_size=512,
    # Grokfast
    filter="none",         # none | ema | ma
    alpha=0.98, lamb=2.0, window_size=100,
    # budget and evaluation
    max_steps=100_000,
    eval_every=10,         # 10 steps = one epoch at 50% data, like the official code
    grok_threshold=0.95,   # "grok step" = first eval with val acc >= this (as in Grokfast)
    stop_acc=0.95,         # stop `patience_steps` after val acc first reaches this
    patience_steps=1000,   # set to -1 to never stop early
    # (0.95 = the grok threshold: some runs plateau near 97% and would
    #  otherwise run to max_steps without changing any reported number)
    seed=0,
    device="auto",
)


def resolve_config(overrides: dict) -> dict:
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **overrides}
    for k in ("max_steps", "eval_every", "batch_size", "warmup_steps", "window_size", "seed",
              "p", "dim", "num_layers", "num_heads", "patience_steps"):
        cfg[k] = int(cfg[k])
    for k in ("train_frac", "lr", "beta1", "beta2", "weight_decay", "alpha", "lamb",
              "grok_threshold", "stop_acc"):
        cfg[k] = float(cfg[k])
    return cfg


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(cfg, params, device):
    kw = dict(lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), weight_decay=cfg["weight_decay"])
    if device.type == "cuda":
        kw["fused"] = True  # one kernel for the whole update: same maths, much less launch overhead
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(params, **kw)
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(params, **kw)
    raise ValueError(f"unknown optimizer {cfg['optimizer']!r}; choose adam or adamw")


@torch.no_grad()
def evaluate(model, splits):
    """Accuracy and mean loss on train / val / test, plus the weight norm.
    One forward pass over all 9,312 equations and one host sync."""
    was_training = model.training
    model.eval()
    if not hasattr(splits, "_all"):
        splits._all = (torch.cat([splits.train_x, splits.val_x, splits.test_x]),
                       torch.cat([splits.train_y, splits.val_y, splits.test_y]))
    x, y = splits._all
    logits = model(x).float()
    correct = (logits.argmax(-1) == y).float()
    loss = F.cross_entropy(logits, y, reduction="none")
    vals = []
    for part in torch.split(torch.stack([correct, loss]), [len(splits.train_y), len(splits.val_y),
                                                          len(splits.test_y)], dim=1):
        vals += [part[0].mean(), part[1].mean()]
    vals.append(weight_norm(model))
    out = torch.stack(vals).tolist()
    model.train(was_training)
    keys = ["train_acc", "train_loss", "val_acc", "val_loss", "test_acc", "test_loss", "weight_norm"]
    return dict(zip(keys, out))


def _keep_in_history(step: int) -> bool:
    # every evaluation for the first 2000 steps, then every 100 steps
    return step <= 2000 or step % 100 == 0


def run(overrides: dict | None = None, verbose: bool = False, log_prefix: str = "",
        log_every: int = 0) -> dict:
    """Train once. ``verbose`` prints progress every 1000 steps; otherwise
    ``log_every`` (if > 0) prints a one-line progress report every that many
    steps, prefixed with ``log_prefix`` (used by sweep.py)."""
    cfg = resolve_config(overrides or {})
    device = pick_device(cfg["device"])
    if verbose:
        log_every = 1000
    if log_every:
        log_every = max(cfg["eval_every"], log_every // cfg["eval_every"] * cfg["eval_every"])

    torch.manual_seed(cfg["seed"])  # model initialisation
    splits = make_splits(cfg["task"], cfg["p"], cfg["train_frac"], cfg["seed"]).to(device)
    model = Decoder(dim=cfg["dim"], num_layers=cfg["num_layers"], num_heads=cfg["num_heads"],
                    num_tokens=cfg["p"] + 2, seq_len=5).to(device)
    opt = build_optimizer(cfg, model.parameters(), device)
    w = cfg["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, (lambda u: 1.0 if u > w else u / w) if w > 0 else (lambda u: 1.0))
    filt = build_filter(cfg["filter"], model, alpha=cfg["alpha"], lamb=cfg["lamb"],
                        window_size=cfg["window_size"])

    # Shuffling has its own generator, so every method sees the same minibatch
    # order for a given seed (paired comparisons).
    shuffle_gen = torch.Generator().manual_seed(cfg["seed"] + 1_000_003)
    n_train = len(splits.train_y)

    names = ["train_acc", "train_loss", "val_acc", "val_loss", "test_acc", "test_loss", "weight_norm"]
    history = {"step": [], "time_s": [], **{k: [] for k in names}}
    milestones = {"step_train99": None, "step_val95": None, "step_test95": None,
                  "step_val99": None, "step_test99": None, "time_val95_s": None}
    max_val, min_val_after_grok = 0.0, None
    stop_at, diverged, step = None, False, 0
    thr = cfg["grok_threshold"]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    # Timing: `train_time` counts training steps only, not evaluation, so the
    # per-step cost of the filters is not diluted by evaluation cost.
    sync()
    t0 = t_mark = time.perf_counter()
    train_time = 0.0
    model.train()
    done = False
    while not done:
        perm = torch.randperm(n_train, generator=shuffle_gen).to(device)
        for idx in perm.split(cfg["batch_size"]):
            logits = model(splits.train_x[idx])
            loss = F.cross_entropy(logits, splits.train_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if filt is not None:
                filt()
            opt.step()
            sched.step()
            step += 1

            last = step >= cfg["max_steps"]
            if step % cfg["eval_every"] == 0 or last:
                sync()
                train_time += time.perf_counter() - t_mark
                elapsed = train_time
                ev = evaluate(model, splits)
                if not all(math.isfinite(v) for v in ev.values()):
                    diverged, done = True, True
                    break
                if milestones["step_train99"] is None and ev["train_acc"] >= 0.99:
                    milestones["step_train99"] = step
                if milestones["step_val95"] is None and ev["val_acc"] >= thr:
                    milestones["step_val95"], milestones["time_val95_s"] = step, elapsed
                if milestones["step_test95"] is None and ev["test_acc"] >= thr:
                    milestones["step_test95"] = step
                if milestones["step_val99"] is None and ev["val_acc"] >= 0.99:
                    milestones["step_val99"] = step
                if stop_at is None and cfg["patience_steps"] >= 0 and ev["val_acc"] >= cfg["stop_acc"]:
                    stop_at = step + cfg["patience_steps"]
                if milestones["step_test99"] is None and ev["test_acc"] >= 0.99:
                    milestones["step_test99"] = step
                max_val = max(max_val, ev["val_acc"])
                if milestones["step_val95"] is not None:
                    min_val_after_grok = ev["val_acc"] if min_val_after_grok is None \
                        else min(min_val_after_grok, ev["val_acc"])
                if _keep_in_history(step) or last:
                    history["step"].append(step)
                    history["time_s"].append(round(elapsed, 3))
                    for k in names:
                        history[k].append(round(ev[k], 6))
                if log_every and step % log_every == 0:
                    print(f"{log_prefix}step {step:>7}  train {ev['train_acc']:.3f}  val {ev['val_acc']:.3f}  "
                          f"test {ev['test_acc']:.3f}  |w| {ev['weight_norm']:.1f}  "
                          f"{1000 * elapsed / step:.1f} ms/step", flush=True)
                if stop_at is not None and step >= stop_at:
                    done = True
                    break
                t_mark = time.perf_counter()
            if last:
                done = True
                break

    runtime = time.perf_counter() - t0
    final = {k: history[k][-1] if history[k] else None for k in names}
    s95, s99 = milestones["step_val95"], milestones["step_train99"]
    metrics = {
        **milestones,
        "grokked": s95 is not None,
        "diverged": diverged,
        "delay_steps": (s95 - s99) if (s95 is not None and s99 is not None) else None,
        "max_val_acc": max_val,
        "min_val_acc_after_grok": min_val_after_grok,
        "final": final,
        "steps_run": step,
        "runtime_s": round(runtime, 2),          # wall clock including evaluation
        "train_time_s": round(train_time, 2),    # training steps only
        "time_per_step_ms": round(1000 * train_time / max(step, 1), 3),
    }
    meta = {
        "n_params": count_params(model),
        "split_sizes": splits.sizes(),
        "device": str(device) if device.type != "cuda" else torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    return {"config": cfg, "metrics": metrics, "history": history, "meta": meta}
