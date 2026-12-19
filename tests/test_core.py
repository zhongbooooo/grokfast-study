"""Fast correctness checks (CPU, a few seconds). Run: python -m pytest -q"""

import math

import pytest
import torch
import torch.nn as nn

from grokstudy.data import TASKS, make_equations, make_splits
from grokstudy.experiments import expand
from grokstudy.filters import GrokfastEMA, GrokfastMA
from grokstudy.model import Decoder, count_params
from grokstudy.train import resolve_config, run


# ---------------- data ----------------

@pytest.mark.parametrize("task", TASKS)
def test_labels_are_correct(task):
    p = 97
    x, c = make_equations(task, p)
    assert x.shape == (p * (p - 1), 4) and c.shape == (p * (p - 1),)
    for i in torch.randint(len(c), (200,)).tolist():
        a, b = int(x[i, 0]), int(x[i, 2])
        expected = {
            "add": (a + b) % p,
            "sub": (a - b) % p,
            "mul": (a * b) % p,
            "div": next(z for z in range(p) if (z * b) % p == a),
            "poly": (a * a + a * b + b * b) % p,
        }[task]
        assert int(c[i]) == expected
    assert (x[:, 1] == p + 1).all() and (x[:, 3] == p).all()  # op and '=' tokens


def test_splits_are_disjoint_and_cover_everything():
    s = make_splits("mul", 97, 0.5, seed=3)
    assert s.sizes() == {"train": 4656, "val": 2328, "test": 2328}  # same train size as official
    rows = [tuple(r) for t in (s.train_x, s.val_x, s.test_x) for r in t[:, [0, 2]].tolist()]
    assert len(rows) == len(set(rows)) == 97 * 96


def test_split_depends_only_on_seed():
    a, b = make_splits("add", 97, 0.3, seed=1), make_splits("add", 97, 0.3, seed=1)
    assert torch.equal(a.train_x, b.train_x)
    assert not torch.equal(a.train_x, make_splits("add", 97, 0.3, seed=2).train_x)


# ---------------- model ----------------

def test_param_count_matches_official_model():
    # Official Decoder(dim=128, num_layers=2, num_heads=4, num_tokens=99, seq_len=5):
    emb = 99 * 128 + 5 * 128
    block = 2 * 2 * 128 + (3 * 128 * 128 + 3 * 128 + 128 * 128 + 128) + (128 * 512 + 512 + 512 * 128 + 128)
    expected = emb + 2 * block + 2 * 128 + 128 * 99
    assert count_params(Decoder()) == expected == 422784


def _hidden(m, x):
    """All positions' final hidden states (the forward pass returns only the last)."""
    x = x.T
    h = m.token_embeddings(x) + m.position_embeddings(torch.arange(x.shape[0]).unsqueeze(-1))
    for layer in m.layers:
        h = layer(h, m._mask(x.shape[0], h.device, h.dtype))
    return m.ln_f(h)


def test_attention_is_causal():
    torch.manual_seed(0)
    m = Decoder().eval()
    x1 = torch.tensor([[3, 98, 5, 97]])
    x2 = torch.tensor([[3, 98, 6, 97]])  # differs at position 2
    h1, h2 = _hidden(m, x1), _hidden(m, x2)
    assert torch.allclose(h1[:2], h2[:2])         # earlier positions cannot see it
    assert not torch.allclose(h1[2:], h2[2:])
    assert m(x1).shape == (1, 99)


# ---------------- filters ----------------

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(3))


def _feed(filt, model, g):
    model.w.grad = g.clone()
    filt()
    return model.w.grad.clone()


def test_ema_matches_the_update_rule():
    torch.manual_seed(0)
    m, alpha, lamb = Tiny(), 0.9, 2.0
    f = GrokfastEMA(m, alpha=alpha, lamb=lamb)
    h = None
    for _ in range(20):
        g = torch.randn(3)
        h = g.clone() if h is None else alpha * h + (1 - alpha) * g
        assert torch.allclose(_feed(f, m, g), g + lamb * h, atol=1e-6)


def test_ma_matches_window_mean_and_warmup():
    torch.manual_seed(0)
    m, w, lamb = Tiny(), 5, 3.0
    f = GrokfastMA(m, window_size=w, lamb=lamb)
    hist = []
    for t in range(23):
        g = torch.randn(3)
        hist.append(g)
        out = _feed(f, m, g)
        if len(hist) < w:  # official warm-up: no change until the window is full
            assert torch.allclose(out, g)
        else:
            mean = torch.stack(hist[-w:]).mean(0)
            assert torch.allclose(out, g + lamb * mean, atol=1e-5)


# ---------------- configs and training ----------------

def test_unknown_config_key_is_an_error():
    with pytest.raises(KeyError):
        resolve_config({"weight_dacay": 0.1})


def test_expand_grid_variants_and_tuple_keys():
    cfg = {"name": "t", "seeds": [0, 1],
           "variants": [{"label": "a", "filter": "none",
                         "grid": {"optimizer,weight_decay": [["adam", 0.01], ["adamw", 1.0]]}},
                        {"label": "b", "filter": "ema"}],
           "grid": {"lamb": [2.0, 5.0]}}
    runs = expand(cfg)
    assert len(runs) == 2 * 2 + 2 * 2
    a = [r for r in runs if r["label"] == "a"]
    assert {(r["params"]["optimizer"], r["params"]["weight_decay"]) for r in a} == {("adam", 0.01), ("adamw", 1.0)}
    assert all("lamb" not in r["params"] for r in a)  # variant grid replaces the top-level grid
    assert len({r["run_id"] for r in runs}) == len(runs)


def test_short_run_produces_complete_result():
    res = run({"max_steps": 30, "eval_every": 10, "filter": "ema", "device": "cpu"})
    m = res["metrics"]
    assert m["steps_run"] == 30 and not m["diverged"]
    assert res["history"]["step"] == [10, 20, 30]
    assert all(math.isfinite(v) for v in res["history"]["val_acc"])
    assert res["meta"]["n_params"] == 422784


def test_same_seed_same_run():
    a = run({"max_steps": 20, "eval_every": 10, "device": "cpu", "seed": 4})
    b = run({"max_steps": 20, "eval_every": 10, "device": "cpu", "seed": 4})
    assert a["history"]["val_loss"] == b["history"]["val_loss"]


# ---------------- reuse of earlier runs ----------------

def test_reused_prefix_equals_a_fresh_short_run():
    from grokstudy.experiments import reuse_prefix
    base = {"max_steps": 60, "eval_every": 10, "device": "cpu", "seed": 2, "filter": "ema"}
    long = run(base)
    short = run({**base, "max_steps": 30})
    cut = reuse_prefix(long, resolve_config({**base, "max_steps": 30}))
    assert cut is not None and cut["metrics"]["steps_run"] == 30
    assert cut["history"]["step"] == short["history"]["step"]
    assert cut["history"]["val_loss"] == short["history"]["val_loss"]
    assert cut["config"]["max_steps"] == 30


def test_no_reuse_when_the_new_run_would_go_further():
    from grokstudy.experiments import reuse_prefix
    base = {"max_steps": 30, "eval_every": 10, "device": "cpu"}
    res = run(base)
    assert reuse_prefix(res, resolve_config({**base, "max_steps": 60})) is None
    assert reuse_prefix(res, resolve_config({**base, "lr": 3e-3})) is None  # training setting differs


def test_reuse_cuts_at_the_new_stopping_point():
    import copy
    from grokstudy.experiments import reuse_prefix
    base = {"max_steps": 60, "eval_every": 10, "device": "cpu"}
    res = run(base)
    fake = copy.deepcopy(res)  # pretend it grokked at step 20 and kept going to 60
    fake["metrics"].update(step_val95=20, step_val99=50, grokked=True)
    cfg = resolve_config({**base, "max_steps": 100, "stop_acc": 0.95, "patience_steps": 10})
    cut = reuse_prefix(fake, cfg)
    assert cut["metrics"]["steps_run"] == 30 and cut["metrics"]["step_val95"] == 20
    assert cut["metrics"]["step_val99"] is None and max(cut["history"]["step"]) == 30


def test_stable_step():
    from analysis.common import stable_step
    run_ = {"history": {"step": [10, 20, 30, 40, 50], "val_acc": [0.5, 0.96, 0.4, 0.96, 0.93]}}
    assert stable_step(run_) == 40        # the dip at step 30 rules out step 20
    run_["history"]["val_acc"][-1] = 0.85
    assert stable_step(run_) is None      # never stays above 90%
