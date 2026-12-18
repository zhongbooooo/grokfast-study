"""Grokfast gradient filters (Lee et al., 2024).

Re-implemented from the update rules in the paper and in ``grokfast.py`` of the
official repository (https://github.com/ironjr/grokfast, MIT License). Both
filters are applied after ``loss.backward()`` and before ``optimizer.step()``;
they modify ``p.grad`` in place.

Grokfast-EMA (the method the paper calls "Grokfast"):
    h_t = alpha * h_{t-1} + (1 - alpha) * g_t,   with h_0 = g_0
    g_t <- g_t + lamb * h_t

Grokfast-MA:
    m_t = mean of the last ``window_size`` raw gradients (including g_t)
    g_t <- g_t + lamb * m_t, applied only once the window is full

The official MA keeps the window in a deque and sums all of it every step. We
keep a running sum instead (recomputed exactly every ``window_size`` steps so
rounding error cannot build up). The result is the same; it is just faster, so
our wall-clock numbers for MA are lower than the official ones.
"""

from collections import deque

import torch


def _params(model):
    return [p for p in model.parameters() if p.requires_grad]


def _grads(params):
    grads = [p.grad for p in params]
    if any(g is None for g in grads):
        raise RuntimeError("every trainable parameter needs a gradient before filtering")
    return grads


class GrokfastEMA:
    def __init__(self, model, alpha: float = 0.98, lamb: float = 2.0):
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        self.params = _params(model)
        self.alpha, self.lamb = float(alpha), float(lamb)
        self.state = None

    @torch.no_grad()
    def __call__(self):
        grads = _grads(self.params)
        if self.state is None:
            self.state = [g.detach().clone() for g in grads]
        else:
            torch._foreach_mul_(self.state, self.alpha)
            torch._foreach_add_(self.state, grads, alpha=1.0 - self.alpha)
        torch._foreach_add_(grads, self.state, alpha=self.lamb)


class GrokfastMA:
    def __init__(self, model, window_size: int = 100, lamb: float = 5.0):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.params = _params(model)
        self.w, self.lamb = int(window_size), float(lamb)
        self.buf = deque()
        self.sum = None
        self.count = 0

    @torch.no_grad()
    def __call__(self):
        grads = _grads(self.params)
        new = [g.detach().clone() for g in grads]
        if self.sum is None:
            self.sum = [torch.zeros_like(g) for g in new]
        if len(self.buf) == self.w:
            torch._foreach_sub_(self.sum, self.buf.popleft())
        self.buf.append(new)
        torch._foreach_add_(self.sum, new)
        self.count += 1
        if self.count % self.w == 0:  # exact recompute, removes rounding drift
            self.sum = [torch.stack(ts).sum(0) for ts in zip(*self.buf)]
        if len(self.buf) == self.w:
            torch._foreach_add_(grads, self.sum, alpha=self.lamb / self.w)


def build_filter(name: str, model, alpha=0.98, lamb=2.0, window_size=100):
    if name in (None, "none"):
        return None
    if name == "ema":
        return GrokfastEMA(model, alpha=alpha, lamb=lamb)
    if name == "ma":
        return GrokfastMA(model, window_size=window_size, lamb=lamb)
    raise ValueError(f"unknown filter {name!r}; choose none, ema or ma")
