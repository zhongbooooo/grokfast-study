"""Modular-arithmetic datasets.

Every example is the token sequence ``[x, <op>, y, <=>]`` and the target is
``x ∘ y (mod p)``. This is the format of Power et al. (2022) and of the
official Grokfast code (https://github.com/ironjr/grokfast, ``main.py``).

The official code only builds ``x * y (mod p)`` with ``0 <= x < p`` and
``0 < y < p`` (9312 equations for p = 97). We keep that domain for every task,
so all tasks have the same number of equations and division is always defined.

Unlike the official code, which splits the data 50/50 into train and
validation, we split the held-out part again into validation and test, so that
hyperparameters can be chosen on validation and results reported on test.
"""

from dataclasses import dataclass, fields

import torch

TASKS = ("add", "sub", "mul", "div", "poly")


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def make_equations(task: str, p: int):
    """Return ``inputs`` of shape (N, 4) and ``targets`` of shape (N,)."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {TASKS}")
    if task == "div" and not is_prime(p):
        raise ValueError("division needs a prime modulus")

    x = torch.arange(p)
    y = torch.arange(1, p)  # y != 0, as in the official code
    x, y = torch.cartesian_prod(x, y).T

    if task == "add":
        c = (x + y) % p
    elif task == "sub":
        c = (x - y) % p
    elif task == "mul":
        c = (x * y) % p
    elif task == "div":
        # x / y = x * y^(p-2) (Fermat's little theorem); entry 0 is never used
        inv = torch.tensor([pow(v, p - 2, p) if v else 0 for v in range(p)])
        c = (x * inv[y]) % p
    else:  # poly: x^2 + xy + y^2, one of the harder tasks of Power et al.
        c = (x * x + x * y + y * y) % p

    eq_token, op_token = p, p + 1
    inputs = torch.stack(
        [x, torch.full_like(x, op_token), y, torch.full_like(x, eq_token)], dim=1
    )
    return inputs, c


@dataclass
class Splits:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor

    def to(self, device):
        return Splits(*(getattr(self, f.name).to(device) for f in fields(self)))

    def sizes(self):
        return {"train": len(self.train_y), "val": len(self.val_y), "test": len(self.test_y)}


def make_splits(task: str, p: int, train_frac: float, seed: int) -> Splits:
    """Random split: ``train_frac`` of all equations for training, the rest
    divided equally between validation and test.

    The split uses its own random generator, so it depends only on ``seed``
    (not on anything else that consumes random numbers).
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    inputs, targets = make_equations(task, p)
    n = len(targets)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_train = int(round(train_frac * n))
    rest = perm[n_train:]
    n_val = len(rest) // 2
    tr, va, te = perm[:n_train], rest[:n_val], rest[n_val:]
    return Splits(inputs[tr], targets[tr], inputs[va], targets[va], inputs[te], targets[te])
