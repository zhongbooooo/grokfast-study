"""The transformer used by the official Grokfast code for algorithmic data.

Same architecture and the same parameter count as ``Decoder`` in
https://github.com/ironjr/grokfast/blob/main/main.py (MIT License): 2 layers,
width 128, 4 heads, causal attention, loss on the answer position only.

Two notes for anyone reading the code:
* The block adds the attention output to the *normalised* input
  (``x = ln_1(x); x = x + attn(x)``), not to the raw residual stream. This is
  how the official code does it, and we keep it so the reproduction is exact.
* The official model has 5 position embeddings but only 4 input positions are
  ever used. We keep 5 so the parameter count (and weight norm) match.

The only interface change: ``forward`` takes batch-first input of shape
(batch, seq) and returns the logits at the last position, shape (batch, vocab).
"""

import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.ln_2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads)  # sequence-first
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x, attn_mask):
        x = self.ln_1(x)
        a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x


class Decoder(nn.Module):
    def __init__(self, dim=128, num_layers=2, num_heads=4, num_tokens=99, seq_len=5):
        super().__init__()
        self.token_embeddings = nn.Embedding(num_tokens, dim)
        self.position_embeddings = nn.Embedding(seq_len, dim)
        self.layers = nn.ModuleList([Block(dim, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_tokens, bias=False)
        self._masks = {}

    def _mask(self, n, device, dtype):
        key = (n, device, dtype)
        if key not in self._masks:
            m = torch.full((n, n), float("-inf"), device=device, dtype=dtype)
            self._masks[key] = torch.triu(m, diagonal=1)
        return self._masks[key]

    def forward(self, x):
        x = x.T  # (seq, batch), as in the official code
        h = self.token_embeddings(x)
        positions = torch.arange(x.shape[0], device=x.device).unsqueeze(-1)
        h = h + self.position_embeddings(positions).expand_as(h)
        mask = self._mask(x.shape[0], h.device, h.dtype)
        for layer in self.layers:
            h = layer(h, mask)
        h = self.ln_f(h)
        return self.head(h[-1])  # logits for the answer token


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def weight_norm(model: nn.Module) -> torch.Tensor:
    """Global L2 norm of all parameters (as a 0-dim tensor, no host sync)."""
    norms = torch._foreach_norm([p.detach() for p in model.parameters()])
    return torch.linalg.vector_norm(torch.stack(norms))
