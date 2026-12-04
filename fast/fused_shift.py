"""Fused Causal2DShiftV4 pair (shift_qkv + shift_gate) for the 2D wavefront blocks.

Upstream builds the left/up neighbour tensors TWICE per layer:

    xqkv = self.shift_qkv(xn, doc, ...)   # allocates x_left, x_up  [B,Hg,Wg,D] each
    xg   = self.shift_gate(xn, doc, ...)  # allocates them AGAIN

At bs=64 that is 2 x 2 x 402 MB = 1.6 GB of pure elementwise traffic per layer
(~50 GB per forward+backward pass over 32 layers). The neighbours are identical,
only the mixing coefficients differ, so compute them once.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


def causal2d_shift_pair(
    x2d: torch.Tensor,                     # [B, Hg, Wg, D]
    doc_id_2d: torch.Tensor,               # [B, Hg, Wg]
    mix_left_a: torch.Tensor,              # [1,1,1,D] parameter of shift_a
    mix_up_a: torch.Tensor,
    mix_left_b: torch.Tensor,
    mix_up_b: torch.Tensor,
    prev_row_x: Optional[torch.Tensor] = None,
    prev_row_doc: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (shift_a(x2d), shift_b(x2d)) with the neighbour tensors built once."""
    B, Hg, Wg, D = x2d.shape
    dt = x2d.dtype

    x_left = torch.zeros_like(x2d)
    if Wg > 1:
        same_left = (doc_id_2d[:, :, 1:] == doc_id_2d[:, :, :-1]).unsqueeze(-1).to(dt)
        x_left[:, :, 1:, :] = x2d[:, :, :-1, :] * same_left
    x_up = x2d[:, :-1, :, :] if Hg > 1 else None
    if Hg > 1:
        same_up = (doc_id_2d[:, 1:, :] == doc_id_2d[:, :-1, :]).unsqueeze(-1).to(dt)
        x_up = torch.cat([torch.zeros_like(x2d[:, :1]), x2d[:, :-1] * same_up], dim=1)
    else:
        x_up = torch.zeros_like(x2d)
    if prev_row_x is not None and prev_row_doc is not None:
        same_top0 = (doc_id_2d[:, 0, :] == prev_row_doc).unsqueeze(-1).to(dt)
        x_up = torch.cat([(prev_row_x.to(dt) * same_top0).unsqueeze(1), x_up[:, 1:]], dim=1)

    def _mix(mix_left, mix_up):
        ml = torch.sigmoid(mix_left).to(dt) * 0.45
        mu = torch.sigmoid(mix_up).to(dt) * 0.35
        return x2d * (1.0 - ml - mu) + x_left * ml + x_up * mu

    return _mix(mix_left_a, mix_up_a), _mix(mix_left_b, mix_up_b)
