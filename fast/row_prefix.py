"""Row-wavefront prefix carry without materialising the 402 MB/层 deltas tensor.

Upstream (_compute_row_prefix_for_next) builds
    deltas   = S_end_rows - S_in_rows * same_se         # [B,Hg,H,Dh,Dh]  << write+read
    cum_prev = match_f @ deltas.reshape(...)            # another 402 MB
    out_cum  = (deltas * match_last).sum(dim=1)
i.e. two full-size temporaries per Row layer. Both are algebraically the same as

    cum_prev = match_f @ S_end - (match_f * same_se) @ S_in
    out_cum  = sum_r match_last[r] (S_end[r] - same_se[r] S_in[r])

which needs zero full-size temporaries (the matmul accumulators are the outputs).

Also folds norm_bound_state into a single in-place multiply on the freshly produced
prefix tensor (it is a leaf of that subgraph, so autograd-safe).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


def row_prefix_fast(
    S_in_rows: torch.Tensor,     # [B, Hg, H, Dh, Dh]
    S_end_rows: torch.Tensor,    # [B, Hg, H, Dh, Dh]
    doc_id_2d: torch.Tensor,     # [B, Hg, Wg]
    gate_raw: torch.Tensor,      # [1,1,H,1,1] prefix_gate parameter
    max_fro: float = 12.0,
    prev_cum: Optional[torch.Tensor] = None,
    prev_cnt: Optional[torch.Tensor] = None,
    prev_doc: Optional[torch.Tensor] = None,
    need_carry_out: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    B, Hg, H, Dh, _ = S_end_rows.shape
    dt = S_end_rows.dtype
    dev = S_end_rows.device
    flat = H * Dh * Dh

    d_start = doc_id_2d[:, :, 0]
    d_end = doc_id_2d[:, :, -1]
    same_se = (d_start == d_end).to(dt)                              # [B,Hg]

    idx = torch.arange(Hg, device=dev)
    strict_row = idx.unsqueeze(1) > idx.unsqueeze(0)                 # [Hg,Hg]
    match_doc = (d_start.unsqueeze(2) == d_end.unsqueeze(1)) & strict_row   # [B,Hg,Hg]
    match_f = match_doc.to(dt)

    se_flat = S_end_rows.reshape(B, Hg, flat)
    si_flat = S_in_rows.reshape(B, Hg, flat)

    # cum_prev = match_f @ S_end - (match_f * same_se) @ S_in   (two accumulators, no deltas)
    cum_prev = torch.bmm(match_f, se_flat) - torch.bmm(match_f * same_se.unsqueeze(1), si_flat)
    cnt_prev = match_f.sum(dim=-1)

    if prev_cum is not None and prev_cnt is not None and prev_doc is not None:
        mp = (d_start == prev_doc.unsqueeze(1)).to(dt)
        cum_prev = cum_prev + prev_cum.to(dt).view(B, 1, flat) * mp.unsqueeze(-1)
        cnt_prev = cnt_prev + prev_cnt.to(dt).unsqueeze(1) * mp

    denom = cnt_prev.clamp(min=1.0).sqrt()                           # [B,Hg]
    has_prev = (cnt_prev > 0.5).to(dt)
    # head layout for broadcasting: [B,Hg,H,Dh*Dh]  (views only, nothing materialised)
    gate_h = torch.sigmoid(gate_raw.to(dt)).view(1, 1, H, 1)          # [1,1,H,1]
    cum_h = cum_prev.view(B, Hg, H, Dh * Dh)
    si_h = S_in_rows.to(dt).view(B, Hg, H, Dh * Dh)
    w = gate_h * has_prev.view(B, Hg, 1, 1) * (1.0 / denom.view(B, Hg, 1, 1))

    prefix = si_h + w * cum_h
    # norm_bound_state folded into one multiply (fro norm per (b,row,h))
    fro = prefix.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    prefix = (prefix * torch.clamp(max_fro / fro, max=1.0))
    prefix = prefix.view(B, Hg, H, Dh, Dh)

    if not need_carry_out:
        return prefix, None, None, None

    last_doc = d_end[:, -1]
    match_last = (d_end == last_doc.unsqueeze(1)).to(dt)             # [B,Hg]
    out_cum = ((se_flat * match_last.unsqueeze(-1)).sum(dim=1)
               - (si_flat * (match_last * same_se).unsqueeze(-1)).sum(dim=1)).view(B, H, Dh, Dh)
    out_cnt = match_last.sum(dim=1)
    if prev_cum is not None and prev_cnt is not None and prev_doc is not None:
        mp_last = (last_doc == prev_doc).to(dt)
        out_cum = out_cum + prev_cum.to(dt).view(B, H, Dh, Dh) * mp_last.view(B, 1, 1, 1)
        out_cnt = out_cnt + prev_cnt.to(dt) * mp_last
    return prefix, out_cum, out_cnt, last_doc