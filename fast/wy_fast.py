"""Optimized Pure-PyTorch Gated-DeltaNet WY operator for KhromA-ChainWave v4.1.

All paths are mathematically identical to upstream bf16_nilpotent_wy_step_masked:
  1. Merge GEMMs that share an operand (W@S0 + q@S0 + q2@S0 -> one bmm;
     q@k^T + q2@k^T -> one bmm) => fewer kernels / fewer HBM round-trips.
  2. No extra copies of S_init, no float() casts of masks, explicit zeros kept.
  3. fp32 only where the reference uses fp32 (gamma / exp / clamp domain).
  4. Ships a token-by-token recurrent reference (the mathematical definition),
     so a future Triton kernel can be validated independently of the WY algebra.

Runs unchanged on CPU, ROCm (RX 9070 XT) and CUDA (H200).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch


ZERO = 0.0


def wy_recurrent_reference(
    S_init: torch.Tensor,       # [N, H, Dh, Dh]
    q: torch.Tensor,            # [N, H, C, Dh]
    k: torch.Tensor,            # [N, H, C, Dh]
    v: torch.Tensor,            # [N, H, C, Dh]
    log_d: torch.Tensor,        # [N, H, C] fp32
    beta: torch.Tensor,         # [N, H, C] fp32
    doc_id: torch.Tensor,       # [N, C] int64
    doc_init: torch.Tensor,     # [N] int64
    return_state: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """S_t = d_t S_{t-1} + beta_t k_t^T (v_t - k_t (d_t S_{t-1})), doc boundary => S = 0.

    This is the mathematical definition implemented by step(); the chunk algebra must match it.
    """
    dt = q.dtype
    N, H, C, Dh = q.shape
    S = S_init.to(dt).clone()
    outs = []
    prev_doc = doc_init
    for t in range(C):
        cur = doc_id[:, t]
        reset = (cur != prev_doc).view(N, 1, 1, 1)
        S = torch.where(reset, torch.zeros_like(S), S)
        prev_doc = cur
        dec = torch.exp(log_d[:, :, t].clamp(min=-25.0)).to(dt).unsqueeze(-1).unsqueeze(-1)
        S = dec * S
        kS = torch.einsum("nhd,nhde->nhe", k[:, :, t], S)
        u = beta[:, :, t].to(dt).unsqueeze(-1) * (v[:, :, t] - kS)
        S = S + torch.einsum("nhd,nhe->nhde", k[:, :, t], u)
        outs.append(torch.einsum("nhd,nhde->nhe", q[:, :, t], S))
    o = torch.stack(outs, dim=2)
    return o, (S if return_state else None)


def wy_step_fast(
    S_init: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_d: torch.Tensor,
    beta: torch.Tensor,
    doc_id: torch.Tensor,
    doc_id_init: torch.Tensor,
    tril_mask: torch.Tensor,
    strict_tril: torch.Tensor,
    eye_c: torch.Tensor,
    return_state: bool = True,
    q2: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], tuple]:
    """Merged-GEMM WY step.

    q2 (optional, [N,H,C,Dh]) : ChunkChain 2-hop query, fused into the same q@S0 and q@k^T GEMMs.

    Returns (o1, S_next, aux) with aux = (qk, u_tilde, decay, exp_gamma, o2).
    o2 is None unless q2 was supplied.
    """
    dt = q.dtype
    N, H, C, Dh = q.shape
    f32 = torch.float32

    # Keep [N,1,C,C] shapes exactly like upstream, so matmul broadcasts over heads
    same_doc = (doc_id.unsqueeze(-1) == doc_id.unsqueeze(-2)).unsqueeze(1)   # [N,1,C,C]
    valid_tril = tril_mask.view(1, 1, C, C) & same_doc                       # [N,1,C,C]
    valid_strict = strict_tril.view(1, 1, C, C) & same_doc
    valid_tril_bf = valid_tril.to(dt)
    same_init = (doc_id == doc_id_init.unsqueeze(-1)).unsqueeze(1)           # [N,1,C]

    gamma = torch.matmul(valid_tril.to(f32), log_d.to(f32).unsqueeze(-1)).squeeze(-1)
    diff = torch.where(valid_tril, gamma.unsqueeze(-1) - gamma.unsqueeze(-2), torch.tensor(ZERO, dtype=f32, device=gamma.device))
    decay = torch.exp(diff.clamp(min=-25.0, max=0.0)).to(dt) * valid_tril_bf
    exp_gamma = (torch.exp(gamma.clamp(min=-25.0)) * same_init).to(dt).unsqueeze(-1)

    beta_dt = beta.to(dt).unsqueeze(-1)
    kk = torch.matmul(k, k.transpose(-1, -2))
    M = ((beta_dt * decay) * kk).masked_fill(~valid_strict, ZERO)

    eye_dt = eye_c.to(dt)
    inv_A = eye_dt - M
    P = torch.matmul(M, M)
    inv_A = torch.matmul(inv_A, eye_dt + P)
    if C > 4:
        P = torch.matmul(P, P)
        inv_A = torch.matmul(inv_A, eye_dt + P)
    if C > 8:
        P = torch.matmul(P, P)
        inv_A = torch.matmul(inv_A, eye_dt + P)
    if C > 16:
        P = torch.matmul(P, P)
        inv_A = torch.matmul(inv_A, eye_dt + P)

    U = torch.matmul(inv_A, beta_dt * v)
    W = torch.matmul(inv_A, (beta_dt * exp_gamma) * k)

    S_dt = S_init.to(dt)
    # One GEMM for [W; q; q2] @ S0
    if q2 is None:
        stacked = torch.cat([W, q], dim=-2)
    else:
        stacked = torch.cat([W, q, q2], dim=-2)
    WS = torch.matmul(stacked, S_dt)
    u_tilde = U - WS[:, :, :C]

    # One GEMM for [q; q2] @ k^T, matrix reused for both readouts
    qs = q if q2 is None else torch.cat([q, q2], dim=-2)
    qk_raw = torch.matmul(qs, k.transpose(-1, -2))
    qk = qk_raw * decay

    eg = exp_gamma if q2 is None else exp_gamma.repeat(1, 1, 2, 1)
    o_all = eg * WS[:, :, C:] + torch.matmul(qk, u_tilde)
    if q2 is None:
        o1, o2 = o_all, None
    else:
        o1, o2 = o_all[:, :, :C], o_all[:, :, C:]

    if not return_state:
        return o1, None, (qk_raw[:, :, :C], u_tilde, decay, exp_gamma, o2)

    doc_last = doc_id[:, -1:]
    same_end = doc_id == doc_last
    init_to_end = (doc_id_init == doc_last.squeeze(-1)).to(f32).view(N, 1, 1)
    gamma_end = gamma[..., -1:]
    end_diff = torch.where(same_end.unsqueeze(1), gamma_end - gamma, torch.tensor(ZERO, dtype=f32, device=gamma.device))
    end_decay = (torch.exp(end_diff.clamp(min=-25.0, max=0.0)) * same_end.unsqueeze(1)).to(dt).unsqueeze(-1)
    init_decay = (torch.exp(gamma_end.clamp(min=-25.0)) * init_to_end).to(dt).unsqueeze(-1)
    S_next = init_decay * S_dt + torch.matmul((k * end_decay).transpose(-1, -2), u_tilde)
    return o1, S_next, (qk_raw[:, :, :C], u_tilde, decay, exp_gamma, o2)