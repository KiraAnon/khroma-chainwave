"""SRAM-fused Triton kernel for the v4.1 Gated-DeltaNet WY step (forward only).

STATUS: NOT validated on an H200 in this workspace (the training box is busy and the
local card has no Triton installed). Treat as a starting point: run
scripts/h200_verify.sh first, which checks numerical equivalence and timing.

Design (one Triton program per (line, head)):
    line = 32 glyphs along the sweep axis, H = 24 heads, Dh = 64.
Everything (gamma, decay, M, the 5-step nilpotent inverse, U/W, the readout and
S_end) stays in registers/SRAM: q/k/v [32,64], S0 [64,64], plus 32x32 temporaries.
No [32,32] intermediate ever reaches HBM, which attacks upstream killers #1 and #2.

Backward is intentionally NOT hand-written here. Two supported paths:
  (a) keep autograd and use wy_fast.wy_step_fast (verified, 1.3-1.5x, zero risk);
  (b) use this kernel for inference / step() / sampling where no gradient is needed.
A hand-written backward is the next step once the forward kernel is validated.
"""
from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False
    triton = None
    tl = None


if HAS_TRITON:

    @triton.jit
    def _wy_fwd_kernel(
        Q, K, V, LOGD, BETA, DOC, DOC0, S0P, OP, SEP,
        H: tl.constexpr, C: tl.constexpr, Dh: tl.constexpr,
        CLAMP_LO: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n = pid // H
        h = pid % H

        ic = tl.arange(0, C)
        idd = tl.arange(0, Dh)
        rows = ic[:, None]
        cols = ic[None, :]

        q_base = ((n * H + h) * C) * Dh
        q = tl.load(Q + q_base + rows * Dh + idd[None, :]).to(tl.float32)
        k = tl.load(K + q_base + rows * Dh + idd[None, :]).to(tl.float32)
        v = tl.load(V + q_base + rows * Dh + idd[None, :]).to(tl.float32)

        ld = tl.load(LOGD + (n * H + h) * C + ic).to(tl.float32)
        be = tl.load(BETA + (n * H + h) * C + ic).to(tl.float32)
        doc = tl.load(DOC + n * C + ic)

        s_base = (n * H + h) * Dh * Dh
        S0 = tl.load(S0P + s_base + idd[:, None] * Dh + idd[None, :]).to(tl.float32)
        doc0 = tl.load(DOC0 + n)

        same = tl.where(doc[:, None] == doc[None, :], 1.0, 0.0)
        tril = tl.where(rows >= cols, 1.0, 0.0)
        strict = tl.where(rows > cols, 1.0, 0.0)

        gamma = tl.sum(tril * same * ld[None, :], axis=1)
        diff = tl.maximum(tl.minimum(gamma[:, None] - gamma[None, :], 0.0), CLAMP_LO)
        decay = tl.exp(diff) * tril * same
        exp_gamma = tl.exp(tl.maximum(gamma, CLAMP_LO)) * tl.where(doc == doc0, 1.0, 0.0)

        beta_c = be[:, None]
        M = (beta_c * decay) * tl.dot(k, tl.trans(k)) * strict

        eye = tl.where(rows == cols, 1.0, 0.0)
        inv = eye - M
        P = tl.dot(M, M)
        inv = tl.dot(inv, eye + P)
        P = tl.dot(P, P)
        inv = tl.dot(inv, eye + P)
        P = tl.dot(P, P)
        inv = tl.dot(inv, eye + P)
        P = tl.dot(P, P)
        inv = tl.dot(inv, eye + P)

        U = tl.dot(inv, beta_c * v)
        W = tl.dot(inv, (beta_c * exp_gamma[:, None]) * k)
        u_tilde = U - tl.dot(W, S0)

        o1 = exp_gamma[:, None] * tl.dot(q, S0) + tl.dot(tl.dot(q, tl.trans(k)) * decay, u_tilde)

        last_doc = tl.load(DOC + n * C + (C - 1))
        same_end = tl.where(doc == last_doc, 1.0, 0.0)
        init_to_end = 1.0 if doc0 == last_doc else 0.0
        gamma_end = tl.sum(tl.where(ic == C - 1, gamma, 0.0))
        end_decay = tl.exp(tl.maximum(tl.minimum(gamma_end - gamma, 0.0), CLAMP_LO)) * same_end
        init_decay = tl.exp(tl.maximum(gamma_end, CLAMP_LO)) * init_to_end
        S_end = init_decay * S0 + tl.dot(tl.trans(k * end_decay[:, None]), u_tilde)

        tl.store(OP + q_base + rows * Dh + idd[None, :], o1)
        tl.store(SEP + s_base + idd[:, None] * Dh + idd[None, :], S_end)


def wy_forward_triton(
    S0: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_d: torch.Tensor,
    beta: torch.Tensor,
    doc_id: torch.Tensor,
    doc_id_init: torch.Tensor,
    clamp_lo: float = -25.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward-only fused WY. Requires a CUDA/ROCm device with Triton installed."""
    assert HAS_TRITON, "triton not available in this environment"
    N, H, C, Dh = q.shape
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    S0 = S0.contiguous()
    log_d = log_d.contiguous().float()
    beta = beta.contiguous().float()
    doc_id = doc_id.contiguous()
    doc_id_init = doc_id_init.contiguous()
    o = torch.empty_like(v)
    S_end = torch.empty_like(S0)
    _wy_fwd_kernel[(N * H,)](
        q, k, v, log_d, beta, doc_id, doc_id_init, S0, o, S_end,
        H=H, C=C, Dh=Dh, CLAMP_LO=clamp_lo, num_warps=4, num_stages=1,
    )
    return o, S_end


def wy_forward_dispatch(S0, q, k, v, log_d, beta, doc_id, doc_id_init, use_triton: bool = True):
    """Triton when available, otherwise the verified recurrent definition."""
    if use_triton and HAS_TRITON and q.is_cuda:
        return wy_forward_triton(S0, q, k, v, log_d, beta, doc_id, doc_id_init)
    from .wy_fast import wy_recurrent_reference
    return wy_recurrent_reference(S0, q, k, v, log_d, beta, doc_id, doc_id_init)
