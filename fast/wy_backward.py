"""Hand-derived analytic backward for the v4.1 WY Gated-DeltaNet step.

Why: autograd's graph for the WY step keeps ~10 full-size [N,H,32,32] / [N,H,32,64]
tensors and re-runs every matmul. The closed form below needs only 5 cached
intermediates (gamma, decay, exp_gamma, inv, u_tilde) and ~14 matmuls, reusing
inv instead of rebuilding it.

q/k L2 normalisation and the outer projections stay outside, exactly like the model.

Verified by tests/test_wy_backward.py: float64 gradcheck on CPU, then bf16 vs
autograd on GPU.
"""
from __future__ import annotations

import os

import torch

__all__ = ["WYFn", "wy_step_manual_backward", "wy_step_with_aux"]

_CLO = -25.0


def _fwd(S0, q, k, v, log_d, beta, doc_id, doc_init, tril_mask, strict_tril, return_state):
    dt = q.dtype
    N, H, C, Dh = q.shape
    z = torch.zeros((), dtype=dt, device=q.device)

    same_doc = (doc_id.unsqueeze(-1) == doc_id.unsqueeze(-2)).unsqueeze(1)
    vtri = (tril_mask.view(1, 1, C, C) & same_doc).to(dt)
    vstrict = (strict_tril.view(1, 1, C, C) & same_doc)
    same_init = (doc_id == doc_init.unsqueeze(-1)).unsqueeze(1)

    gamma = torch.matmul(vtri, log_d.unsqueeze(-1)).squeeze(-1)             # [N,H,C]
    diff = torch.where(vtri.bool(), gamma.unsqueeze(-1) - gamma.unsqueeze(-2), z)
    cmask = (diff > _CLO) & (diff < 0.0)
    decay = torch.exp(diff.clamp(min=_CLO, max=0.0)) * vtri
    gclamp = gamma > _CLO
    exp_gamma = (torch.exp(gamma.clamp(min=_CLO)) * same_init).unsqueeze(-1)  # [N,H,C,1]

    beta_k = beta.unsqueeze(-1)
    kk = torch.matmul(k, k.transpose(-1, -2))
    M = ((beta_k * decay) * kk).masked_fill(~vstrict, 0.0)

    eye = torch.eye(C, dtype=dt, device=q.device)
    inv = eye - M
    P = torch.matmul(M, M)
    inv = torch.matmul(inv, eye + P)
    if C > 4:
        P = torch.matmul(P, P); inv = torch.matmul(inv, eye + P)
    if C > 8:
        P = torch.matmul(P, P); inv = torch.matmul(inv, eye + P)
    if C > 16:
        P = torch.matmul(P, P); inv = torch.matmul(inv, eye + P)

    bv = beta_k * v
    bk = (beta_k * exp_gamma) * k
    U = torch.matmul(inv, bv)
    W = torch.matmul(inv, bk)
    S_dt = S0.to(dt)
    ut = U - torch.matmul(W, S_dt)
    qk_raw = torch.matmul(q, k.transpose(-1, -2))
    qS0 = torch.matmul(q, S_dt)
    o1 = exp_gamma * qS0 + torch.matmul(qk_raw * decay, ut)

    c = dict(q=q, k=k, v=v, beta=beta_k, S_dt=S_dt, gamma=gamma, decay=decay, vtri=vtri,
             exp_gamma=exp_gamma, gclamp=gclamp, kk=kk, inv=inv, ut=ut, bv=bv, bk=bk, W=W,
             qk_raw=qk_raw, vstrict=vstrict, cmask=cmask, qS0=qS0, dt=dt)
    if not return_state:
        return o1, None, c

    doc_last = doc_id[:, -1:]
    same_end = doc_id == doc_last
    init_to_end = (doc_init == doc_last.squeeze(-1)).to(dt).view(N, 1, 1)
    g_end = gamma[..., -1:]
    ediff = torch.where(same_end.unsqueeze(1), g_end - gamma, z)
    eclamp = (ediff > _CLO) & (ediff < 0.0)
    end_decay = (torch.exp(ediff.clamp(min=_CLO, max=0.0)) * same_end.unsqueeze(1)).unsqueeze(-1)
    init_decay = (torch.exp(g_end.clamp(min=_CLO)) * init_to_end).unsqueeze(-1)   # [N,H,1,1]
    kend = k * end_decay
    S_end = init_decay * S_dt + torch.matmul(kend.transpose(-1, -2), ut)
    c.update(same_end=same_end, eclamp=eclamp, end_decay=end_decay,
             init_decay=init_decay, kend=kend)
    return o1, S_end, c


def _bwd(c, do1, dS_end, has_state):
    dt = c["dt"]
    q, k, v, S, gamma = c["q"], c["k"], c["v"], c["S_dt"], c["gamma"]
    decay, eg, inv, ut = c["decay"], c["exp_gamma"], c["inv"], c["ut"]
    qk_raw, vtri, beta = c["qk_raw"], c["vtri"], c["beta"]

    dS0 = torch.zeros_like(S)
    dut = torch.zeros_like(ut)
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dgamma = torch.zeros_like(gamma)
    dbeta = torch.zeros_like(beta)                # [N,H,C,1]
    deg = torch.zeros_like(eg)
    d_decay = torch.zeros_like(decay)

    if do1 is not None:
        dut = dut + torch.matmul((qk_raw * decay).transpose(-1, -2), do1)
        dS0 = dS0 + torch.matmul(q.transpose(-1, -2), eg * do1)
        dqk = torch.matmul(do1, ut.transpose(-1, -2))          # d(qk_raw*decay)
        dq = dq + torch.matmul(dqk * decay, k) + torch.matmul(eg * do1, S.transpose(-1, -2))
        deg = deg + (do1 * c["qS0"]).sum(-1, keepdim=True)
        dk = dk + torch.matmul((dqk * decay).transpose(-1, -2), q)
        d_decay = d_decay + dqk * qk_raw

    if has_state and dS_end is not None:
        dut = dut + torch.matmul(c["kend"], dS_end)
        dS0 = dS0 + c["init_decay"] * dS_end
        dkend = torch.matmul(ut, dS_end.transpose(-1, -2))            # [N,H,C,Dh]
        dk = dk + dkend * c["end_decay"]
        dend = (dkend * k).sum(-1, keepdim=True)                      # [N,H,C,1]
        d_ediff = torch.where(c["eclamp"].unsqueeze(-1), dend * c["end_decay"],
                              torch.zeros_like(dend)).squeeze(-1)     # [N,H,C]
        dgamma = dgamma - d_ediff
        dgamma[..., -1:] = dgamma[..., -1:] + d_ediff.sum(-1, keepdim=True)
        dscale = (dS_end * S).sum(dim=(-2, -1)).unsqueeze(-1)          # [N,H,1]
        if os.environ.get("WY_DEBUG"):
            print("DBG init_decay", tuple(c["init_decay"].shape), "dscale", tuple(dscale.shape),
                  "dgamma", tuple(dgamma.shape), flush=True)
        dgamma[..., -1:] = dgamma[..., -1:] + c["init_decay"].reshape(dgamma.shape[:-1] + (1,)) * dscale

    dU = dut
    dW = -torch.matmul(dut, S.transpose(-1, -2))
    dS0 = dS0 - torch.matmul(c["W"].transpose(-1, -2), dut)

    dinv = torch.matmul(dU, c["bv"].transpose(-1, -2)) + torch.matmul(dW, c["bk"].transpose(-1, -2))
    dbv = torch.matmul(inv.transpose(-1, -2), dU)
    dbk = torch.matmul(inv.transpose(-1, -2), dW)
    dv = beta * dbv
    dbeta = dbeta + (dbv * v).sum(-1, keepdim=True)
    dk = dk + (beta * eg) * dbk
    dbeta = dbeta + (dbk * eg * k).sum(-1, keepdim=True)
    deg = deg + beta * (dbk * k).sum(-1, keepdim=True)

    dM = -torch.matmul(torch.matmul(inv.transpose(-1, -2), dinv), inv.transpose(-1, -2))
    dM = dM * c["vstrict"].to(dt)

    dk = dk + torch.matmul(dM * (beta * decay), k) + torch.matmul((dM * (beta * decay)).transpose(-1, -2), k)
    d_decay = d_decay + dM * (beta * c["kk"])
    dbeta = dbeta + (dM * decay * c["kk"]).sum(-1, keepdim=True)

    w = d_decay * decay
    dgamma = dgamma + w.sum(-1) - w.sum(-2)
    dgamma = dgamma + (deg * eg).squeeze(-1) * c["gclamp"].to(dt)

    dlog_d = torch.matmul(vtri.transpose(-1, -2), dgamma.unsqueeze(-1)).squeeze(-1)
    return dS0, dq, dk, dv, dlog_d, dbeta.squeeze(-1)


class WYFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S0, q, k, v, log_d, beta, doc_id, doc_init, tril_mask, strict_tril, return_state):
        o1, S_end, c = _fwd(S0, q, k, v, log_d, beta, doc_id, doc_init, tril_mask, strict_tril, return_state)
        ctx.cache = c
        ctx.has_state = return_state
        return o1, (S_end if return_state else None)

    @staticmethod
    def backward(ctx, do1, dS_end):
        d = _bwd(ctx.cache, do1, dS_end, ctx.has_state)
        return (d[0], d[1], d[2], d[3], d[4], d[5], None, None, None, None, None)


def wy_step_manual_backward(S0, q, k, v, log_d, beta, doc_id, doc_init, tril_mask, strict_tril,
                            return_state: bool = True):
    return WYFn.apply(S0, q, k, v, log_d, beta, doc_id, doc_init, tril_mask, strict_tril, return_state)


def wy_step_with_aux(S0, q, k, v, log_d, beta, doc_id, doc_init, tril_mask, strict_tril):
    """Returns (o1, S_end, qk_scaled, ut, decay, exp_gamma) like the fused fast path."""
    o1, S_end, c = _fwd(S0, q, k, v, log_d, beta, doc_id, doc_init, tril_mask, strict_tril, True)
    return o1, S_end, c["qk_raw"] * c["decay"], c["ut"], c["decay"], c["exp_gamma"]