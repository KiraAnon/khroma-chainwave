"""Chunked (online) cross-entropy for the zero-lm_head visual-prototype resonance head.

Why: the stock path materializes logits [B*L, 65792] bf16 (8.6 GB at bs=64), then
log_softmax keeps another copy and the bf16 gradient a third one (~26 GB total).
That tensor is a main reason the 1.03B model is forced into full 32-layer
gradient checkpointing.

This computes the same loss with O(tile) memory: an online LogSumExp pass over the
vocab/token tiles, then one recompute pass in backward for dL/dvis_q and dL/dvis_k.

Contract (bit-for-bit in fp32, up to reduction order):
    loss = mean_i( logsumexp_j(z_ij) - z_i,target_i )
    z    = concat( scale * <vis_q, vis_k> , z_vault )
Same gradients as F.cross_entropy over that concatenation, including gradient flow
into vis_k (so the shared visual_stem keeps receiving gradient).
"""
from __future__ import annotations

from typing import Tuple

import torch

__all__ = ["visual_prototype_cce", "VisualPrototypeCCE"]


def _tile_sizes(n_tok: int, n_vocab: int, budget_elems: int = 16_000_000) -> Tuple[int, int]:
    vt = min(n_vocab, 8192)
    tt = max(1, min(n_tok, budget_elems // max(1, vt)))
    return tt, vt


class VisualPrototypeCCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vis_q, vis_k, z_vault, target, scale, ignored_index: int = -100):
        N, D = vis_q.shape
        V = vis_k.shape[0]
        K = z_vault.shape[1]
        dev = vis_q.device
        s = scale.float()
        valid = target != ignored_index
        n_valid = int(valid.sum().item())

        # z of the true class (direct dot products, no tile materialisation)
        main = target.clamp(0, V - 1)
        z_main = torch.einsum("nd,nd->n", vis_q.float(), vis_k[main].float()) * s
        if K > 0:
            z_v = torch.gather(z_vault.float(), 1, (target - V).clamp(0, K - 1).unsqueeze(1)).squeeze(1)
            z_t = torch.where(target >= V, z_v, z_main)
        else:
            z_t = z_main
        z_t = torch.where(valid, z_t, torch.zeros_like(z_t))

        tt, vt = _tile_sizes(N, V)
        rm = torch.full((N,), -float("inf"), device=dev, dtype=torch.float32)
        rs = torch.zeros((N,), device=dev, dtype=torch.float32)
        dt = vis_q.dtype

        for t0 in range(0, N, tt):
            t1 = min(N, t0 + tt)
            q_dt = vis_q[t0:t1]
            m = rm[t0:t1]
            ssum = rs[t0:t1]
            for v0 in range(0, V, vt):
                v1 = min(V, v0 + vt)
                z = torch.matmul(q_dt, vis_k[v0:v1].t()).float() * s
                m_new = torch.maximum(m, z.max(dim=1).values)
                ssum = ssum * torch.exp(m - m_new) + torch.exp(z - m_new.unsqueeze(1)).sum(dim=1)
                m = m_new
            if K > 0:
                zv = z_vault[t0:t1].float()
                m_new = torch.maximum(m, zv.max(dim=1).values)
                ssum = ssum * torch.exp(m - m_new) + torch.exp(zv - m_new.unsqueeze(1)).sum(dim=1)
                m = m_new
            rm[t0:t1] = m
            rs[t0:t1] = ssum

        lse = rm + torch.log(rs.clamp(min=1e-30))
        loss = ((lse - z_t) * valid.float()).sum() / max(1, n_valid)

        ctx.save_for_backward(vis_q, vis_k, z_vault, target, scale, lse)
        ctx.n_valid = max(1, n_valid)
        ctx.tt, ctx.vt, ctx.V, ctx.K = tt, vt, V, K
        ctx.ignored_index = ignored_index
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        vis_q, vis_k, z_vault, target, scale, lse = ctx.saved_tensors
        N, D = vis_q.shape
        V, K = ctx.V, ctx.K
        dev = vis_q.device
        dt = vis_q.dtype
        s = scale.float()
        valid = target != ctx.ignored_index
        valid_f = valid.float()
        g_scalar = grad_out.float() / ctx.n_valid
        tt, vt = ctx.tt, ctx.vt
        onehot_v = target.clamp(0, V - 1)
        vault_hot = (target - V).clamp(0, max(0, K - 1))

        grad_q = torch.zeros(N, D, device=dev, dtype=torch.float32)
        grad_k = torch.zeros_like(vis_k, dtype=torch.float32)
        grad_vault = torch.zeros_like(z_vault, dtype=torch.float32)
        grad_scale_acc = torch.zeros((), device=dev, dtype=torch.float32)

        for t0 in range(0, N, tt):
            t1 = min(N, t0 + tt)
            q_dt = vis_q[t0:t1]
            lse_t = lse[t0:t1].unsqueeze(1)
            rows = torch.arange(t1 - t0, device=dev)
            oh = onehot_v[t0:t1]
            vf = valid_f[t0:t1].unsqueeze(1)
            gq_acc = torch.zeros(t1 - t0, D, device=dev, dtype=torch.float32)

            for v0 in range(0, V, vt):
                v1 = min(V, v0 + vt)
                k_dt = vis_k[v0:v1]
                dot = torch.matmul(q_dt, k_dt.t()).float()
                z = dot * s
                p = torch.exp(z - lse_t) * vf                    # softmax over full vocab
                in_range = (oh >= v0) & (oh < v1) & valid[t0:t1] & (target[t0:t1] < V)
                p[rows[in_range], oh[in_range] - v0] -= 1.0
                grad_scale_acc += (p * dot).sum() * g_scalar
                p_dt = (p * (s * g_scalar)).to(dt)
                grad_k[v0:v1] += torch.matmul(p_dt.t(), q_dt).float()
                gq_acc += torch.matmul(p_dt, k_dt).float()
            grad_q[t0:t1] = gq_acc

            if K > 0:
                zv = z_vault[t0:t1].float()
                pv = torch.exp(zv - lse_t) * vf
                in_v = (target[t0:t1] >= V) & valid[t0:t1]
                pv[rows[in_v], vault_hot[t0:t1][in_v]] -= 1.0
                pv *= g_scalar  # vault logits are already temperature-scaled upstream
                grad_vault[t0:t1] = pv

        return grad_q.to(dt), grad_k.to(dt), grad_vault.to(z_vault.dtype), None, grad_scale_acc.to(scale.dtype), None


def visual_prototype_cce(vis_q, vis_k, z_vault, target, scale, ignored_index: int = -100):
    return VisualPrototypeCCE.apply(vis_q, vis_k, z_vault, target, scale, ignored_index)