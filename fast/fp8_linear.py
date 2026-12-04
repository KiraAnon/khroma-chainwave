"""FP8 (E4M3) linear layer for the H200 main-trunk projections.

Apply ONLY to the 2D weight matrices of the 32 wavefront blocks:
    w_q, w_k, w_v, w_r, w_o, ffn.w_gate, ffn.w_up, ffn.w_down, vis_out_proj
Keep these in BF16:
    visual_stem (48-dim RGB input, quantisation kills the constellation signal),
    all WY matmuls (exp/decay domain needs headroom),
    MARFlowRGBHead, RMSNorm, ptr_q / ptr_k, hop_bridge.

Forward: dynamic per-tensor scaling -> torch._scaled_mm.
Backward: plain bf16 matmul on the saved activations (same convention as torchao
Float8Linear: fp8 only in the forward GEMM). This is an approximation, but it keeps
gradient dtype stable and avoids fp8 gradient scaling bugs.

Requires: CUDA (Hopper+) + PyTorch >= 2.4 with torch._scaled_mm.
Falls back to nn.Linear on any other device (ROCm / CPU), so the same code runs locally.
"""
from __future__ import annotations

import torch
import torch.nn as nn

FP8_MAX = 448.0          # e4m3fn
FP8_DTYPE = torch.float8_e4m3fn


def _has_scaled_mm() -> bool:
    return hasattr(torch, "_scaled_mm")


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, bias):
        x2 = x.reshape(-1, x.shape[-1])
        dt = torch.bfloat16
        sx = x2.detach().abs().amax().clamp(min=1e-8) / FP8_MAX
        sw = w.detach().abs().amax().clamp(min=1e-8) / FP8_MAX
        x8 = (x2 / sx).to(FP8_DTYPE)
        w8 = (w / sw).to(FP8_DTYPE)
        y = torch._scaled_mm(x8, w8.t(), scale_a=1.0 / sx, scale_b=1.0 / sw, out_dtype=dt)
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(x2, w)
        ctx.shape = x.shape
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, gy):
        x2, w = ctx.saved_tensors
        g2 = gy.reshape(-1, gy.shape[-1]).to(torch.bfloat16)
        xb = x2.to(torch.bfloat16)
        gx = g2 @ w.to(torch.bfloat16).t()
        gw = g2.t() @ xb
        return gx.reshape(ctx.shape), gw, None


class FP8Linear(nn.Module):
    """Drop-in nn.Linear replacement with an fp8 forward GEMM on Hopper."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, enabled: bool = True):
        super().__init__()
        self.inner = nn.Linear(in_features, out_features, bias=bias)
        self.enabled = enabled and _has_scaled_mm()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not x.is_cuda or x.dtype != torch.bfloat16:
            return self.inner(x)
        return _FP8LinearFn.apply(x, self.inner.weight, self.inner.bias)

    @property
    def weight(self):
        return self.inner.weight

    @property
    def bias(self):
        return self.inner.bias


def convert_to_fp8(model: nn.Module, keep_bf16_prefixes=("visual_stem", "flow_rgb_head",
                                                         "ptr_", "hop_bridge", "norm")) -> int:
    """Swap the trunk nn.Linear layers for FP8Linear in place. Returns the converted count."""
    if not (_has_scaled_mm() and torch.cuda.is_available()):
        return 0
    n = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            full = f"{name}.{child_name}" if name else child_name
            if any(k in full for k in keep_bf16_prefixes):
                continue
            if child.in_features % 16 != 0 or child.out_features % 16 != 0:
                continue
            setattr(module, child_name, FP8Linear(child.in_features, child.out_features,
                                                  child.bias is not None))
            getattr(module, child_name).inner.weight = child.weight
            if child.bias is not None:
                getattr(module, child_name).inner.bias = child.bias
            n += 1
    return n
