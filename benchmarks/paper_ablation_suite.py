"""ICLR/NeurIPS-Grade Iso-Data / Iso-Parameter Ablation & Scaling Suite for KhromA-ChainWave v4.1.

Runs 100% locally on AMD RX 9070 XT (pure fp32 ROCm-safe, ZERO cloud cost!) and outputs
publication-ready JSON + Markdown tables to `output_audited/paper_ablation_results.json`.

Experiments:
  [Exp 1] Iso-Total-Parameter (~35M) & Iso-Data Fair Benchmark (5 models, identical 64K corpus/seed/steps):
      M1: Standard Transformer (Llama-style RoPE + SwiGLU + Softmax Attention + tied 65K Embedding)
      M2: Standard 1D Linear Gated-DeltaNet (1D WY-DeltaNet + SwiGLU + tied 65K Embedding)
      M3: KhromA-ChainWave v4.1 Full (ZERO Embedding, ZERO lm_head, 2D Orthogonal Wavefront + Reset Gate + MAR Flow RGB)
      M4: Ablation — KhromA v4.1 w/o 2D Col-Wave (Row-Only 1D Wavefront, isolates 2D Orthogonal gain)
      M5: Ablation — KhromA v4.1 w/o Document Reset Gate (isolates cross-doc contamination on packed frames)
  [Exp 2] MAR Continuous 4x4 RGB Flow-Matching Pixel Denoiser Quantitative Audit (Bit Acc & Nearest-Glyph Acc)
  [Exp 3] Long-Context Inference Scaling Curve (L = 512 .. 16,384): Standard Transformer KV-Cache vs KhromA v4.1 O(1) State!
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from khroma_chat_model import RMSNorm
from khroma_v05_codec import KhromAV05Tokenizer, MAX_VAULT_V5, VAULT_OFFSET_V5, VOCAB_SIZE_V5
from khroma_v4_model import (
    Alternating2DWaveBlockV4,
    KhromAChainWaveV4,
    bf16_nilpotent_wy_step_masked,
)

DS_PATH = (
    r"C:\Users\Administrator\AppData\Local\Deepseek Harness EAC\dpx\dsh-environments"
    r"\eac-beta\home\Documents\deepseek-harness\default-workspace\deepseek_distill_sft.jsonl"
)
LIT_PATH = os.path.join(ROOT, "gemini_literature_sft.jsonl")
OUT_JSON = os.path.join(ROOT, "output_audited", "paper_ablation_results.json")

SEQ_LEN = 256  # 16x16 2D canvas for fast rigorous iso-compute ablation


# ---------------------------------------------------------------------------
# Baseline 1: Standard Llama-Style Transformer (RoPE + SwiGLU + Softmax Attn)
# ---------------------------------------------------------------------------
def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh]
    x1, x2 = x[..., ::2], x[..., 1::2]
    rx = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rx.flatten(-2)


class LlamaBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_hid: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, ffn_hid, bias=False)
        self.w_up = nn.Linear(dim, ffn_hid, bias=False)
        self.w_down = nn.Linear(ffn_hid, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head
        xn = self.norm1(x)
        q = apply_rope(self.wq(xn).view(B, L, H, Dh).transpose(1, 2), cos, sin)
        k = apply_rope(self.wk(xn).view(B, L, H, Dh).transpose(1, 2), cos, sin)
        v = self.wv(xn).view(B, L, H, Dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(o.transpose(1, 2).reshape(B, L, D))
        xn2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(xn2)) * self.w_up(xn2))
        return x


class BaselineTransformerLM(nn.Module):
    """Standard Llama-style Transformer with weight-tied 65K text nn.Embedding."""

    def __init__(self, vocab_size: int = VOCAB_SIZE_V5, dim: int = 384, n_layers: int = 6, n_heads: int = 6, ffn_hid: int = 1024):
        super().__init__()
        self.dim = dim
        self.d_head = dim // n_heads
        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([LlamaBlock(dim, n_heads, ffn_hid) for _ in range(n_layers)])
        self.ln_out = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight-tied standard practice!
        self._init_w()

    def _init_w(self):
        nn.init.normal_(self.embed.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, std=0.02)

    def _rope(self, L: int, device: torch.device, dtype: torch.dtype):
        half = self.d_head // 2
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
        pos = torch.arange(L, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv)
        return freqs.cos().to(dtype).view(1, 1, L, half), freqs.sin().to(dtype).view(1, 1, L, half)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(token_ids)
        cos, sin = self._rope(token_ids.size(1), x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.lm_head(self.ln_out(x))


# ---------------------------------------------------------------------------
# Baseline 2: Standard 1D Linear Gated-DeltaNet (Chunk=32 WY + SwiGLU + Tied Emb)
# ---------------------------------------------------------------------------
class DeltaNet1DBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_hid: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wr = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.w_decay = nn.Linear(dim, n_heads, bias=False)
        rates = torch.logspace(math.log10(0.002), math.log10(0.09), steps=n_heads)
        self.w_base = nn.Parameter(torch.log(torch.expm1(rates).clamp(min=1e-5)).clone())
        self.w_beta = nn.Linear(dim, n_heads, bias=True)
        nn.init.constant_(self.w_beta.bias, -0.9)
        self.head_norm = RMSNorm(self.d_head)
        self.norm2 = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, ffn_hid, bias=False)
        self.w_up = nn.Linear(dim, ffn_hid, bias=False)
        self.w_down = nn.Linear(ffn_hid, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head
        C = 32
        n_chunks = L // C
        xn = self.norm1(x)
        q = F.normalize(self.wq(xn).view(B, L, H, Dh).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(self.wk(xn).view(B, L, H, Dh).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        v = self.wv(xn).view(B, L, H, Dh)
        r = torch.sigmoid(self.wr(xn)).view(B, L, H, Dh)
        log_d = -F.softplus(self.w_decay(xn).float() + self.w_base.float().view(1, 1, H))
        beta = 0.92 * torch.sigmoid(self.w_beta(xn).float())

        eye_c = torch.eye(C, device=x.device, dtype=torch.float32)
        tril = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool))
        stril = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1)
        doc_z = torch.zeros((B, C), device=x.device, dtype=torch.long)
        doc_i = torch.zeros((B,), device=x.device, dtype=torch.long)

        S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=x.dtype)
        outs = []
        for ci in range(n_chunks):
            s0, s1 = ci * C, (ci + 1) * C
            o_c, S, _, _, _ = bf16_nilpotent_wy_step_masked(
                S,
                q[:, s0:s1].transpose(1, 2),
                k[:, s0:s1].transpose(1, 2),
                v[:, s0:s1].transpose(1, 2),
                log_d[:, s0:s1].transpose(1, 2),
                beta[:, s0:s1].transpose(1, 2),
                doc_z, doc_i, tril, stril, eye_c, return_state=True,
            )
            outs.append(o_c.transpose(1, 2))
        o = torch.cat(outs, dim=1)
        x = x + self.wo((self.head_norm(o) * r).reshape(B, L, D))
        xn2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(xn2)) * self.w_up(xn2))
        return x


class BaselineDeltaNet1DLM(nn.Module):
    """Standard 1D Linear Gated-DeltaNet with weight-tied 65K text nn.Embedding."""

    def __init__(self, vocab_size: int = VOCAB_SIZE_V5, dim: int = 384, n_layers: int = 6, n_heads: int = 6, ffn_hid: int = 1024):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([DeltaNet1DBlock(dim, n_heads, ffn_hid) for _ in range(n_layers)])
        self.ln_out = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(token_ids)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_out(x))


# ---------------------------------------------------------------------------
# Corpus Packing (Identical Train/Val Split for ALL 5 Models!)
# ---------------------------------------------------------------------------
def build_iso_dataset(tok: KhromAV05Tokenizer) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    docs: List[Tuple[List[int], List[str]]] = []
    for path in (DS_PATH, LIT_PATH):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                q = (obj.get("instruction") or obj.get("prompt") or "").strip()
                a = (obj.get("output") or obj.get("response") or "").strip()
                if q and a:
                    v_lits = tok.extract_vault_from_text(q)
                    ids = [tok.bos_id, tok.role_q_id] + tok.encode_text(q, v_lits=v_lits) + [tok.role_a_id] + tok.encode_text(a, v_lits=v_lits) + [tok.eos_id]
                    docs.append((ids, v_lits))
                else:
                    msgs = obj.get("conversations") or obj.get("messages")
                    if isinstance(msgs, list) and msgs:
                        first_q = ""
                        for m in msgs:
                            if m.get("role") in ("user", "human"):
                                first_q = (m.get("content") or m.get("value") or "").strip()
                                break
                        v_lits = tok.extract_vault_from_text(first_q)
                        ids = [tok.bos_id]
                        for m in msgs:
                            r = m.get("role") or m.get("from") or ""
                            c = (m.get("content") or m.get("value") or "").strip()
                            if not c:
                                continue
                            if r in ("user", "human"):
                                ids.append(tok.role_q_id)
                                ids.extend(tok.encode_text(c, v_lits=v_lits))
                            elif r in ("assistant", "gpt"):
                                ids.append(tok.role_a_id)
                                ids.extend(tok.encode_text(c, v_lits=v_lits))
                        ids.append(tok.eos_id)
                        if len(ids) > 12:
                            docs.append((ids, v_lits))

    rng = random.Random(2026)
    rng.shuffle(docs)
    n_val = max(200, len(docs) // 10)
    val_docs = docs[:n_val]
    trn_docs = docs[n_val:]

    def pack(doc_list):
        frames, vu8s, vmks = [], [], []
        cur_ids: List[int] = []
        cur_v: List[str] = []
        for ids, vl in doc_list:
            if not cur_ids:
                cur_v = vl
            else:
                # Strip vault pointers for packed Doc > 0
                ids = [tok.pad_id if x >= VAULT_OFFSET_V5 else x for x in ids]
            cur_ids.extend(ids)
            while len(cur_ids) >= SEQ_LEN + 1:
                frames.append(cur_ids[: SEQ_LEN + 1])
                vb, vm = tok.pack_vault_bytes(cur_v)
                vu8s.append(vb)
                vmks.append(vm)
                cur_ids = cur_ids[SEQ_LEN:]
                cur_v = []
        return np.asarray(frames, dtype=np.int64), np.asarray(vu8s, dtype=np.uint8), np.asarray(vmks, dtype=np.uint8)

    tr_t, tr_u, tr_m = pack(trn_docs)
    va_t, va_u, va_m = pack(val_docs)
    return tr_t, tr_u, tr_m, va_t, va_u, va_m


def train_and_eval_model(
    name: str,
    model: nn.Module,
    is_khroma: bool,
    disable_doc_reset: bool,
    data_pack,
    steps: int,
    batch_size: int,
    device: str,
) -> Dict[str, object]:
    tr_t, tr_u, tr_m, va_t, va_u, va_m = data_pack
    n_params = sum(p.numel() for p in model.parameters())
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.05)

    rng = np.random.default_rng(1234)
    t0 = time.time()
    model.train()
    tr_losses = []
    flow_losses = []

    for step in range(1, steps + 1):
        lr = 6e-4 * (step / 40.0) if step < 40 else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + math.cos(math.pi * (step - 40) / max(1, steps - 40)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = rng.integers(0, len(tr_t), size=batch_size)
        toks = torch.from_numpy(tr_t[idx]).to(device)
        inp, tgt = toks[:, :-1], toks[:, 1:]

        opt.zero_grad(set_to_none=True)
        if is_khroma:
            vu8 = torch.from_numpy(tr_u[idx]).to(device)
            vmk = torch.from_numpy(tr_m[idx]).to(device)
            doc_ids = torch.zeros_like(inp) if disable_doc_reset else model._compute_doc_ids(inp)
            lg, y_hid = model(inp, vu8, vmk, augment_fog=True, doc_ids=doc_ids, return_hidden=True)
            l_vis = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))
            l_flow = model.compute_flow_rgb_loss(y_hid, tgt, max_positions=512, n_time_samples=2)
            loss = l_vis + 0.5 * l_flow
            tr_losses.append(float(l_vis.item()))
            flow_losses.append(float(l_flow.item()))
        else:
            lg = model(inp)
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))
            tr_losses.append(float(loss.item()))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps:
            fl_s = f" | flow={flow_losses[-1]:.4f}" if flow_losses else ""
            print(f"  [{name}] step {step:4d}/{steps} | tr_loss={np.mean(tr_losses[-20:]):.4f}{fl_s} | {time.time()-t0:.1f}s", flush=True)

    train_s = time.time() - t0

    # Held-out Validation Evaluation (Exact same validation frames!)
    model.eval()
    val_nll_sum = 0.0
    val_tok_cnt = 0
    val_flow_sum = 0.0
    val_flow_cnt = 0
    val_bit_acc = None
    val_exact_glyph_acc = None

    with torch.no_grad():
        n_eval = min(len(va_t), 256)
        for s in range(0, n_eval, batch_size):
            toks = torch.from_numpy(va_t[s : s + batch_size]).to(device)
            inp, tgt = toks[:, :-1], toks[:, 1:]
            if is_khroma:
                vu8 = torch.from_numpy(va_u[s : s + batch_size]).to(device)
                vmk = torch.from_numpy(va_m[s : s + batch_size]).to(device)
                doc_ids = torch.zeros_like(inp) if disable_doc_reset else model._compute_doc_ids(inp)
                lg, y_hid = model(inp, vu8, vmk, augment_fog=False, doc_ids=doc_ids, return_hidden=True)
                val_flow_sum += float(model.compute_flow_rgb_loss(y_hid, tgt, max_positions=256, n_time_samples=1).item())
                val_flow_cnt += 1
                # MAR Pure-RGB Flow quantitative audit on first val batch!
                if s == 0:
                    cond_sub = y_hid[0, :64]  # [64, D]
                    tgt_sub = tgt[0, :64]
                    drawn = model.flow_rgb_head.sample_rgb48(cond_sub, steps=8)  # [64, 48]
                    tgt_rgb = model.target_ids_to_norm_rgb48(tgt_sub)
                    pred_bits = (drawn[:, 3:] > 0).float()
                    true_bits = (tgt_rgb[:, 3:] > 0).float()
                    val_bit_acc = float((pred_bits == true_bits).float().mean().item())
                    # Check agreement between MAR continuous RGB draw and top-1 Visual Resonance!
                    sign_bank = model.visual_stem.sign_table[:VAULT_OFFSET_V5].float()
                    flow_pred_id = torch.matmul(drawn[:, 3:].float(), sign_bank.t()).argmax(dim=-1)
                    vis_pred_id = lg[0, :64, :VAULT_OFFSET_V5].argmax(dim=-1)
                    val_exact_glyph_acc = float((flow_pred_id == vis_pred_id).float().mean().item())
            else:
                lg = model(inp)
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum")
            val_nll_sum += float(nll.item())
            val_tok_cnt += tgt.numel()

    val_loss = val_nll_sum / max(1, val_tok_cnt)
    val_ppl = math.exp(min(20.0, val_loss))
    res = {
        "model": name,
        "total_params_M": round(n_params / 1e6, 2),
        "vocab_table_params_M": 0.0 if is_khroma else round(VOCAB_SIZE_V5 * model.embed.embedding_dim / 1e6, 2),
        "train_seconds": round(train_s, 1),
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
    }
    if val_flow_cnt > 0:
        res["val_flow_rgb_mse"] = round(val_flow_sum / val_flow_cnt, 4)
        res["mar_45bit_acc"] = round(val_bit_acc * 100.0, 2) if val_bit_acc is not None else None
        res["mar_vs_vis_agreement_pct"] = round(val_exact_glyph_acc * 100.0, 2) if val_exact_glyph_acc is not None else None

    print(f"==> DONE [{name}] | Params={res['total_params_M']}M (VocabTbl={res['vocab_table_params_M']}M) | ValLoss={val_loss:.4f} | ValPPL={val_ppl:.2f}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Exp 3: Long-Context Scaling Benchmark (512 .. 16,384) — O(1) vs O(N^2)!
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_scaling_curve(anchors: torch.Tensor, signs: torch.Tensor, eos_id: int, device: str) -> List[Dict[str, object]]:
    print("\n" + "=" * 80)
    print("EXP 3: Long-Context Memory & Latency Scaling (512 -> 16,384, RX 9070 XT)")
    print("=" * 80)
    lengths = [512, 1024, 2048, 4096, 8192, 16384]
    rows = []

    # 1. Standard Transformer (12L, d=768, H=12) KV-cache + attention cost per token
    d, H, L_blk = 768, 12, 12
    Dh = d // H
    q_proj = nn.Linear(d, d, bias=False).to(device)
    o_proj = nn.Linear(d, d, bias=False).to(device)

    # 2. KhromA-ChainWave v4.1 (12L, d=768, H=12, W=32) O(1) recurrent step!
    km = KhromAChainWaveV4(anchors, signs, dim=d, n_layers=L_blk, n_heads=H, ffn_hid=2048, canvas_h=32, canvas_w=32, eos_id=eos_id).to(device).eval()
    vu8 = torch.zeros(1, MAX_VAULT_V5, 16, dtype=torch.uint8, device=device)
    vmk = torch.zeros(1, MAX_VAULT_V5, dtype=torch.uint8, device=device)
    st = km.init_state(vu8, vmk)
    # Warmup KhromA O(1) step
    cur_t = torch.tensor([100], dtype=torch.long, device=device)
    for _ in range(8):
        _, st = km.step(cur_t, st)
    torch.cuda.synchronize()

    # Exact O(1) KhromA state cache MB (12 layers, fp32)
    khroma_cache_bytes = 0
    for ls in st.layer_states:
        for v in ls.values():
            if isinstance(v, torch.Tensor):
                khroma_cache_bytes += v.numel() * v.element_size()
    khroma_cache_mb = khroma_cache_bytes / (1024 ** 2)

    for ctx_len in lengths:
        # Measure Transformer single-token decode attention over KV cache of length ctx_len (12 layers)
        torch.cuda.empty_cache()
        k_cache = torch.randn(L_blk, 1, H, ctx_len, Dh, device=device)
        v_cache = torch.randn(L_blk, 1, H, ctx_len, Dh, device=device)
        kv_mb = (k_cache.numel() + v_cache.numel()) * 4 / (1024 ** 2)
        x_in = torch.randn(1, 1, d, device=device)
        # Warmup
        q = q_proj(x_in).view(1, 1, H, Dh).transpose(1, 2)
        _ = F.scaled_dot_product_attention(q, k_cache[0], v_cache[0])
        torch.cuda.synchronize()
        t0 = time.time()
        n_rep = 20
        for _ in range(n_rep):
            for li in range(L_blk):
                q = q_proj(x_in).view(1, 1, H, Dh).transpose(1, 2)
                o = F.scaled_dot_product_attention(q, k_cache[li], v_cache[li])
                _ = o_proj(o.transpose(1, 2).reshape(1, 1, d))
        torch.cuda.synchronize()
        tf_ms = (time.time() - t0) / n_rep * 1000.0
        del k_cache, v_cache

        # Measure KhromA v4.1 full 12-layer O(1) step latency (constant at ANY ctx_len!)
        st.pos = ctx_len
        t0 = time.time()
        for _ in range(n_rep):
            _, st = km.step(cur_t, st)
        torch.cuda.synchronize()
        kh_ms = (time.time() - t0) / n_rep * 1000.0

        row = {
            "context_len": ctx_len,
            "transformer_kv_cache_MB": round(kv_mb, 2),
            "khroma_v4_state_cache_MB": round(khroma_cache_mb, 2),
            "transformer_attn_ms": round(tf_ms, 2),
            "khroma_v4_full_step_ms": round(kh_ms, 2),
        }
        rows.append(row)
        print(f"  L={ctx_len:5d} | Transformer KV={kv_mb:7.1f} MB ({tf_ms:5.2f} ms attn) | KhromA v4.1 State={khroma_cache_mb:5.1f} MB ({kh_ms:5.2f} ms full)", flush=True)

    del km, q_proj, o_proj
    torch.cuda.empty_cache()
    return rows


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Paper Ablation Suite | Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})", flush=True)
    tok = KhromAV05Tokenizer(os.path.join(ROOT, "codebook_kh05_64k.json"), verify_sha256=True)
    anchors, signs = tok.build_visual_render_tables()

    data_pack = build_iso_dataset(tok)
    print(f"[Data] Iso-Corpus ready: train={len(data_pack[0]):,} frames ({len(data_pack[0])*SEQ_LEN/1e6:.2f}M glyphs) | val={len(data_pack[3]):,} frames", flush=True)

    STEPS = 500
    BS = 8  # 500 * 8 * 256 = 1.024M glyphs per model — identical across all 5!

    results_models = []

    # M1: Standard Llama Transformer (~35.9M)
    torch.manual_seed(42)
    m1 = BaselineTransformerLM(VOCAB_SIZE_V5, dim=384, n_layers=6, n_heads=6, ffn_hid=1024)
    results_models.append(train_and_eval_model("M1_Transformer_Llama", m1, False, False, data_pack, STEPS, BS, device))

    # M2: Standard 1D Linear DeltaNet (~35.8M)
    torch.manual_seed(42)
    m2 = BaselineDeltaNet1DLM(VOCAB_SIZE_V5, dim=384, n_layers=6, n_heads=6, ffn_hid=1024)
    results_models.append(train_and_eval_model("M2_DeltaNet_1D_Linear", m2, False, False, data_pack, STEPS, BS, device))

    # M3: KhromA-ChainWave v4.1 FULL (ZERO Embedding, ZERO lm_head, 2D Orthogonal + Doc Reset + MAR Flow RGB, ~35.4M)
    torch.manual_seed(42)
    m3 = KhromAChainWaveV4(anchors, signs, dim=512, n_layers=8, n_heads=8, ffn_hid=1408, canvas_h=16, canvas_w=16, eos_id=tok.eos_id, use_grad_ckpt=False)
    results_models.append(train_and_eval_model("M3_KhromA_v41_Full_PureVisual", m3, True, False, data_pack, STEPS, BS, device))

    # M4: Ablation — KhromA v4.1 w/o 2D Col-Wave (Row-Only 1D Wavefront, ~35.4M)
    torch.manual_seed(42)
    m4 = KhromAChainWaveV4(anchors, signs, dim=512, n_layers=8, n_heads=8, ffn_hid=1408, canvas_h=16, canvas_w=16, eos_id=tok.eos_id, use_grad_ckpt=False)
    for i in range(len(m4.blocks)):
        m4.blocks[i] = Alternating2DWaveBlockV4(512, n_heads=8, axis="row", use_chain=((i + 1) % 4 == 0), ffn_hid=1408)
    results_models.append(train_and_eval_model("M4_Ablation_No2D_RowOnly", m4, True, False, data_pack, STEPS, BS, device))

    # M5: Ablation — KhromA v4.1 w/o Document Reset Gate (~35.4M)
    torch.manual_seed(42)
    m5 = KhromAChainWaveV4(anchors, signs, dim=512, n_layers=8, n_heads=8, ffn_hid=1408, canvas_h=16, canvas_w=16, eos_id=tok.eos_id, use_grad_ckpt=False)
    results_models.append(train_and_eval_model("M5_Ablation_NoDocResetGate", m5, True, True, data_pack, STEPS, BS, device))

    # Exp 3: Long-Context Scaling Curve (512 -> 16,384)
    scaling_rows = run_scaling_curve(anchors, signs, tok.eos_id, device)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    report = {
        "experiment": "KhromA-ChainWave v4.1 Paper Iso-Data / Iso-Param Ablation & Scaling Suite",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "seq_len": SEQ_LEN,
        "steps": STEPS,
        "batch_size": BS,
        "glyphs_per_model": STEPS * BS * SEQ_LEN,
        "models": results_models,
        "scaling_curve": scaling_rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"[ALL PAPER ABLATIONS COMPLETE!] Saved -> {OUT_JSON}")
    print("=" * 80)
    for r in results_models:
        print(f"  {r['model']:32s} | {r['total_params_M']:5.2f}M (Emb={r['vocab_table_params_M']:5.2f}M) | ValLoss={r['val_loss']:.4f} | PPL={r['val_ppl']:7.2f}")


if __name__ == "__main__":
    main()
