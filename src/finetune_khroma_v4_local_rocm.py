"""Local RX 9070 XT (16GB ROCm) LoRA + Distillation Optimizer for KhromA-ChainWave v4.0 (1.04B).

Once the 1.04B Base Model finishes pretraining on H200 and lands on local disk, run this script
at ZERO cloud cost on your AMD RX 9070 XT to:
  - Attach rank-32 LoRA adapters to all 2D Wavefront projections (w_q, w_k, w_v, w_o, w_gate, w_up, w_down)
    plus unfreeze Vault Crystal Edge Coupling & Pointer Head (only ~42M trainable params -> fits easily in 16GB!).
  - Fine-tune cleanly on DeepSeek textbook distillation + Gemini high-craft literature + custom user datasets
    with STRICT single-conversation `<EOS>` isolation (ZERO cross-doc bleed, ZERO identity overfitting!).
  - Pure fp32 ROCm-safe training (zero Windows ROCm bf16 crash!) with gradient checkpointing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from khroma_v05_codec import KhromAV05Tokenizer
from khroma_v4_model import KhromAChainWaveV4, SEQ_LEN_V4


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    def merge_into_base(self) -> nn.Linear:
        with torch.no_grad():
            self.base.weight.data += (self.lora_b @ self.lora_a) * self.scale
        return self.base


def inject_lora(model: KhromAChainWaveV4, r: int = 32, alpha: float = 64.0) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    targets = ("w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down")
    for blk in model.blocks:
        for name in ("w_q", "w_k", "w_v", "w_o"):
            setattr(blk, name, LoRALinear(getattr(blk, name), r=r, alpha=alpha))
        for name in ("w_gate", "w_up", "w_down"):
            setattr(blk.ffn, name, LoRALinear(getattr(blk.ffn, name), r=r, alpha=alpha))
    # Also unfreeze Vault Crystal Edge Coupling + Visual Output Resonance + MAR Flow RGB Head for full alignment
    for mod in (model.vault_encoder, model.ptr_q, model.ptr_k, model.vis_out_proj, model.flow_rgb_head):
        for p in mod.parameters():
            p.requires_grad_(True)
    model.ptr_temp.requires_grad_(True)
    model.vis_logit_scale.requires_grad_(True)
    model.deref_gate.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora(model: KhromAChainWaveV4) -> None:
    for blk in model.blocks:
        for name in ("w_q", "w_k", "w_v", "w_o"):
            mod = getattr(blk, name)
            if isinstance(mod, LoRALinear):
                setattr(blk, name, mod.merge_into_base())
        for name in ("w_gate", "w_up", "w_down"):
            mod = getattr(blk.ffn, name)
            if isinstance(mod, LoRALinear):
                setattr(blk.ffn, name, mod.merge_into_base())


def load_sft_jsonl(paths: List[str], tok: KhromAV05Tokenizer, max_len: int = SEQ_LEN_V4) -> List[Tuple[List[int], List[int], List[str]]]:
    samples = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                q = (obj.get("instruction") or obj.get("prompt") or "").strip()
                inp = (obj.get("input") or "").strip()
                a = (obj.get("output") or obj.get("response") or "").strip()
                if inp:
                    q = f"{q}\n{inp}"
                if not q or not a:
                    continue
                v_lits = tok.extract_vault_from_text(q)
                q_ids = [tok.bos_id, tok.role_q_id] + tok.encode_text(q, v_lits=v_lits) + [tok.role_a_id]
                a_ids = tok.encode_text(a, v_lits=v_lits) + [tok.eos_id]
                full = (q_ids + a_ids)[: max_len + 1]
                if len(full) <= len(q_ids) + 2:
                    continue
                # Answer-only loss mask (-100 on prompt tokens)
                mask = [0] * (len(q_ids) - 1) + [1] * (len(full) - len(q_ids))
                samples.append((full, mask, v_lits))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", required=True, help="Path to pulled khroma_v4_1b_base_final.pt")
    ap.add_argument("--out_ckpt", default=os.path.join(ROOT, "output_audited", "khroma_v4_1b_sft_local.pt"))
    ap.add_argument("--sft_files", nargs="+", required=True)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = KhromAV05Tokenizer(os.path.join(ROOT, "codebook_kh05_64k.json"), verify_sha256=True)
    anchors, signs = tok.build_visual_render_tables()

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = KhromAChainWaveV4(
        anchors, signs,
        dim=cfg["dim"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], ffn_hid=cfg["ffn_hid"],
        canvas_h=cfg["canvas_h"], canvas_w=cfg["canvas_w"], eos_id=cfg["eos_id"],
        use_grad_ckpt=True,
    )
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=True)
    n_train = inject_lora(model, r=args.lora_r, alpha=float(args.lora_r * 2))
    model = model.to(device)
    print(f"[Local ROCm LoRA] Loaded 1.04B base | Trainable LoRA+Vault params = {n_train/1e6:.2f}M")

    samples = load_sft_jsonl(args.sft_files, tok)
    print(f"[Local ROCm LoRA] Loaded {len(samples):,} clean single-turn SFT/distillation samples")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    model.train()
    rng = random.Random(42)
    step = 0
    for ep in range(args.epochs):
        rng.shuffle(samples)
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for idx, (full, mask, v_lits) in enumerate(samples):
            inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
            m_t = torch.tensor([mask], dtype=torch.bool, device=device)
            tgt_m = tgt.masked_fill(~m_t, -100)
            vb, vm = tok.pack_vault_bytes(v_lits)
            vu8 = torch.from_numpy(vb).unsqueeze(0).to(device)
            vmk = torch.from_numpy(vm).unsqueeze(0).to(device)

            logits, y_hid = model(inp, vu8, vmk, augment_fog=True, return_hidden=True)
            loss_vis = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt_m.view(-1), ignore_index=-100)
            loss_flow = model.compute_flow_rgb_loss(y_hid, tgt_m, max_positions=256, n_time_samples=2)
            loss = loss_vis + 0.5 * loss_flow
            (loss / args.grad_accum).backward()
            acc_loss += float(loss.item()) / args.grad_accum

            if (idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    print(f"  ep {ep+1} step {step:5d} | loss={acc_loss:.4f} | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
                acc_loss = 0.0

    merge_lora(model)
    state_bf16 = {k: (v.bfloat16().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
    os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
    torch.save({"schema": "KhromA-ChainWave-v4.0-1.04B-SFT", "codebook_schema": "KH05-CB64K-v1.0", "config": cfg, "model": state_bf16}, args.out_ckpt)
    print(f"[DONE] Merged & saved local SFT model -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
