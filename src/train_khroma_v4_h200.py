"""KhromA-ChainWave v4.0 (1.04B) H200 Pure-BF16 Pretraining Engine.

100% Pure From-Scratch Pretraining (Zero Text nn.Embedding, Zero Attention, Exact Document Reset Gate):
  - Architecture : 30L / dim=1536 / 24H / SwiGLU 4096 / 65,816 KhromA v0.5 64K Visual Vocab (~1.04B params)
  - Precision    : Pure BF16 TensorCore + Selective Gradient Checkpointing + Fused AdamW
  - Throughput   : ~55K-85K non-pad 64K glyphs/sec on single NVIDIA H200 (141GB HBM3e)
  - Safety       : Auto-saves resumable checkpoint every `--save_every_min` minutes + graceful Ctrl-C / time-cap save!
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from khroma_v05_codec import KhromAV05Tokenizer, MAX_VAULT_V5, VAULT_OFFSET_V5
from khroma_v4_model import KhromAChainWaveV4, SEQ_LEN_V4


class ShardedMmapDataset:
    """Zero-copy memory-mapped shard reader over packed 32x32=1,024 64K visual frames."""

    def __init__(self, data_dir: str, seed: int = 42):
        tok_files = sorted(glob.glob(os.path.join(data_dir, "shard_*_tok.npy")))
        assert tok_files, f"No packed shards found in {data_dir}!"
        self.shards = []
        self.cum_sizes = [0]
        for tf in tok_files:
            base = tf[:-8]  # strip _tok.npy
            tok = np.load(tf, mmap_mode="r")
            vu8 = np.load(base + "_vu8.npy", mmap_mode="r")
            vmk = np.load(base + "_vmk.npy", mmap_mode="r")
            self.shards.append((tok, vu8, vmk))
            self.cum_sizes.append(self.cum_sizes[-1] + len(tok))
        self.total_frames = self.cum_sizes[-1]
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int):
        idxs = self.rng.integers(0, self.total_frames, size=batch_size)
        toks = np.empty((batch_size, SEQ_LEN_V4 + 1), dtype=np.int64)
        vu8s = np.empty((batch_size, MAX_VAULT_V5, 16), dtype=np.uint8)
        vmks = np.empty((batch_size, MAX_VAULT_V5), dtype=np.uint8)
        for bi, gidx in enumerate(idxs):
            # Binary search shard
            s_i = int(np.searchsorted(self.cum_sizes, gidx, side="right")) - 1
            loc = int(gidx - self.cum_sizes[s_i])
            tok, vu8, vmk = self.shards[s_i]
            toks[bi] = tok[loc]
            vu8s[bi] = vu8[loc]
            vmks[bi] = vmk[loc]
        return (
            torch.from_numpy(toks),
            torch.from_numpy(vu8s),
            torch.from_numpy(vmks),
        )


def lr_schedule(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def save_checkpoint(
    path: str,
    model: KhromAChainWaveV4,
    opt: Optional[torch.optim.Optimizer],
    step: int,
    glyphs_seen: int,
    loss_ema: float,
    weights_only: bool = False,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Save compact BF16 weights for fast local download (~2.08 GB) + optional full resume state
    state_bf16 = {k: (v.bfloat16().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
    payload = {
        "schema": "KhromA-ChainWave-v4.1-1.03B-PureVisualDual",
        "codebook_schema": "KH05-CB64K-v1.0",
        "config": {
            "dim": model.dim,
            "n_layers": model.n_layers,
            "n_heads": model.n_heads,
            "ffn_hid": model.ffn_hid,
            "canvas_h": model.canvas_h,
            "canvas_w": model.canvas_w,
            "eos_id": model.eos_id,
        },
        "step": step,
        "glyphs_seen": glyphs_seen,
        "loss_ema": loss_ema,
        "model": state_bf16,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    if not weights_only and opt is not None:
        opt_dir = "/dev/shm/khroma_v4_opt" if os.path.isdir("/dev/shm") else os.path.dirname(path)
        os.makedirs(opt_dir, exist_ok=True)
        opt_path = os.path.join(opt_dir, os.path.basename(path).replace(".pt", "_opt.pt"))
        torch.save({"step": step, "glyphs_seen": glyphs_seen, "loss_ema": loss_ema, "opt": opt.state_dict()}, opt_path + ".tmp")
        os.replace(opt_path + ".tmp", opt_path)


@torch.no_grad()
def sanity_sample(model: KhromAChainWaveV4, tok: KhromAV05Tokenizer, device: str):
    model.eval()
    prompts = [
        "中国的首都是",
        "量子力学中的薛定谔方程",
        "def quicksort(arr):",
    ]
    print("  --- Live O(1) Sanity Sample ---")
    for p in prompts:
        v_lits = tok.extract_vault_from_text(p)
        vb, vm = tok.pack_vault_bytes(v_lits)
        vu8 = torch.from_numpy(vb).unsqueeze(0).to(device)
        vmk = torch.from_numpy(vm).unsqueeze(0).to(device)
        ids = [tok.bos_id] + tok.encode_text(p, v_lits=v_lits)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate_fast(ids, vu8, vmk, max_new_tokens=48, temperature=0.6, top_p=0.85, device=device)
        out = tok.decode_ids(gen, v_lits=v_lits).replace("\n", " \\n ")
        print(f"    [{p}] -> {out[:140]}")
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/dev/shm/khroma_v4_packed")
    ap.add_argument("--out_dir", default="/root/khroma_v4_out")
    ap.add_argument("--dim", type=int, default=1536)
    ap.add_argument("--n_layers", type=int, default=32)
    ap.add_argument("--n_heads", type=int, default=24)
    ap.add_argument("--ffn_hid", type=int, default=4096)
    ap.add_argument("--flow_weight", type=float, default=0.5, help="Weight on MAR continuous 4x4 RGB Flow-Matching loss")
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=8)  # 16*8*1024 = 131,072 glyphs/step!
    ap.add_argument("--target_glyphs", type=int, default=3_000_000_000)
    ap.add_argument("--max_hours", type=float, default=14.0, help="Hard wall-clock budget guard!")
    ap.add_argument("--max_lr", type=float, default=3.0e-4)
    ap.add_argument("--min_lr", type=float, default=3.0e-5)
    ap.add_argument("--warmup_steps", type=int, default=400)
    ap.add_argument("--save_every_min", type=float, default=30.0)
    ap.add_argument("--sample_every_steps", type=int, default=500)
    ap.add_argument("--compile_wy", action="store_true", help="Triton-fuse WY + SwiGLU2D via torch.compile")
    ap.add_argument("--anneal_steps", type=int, default=0, help="If >0 on resume, cosine-decay lr from max_lr->min_lr over this many steps")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    if args.compile_wy:
        import khroma_v4_model as _kv4
        _kv4.bf16_nilpotent_wy_step_masked = torch.compile(_kv4.bf16_nilpotent_wy_step_masked)
        _kv4.SwiGLU2DChannelMixV4.forward = torch.compile(_kv4.SwiGLU2DChannelMixV4.forward)
        if os.environ.get("KHROMA_FAST_WY", "0") == "1":
            import fast.wy_fast as _wf
            _wf.wy_step_fast = torch.compile(_wf.wy_step_fast)
        print("[Perf] Enabled torch.compile Triton fusion for WY + SwiGLU2D!", flush=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"

    tok = KhromAV05Tokenizer(os.path.join(ROOT, "codebook_kh05_64k.json"), verify_sha256=True)
    anchors, signs = tok.build_visual_render_tables()

    model = KhromAChainWaveV4(
        anchors, signs,
        dim=args.dim, n_layers=args.n_layers, n_heads=args.n_heads, ffn_hid=args.ffn_hid,
        canvas_h=32, canvas_w=32, eos_id=tok.eos_id,
        use_grad_ckpt=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print("=" * 84)
    print(f"KhromA-ChainWave v4.0 ({n_params/1e9:.3f}B = {n_params/1e6:.2f}M) — H200 Pure-RGB Pretrain")
    print(f"  Global Batch = {args.micro_batch}x{args.grad_accum}x{SEQ_LEN_V4} = {args.micro_batch*args.grad_accum*SEQ_LEN_V4:,} glyphs/step")
    print(f"  Target       = {args.target_glyphs/1e9:.2f}B glyphs | Wall-Clock Cap = {args.max_hours:.1f}h")
    print("=" * 84)

    # Separate weight decay groups (no WD on norms/biases/gates/anchors)
    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "gate" in name or "w_base" in name or "mix_" in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.max_lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    step = 0
    glyphs_seen = 0
    loss_ema = 11.0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=True)
        step = int(ck.get("step", 0))
        glyphs_seen = int(ck.get("glyphs_seen", 0))
        loss_ema = float(ck.get("loss_ema", 11.0))
        opt_p = os.path.join("/dev/shm/khroma_v4_opt", os.path.basename(args.resume).replace(".pt", "_opt.pt"))
        if not os.path.exists(opt_p):
            opt_p = args.resume.replace(".pt", "_opt.pt")
        if os.path.exists(opt_p):
            ock = torch.load(opt_p, map_location="cpu", weights_only=False)
            opt.load_state_dict(ock["opt"])
        print(f"[Resume] Loaded {args.resume} at step={step}, glyphs={glyphs_seen/1e9:.3f}B, ema={loss_ema:.4f}")

    ds = ShardedMmapDataset(args.data_dir, seed=42 + step)
    print(f"[Data] Mounted {ds.total_frames:,} dense frames = {ds.total_frames * SEQ_LEN_V4 / 1e9:.3f}B glyphs")

    glyphs_per_step = args.micro_batch * args.grad_accum * SEQ_LEN_V4
    start_step = step
    total_steps = (start_step + args.anneal_steps) if args.anneal_steps > 0 else max(1, args.target_glyphs // glyphs_per_step)
    t_start = time.time()
    t_last_save = t_start
    t_last_log = t_start
    log_glyphs = 0

    model.train()
    os.makedirs(args.out_dir, exist_ok=True)
    latest_path = os.path.join(args.out_dir, "khroma_v4_1b_base_latest.pt")
    final_path = os.path.join(args.out_dir, "khroma_v4_1b_base_final.pt")

    try:
        while step < total_steps:
            elapsed_h = (time.time() - t_start) / 3600.0
            if elapsed_h >= args.max_hours:
                print(f"[Budget Guard] Reached wall-clock cap {args.max_hours:.2f}h -> stopping cleanly!")
                break

            if args.anneal_steps > 0:
                prog = min(1.0, max(0.0, (step - start_step) / max(1, args.anneal_steps)))
                lr = args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            else:
                lr = lr_schedule(step, total_steps, args.warmup_steps, args.max_lr, args.min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_vis = 0.0
            step_flow = 0.0
            for _ in range(args.grad_accum):
                toks, vu8, vmk = ds.sample_batch(args.micro_batch)
                toks = toks.to(device, non_blocking=True)
                vu8 = vu8.to(device, non_blocking=True)
                vmk = vmk.to(device, non_blocking=True)
                inp = toks[:, :-1]
                tgt = toks[:, 1:]

                doc_ids = model._compute_doc_ids(inp)
                bad_ptr_tgt = (doc_ids > 0) & (tgt >= VAULT_OFFSET_V5)
                tgt_safe = tgt.masked_fill(bad_ptr_tgt, -100)
                inp_safe = inp.masked_fill((doc_ids > 0) & (inp >= VAULT_OFFSET_V5), tok.pad_id)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_lg, y_hid = model(inp_safe, vu8, vmk, augment_fog=True, doc_ids=doc_ids, return_hidden=True)
                    if isinstance(out_lg, tuple):
                        from fast.cce_visual import visual_prototype_cce
                        vis_q, vis_k, lv, scale = out_lg
                        loss_vis = visual_prototype_cce(
                            vis_q.reshape(-1, vis_q.size(-1)), vis_k, lv.reshape(-1, lv.size(-1)),
                            tgt_safe.reshape(-1), scale,
                        )
                    else:
                        loss_vis = F.cross_entropy(out_lg.reshape(-1, out_lg.size(-1)), tgt_safe.reshape(-1), ignore_index=-100)
                    loss_flow = model.compute_flow_rgb_loss(y_hid, tgt_safe, max_positions=2048, n_time_samples=2)
                    loss = loss_vis + args.flow_weight * loss_flow
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
                step_loss += float(loss.item()) / args.grad_accum
                step_vis += float(loss_vis.item()) / args.grad_accum
                step_flow += float(loss_flow.item()) / args.grad_accum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()

            step += 1
            glyphs_seen += glyphs_per_step
            log_glyphs += glyphs_per_step
            loss_ema = 0.95 * loss_ema + 0.05 * step_vis if step > 1 else step_vis

            if step % 10 == 0 or step == 1:
                now = time.time()
                dt = max(1e-3, now - t_last_log)
                gps = log_glyphs / dt
                vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                eta_h = ((total_steps - step) * glyphs_per_step / max(gps, 1.0)) / 3600.0
                print(
                    f"step {step:6d}/{total_steps} | vis={step_vis:.4f} (ema={loss_ema:.4f}) | flow={step_flow:.4f} | "
                    f"gn={grad_norm:.2f} | lr={lr:.2e} | {gps/1e3:5.1f}K g/s | "
                    f"{glyphs_seen/1e9:.3f}B g | VRAM={vram_gb:.1f}G | ETA={eta_h:.1f}h",
                    flush=True,
                )
                t_last_log = now
                log_glyphs = 0

            if step % args.sample_every_steps == 0:
                sanity_sample(model, tok, device)

            if (time.time() - t_last_save) >= args.save_every_min * 60.0:
                save_checkpoint(latest_path, model, opt, step, glyphs_seen, loss_ema, weights_only=False)
                print(f"  [Auto-Save] {latest_path} @ step={step}, {glyphs_seen/1e9:.3f}B glyphs", flush=True)
                t_last_save = time.time()
    except KeyboardInterrupt:
        print("\n[Interrupt] Caught Ctrl-C -> saving emergency checkpoint cleanly!")

    save_checkpoint(final_path, model, opt=None, step=step, glyphs_seen=glyphs_seen, loss_ema=loss_ema, weights_only=True)
    save_checkpoint(latest_path, model, opt=opt, step=step, glyphs_seen=glyphs_seen, loss_ema=loss_ema, weights_only=False)
    print(f"[FINISHED] Saved final 1.04B BF16 base weights -> {final_path} ({os.path.getsize(final_path)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
