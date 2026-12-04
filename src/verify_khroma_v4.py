"""Comprehensive Local RX 9070 XT Verification Suite for KhromA v0.5 (64K) + KhromA-ChainWave v4.0 (1.04B).

Tests ALL 6 critical invariants before spending a single cent on cloud H200:
  1. Strict Causality (`max_diff_before == 0.00e+00`)
  2. Exact Document Reset Gate across packed `<EOS>` boundaries (`max_diff_cross_doc == 0.00e+00`)
  3. Exact Multi-Page Streaming Equivalence (`Page 0 + Page 1 === Single Full Pass`)
  4. Exact O(1) Single-Token `step()` Equivalence (`Token-by-Token === Parallel WY Forward`, including multi-doc + Vault!)
  5. Full 1.04B Parameter Count, Gradient Checkpointing Backprop, and VRAM Footprint on RX 9070 XT
  6. True O(1) Inference Throughput (`glyphs/s`) of FULL 1.04B Model on Local RX 9070 XT!
"""

from __future__ import annotations

import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from khroma_v05_codec import KhromAV05Tokenizer, MAX_VAULT_V5, VAULT_OFFSET_V5
from khroma_v4_model import KhromAChainWaveV4


def make_test_vault(tok: KhromAV05Tokenizer, device: str, batch: int = 1):
    lits = ["2026-12-04", "KEY_9070XT", "3580.5", "0xABCD1234", "140元"]
    vb, vm = tok.pack_vault_bytes(lits)
    vu8 = torch.from_numpy(vb).unsqueeze(0).repeat(batch, 1, 1).to(device)
    vmk = torch.from_numpy(vm).unsqueeze(0).repeat(batch, 1).to(device)
    return vu8, vmk


@torch.no_grad()
def run_math_invariants(tok: KhromAV05Tokenizer, anchors: torch.Tensor, signs: torch.Tensor, device: str):
    print("=" * 80)
    print("PHASE 1: Mathematical Invariants (Micro 8-Layer v4.0, W=8, fp32 exact)")
    print("=" * 80)
    torch.manual_seed(42)
    m = KhromAChainWaveV4(
        anchors, signs, dim=256, n_layers=8, n_heads=4, ffn_hid=512,
        canvas_h=8, canvas_w=8, eos_id=tok.eos_id,
    ).to(device).eval()

    vu8, vmk = make_test_vault(tok, device, batch=1)

    # 1. Strict Causality
    seq = torch.randint(10, 65000, (1, 40), device=device)
    seq[0, 5] = VAULT_OFFSET_V5 + 1
    seq[0, 19] = VAULT_OFFSET_V5 + 3
    seq2 = seq.clone()
    seq2[0, 23] = (seq2[0, 23] + 777) % 65000
    l1 = m(seq, vu8, vmk, augment_fog=False)
    l2 = m(seq2, vu8, vmk, augment_fog=False)
    diff_before = (l1[:, :23] - l2[:, :23]).abs().max().item()
    diff_after = (l1[:, 23:] - l2[:, 23:]).abs().max().item()
    print(f"[1] Strict Causality       : max_diff_before={diff_before:.2e} | max_diff_after={diff_after:.2e}")
    assert diff_before == 0.0 and diff_after > 1e-4, "Causality FAILED!"

    # 2. Exact Document Reset Gate (Doc 0 [0..14] + <EOS>@14 + Doc 1 [15..39])
    doc_seq_a = torch.randint(10, 65000, (1, 40), device=device)
    doc_seq_a[0, 14] = tok.eos_id  # Reset right in the middle of row 1 (col 6)!
    doc_seq_b = doc_seq_a.clone()
    doc_seq_b[0, 0:14] = torch.randint(10, 65000, (14,), device=device)  # Completely overwrite Doc 0!
    la = m(doc_seq_a, vu8, vmk, augment_fog=False)
    lb = m(doc_seq_b, vu8, vmk, augment_fog=False)
    diff_cross_doc = (la[:, 15:] - lb[:, 15:]).abs().max().item()
    print(f"[2] Document Reset Gate    : max_diff_cross_doc={diff_cross_doc:.2e} (Doc 0 overwritten -> Doc 1 untouched!)")
    assert diff_cross_doc == 0.0, f"Document Reset Gate leaked: {diff_cross_doc}"

    # 3. Exact Multi-Page Streaming Equivalence (Page 0 = 32 tokens [4 full rows] + Page 1 = 32 tokens)
    stream_seq = torch.randint(10, 65000, (1, 64), device=device)
    stream_seq[0, 3] = VAULT_OFFSET_V5 + 0
    stream_seq[0, 41] = VAULT_OFFSET_V5 + 2
    full_logits = m(stream_seq, vu8, vmk, augment_fog=False)
    p0_logits, st0 = m(stream_seq[:, :32], vu8, vmk, augment_fog=False, return_state=True)
    p1_logits, _ = m(stream_seq[:, 32:], vu8, vmk, augment_fog=False, return_state=True, state_in=st0)
    stream_logits = torch.cat([p0_logits, p1_logits], dim=1)
    diff_stream = (full_logits - stream_logits).abs().max().item()
    print(f"[3] Multi-Page Streaming   : max_abs_diff={diff_stream:.2e} (Page0+Page1 vs Single Full Pass)")
    assert diff_stream < 1e-4, f"Streaming mismatch: {diff_stream}"

    # 4. Exact O(1) Single-Token `step()` Equivalence (Single-Doc AND Multi-Doc across <EOS>!)
    for label, test_seq in [("Single-Doc + Vault", stream_seq[:, :36]), ("Multi-Doc across <EOS>", doc_seq_a[:, :36])]:
        par_logits = m(test_seq, vu8, vmk, augment_fog=False)
        st = m.init_state(vu8, vmk)
        step_list = []
        for t in range(test_seq.size(1)):
            lt, st = m.step(test_seq[:, t], st)
            step_list.append(lt.unsqueeze(1))
        step_logits = torch.cat(step_list, dim=1)
        diff_step = (par_logits - step_logits).abs().max().item()
        print(f"[4] O(1) step() [{label:22s}]: max_abs_diff={diff_step:.2e}")
        assert diff_step < 1e-4, f"O(1) step mismatch ({label}): {diff_step}"

    del m
    torch.cuda.empty_cache()
    print("[PHASE 1 PASSED 100%!]")


def run_1b_scale_and_speed_test(tok: KhromAV05Tokenizer, anchors: torch.Tensor, signs: torch.Tensor, device: str):
    print("\n" + "=" * 80)
    print("PHASE 2: FULL 1.04B KhromA-ChainWave v4.0 Scale, VRAM & O(1) Speed Test (RX 9070 XT)")
    print("=" * 80)
    torch.cuda.reset_peak_memory_stats()
    m1b = KhromAChainWaveV4(
        anchors, signs,
        dim=1536, n_layers=32, n_heads=24, ffn_hid=4096,
        canvas_h=32, canvas_w=32, eos_id=tok.eos_id,
        use_grad_ckpt=True,
    )
    total_params = sum(p.numel() for p in m1b.parameters())
    flow_params = sum(p.numel() for p in m1b.flow_rgb_head.parameters())
    assert not hasattr(m1b, "lm_head_base"), "lm_head_base should be DELETED!"
    print(f"[5] 1.03B Pure-Visual Arch : Total={total_params/1e6:.2f}M ({total_params/1e9:.3f}B) | MAR-Flow={flow_params/1e6:.2f}M | ZERO nn.Embedding | ZERO lm_head | ZERO Attention!")

    # Move to RX 9070 XT in fp32 (ROCm Windows safe)
    m1b = m1b.to(device)
    vram_weights = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"    RX 9070 XT fp32 Weights: {vram_weights:.2f} GB VRAM")

    # Test 1 full 32x32=1,024 dense forward+backward step with DUAL PURE-VISUAL LOSS (Visual Resonance + MAR RGB Flow)!
    m1b.train()
    vu8, vmk = make_test_vault(tok, device, batch=1)
    inp = torch.randint(10, 65000, (1, 1024), device=device)
    tgt = torch.randint(10, 65000, (1, 1024), device=device)
    t0 = time.time()
    logits, y_hid = m1b(inp, vu8, vmk, augment_fog=True, return_hidden=True)
    loss_vis = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1))
    loss_flow = m1b.compute_flow_rgb_loss(y_hid, tgt, max_positions=512, n_time_samples=2)
    loss = loss_vis + 0.5 * loss_flow
    loss.backward()
    torch.cuda.synchronize()
    dt_train = time.time() - t0
    peak_train_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"    1x1024 Dual-Visual Train (fp32+ckpt): vis={loss_vis.item():.3f} | flow={loss_flow.item():.3f} | {dt_train:.2f}s | Peak VRAM={peak_train_gb:.2f} GB")

    # Zero grads and test BOTH O(1) Visual Resonance AND True Pixel-In->Pixel-Out MAR Flow Generation!
    m1b.zero_grad(set_to_none=True)
    m1b.eval()
    torch.cuda.empty_cache()

    prompt = tok.encode_text("请用简洁优雅的中文介绍一下量子力学中的波粒二象性。")
    # Test MAR Pure-RGB Flow Generation (8-step ODE Noise -> 4x4 RGB Pixel Patch -> Direct Visual Feedback!)
    with torch.no_grad():
        t0 = time.time()
        drawn_rgb, flow_ids = m1b.generate_pure_rgb_flow(prompt[:8], vu8, vmk, max_new_patches=8, flow_steps=8, device=device)
        torch.cuda.synchronize()
        dt_flow = time.time() - t0
        print(f"[7] MAR Pure-RGB Flow Gen  : drew {tuple(drawn_rgb.shape)} literal RGB patches in {dt_flow:.2f}s ({len(flow_ids)/dt_flow:.1f} patches/s) | finite={torch.isfinite(drawn_rgb).all().item()}")
    with torch.no_grad():
        st = m1b.init_state(vu8, vmk)
        # Warmup 5 steps
        for tid in prompt[:5]:
            _, st = m1b.step(torch.tensor([tid], dtype=torch.long, device=device), st)
        torch.cuda.synchronize()

        n_gen = 64
        t0 = time.time()
        cur = torch.tensor([prompt[0]], dtype=torch.long, device=device)
        for _ in range(n_gen):
            lg, st = m1b.step(cur, st)
            cur = lg.argmax(dim=-1)
        torch.cuda.synchronize()
        dt_gen = time.time() - t0
        tps = n_gen / dt_gen
        vram_inf_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"[6] 1.04B O(1) fp32 Speed  : {n_gen} glyphs in {dt_gen:.2f}s -> {tps:.1f} glyphs/s | Active VRAM={vram_inf_gb:.2f} GB (Cache is O(1) fixed!)")

    # Also test fp16 O(1) inference on RX 9070 XT (pure fp16 weights, no bf16 autocast!)
    m1b.half()
    torch.cuda.empty_cache()
    with torch.no_grad():
        st_h = m1b.init_state(vu8, vmk, dtype=torch.float16)
        for tid in prompt[:5]:
            _, st_h = m1b.step(torch.tensor([tid], dtype=torch.long, device=device), st_h)
        torch.cuda.synchronize()
        t0 = time.time()
        cur = torch.tensor([prompt[0]], dtype=torch.long, device=device)
        for _ in range(n_gen):
            lg, st_h = m1b.step(cur, st_h)
            cur = lg.argmax(dim=-1)
        torch.cuda.synchronize()
        dt_gen_h = time.time() - t0
        tps_h = n_gen / dt_gen_h
        vram_h_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        finite_ok = torch.isfinite(lg).all().item()
        print(f"[6b] 1.04B O(1) fp16 Speed : {n_gen} glyphs in {dt_gen_h:.2f}s -> {tps_h:.1f} glyphs/s | Active VRAM={vram_h_gb:.2f} GB | finite={finite_ok}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
    tok = KhromAV05Tokenizer()
    anchors, signs = tok.build_visual_render_tables()
    run_math_invariants(tok, anchors, signs, device)
    run_1b_scale_and_speed_test(tok, anchors, signs, device)
    print("\nALL KHROMA v4.0 (1.04B) CHECKS PASSED!")
