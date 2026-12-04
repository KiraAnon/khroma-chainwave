"""Authoritative 0-Shot Benchmark (C-Eval 1,346 Qs + ARC-Easy 500 Qs) & MAR Pure-RGB Pixel Audit for KhromA v4.1 (1.035B).

Uses the EXACT identical C-Eval & ARC-Easy prompt templates and length-normalized scoring protocol
as `bench_authoritative_ceval_arc.py` (so results drop straight into Table 3 of our paper!).
Runs locally on AMD RX 9070 XT in fp16 O(1) / chunked eval (~2.7 GB VRAM -> super fast!).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import pyarrow.parquet as pq  # import AFTER torch on Windows ROCm!

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from khroma_v05_codec import KhromAV05Tokenizer, MAX_VAULT_V5, VAULT_OFFSET_V5
from khroma_v4_model import KhromAChainWaveV4

BENCH_DIR = os.path.join(ROOT, "benchmarks")
OUT_JSON = os.path.join(ROOT, "output_audited", "authoritative_ceval_arc_results.json")
MAR_JSON = os.path.join(ROOT, "output_audited", "v41_1b_mar_audit.json")


def load_ceval_items() -> List[dict]:
    items = []
    # Match exact parquet loader used in bench_authoritative_ceval_arc.py
    ceval_dir = os.path.join(BENCH_DIR, "ceval")
    if os.path.isdir(ceval_dir):
        for fp in sorted(glob.glob(os.path.join(ceval_dir, "**", "*.parquet"), recursive=True)):
            tbl = pq.read_table(fp).to_pylist()
            subj = os.path.basename(os.path.dirname(fp)) if os.path.basename(fp).startswith("val") else os.path.splitext(os.path.basename(fp))[0]
            for row in tbl:
                ans = str(row.get("answer", "")).strip().upper()
                if ans not in ("A", "B", "C", "D"):
                    continue
                items.append({
                    "subject": subj,
                    "question": str(row.get("question", "")).strip(),
                    "choices": [str(row.get(k, "")).strip() for k in ("A", "B", "C", "D")],
                    "answer": "ABCD".index(ans),
                })
    return items


def load_cmmlu_items(per_subject: int = 20) -> List[dict]:
    """Load stratified official CMMLU (all 67 Chinese subjects, deterministic first `per_subject` Qs each = ~1,340 Qs)."""
    items = []
    cm_dir = os.path.join(BENCH_DIR, "cmmlu", "test")
    if not os.path.isdir(cm_dir):
        return items
    for fp in sorted(glob.glob(os.path.join(cm_dir, "*.csv"))):
        subj = os.path.splitext(os.path.basename(fp))[0]
        cnt = 0
        with open(fp, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ans = str(row.get("Answer", "")).strip().upper()
                if ans not in ("A", "B", "C", "D"):
                    continue
                items.append({
                    "subject": subj,
                    "question": str(row.get("Question", "")).strip(),
                    "choices": [str(row.get(k, "")).strip() for k in ("A", "B", "C", "D")],
                    "answer": "ABCD".index(ans),
                })
                cnt += 1
                if per_subject > 0 and cnt >= per_subject:
                    break
    return items


def load_arc_easy_items(limit: int = 500) -> List[dict]:
    items = []
    for sub in ("arc", "arc_easy"):
        arc_dir = os.path.join(BENCH_DIR, sub)
        if os.path.isdir(arc_dir):
            for fp in sorted(glob.glob(os.path.join(arc_dir, "**", "*.parquet"), recursive=True)):
                tbl = pq.read_table(fp).to_pylist()
                for row in tbl:
                    ch = row.get("choices", {})
                    texts = ch.get("text", []) if isinstance(ch, dict) else []
                    labels = ch.get("label", []) if isinstance(ch, dict) else []
                    key = str(row.get("answerKey", "")).strip()
                    if len(texts) != 4 or key not in labels:
                        continue
                    items.append({
                        "question": str(row.get("question", "")).strip(),
                        "choices": [str(t).strip() for t in texts],
                        "answer": labels.index(key),
                    })
                    if len(items) >= limit:
                        return items
    return items


@torch.no_grad()
def score_mcq_v41(
    model: KhromAChainWaveV4,
    tok: KhromAV05Tokenizer,
    prompt: str,
    choices: List[str],
    device: str,
    use_half: bool = True,
) -> Tuple[int, int]:
    """Score 4-choice MCQ with identical 0-shot protocol: (pred_acc_norm, pred_letter)."""
    v_lits = tok.extract_vault_from_text(prompt)
    vb, vm = tok.pack_vault_bytes(v_lits)
    vu8 = torch.from_numpy(vb).unsqueeze(0).to(device)
    vmk = torch.from_numpy(vm).unsqueeze(0).to(device)

    p_ids = [tok.bos_id] + tok.encode_text(prompt, v_lits=v_lits)
    if len(p_ids) > 448:
        p_ids = p_ids[-448:]
    p_len = len(p_ids)

    # 1. Direct choice-letter logits at end of prompt
    p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    p_lg = model(p_t, vu8, vmk, augment_fog=False)[0, -1, :].float()
    letter_ids = [tok.encode_text(ch)[0] for ch in ("A", "B", "C", "D")]
    pred_let = int(torch.tensor([p_lg[i].item() for i in letter_ids]).argmax().item())

    # 2. Length-normalized log-likelihood over each choice text (batch all 4 together!)
    seqs = []
    c_lens = []
    for ch in choices:
        c_ids = tok.encode_text(ch, v_lits=v_lits) or [tok.pad_id]
        c_ids = c_ids[:64]
        seqs.append(p_ids + c_ids)
        c_lens.append(len(c_ids))
    max_l = max(len(s) for s in seqs)
    batch = torch.full((4, max_l), tok.pad_id, dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        batch[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    vu8_4 = vu8.expand(4, -1, -1)
    vmk_4 = vmk.expand(4, -1)
    lg = model(batch[:, :-1], vu8_4, vmk_4, augment_fog=False).float()
    logp = F.log_softmax(lg, dim=-1)

    norm_scores = []
    for bi in range(4):
        cl = c_lens[bi]
        # Targets for choice tokens sit at indices p_len-1 .. p_len+cl-2 in lg
        tgt = batch[bi, p_len : p_len + cl]
        lp = logp[bi, p_len - 1 : p_len + cl - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        norm_scores.append(float(lp.mean().item()))
    pred_norm = int(max(range(4), key=lambda i: norm_scores[i]))
    return pred_norm, pred_let


@torch.no_grad()
def run_mar_pixel_audit(model: KhromAChainWaveV4, tok: KhromAV05Tokenizer, device: str) -> dict:
    """Quantitative audit of MAR Continuous 4x4 RGB Flow-Matching Pixel Head on unseen Chinese/STEM/Code text."""
    passages = [
        "中华人民共和国的首都是北京，它位于华北平原北部，是全国的政治、文化和国际交往中心。",
        "量子力学中的薛定谔方程描述了微观粒子波函数随时间演化的规律，是现代物理学的核心方程之一。",
        "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "落霞与孤鹜齐飞，秋水共长天一色。渔舟唱晚，响穷彭蠡之滨；雁阵惊寒，声断衡阳之浦。",
    ]
    total_bits = 0
    correct_bits = 0
    total_pos = 0
    exact_id_match = 0
    top1_vis_agree = 0
    mse_list = []
    sign_bank = model.visual_stem.sign_table[:VAULT_OFFSET_V5].float()

    for txt in passages:
        ids = [tok.bos_id] + tok.encode_text(txt)
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        vu8 = torch.zeros((1, MAX_VAULT_V5, 16), dtype=torch.uint8, device=device)
        vmk = torch.zeros((1, MAX_VAULT_V5), dtype=torch.uint8, device=device)
        lg, y_hid = model(inp, vu8, vmk, augment_fog=False, return_hidden=True)
        mse = model.compute_flow_rgb_loss(y_hid, tgt, max_positions=256, n_time_samples=2)
        mse_list.append(float(mse.item()))

        cond = y_hid[0]  # [L, D]
        drawn = model.flow_rgb_head.sample_rgb48(cond, steps=8)  # [L, 48]
        tgt_rgb = model.target_ids_to_norm_rgb48(tgt[0])
        pb = (drawn[:, 3:] > 0).float()
        tb = (tgt_rgb[:, 3:] > 0).float()
        correct_bits += int((pb == tb).sum().item())
        total_bits += pb.numel()

        flow_ids = torch.matmul(drawn[:, 3:].float(), sign_bank.t()).argmax(dim=-1)
        vis_ids = lg[0, :, :VAULT_OFFSET_V5].argmax(dim=-1)
        exact_id_match += int((flow_ids == tgt[0]).sum().item())
        top1_vis_agree += int((flow_ids == vis_ids).sum().item())
        total_pos += tgt.size(1)

    # Qualitative O(1) Visual Resonance generations
    samples = {}
    for p in ["中国的首都是", "量子力学中的薛定谔方程", "请写一段描写秋夜的简短散文：", "def fib(n):"]:
        v_lits = tok.extract_vault_from_text(p)
        vb, vm = tok.pack_vault_bytes(v_lits)
        vu8 = torch.from_numpy(vb).unsqueeze(0).to(device)
        vmk = torch.from_numpy(vm).unsqueeze(0).to(device)
        p_ids = [tok.bos_id] + tok.encode_text(p, v_lits=v_lits)
        gen = model.generate_fast(p_ids, vu8, vmk, max_new_tokens=64, temperature=0.55, top_p=0.85, device=device)
        samples[p] = tok.decode_ids(gen, v_lits=v_lits)

    return {
        "mar_flow_mse": round(sum(mse_list) / len(mse_list), 4),
        "mar_45bit_acc_pct": round(100.0 * correct_bits / max(1, total_bits), 2),
        "mar_exact_next_glyph_pct": round(100.0 * exact_id_match / max(1, total_pos), 2),
        "mar_vs_vis_top1_agree_pct": round(100.0 * top1_vis_agree / max(1, total_pos), 2),
        "total_eval_positions": total_pos,
        "qualitative_samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--key", default="khroma_v41_1b_base")
    ap.add_argument("--label", default="KhromA-ChainWave v4.1 (1.035B, Zero-lm_head Pure-Visual)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--arc_only", action="store_true")
    ap.add_argument("--cmmlu_per_subj", type=int, default=20, help="Questions per CMMLU subject (67*20=1,340; 0=skip)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = KhromAV05Tokenizer(os.path.join(ROOT, "codebook_kh05_64k.json"), verify_sha256=True)
    anchors, signs = tok.build_visual_render_tables()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = KhromAChainWaveV4(
        anchors, signs,
        dim=cfg["dim"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"], ffn_hid=cfg["ffn_hid"],
        canvas_h=cfg["canvas_h"], canvas_w=cfg["canvas_w"], eos_id=cfg["eos_id"],
    )
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=True)
    if not args.fp32 and device == "cuda":
        model = model.half()
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Loaded] {args.label} ({n_params/1e6:.2f}M) | step={ck.get('step')} | glyphs={ck.get('glyphs_seen',0)/1e9:.3f}B | dtype={'fp32' if args.fp32 else 'fp16'}", flush=True)

    existing = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)

    if not args.arc_only:
        # 1. MAR Continuous RGB Pixel Audit + Qualitative Samples
        t0 = time.time()
        mar = run_mar_pixel_audit(model, tok, device)
        print(f"[MAR Audit] MSE={mar['mar_flow_mse']} | 45-bit Acc={mar['mar_45bit_acc_pct']}% | Exact Next={mar['mar_exact_next_glyph_pct']}% | MAR-Vis Agree={mar['mar_vs_vis_top1_agree_pct']}% ({time.time()-t0:.1f}s)", flush=True)
        for k, v in mar["qualitative_samples"].items():
            print(f"  Sample [{k}] -> {v[:120].replace(chr(10), ' ')}", flush=True)

        # 2. C-Eval (1,346 Qs)
        ceval_items = load_ceval_items()
        print(f"[C-Eval] Running {len(ceval_items)} questions...", flush=True)
        c_norm = c_let = 0
        t0 = time.time()
        for i, it in enumerate(ceval_items):
            prompt = f"以下是单项选择题，请选出正确答案。\n题目：{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\n答案："
            pn, pl = score_mcq_v41(model, tok, prompt, it["choices"], device)
            c_norm += int(pn == it["answer"])
            c_let += int(pl == it["answer"])
            if (i + 1) % 250 == 0 or (i + 1) == len(ceval_items):
                print(f"  C-Eval {i+1:4d}/{len(ceval_items)} | acc_norm={100*c_norm/(i+1):.2f}% | let={100*c_let/(i+1):.2f}% | {time.time()-t0:.1f}s", flush=True)
            if (i + 1) % 200 == 0:
                torch.cuda.empty_cache()
        ceval_res = {
            "n": len(ceval_items),
            "acc_norm_pct": round(100.0 * c_norm / max(1, len(ceval_items)), 2),
            "acc_letter_pct": round(100.0 * c_let / max(1, len(ceval_items)), 2),
        }
        with open(MAR_JSON, "w", encoding="utf-8") as f:
            json.dump({"ckpt": args.ckpt, "step": ck.get("step"), "glyphs_seen": ck.get("glyphs_seen"), **mar}, f, indent=2, ensure_ascii=False)
    else:
        ceval_res = existing.get(args.key, {}).get("ceval", {"n": 0, "acc_norm_pct": 0.0, "acc_letter_pct": 0.0})

    # 3. ARC-Easy (500 Qs)
    arc_items = load_arc_easy_items(500)
    print(f"[ARC-Easy] Running {len(arc_items)} questions...", flush=True)
    a_norm = a_let = 0
    t0 = time.time()
    for i, it in enumerate(arc_items):
        prompt = f"Question: {it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\nAnswer: "
        pn, pl = score_mcq_v41(model, tok, prompt, it["choices"], device)
        a_norm += int(pn == it["answer"])
        a_let += int(pl == it["answer"])
        if (i + 1) % 100 == 0 or (i + 1) == len(arc_items):
            print(f"  ARC-Easy {i+1:3d}/{len(arc_items)} | acc_norm={100*a_norm/(i+1):.2f}% | let={100*a_let/(i+1):.2f}% | {time.time()-t0:.1f}s", flush=True)
        if (i + 1) % 200 == 0:
            torch.cuda.empty_cache()

    # 4. CMMLU (67 Chinese subjects, stratified)
    cmmlu_res = existing.get(args.key, {}).get("cmmlu")
    if args.cmmlu_per_subj > 0 and not args.arc_only:
        cm_items = load_cmmlu_items(args.cmmlu_per_subj)
        print(f"[CMMLU] Running {len(cm_items)} questions across 67 Chinese subjects...", flush=True)
        m_norm = m_let = 0
        t0 = time.time()
        for i, it in enumerate(cm_items):
            prompt = f"以下是关于{it['subject']}的单项选择题，请选出正确答案。\n题目：{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\n答案："
            pn, pl = score_mcq_v41(model, tok, prompt, it["choices"], device)
            m_norm += int(pn == it["answer"])
            m_let += int(pl == it["answer"])
            if (i + 1) % 250 == 0 or (i + 1) == len(cm_items):
                print(f"  CMMLU {i+1:4d}/{len(cm_items)} | acc_norm={100*m_norm/(i+1):.2f}% | let={100*m_let/(i+1):.2f}% | {time.time()-t0:.1f}s", flush=True)
            if (i + 1) % 200 == 0:
                torch.cuda.empty_cache()
        cmmlu_res = {
            "n": len(cm_items),
            "acc_norm_pct": round(100.0 * m_norm / max(1, len(cm_items)), 2),
            "acc_letter_pct": round(100.0 * m_let / max(1, len(cm_items)), 2),
        }

    existing[args.key] = {
        "name": args.label,
        "params_M": round(n_params / 1e6, 2),
        "step": ck.get("step"),
        "glyphs_seen": ck.get("glyphs_seen"),
        "ceval": ceval_res,
        "cmmlu": cmmlu_res,
        "arc_easy": {
            "n": len(arc_items),
            "acc_norm_pct": round(100.0 * a_norm / max(1, len(arc_items)), 2),
            "acc_letter_pct": round(100.0 * a_let / max(1, len(arc_items)), 2),
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
