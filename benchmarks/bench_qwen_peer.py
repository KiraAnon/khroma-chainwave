"""Run the EXACT same 0-shot C-Eval (1,346 Qs) + CMMLU (67x20=1,340 Qs) + ARC-Easy (500 Qs) protocol
on local `peers/Qwen2.5-1.5B` (and optional `peers/MiniMind2` for CMMLU) on AMD RX 9070 XT.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bench_v41_1b import OUT_JSON, load_arc_easy_items, load_ceval_items, load_cmmlu_items


@torch.no_grad()
def score_mcq_hf(model, tokenizer, prompt: str, choices: List[str], device: str) -> Tuple[int, int]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    if len(p_ids) > 448:
        p_ids = p_ids[-448:]
    p_len = len(p_ids)

    # 1. Direct letter logits at end of prompt
    p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    p_lg = model(input_ids=p_t).logits[0, -1, :].float()
    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    pred_let = int(torch.tensor([p_lg[i].item() for i in letter_ids]).argmax().item())

    # 2. Length-normalized log-likelihood over all 4 choice continuations in one batch
    seqs, c_lens = [], []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    for ch in choices:
        c_ids = tokenizer.encode(ch, add_special_tokens=False) or [pad_id]
        c_ids = c_ids[:64]
        seqs.append(p_ids + c_ids)
        c_lens.append(len(c_ids))
    max_l = max(len(s) for s in seqs)
    batch = torch.full((4, max_l), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((4, max_l), dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        batch[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn[bi, : len(s)] = 1

    lg = model(input_ids=batch[:, :-1], attention_mask=attn[:, :-1]).logits.float()
    logp = F.log_softmax(lg, dim=-1)
    scores = []
    for bi in range(4):
        cl = c_lens[bi]
        tgt = batch[bi, p_len : p_len + cl]
        lp = logp[bi, p_len - 1 : p_len + cl - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        scores.append(float(lp.mean().item()))
    pred_norm = int(max(range(4), key=lambda i: scores[i]))
    return pred_norm, pred_let


def eval_suite(model, tokenizer, items: List[dict], fmt: str, device: str, tag: str) -> dict:
    n_norm = n_let = 0
    t0 = time.time()
    for i, it in enumerate(items):
        if fmt == "ceval":
            prompt = f"以下是单项选择题，请选出正确答案。\n题目：{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\n答案："
        elif fmt == "cmmlu":
            prompt = f"以下是关于{it['subject']}的单项选择题，请选出正确答案。\n题目：{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\n答案："
        else:
            prompt = f"Question: {it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\nAnswer: "
        pn, pl = score_mcq_hf(model, tokenizer, prompt, it["choices"], device)
        n_norm += int(pn == it["answer"])
        n_let += int(pl == it["answer"])
        if (i + 1) % 250 == 0 or (i + 1) == len(items):
            print(f"  [{tag}] {i+1:4d}/{len(items)} | acc_norm={100*n_norm/(i+1):.2f}% | let={100*n_let/(i+1):.2f}% | {time.time()-t0:.1f}s", flush=True)
        if (i + 1) % 200 == 0:
            torch.cuda.empty_cache()
    return {
        "n": len(items),
        "acc_norm_pct": round(100.0 * n_norm / max(1, len(items)), 2),
        "acc_letter_pct": round(100.0 * n_let / max(1, len(items)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=os.path.join(ROOT, "peers", "Qwen2.5-1.5B"))
    ap.add_argument("--key", default="qwen25_1_5b_base")
    ap.add_argument("--label", default="Qwen2.5-1.5B (1.54B, Transformer, 18T Tokens)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    # fp16 works fast and cleanly on RX 9070 XT (~3.1 GB VRAM)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=(torch.float16 if device == "cuda" else torch.float32), trust_remote_code=True
    ).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Loaded] {args.label} | params={n_params/1e6:.2f}M | device={device}", flush=True)

    ceval_res = eval_suite(model, tok, load_ceval_items(), "ceval", device, "C-Eval")
    cmmlu_res = eval_suite(model, tok, load_cmmlu_items(20), "cmmlu", device, "CMMLU")
    arc_res = eval_suite(model, tok, load_arc_easy_items(500), "arc", device, "ARC-Easy")

    existing = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing[args.key] = {
        "name": args.label,
        "params_M": round(n_params / 1e6, 2),
        "ceval": ceval_res,
        "cmmlu": cmmlu_res,
        "arc_easy": arc_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Qwen2.5-1.5B saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
