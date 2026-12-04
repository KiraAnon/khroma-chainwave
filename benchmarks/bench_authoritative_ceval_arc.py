"""Authoritative OpenCompass / lm-eval Standard 0-Shot Benchmark: C-Eval (52 subjects, 1346 Qs) + ARC-Easy (500 Qs).

Evaluates 100M-150M peers fairly on the EXACT same official validation/test splits using:
  - Length-normalized option log-likelihood (`acc_norm`, EleutherAI lm-eval standard — tokenizer-invariant!)
  - Direct A/B/C/D letter next-token probability (`acc_letter`)
Models:
  1) KhromA-ChainWave-Chat v2.0 (134.98M, Pure RGB 4x4 Pixels, 2D Orthogonal Wavefront, Zero Attention)
  2) MiniMind2 (104.03M, Standard O(N^2) Transformer, Same Chinese Dataset)
  3) SmolLM2-135M-Instruct (134.52M, Standard O(N^2) Transformer, 2T Tokens)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import concurrent.futures
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import requests
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(BASE_DIR, "benchmarks")
CEVAL_DIR = os.path.join(BENCH_DIR, "ceval")
ARC_DIR = os.path.join(BENCH_DIR, "arc")

STEM_SUBJ = {
    "computer_network", "operating_system", "computer_architecture", "college_programming",
    "college_physics", "college_chemistry", "advanced_mathematics", "probability_and_statistics",
    "discrete_mathematics", "electrical_engineer", "metrology_engineer", "high_school_mathematics",
    "high_school_physics", "high_school_chemistry", "high_school_biology", "middle_school_mathematics",
    "middle_school_biology", "middle_school_physics", "middle_school_chemistry", "veterinary_medicine",
}
SOCIAL_SUBJ = {
    "college_economics", "business_administration", "marxism", "mao_zedong_thought",
    "education_science", "teacher_qualification", "high_school_politics", "high_school_geography",
    "middle_school_politics", "middle_school_geography",
}
HUMANITIES_SUBJ = {
    "modern_chinese_history", "ideological_and_moral_cultivation", "logic", "law",
    "chinese_language_and_literature", "art_studies", "professional_tour_guide",
    "legal_professional", "high_school_chinese", "high_school_history", "middle_school_history",
}


def download_benchmarks() -> Tuple[List[Dict], List[Dict]]:
    os.makedirs(CEVAL_DIR, exist_ok=True)
    os.makedirs(ARC_DIR, exist_ok=True)
    manifest_path = os.path.join(BENCH_DIR, "ceval_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        ceval_files: List[str] = json.load(f)

    def fetch_one(rel_path: str):
        subj = rel_path.split("/")[0]
        dst = os.path.join(CEVAL_DIR, f"{subj}_val.parquet")
        if os.path.exists(dst) and os.path.getsize(dst) > 500:
            return dst
        url = f"https://hf-mirror.com/datasets/ceval/ceval-exam/resolve/main/{rel_path}"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        with open(dst, "wb") as fout:
            fout.write(r.content)
        return dst

    t0 = time.time()
    print(f"Downloading/verifying {len(ceval_files)} official C-Eval val subjects + ARC-Easy test...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(fetch_one, ceval_files))

    arc_dst = os.path.join(ARC_DIR, "arc_easy_test.parquet")
    if not (os.path.exists(arc_dst) and os.path.getsize(arc_dst) > 1000):
        r = requests.get("https://hf-mirror.com/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet", timeout=30)
        r.raise_for_status()
        with open(arc_dst, "wb") as fout:
            fout.write(r.content)

    # Parse all 52 C-Eval val subjects
    ceval_items: List[Dict] = []
    for rel in ceval_files:
        subj = rel.split("/")[0]
        tbl = pq.read_table(os.path.join(CEVAL_DIR, f"{subj}_val.parquet")).to_pylist()
        cat = "STEM" if subj in STEM_SUBJ else ("Social" if subj in SOCIAL_SUBJ else ("Humanities" if subj in HUMANITIES_SUBJ else "Other"))
        for row in tbl:
            ans = str(row.get("answer", "")).strip().upper()
            if ans not in ("A", "B", "C", "D"):
                continue
            ceval_items.append({
                "subject": subj,
                "category": cat,
                "question": str(row["question"]).strip(),
                "choices": [str(row["A"]).strip(), str(row["B"]).strip(), str(row["C"]).strip(), str(row["D"]).strip()],
                "answer_idx": "ABCD".index(ans),
            })

    # Parse first 500 4-choice ARC-Easy test items
    arc_tbl = pq.read_table(arc_dst).to_pylist()
    arc_items: List[Dict] = []
    for row in arc_tbl:
        ch = row["choices"]
        labels = ch["label"]
        texts = ch["text"]
        ak = str(row["answerKey"]).strip()
        if len(labels) != 4 or ak not in labels:
            continue
        arc_items.append({
            "question": str(row["question"]).strip(),
            "choices": [str(t).strip() for t in texts],
            "answer_idx": labels.index(ak),
        })
        if len(arc_items) >= 500:
            break

    print(f"Loaded {len(ceval_items)} official C-Eval questions (52 subjects) + {len(arc_items)} official ARC-Easy test questions in {time.time()-t0:.1f}s", flush=True)
    return ceval_items, arc_items


@torch.no_grad()
def eval_hf_mc(repo_dir: str, label: str, ceval_items: List[Dict], arc_items: List[Dict], dev: str = "cuda") -> Dict:
    print(f"\n{'='*84}\nEvaluating {label} on C-Eval ({len(ceval_items)}) + ARC-Easy ({len(arc_items)})...\n{'='*84}", flush=True)
    tok = AutoTokenizer.from_pretrained(repo_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(repo_dir, trust_remote_code=True, torch_dtype=torch.float32).to(dev)
    model.eval()
    n_par = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    letter_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in ["A", "B", "C", "D"]]

    def score_dataset(items: List[Dict], is_zh: bool) -> Dict:
        ok_norm = ok_let = 0
        cat_ok: Dict[str, int] = {}
        cat_tot: Dict[str, int] = {}
        t0 = time.time()

        for idx, it in enumerate(items):
            if is_zh:
                prompt = f"题目：{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\n答案："
                prefix_plain = f"题目：{it['question']}\n答案："
            else:
                prompt = f"Question: {it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\nAnswer:"
                prefix_plain = f"Question: {it['question']}\nAnswer: "

            # 1. Direct letter next-token probability
            p_ids = tok.encode(prompt, add_special_tokens=True)[-448:]
            inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp).logits[0, -1, :]
            let_scores = [float(logits[lid].item()) for lid in letter_ids]
            pred_let = int(np.argmax(let_scores))

            # 2. Length-normalized option completion log-likelihood (EleutherAI lm-eval standard!)
            base_ids = tok.encode(prefix_plain, add_special_tokens=True)[-384:]
            opt_scores = []
            for ch_txt in it["choices"]:
                c_ids = tok.encode(ch_txt, add_special_tokens=False)[:96]
                if not c_ids:
                    opt_scores.append(-1e9)
                    continue
                full = base_ids + c_ids
                t_in = torch.tensor([full], dtype=torch.long, device=dev)
                lg = model(input_ids=t_in).logits[0, len(base_ids) - 1 : len(full) - 1, :]
                lp = F.log_softmax(lg.float(), dim=-1)
                tgt = torch.tensor(c_ids, dtype=torch.long, device=dev)
                nll_sum = float(lp.gather(1, tgt.unsqueeze(1)).sum().item())
                opt_scores.append(nll_sum / max(1, len(ch_txt)))
            pred_norm = int(np.argmax(opt_scores))

            gt = it["answer_idx"]
            if pred_norm == gt:
                ok_norm += 1
            if pred_let == gt:
                ok_let += 1
            cat = it.get("category", "All")
            cat_tot[cat] = cat_tot.get(cat, 0) + 1
            if pred_norm == gt:
                cat_ok[cat] = cat_ok.get(cat, 0) + 1

            if (idx + 1) % 300 == 0 or (idx + 1) == len(items):
                print(
                    f"  [{'C-Eval' if is_zh else 'ARC-Easy'}] {idx+1}/{len(items)} | "
                    f"acc_norm={ok_norm/(idx+1)*100:5.2f}% | acc_letter={ok_let/(idx+1)*100:5.2f}% ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        by_cat = {k: round(cat_ok.get(k, 0) / v * 100, 2) for k, v in sorted(cat_tot.items())}
        return {
            "n": len(items),
            "acc_norm_pct": round(ok_norm / len(items) * 100, 2),
            "acc_letter_pct": round(ok_let / len(items) * 100, 2),
            "by_category": by_cat,
        }

    ceval_res = score_dataset(ceval_items, is_zh=True)
    arc_res = score_dataset(arc_items, is_zh=False)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return {"name": label, "params_M": n_par, "ceval": ceval_res, "arc_easy": arc_res}


@torch.no_grad()
def eval_khroma_mc(ckpt_path: str, label: str, ceval_items: List[Dict], arc_items: List[Dict], dev: str = "cuda") -> Dict:
    from khroma_chat_model import CANVAS_H, CANVAS_W, KhromAChainWaveChatV2, KhromAChatTokenizer

    print(f"\n{'='*84}\nEvaluating {label} ({ckpt_path}) on C-Eval ({len(ceval_items)}) + ARC-Easy ({len(arc_items)})...\n{'='*84}", flush=True)
    tok = KhromAChatTokenizer(os.path.join(BASE_DIR, "codebook_kh04_16k.json"))
    anc_tbl, sgn_tbl = tok.build_visual_render_tables()
    model = KhromAChainWaveChatV2(
        anc_tbl, sgn_tbl, dim=768, n_layers=12, n_heads=12, canvas_h=CANVAS_H, canvas_w=CANVAS_W
    ).to(dev)
    sd = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    model.eval()
    n_par = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    letter_ids = [tok.encode_text(ch)[-1] for ch in ["A", "B", "C", "D"]]

    def score_dataset(items: List[Dict], is_zh: bool) -> Dict:
        ok_norm = ok_let = 0
        cat_ok: Dict[str, int] = {}
        cat_tot: Dict[str, int] = {}
        t0 = time.time()

        for idx, it in enumerate(items):
            if is_zh:
                prompt = f"题目：{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\n答案："
                prefix_plain = f"题目：{it['question']}\n答案："
            else:
                prompt = f"Question: {it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\nAnswer:"
                prefix_plain = f"Question: {it['question']}\nAnswer: "

            v_lits = tok.extract_vault_from_text(prompt)
            vb_np, vm_np = tok.pack_vault_bytes(v_lits)
            vb = torch.from_numpy(vb_np[None]).to(dev)
            vm = torch.from_numpy(vm_np[None].astype(np.float32)).to(dev)

            # 1. Direct letter next-token probability
            p_ids = ([tok.bos_id, tok.role_q_id] + tok.encode_text(prompt, v_lits=v_lits) + [tok.role_a_id])[-448:]
            inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
            logits = model.forward(inp, vb, vm, augment_fog=False)[0, -1, :]
            let_scores = [float(logits[lid].item()) for lid in letter_ids]
            pred_let = int(np.argmax(let_scores))

            # 2. Length-normalized option completion log-likelihood (batch all 4 options in 1 GPU call!)
            v_lits2 = tok.extract_vault_from_text(prefix_plain)
            vb2_np, vm2_np = tok.pack_vault_bytes(v_lits2)
            base_ids = ([tok.bos_id, tok.role_q_id] + tok.encode_text(prefix_plain, v_lits=v_lits2) + [tok.role_a_id])[-384:]

            seqs, c_lens, ch_lens = [], [], []
            for ch_txt in it["choices"]:
                c_ids = tok.encode_text(ch_txt, v_lits=v_lits2)[:96]
                if not c_ids:
                    c_ids = [tok.eos_id]
                b_cut = base_ids[-(512 - len(c_ids)) :]
                seqs.append(b_cut + c_ids)
                c_lens.append((len(b_cut), len(c_ids)))
                ch_lens.append(max(1, len(ch_txt)))

            max_l = min(512, max(len(s) for s in seqs))
            batch_ids = np.full((4, max_l), tok.pad_id, dtype=np.int64)
            for bi, s in enumerate(seqs):
                batch_ids[bi, : len(s)] = s[:max_l]
            vb4 = torch.from_numpy(np.repeat(vb2_np[None], 4, axis=0)).to(dev)
            vm4 = torch.from_numpy(np.repeat(vm2_np[None].astype(np.float32), 4, axis=0)).to(dev)
            lg4 = model.forward(torch.from_numpy(batch_ids).to(dev), vb4, vm4, augment_fog=False)

            opt_scores = []
            for bi in range(4):
                b_len, cl = c_lens[bi]
                lg = lg4[bi, b_len - 1 : b_len - 1 + cl, :]
                lp = F.log_softmax(lg.float(), dim=-1)
                tgt = torch.tensor(seqs[bi][b_len : b_len + cl], dtype=torch.long, device=dev)
                nll_sum = float(lp.gather(1, tgt.unsqueeze(1)).sum().item())
                opt_scores.append(nll_sum / ch_lens[bi])
            if (idx + 1) % 100 == 0 and dev == "cuda":
                torch.cuda.empty_cache()
            pred_norm = int(np.argmax(opt_scores))

            gt = it["answer_idx"]
            if pred_norm == gt:
                ok_norm += 1
            if pred_let == gt:
                ok_let += 1
            cat = it.get("category", "All")
            cat_tot[cat] = cat_tot.get(cat, 0) + 1
            if pred_norm == gt:
                cat_ok[cat] = cat_ok.get(cat, 0) + 1

            if (idx + 1) % 300 == 0 or (idx + 1) == len(items):
                print(
                    f"  [{'C-Eval' if is_zh else 'ARC-Easy'}] {idx+1}/{len(items)} | "
                    f"acc_norm={ok_norm/(idx+1)*100:5.2f}% | acc_letter={ok_let/(idx+1)*100:5.2f}% ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        by_cat = {k: round(cat_ok.get(k, 0) / v * 100, 2) for k, v in sorted(cat_tot.items())}
        return {
            "n": len(items),
            "acc_norm_pct": round(ok_norm / len(items) * 100, 2),
            "acc_letter_pct": round(ok_let / len(items) * 100, 2),
            "by_category": by_cat,
        }

    ceval_res = score_dataset(ceval_items, is_zh=True)
    arc_res = score_dataset(arc_items, is_zh=False)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return {"name": label, "params_M": n_par, "ceval": ceval_res, "arc_easy": arc_res}


@torch.no_grad()
def eval_khroma_v3_mc(ckpt_path: str, label: str, ceval_items: List[Dict], arc_items: List[Dict], dev: str = "cuda") -> Dict:
    from khroma_chat_model import KhromAChatTokenizer
    from khroma_v3_model import CANVAS_H_V3, CANVAS_W_V3, KhromAChainWaveV3, SEQ_LEN_V3

    print(f"\n{'='*84}\nEvaluating {label} ({ckpt_path}) on C-Eval ({len(ceval_items)}) + ARC-Easy ({len(arc_items)})...\n{'='*84}", flush=True)
    tok = KhromAChatTokenizer(os.path.join(BASE_DIR, "codebook_kh04_16k.json"))
    anc_tbl, sgn_tbl = tok.build_visual_render_tables()
    model = KhromAChainWaveV3(
        anc_tbl, sgn_tbl, dim=1280, n_layers=24, n_heads=20, canvas_h=CANVAS_H_V3, canvas_w=CANVAS_W_V3
    ).to(dev)
    sd = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    model.eval()
    n_par = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    letter_ids = [tok.encode_text(ch)[-1] for ch in ["A", "B", "C", "D"]]

    def score_dataset(items: List[Dict], is_zh: bool) -> Dict:
        ok_norm = ok_let = 0
        cat_ok: Dict[str, int] = {}
        cat_tot: Dict[str, int] = {}
        t0 = time.time()

        for idx, it in enumerate(items):
            if is_zh:
                prompt = f"题目：{it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\n答案："
                prefix_plain = f"题目：{it['question']}\n答案："
            else:
                prompt = f"Question: {it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\nAnswer:"
                prefix_plain = f"Question: {it['question']}\nAnswer: "

            v_lits = tok.extract_vault_from_text(prompt)
            vb_np, vm_np = tok.pack_vault_bytes(v_lits)
            vb = torch.from_numpy(vb_np[None]).to(dev)
            vm = torch.from_numpy(vm_np[None].astype(np.float32)).to(dev)

            p_ids = ([tok.bos_id, tok.role_q_id] + tok.encode_text(prompt, v_lits=v_lits) + [tok.role_a_id])[-896:]
            inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
            logits = model.forward(inp, vb, vm, augment_fog=False)[0, -1, :]
            pred_let = int(np.argmax([float(logits[lid].item()) for lid in letter_ids]))

            v_lits2 = tok.extract_vault_from_text(prefix_plain)
            vb2_np, vm2_np = tok.pack_vault_bytes(v_lits2)
            base_ids = ([tok.bos_id, tok.role_q_id] + tok.encode_text(prefix_plain, v_lits=v_lits2) + [tok.role_a_id])[-768:]

            seqs, c_lens, ch_lens = [], [], []
            for ch_txt in it["choices"]:
                c_ids = tok.encode_text(ch_txt, v_lits=v_lits2)[:128]
                if not c_ids:
                    c_ids = [tok.eos_id]
                b_cut = base_ids[-(SEQ_LEN_V3 - len(c_ids)) :]
                seqs.append(b_cut + c_ids)
                c_lens.append((len(b_cut), len(c_ids)))
                ch_lens.append(max(1, len(ch_txt)))

            max_l = min(SEQ_LEN_V3, max(len(s) for s in seqs))
            batch_ids = np.full((4, max_l), tok.pad_id, dtype=np.int64)
            for bi, s in enumerate(seqs):
                batch_ids[bi, : len(s)] = s[:max_l]
            vb4 = torch.from_numpy(np.repeat(vb2_np[None], 4, axis=0)).to(dev)
            vm4 = torch.from_numpy(np.repeat(vm2_np[None].astype(np.float32), 4, axis=0)).to(dev)
            lg4 = model.forward(torch.from_numpy(batch_ids).to(dev), vb4, vm4, augment_fog=False)

            opt_scores = []
            for bi in range(4):
                b_len, cl = c_lens[bi]
                lg = lg4[bi, b_len - 1 : b_len - 1 + cl, :]
                lp = F.log_softmax(lg.float(), dim=-1)
                tgt = torch.tensor(seqs[bi][b_len : b_len + cl], dtype=torch.long, device=dev)
                opt_scores.append(float(lp.gather(1, tgt.unsqueeze(1)).sum().item()) / ch_lens[bi])
            if (idx + 1) % 100 == 0 and dev == "cuda":
                torch.cuda.empty_cache()

            gt = it["answer_idx"]
            pred_norm = int(np.argmax(opt_scores))
            if pred_norm == gt:
                ok_norm += 1
            if pred_let == gt:
                ok_let += 1
            cat = it.get("category", "All")
            cat_tot[cat] = cat_tot.get(cat, 0) + 1
            if pred_norm == gt:
                cat_ok[cat] = cat_ok.get(cat, 0) + 1

            if (idx + 1) % 300 == 0 or (idx + 1) == len(items):
                print(
                    f"  [{'C-Eval' if is_zh else 'ARC-Easy'}] {idx+1}/{len(items)} | "
                    f"acc_norm={ok_norm/(idx+1)*100:5.2f}% | acc_letter={ok_let/(idx+1)*100:5.2f}% ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        by_cat = {k: round(cat_ok.get(k, 0) / v * 100, 2) for k, v in sorted(cat_tot.items())}
        return {"n": len(items), "acc_norm_pct": round(ok_norm / len(items) * 100, 2), "acc_letter_pct": round(ok_let / len(items) * 100, 2), "by_category": by_cat}

    ceval_res = score_dataset(ceval_items, is_zh=True)
    arc_res = score_dataset(arc_items, is_zh=False)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return {"name": label, "params_M": n_par, "ceval": ceval_res, "arc_easy": arc_res}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ceval_items, arc_items = download_benchmarks()
    out_path = os.path.join(BASE_DIR, "output_audited", "authoritative_ceval_arc_results.json")
    data = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

    v2_ckpt = os.path.join(BASE_DIR, "output_audited", "khroma_chat_v2_sft.pt")
    if "khroma_v2_1h" not in data and os.path.exists(v2_ckpt):
        data["khroma_v2_1h"] = eval_khroma_mc(v2_ckpt, "KhromA-Chat v2.0 (135M, Pure RGB 2D Wavefront, 1h H200)", ceval_items, arc_items, dev=dev)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    v21_ckpt = os.path.join(BASE_DIR, "output_audited", "khroma_chat_v21_deep_sft.pt")
    if "khroma_v21_deep" not in data and os.path.exists(v21_ckpt):
        data["khroma_v21_deep"] = eval_khroma_mc(v21_ckpt, "KhromA-Chat v2.1-Deep (135M, Pure RGB 2D Wavefront, 3.5h H200)", ceval_items, arc_items, dev=dev)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    v3_ckpt = os.path.join(BASE_DIR, "output_audited", "khroma_v3_sft.pt")
    if "khroma_v3_550m" not in data and os.path.exists(v3_ckpt):
        data["khroma_v3_550m"] = eval_khroma_v3_mc(v3_ckpt, "KhromA-ChainWave v3.0 (0.55B, 1024-Glyph 2D Wavefront, 2.7h H200)", ceval_items, arc_items, dev=dev)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    for key, path_rel, label in [
        ("minimind2_104m", "peers/MiniMind2", "MiniMind2 (104M, Standard Transformer)"),
        ("smollm2_135m", "peers/SmolLM2-135M", "SmolLM2-135M-Instruct (135M, 2T Tokens)"),
    ]:
        p = os.path.join(BASE_DIR, path_rel)
        if key not in data and os.path.exists(p):
            data[key] = eval_hf_mc(p, label, ceval_items, arc_items, dev=dev)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 86)
    print("AUTHORITATIVE BENCHMARK SUMMARY (Random 4-choice baseline = 25.00%)")
    print("=" * 86)
    for k, v in data.items():
        ce = v["ceval"]
        ar = v["arc_easy"]
        print(
            f"  {v['name']:58s} | C-Eval norm={ce['acc_norm_pct']:5.2f}% (let={ce['acc_letter_pct']:5.2f}%) | "
            f"ARC-Easy norm={ar['acc_norm_pct']:5.2f}% (let={ar['acc_letter_pct']:5.2f}%)"
        )
    print("=" * 86, flush=True)


if __name__ == "__main__":
    main()
