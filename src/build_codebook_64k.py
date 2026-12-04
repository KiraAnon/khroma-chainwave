"""Build `codebook_kh05_64k.json` — KhromA v0.5 65,536-Token High-Density Visual Codebook.

Upgrades KhromA v0.4 (16K, 14-bit) -> KhromA v0.5 (64K, 16-bit Gray-coded 16 Planes x 4,096 Sub-IDs)
while keeping the exact 4x4 RGB 45-bit differential carrier + CRC-8 physical self-healing format.

Sources (zero benchmark contamination):
  1. All 16,384 tokens of frozen `codebook_kh04_16k.json` (100% preserved)
  2. Clean Chinese BPE tokens from local `peers/MiniMind2/tokenizer.json`
  3. Clean English & Code BPE tokens from local `peers/SmolLM2-135M/tokenizer.json`
  4. High-frequency 2..4-char Chinese words/phrases mined from `deepseek_distill_sft.jsonl`
     and `gemini_literature_sft.jsonl` + Python/Code idioms from local `khroma/*.py`
  5. Full GB2312/common CJK characters + Unicode math/Greek/punctuation so OOV -> near 0%
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import re
from typing import Dict, List, Set, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
KH04_PATH = os.path.join(ROOT, "codebook_kh04_16k.json")
MINIMIND_TOK = os.path.join(ROOT, "peers", "MiniMind2", "tokenizer.json")
SMOLLM_TOK = os.path.join(ROOT, "peers", "SmolLM2-135M", "tokenizer.json")
LIT_PATH = os.path.join(ROOT, "gemini_literature_sft.jsonl")
DS_PATH = (
    r"C:\Users\Administrator\AppData\Local\Deepseek Harness EAC\dpx\dsh-environments"
    r"\eac-beta\home\Documents\deepseek-harness\default-workspace\deepseek_distill_sft.jsonl"
)
OUT_PATH = os.path.join(ROOT, "codebook_kh05_64k.json")

TARGET_VOCAB = 65536


def gray_encode(n: int) -> int:
    return n ^ (n >> 1)


def make_gpt2_byte_decoder() -> Dict[str, int]:
    """Exact inverse of GPT-2/HuggingFace ByteLevel BPE unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_hf_bytelevel(tok: str, bdec: Dict[str, int]) -> str | None:
    try:
        raw = bytes(bdec[ch] for ch in tok)
        s = raw.decode("utf-8")
    except Exception:
        return None
    if not s or "\ufffd" in s:
        return None
    # Reject control characters except space/tab (newlines use <CRLF>)
    if any((ord(c) < 32 and c != "\t") or ord(c) == 127 for c in s):
        return None
    if len(s) > 20:
        return None
    return s


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF


def has_cjk(s: str) -> bool:
    return any(is_cjk(c) for c in s)


def is_code_like(s: str) -> bool:
    if any(c in s for c in "{}[]()=<>+-*/%&|^~:;\\@#`_\t"):
        return True
    if s.startswith("  ") and s.strip() == "":
        return True
    return False


def mine_chinese_phrases(paths: List[str], existing: Set[str], max_add: int = 18000) -> List[str]:
    """Mine high-frequency 2..4 char pure-Chinese words/phrases using PMI-weighted frequency."""
    c1 = collections.Counter()
    c2 = collections.Counter()
    c3 = collections.Counter()
    c4 = collections.Counter()
    cjk_run_re = re.compile(r"[\u4e00-\u9fff]{2,}")

    def feed(text: str):
        for m in cjk_run_re.finditer(text):
            run = m.group(0)
            n = len(run)
            for i in range(n):
                c1[run[i]] += 1
            for i in range(n - 1):
                c2[run[i : i + 2]] += 1
            for i in range(n - 2):
                c3[run[i : i + 3]] += 1
            for i in range(n - 3):
                c4[run[i : i + 4]] += 1

    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if p.endswith(".jsonl"):
                    try:
                        obj = json.loads(line)
                        for k in ("instruction", "input", "output", "prompt", "response", "text", "question", "answer"):
                            v = obj.get(k)
                            if isinstance(v, str):
                                feed(v)
                        msgs = obj.get("messages") or obj.get("conversations")
                        if isinstance(msgs, list):
                            for msg in msgs:
                                if isinstance(msg, dict):
                                    v = msg.get("content") or msg.get("value")
                                    if isinstance(v, str):
                                        feed(v)
                    except Exception:
                        feed(line)
                else:
                    feed(line)

    total1 = max(1, sum(c1.values()))
    scored: List[Tuple[float, str]] = []

    # 2-char phrases: score = freq * (pmi-boost)
    for w, cnt in c2.items():
        if cnt < 4 or w in existing:
            continue
        p_w = cnt / total1
        p_ind = (c1[w[0]] / total1) * (c1[w[1]] / total1)
        cohesion = p_w / max(p_ind, 1e-12)
        if cohesion >= 8.0 or cnt >= 25:
            scored.append((cnt * min(cohesion ** 0.35, 10.0), w))

    # 3-char phrases
    for w, cnt in c3.items():
        if cnt < 5 or w in existing:
            continue
        scored.append((cnt * 2.2, w))

    # 4-char idioms / compound terms
    for w, cnt in c4.items():
        if cnt < 4 or w in existing:
            continue
        scored.append((cnt * 3.0, w))

    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    seen = set(existing)
    for _, w in scored:
        if w not in seen:
            seen.add(w)
            out.append(w)
            if len(out) >= max_add:
                break
    return out


def mine_code_tokens(existing: Set[str], max_add: int = 2500) -> List[str]:
    """Mine high-frequency Python/Code tokens & multi-space indents from local codebase."""
    cnt = collections.Counter()
    tok_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,15}|[ \t]{2,8}|==|!=|<=|>=|->|=>|::|\*\*|//|\+=|-=|\*=|/=|\.\w{2,14}")
    for path in glob.glob(os.path.join(ROOT, "*.py")):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            for m in tok_re.finditer(txt):
                s = m.group(0)
                if len(s) <= 16:
                    cnt[s] += 1
        except Exception:
            pass
    out = []
    for s, c in cnt.most_common(max_add * 2):
        if c >= 3 and s not in existing:
            out.append(s)
            if len(out) >= max_add:
                break
    return out


def build_codebook_64k() -> None:
    bdec = make_gpt2_byte_decoder()

    # 1. Load existing KH04-16K
    with open(KH04_PATH, "r", encoding="utf-8") as f:
        kh04 = json.load(f)
    kh04_tokens: List[str] = [tok for _, tok in sorted((int(v), k) for k, v in kh04["tok2id"].items())]
    print(f"[1] Loaded KH04-16K base: {len(kh04_tokens)} tokens")

    # 2. Protocol control tokens (Plane 0 reserved slots)
    ctrl_tokens = [
        "<PAD>", "<BOS>", "<EOS>", "<ROLE_Q>", "<ROLE_A>", "<ROLE_SYS>", "<CRLF>",
        "<DOC_SEP>", "<THINK>", "</THINK>", "<TOOL>", "</TOOL>", "<CODE>", "</CODE>",
        "<VAULT_REF>", "<PAGE_CONT>",
    ]

    # Collect prioritized buckets without duplicates
    seen: Set[str] = set()
    bucket_ctrl: List[str] = []
    bucket_cjk: List[str] = []
    bucket_en: List[str] = []
    bucket_code: List[str] = []
    bucket_misc: List[str] = []

    def add_tok(t: str, force_bucket: str | None = None):
        if not t or t in seen:
            return
        seen.add(t)
        if force_bucket == "ctrl" or (t.startswith("<") and t.endswith(">") and len(t) > 2):
            bucket_ctrl.append(t)
        elif force_bucket == "cjk" or has_cjk(t):
            bucket_cjk.append(t)
        elif force_bucket == "code" or is_code_like(t):
            bucket_code.append(t)
        elif force_bucket == "en" or any("a" <= c.lower() <= "z" for c in t):
            bucket_en.append(t)
        else:
            bucket_misc.append(t)

    for t in ctrl_tokens:
        add_tok(t, "ctrl")
    for t in kh04_tokens:
        add_tok(t)

    # Ensure all printable ASCII single chars + common Chinese punctuation + Math/Greek symbols exist
    for cp in range(32, 127):
        add_tok(chr(cp))
    extra_punct = (
        "，。！？；：、“”‘’（）【】《》〈〉「」『』—…·～￥€£°±×÷≈≠≤≥∞√∑∏∫∂∇"
        "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ→←↑↓⇒⇔∈∉⊂⊃∪∩∀∃"
        "①②③④⑤⑥⑦⑧⑨⑩ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ"
    )
    for ch in extra_punct:
        add_tok(ch, "misc")
    # Indentation & common code idioms
    for ind in ["  ", "   ", "    ", "      ", "        ", "\t", "def ", "class ", "return ", "import ",
                "from ", "self.", "torch.", "nn.", "True", "False", "None", "elif ", "else:", "for ",
                "while ", "with ", "try:", "except ", "async ", "await ", "lambda ", "yield ",
                " == ", " != ", " <= ", " >= ", " -> ", " => ", " += ", " -= ", " *= ", " /= ", " = ",
                "int ", "float ", "str ", "bool ", "list", "dict", "tuple", "set(", "len(", "range(",
                "print(", "super().__init__()", "if __name__ == \"__main__\":", "```python", "```json",
                "```cpp", "```bash", "```", "**", "### ", "## ", "# ", "- ", "1. ", "2. ", "3. "]:
        add_tok(ind, "code")

    # 3. Extract clean Chinese/English BPE tokens from MiniMind2
    mm_added = 0
    if os.path.exists(MINIMIND_TOK):
        with open(MINIMIND_TOK, "r", encoding="utf-8") as f:
            mm = json.load(f)
        vocab = mm.get("model", {}).get("vocab", {})
        for raw_t, idx in sorted(vocab.items(), key=lambda x: x[1]):
            dec = decode_hf_bytelevel(raw_t, bdec)
            if dec and dec not in seen:
                add_tok(dec)
                mm_added += 1
    print(f"[2] Added from MiniMind2 BPE: {mm_added} (total unique={len(seen)})")

    # 4. Mine high-frequency 2..4-char Chinese words/phrases from DeepSeek + Gemini Literature
    ds_phrases = mine_chinese_phrases([DS_PATH, LIT_PATH], seen, max_add=24000)
    for w in ds_phrases:
        add_tok(w, "cjk")
    print(f"[3] Mined Chinese 2..4-char phrases: {len(ds_phrases)} (total unique={len(seen)})")

    # 5. Mine local Python/Code tokens
    code_mined = mine_code_tokens(seen, max_add=1800)
    for w in code_mined:
        add_tok(w, "code")
    print(f"[4] Mined code tokens: {len(code_mined)} (total unique={len(seen)})")

    # 6. Extract top clean English + Code BPE tokens from SmolLM2-135M (in merge-priority order, cap at 20,000 so CJK stays dominant!)
    sm_added = 0
    sm_cap = 20000
    if os.path.exists(SMOLLM_TOK):
        with open(SMOLLM_TOK, "r", encoding="utf-8") as f:
            sm = json.load(f)
        vocab = sm.get("model", {}).get("vocab", {})
        for raw_t, idx in sorted(vocab.items(), key=lambda x: x[1]):
            if len(seen) >= TARGET_VOCAB or sm_added >= sm_cap:
                break
            dec = decode_hf_bytelevel(raw_t, bdec)
            if not dec or dec in seen:
                continue
            # Prefer clean alphabetic / code / numeric tokens (skip weird mojibake)
            if all(ord(c) < 0x3000 or is_cjk(c) for c in dec):
                add_tok(dec)
                sm_added += 1
    print(f"[5] Added from SmolLM2 BPE: {sm_added} (total unique={len(seen)})")

    # 7. Fill any remaining slots up to exact 65,536 with CJK Unified Ideographs (U+4E00..U+9FFF)
    cjk_fill = 0
    for cp in range(0x4E00, 0x9FFF + 1):
        if len(seen) >= TARGET_VOCAB:
            break
        ch = chr(cp)
        if ch not in seen:
            add_tok(ch, "cjk")
            cjk_fill += 1
    print(f"[6] Filled common/extended CJK single chars: {cjk_fill} (total unique={len(seen)})")

    # Safety: if still under 65,536, add remaining SmolLM2 tokens or CJK Extension A
    if len(seen) < TARGET_VOCAB:
        for cp in range(0x3400, 0x4DBF + 1):
            if len(seen) >= TARGET_VOCAB:
                break
            ch = chr(cp)
            if ch not in seen:
                add_tok(ch, "cjk")
    assert len(seen) >= TARGET_VOCAB, f"Expected {TARGET_VOCAB}, got {len(seen)}"

    # Organize into 16 Gray-coded Semantic Color Planes (4,096 tokens per plane = 65,536 exact!)
    ordered: List[str] = []
    # Put control tokens strictly at the very start of Plane 0
    ordered.extend(bucket_ctrl)
    ordered.extend(bucket_misc)
    ordered.extend(bucket_cjk)
    ordered.extend(bucket_en)
    ordered.extend(bucket_code)
    ordered = ordered[:TARGET_VOCAB]
    assert len(ordered) == TARGET_VOCAB and len(set(ordered)) == TARGET_VOCAB

    plane_defs = [
        (0, "Control, Punctuation & Math Symbols", 0.00, 0.72),
        (1, "Core Chinese & High-Freq CJK I", 0.06, 0.78),
        (2, "Core Chinese & High-Freq CJK II", 0.12, 0.78),
        (3, "Chinese Compound Words & Idioms I", 0.18, 0.76),
        (4, "Chinese Compound Words & Idioms II", 0.24, 0.76),
        (5, "Chinese Literature, STEM & Entities I", 0.30, 0.75),
        (6, "Chinese Literature, STEM & Entities II", 0.36, 0.75),
        (7, "Extended CJK & English Core I", 0.44, 0.74),
        (8, "English Subwords & Common Words I", 0.50, 0.76),
        (9, "English Subwords & Common Words II", 0.56, 0.76),
        (10, "English Academic & Technical I", 0.62, 0.76),
        (11, "English Academic & Technical II", 0.68, 0.76),
        (12, "English Extended & Mixed", 0.74, 0.75),
        (13, "English Extended & Code Core I", 0.80, 0.78),
        (14, "Programming, LaTeX & Operators I", 0.87, 0.80),
        (15, "Programming, LaTeX & Operators II", 0.94, 0.80),
    ]
    planes_meta = {
        str(p): {"name": name, "hue": hue, "sat": sat}
        for p, name, hue, sat in plane_defs
    }

    tok2id: Dict[str, int] = {}
    id2tok: Dict[int, str] = {}
    for flat_idx, tok in enumerate(ordered):
        plane = flat_idx // 4096
        sub = flat_idx % 4096
        cid = (gray_encode(plane) << 12) | gray_encode(sub)
        tok2id[tok] = cid
        id2tok[cid] = tok

    assert len(tok2id) == TARGET_VOCAB and len(id2tok) == TARGET_VOCAB

    canonical = "\n".join(f"{cid:04X}\t{tok}" for cid, tok in sorted(id2tok.items()))
    sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    out_obj = {
        "schema_version": "KH05-CB64K-v1.0",
        "vocab_size": TARGET_VOCAB,
        "bits_per_id": 16,
        "planes": planes_meta,
        "sha256_fingerprint": sha256,
        "stats": {
            "ctrl": len(bucket_ctrl),
            "misc": len(bucket_misc),
            "cjk": len(bucket_cjk),
            "en": len(bucket_en),
            "code": len(bucket_code),
        },
        "tok2id": tok2id,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, separators=(",", ":"))

    sz_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"[DONE] Saved {OUT_PATH} ({sz_mb:.2f} MB) | schema=KH05-CB64K-v1.0 | sha256={sha256[:16]}...")
    print(f"       Buckets: ctrl={len(bucket_ctrl)}, misc={len(bucket_misc)}, cjk={len(bucket_cjk)}, en={len(bucket_en)}, code={len(bucket_code)}")


if __name__ == "__main__":
    build_codebook_64k()
