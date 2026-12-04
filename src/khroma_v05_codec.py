"""KhromA v0.5 High-Density 64K Pure-RGB Visual Codec & Fast Longest-Match Trie Tokenizer.

Upgrades over KhromA v0.4 (16K):
  1. 65,536-Token Gray-Coded 16-Bit Semantic Space (`KH05-CB64K-v1.0`: 16 Color Planes x 4,096 Sub-IDs)
     + 256 Lossless UTF-8 Raw Bytes + 24 Dynamic Corner Exact Vault Pointers = 65,816 Unified Visual Vocab.
  2. Dual-Redundant 45-Bit Physical Carrier inside each 4x4 RGB Glyph:
     - `[3-bit gtype | 16-bit cid16 | 16-bit rotated-XOR shadow | 2-bit check | 8-bit CRC-8]`
     - Every 4x4 RGB patch carries full CRC-8 + shadow parity for physical self-healing, AND ZERO text nn.Embedding!
  3. ~1.8x-3.0x higher character/code density per 32x32=1,024 2D RGB canvas (~2,500-3,500 chars/frame!).
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from khroma_train import (
    GTYPE_ASCII4,
    GTYPE_POINTER,
    GTYPE_SEM1,
    N_BITS,
    VAULT_PALETTE,
    make_val45_v4,
)

BASE_VOCAB_V5 = 65536
BYTE_OFFSET_V5 = 65536
VAULT_OFFSET_V5 = 65536 + 256  # 65,792
MAX_VAULT_V5 = 24
VOCAB_SIZE_V5 = VAULT_OFFSET_V5 + MAX_VAULT_V5  # 65,816

# Chinese-boundary-safe exact literal regex (numbers, dates, hex, IDs, metrics)
CHAT_LITERAL_RE_V5 = re.compile(
    r"(?<![A-Za-z0-9_.\-])("
    r"0x[0-9A-Fa-f]{4,}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|[A-Z]{2,}[_-][A-Z0-9_-]{2,}"
    r"|\d+(?:\.\d+)?(?:%|ms|us|ns|px|KB|MB|GB|TB)?"
    r")(?![A-Za-z0-9_.\-])"
)


def gray_encode(n: int) -> int:
    return n ^ (n >> 1)


def gray_decode(g: int) -> int:
    n = g
    shift = 1
    while (n >> shift) > 0:
        n ^= n >> shift
        shift <<= 1
    return n


def pack_v5_sem1_payload(cid16: int) -> int:
    """Pack 16-bit cid16 + 16-bit rotated-XOR shadow copy + 2-bit parity into 34-bit payload."""
    shadow = (((cid16 << 5) | (cid16 >> 11)) & 0xFFFF) ^ 0xA55A
    p2 = (bin(cid16).count("1") & 1) | ((bin(shadow).count("1") & 1) << 1)
    return (cid16 << 18) | (shadow << 2) | p2


class KhromAV05Tokenizer:
    """100% Lossless KhromA v0.5 64K Longest-Prefix Trie Tokenizer + Dynamic Corner Exact Vault (K<=24)."""

    def __init__(self, codebook_path: Optional[str] = None, verify_sha256: bool = True) -> None:
        if codebook_path is None:
            codebook_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codebook_kh05_64k.json")
        with open(codebook_path, "r", encoding="utf-8") as f:
            self.raw = json.load(f)

        self.schema_version: str = self.raw["schema_version"]
        self.tok2id: Dict[str, int] = {k: int(v) for k, v in self.raw["tok2id"].items()}
        self.id2tok: Dict[int, str] = {v: k for k, v in self.tok2id.items()}
        self.planes: Dict[int, Dict[str, object]] = {int(k): v for k, v in self.raw["planes"].items()}

        if verify_sha256:
            canonical = "\n".join(f"{cid:04X}\t{tok}" for cid, tok in sorted(self.id2tok.items()))
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if digest != self.raw["sha256_fingerprint"]:
                raise ValueError("KhromA v0.5 64K Codebook SHA-256 mismatch!")

        sorted_cids = sorted(self.id2tok.keys())
        assert len(sorted_cids) == BASE_VOCAB_V5, f"Expected 65536, got {len(sorted_cids)}"
        self.dense_to_cid: List[int] = sorted_cids
        self.cid_to_dense: Dict[int, int] = {cid: idx for idx, cid in enumerate(sorted_cids)}
        self.dense_to_str: List[str] = [self.id2tok[cid] for cid in sorted_cids]

        # Permanent control token dense IDs
        self.pad_id = self.cid_to_dense[self.tok2id["<PAD>"]]
        self.bos_id = self.cid_to_dense[self.tok2id["<BOS>"]]
        self.eos_id = self.cid_to_dense[self.tok2id["<EOS>"]]
        self.role_q_id = self.cid_to_dense[self.tok2id["<ROLE_Q>"]]
        self.role_a_id = self.cid_to_dense[self.tok2id["<ROLE_A>"]]
        self.role_sys_id = self.cid_to_dense[self.tok2id["<ROLE_SYS>"]]
        self.crlf_id = self.cid_to_dense[self.tok2id["<CRLF>"]]
        self.doc_sep_id = self.cid_to_dense[self.tok2id["<DOC_SEP>"]]
        self.think_start_id = self.cid_to_dense[self.tok2id["<THINK>"]]
        self.think_end_id = self.cid_to_dense[self.tok2id["</THINK>"]]

        # Fast Prefix Trie using `None` sentinel (safe for literal "$" and all Unicode!)
        self._trie: Dict[Optional[str], object] = {}
        for tok, cid in self.tok2id.items():
            if tok.startswith("<") and tok.endswith(">") and len(tok) > 2:
                continue
            node = self._trie
            for ch in tok:
                nxt = node.get(ch)
                if nxt is None:
                    nxt = {}
                    node[ch] = nxt
                node = nxt
            node[None] = self.cid_to_dense[cid]

    def plane_of_cid(self, cid: int) -> int:
        return gray_decode((cid >> 12) & 0xF)

    def hue_sat_of_cid(self, cid: int) -> Tuple[float, float]:
        info = self.planes.get(self.plane_of_cid(cid))
        if info:
            return float(info["hue"]), float(info["sat"])
        return 0.65, 0.75

    def extract_vault_from_text(self, text: str) -> List[str]:
        """Extract up to MAX_VAULT_V5=24 unique exact literals (numbers, dates, keys, code IDs)."""
        lits: List[str] = []
        seen = set()
        for m in CHAT_LITERAL_RE_V5.finditer(text):
            s = m.group(0)
            if len(s) >= 2 and s not in seen:
                seen.add(s)
                lits.append(s)
                if len(lits) >= MAX_VAULT_V5:
                    break
        return lits

    def pack_vault_bytes(self, v_lits: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Pack up to MAX_VAULT_V5=24 literal strings into [24, 16] uint8 bytes + [24] uint8 mask."""
        vb = np.zeros((MAX_VAULT_V5, 16), dtype=np.uint8)
        vm = np.zeros((MAX_VAULT_V5,), dtype=np.uint8)
        for k, s in enumerate(v_lits[:MAX_VAULT_V5]):
            raw = s.encode("utf-8")[:16]
            vb[k, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            vm[k] = 1
        return vb, vm

    def _encode_plain_segment(self, seg: str, ids: List[int]) -> None:
        trie = self._trie
        lines = seg.split("\n")
        for li, ln in enumerate(lines):
            if li > 0:
                ids.append(self.crlf_id)
            i, n = 0, len(ln)
            while i < n:
                node = trie
                best_len = 0
                best_dense = -1
                j = i
                while j < n:
                    nxt = node.get(ln[j])
                    if nxt is None:
                        break
                    node = nxt
                    j += 1
                    d = node.get(None)
                    if d is not None:
                        best_len = j - i
                        best_dense = d
                if best_dense >= 0:
                    ids.append(best_dense)
                    i += best_len
                else:
                    for b in ln[i].encode("utf-8"):
                        ids.append(BYTE_OFFSET_V5 + b)
                    i += 1

    def encode_text(self, text: str, v_lits: Optional[List[str]] = None) -> List[int]:
        ids: List[int] = []
        if not v_lits:
            self._encode_plain_segment(text, ids)
            return ids
        v_idx = {s: idx for idx, s in enumerate(v_lits[:MAX_VAULT_V5])}
        pos = 0
        for m in CHAT_LITERAL_RE_V5.finditer(text):
            s, e = m.span()
            if s > pos:
                self._encode_plain_segment(text[pos:s], ids)
            lit = m.group(0)
            if lit in v_idx:
                ids.append(VAULT_OFFSET_V5 + v_idx[lit])
            else:
                self._encode_plain_segment(lit, ids)
            pos = e
        if pos < len(text):
            self._encode_plain_segment(text[pos:], ids)
        return ids

    def decode_ids(self, ids: List[int], v_lits: Optional[List[str]] = None, skip_special: bool = True) -> str:
        out: List[str] = []
        byte_buf = bytearray()
        special_skip = {
            self.pad_id, self.bos_id, self.eos_id, self.doc_sep_id,
            self.role_q_id, self.role_a_id, self.role_sys_id,
        }

        def flush_bytes():
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for d in ids:
            d = int(d)
            if d >= VAULT_OFFSET_V5:
                flush_bytes()
                slot = d - VAULT_OFFSET_V5
                if v_lits and 0 <= slot < len(v_lits):
                    out.append(v_lits[slot])
                else:
                    out.append(f"<V{slot}>")
                continue
            if d >= BYTE_OFFSET_V5:
                byte_buf.append(min(255, d - BYTE_OFFSET_V5))
                continue
            flush_bytes()
            if d == self.crlf_id:
                out.append("\n")
            elif skip_special and d in special_skip:
                continue
            elif 0 <= d < BASE_VOCAB_V5:
                out.append(self.dense_to_str[d])
        flush_bytes()
        return "".join(out)

    def build_visual_render_tables(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized precomputation of KhromA v0.5 [65816, 3] anchor RGBs & [65816, 45] bipolar constellations."""
        anchors = np.zeros((VOCAB_SIZE_V5, 3), dtype=np.float32)
        v45_arr = np.zeros((VOCAB_SIZE_V5,), dtype=np.uint64)

        # Plane anchor RGB cache (16 semantic planes)
        plane_rgb = np.zeros((16, 3), dtype=np.float32)
        for p in range(16):
            info = self.planes.get(p, {"hue": 0.65, "sat": 0.75})
            r, g, b = colorsys.hsv_to_rgb(float(info["hue"]), float(info["sat"]), 0.74)
            plane_rgb[p] = np.clip([r, g, b], 0.20, 0.80)

        for d in range(BASE_VOCAB_V5):
            cid = self.dense_to_cid[d]
            v45_arr[d] = make_val45_v4(GTYPE_SEM1, pack_v5_sem1_payload(cid))
            anchors[d] = plane_rgb[self.plane_of_cid(cid)]

        for bv in range(256):
            d = BYTE_OFFSET_V5 + bv
            payload = (bv << 24) | ((bv ^ 0xA5) << 16)
            v45_arr[d] = make_val45_v4(GTYPE_ASCII4, payload)
            anchors[d] = np.array([0.48, 0.50, 0.56], dtype=np.float32)

        for slot in range(MAX_VAULT_V5):
            d = VAULT_OFFSET_V5 + slot
            payload = (slot << 28) | ((slot ^ 0x15) << 20)
            v45_arr[d] = make_val45_v4(GTYPE_POINTER, payload)
            col = np.clip(VAULT_PALETTE[slot % len(VAULT_PALETTE)], 58, 197) / 255.0
            anchors[d] = col.astype(np.float32)

        # Fast vectorized bit unpack -> [VOCAB_SIZE_V5, 45] in {-1.0, +1.0}
        shifts = np.arange(44, -1, -1, dtype=np.uint64)
        bits = ((v45_arr[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
        signs = bits * 2.0 - 1.0
        return torch.from_numpy(anchors), torch.from_numpy(signs)
