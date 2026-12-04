# -*- coding: utf-8 -*-
"""
KhromA v0.4 + KhromARWKV — 端到端视觉语言训练与验证管线
=============================================================
接管并全面升级原 v0.3 PoC 脚本，核心演进：
  1. 全面升级至 KhromA v0.4 规范：
     - 离线固定格雷码语义 Codebook（语义相近词共享簇前缀与低汉明距离）
     - 回收 2-bit conf 进 Payload（3b gtype + 34b payload + 8b CRC8 = 45b）
     - 真实动态语义锚点色 + 连续熵暗雾调制（彻底替换原写死 ANCHOR=128）
     - 完整支持 gtype=6 角落精确标注区指针（External Register Vault）
     - 裁除冗余边框的 256x256 纯净张量直出（0% 边框算力浪费）
  2. 原创专属架构 KhromARWKV（纯线性 O(N) 复杂度，针对 KhromA 物理定制）：
     - Dynamic-Anchor Differential Stem：显式提取 [锚点语义色, 45D 相对星座差]，零样本免疫动态锚点与连续暗雾
     - 2D Hilbert + Spatial Neighbor Shift：融合希尔伯特前后步与二维画布上下左右四邻域
     - Chunked Bidirectional Hilbert-WKV：分块并行门控线性递归（O(N) 复杂度 + 满载 GPU 矩阵乘吞吐）
     - Corner Vault Register Bank：O(12*N) 常数级外部硬件寄存器交互，彻底补齐纯 RWKV 精确召回短板
     - RWKV Channel-Mixing（Squared-ReLU 门控前馈）
  3. 双任务实测验证：
     - --task read : 动态语义锚点 + 连续熵雾 + 固定 Codebook + 指针的 100% 读图与 unseen 泛化测试
     - --task qa   : 端到端「问题彩图 -> KhromARWKV 数值逻辑推理 + 角落密钥搬运 -> 回答彩图」完整闭环

用法（需 PyTorch ROCm / CUDA 环境）：
  python KhromA_train.py --task read --model rwkv --frames 400 --limit 512 --epochs 15
  python KhromA_train.py --task qa   --model rwkv --frames 1200 --limit 256 --epochs 35
"""
from __future__ import annotations

import argparse
import colorsys
import hashlib
import math
import re
import time
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. KhromA v0.4 核心规范与固定格雷码语义 Codebook
# ============================================================
W, H = 416, 272
FIELD = 256
GRID = FIELD // 4            # 64 x 64
N_POS = GRID * GRID          # 4,096 图腾位置
FIELD_X, FIELD_Y = 8, 8
N_BITS = 45                  # 15 像素 x 3 通道
VAULT_SLOTS = 12

# 3-bit gtype
GTYPE_EMPTY = 0
GTYPE_SEM2 = 1               # 2 个固定语义词表 ID (2 x 16b)
GTYPE_BMP2 = 2               # 无损回退：2 个 BMP 字符
GTYPE_ASCII4 = 3             # 无损 ASCII：1..4 字节
GTYPE_BMP1 = 4               # 单个 BMP 字符
GTYPE_SEM1 = 5               # 单个固定语义词表 ID
GTYPE_POINTER = 6            # 指向角落精确标注区槽位 0..11

VAULT_PALETTE = np.array([
    (0, 235, 255), (255, 75, 165), (255, 205, 35), (80, 255, 130),
    (175, 105, 255), (255, 125, 45), (75, 165, 255), (220, 255, 60),
    (255, 85, 85), (60, 240, 200), (255, 155, 220), (155, 210, 255),
], dtype=np.int32)

EXACT_LITERAL_RE = re.compile(
    r'("[^"\n]{1,36}"'
    r"|'[^'\n]{1,36}'"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b0x[0-9a-fA-F]+\b"
    r"|\b[A-Z]{2,}(?:[-_][A-Z0-9]+)+\b"
    r"|\b[a-zA-Z]+_[a-zA-Z0-9_]+\b"
    r"|\b\d+(?:\.\d+)?(?:%|[A-Za-z]{1,4}\b|\b))"
)

SEMANTIC_CLUSTERS = [
    (0, 0.08, ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "万", "第", "双", "单", "全", "部", "每", "级"]),
    (1, 0.14, ["如果", "因为", "所以", "但是", "必须", "禁止", "允许", "严格", "依据", "判定", "结论", "规则", "条件", "逻辑", "验证", "校验", "确保", "阈值", "上限", "下限", "约束", "协议", "正常", "放行", "通过", "当", "则", "若", "且", "或", "非", "不", "无", "有", "是", "为", "已", "并"]),
    (2, 0.38, ["计算", "执行", "推理", "演化", "压缩", "映射", "生成", "传输", "读取", "写入", "切换", "扫描", "恢复", "同步", "调度", "处理", "触发", "运行", "输出", "输入", "翻译", "优化", "训练", "学习", "保持", "保留", "隔离", "绑定", "匹配", "比对", "存证", "锁存", "回滚", "阻断", "拦截", "还原", "启动", "编码", "解码", "检测", "接收", "搬运"]),
    (3, 0.54, ["模型", "架构", "视觉", "图像", "像素", "色彩", "画布", "空间", "语义", "矩阵", "通道", "向量", "神经", "节点", "图腾", "系统", "内存", "总线", "链接", "锚点", "标注", "框架", "词元", "语言", "容器", "结构", "张量", "问题", "回答", "算法", "数据", "信息", "槽位", "角落", "常量", "密钥", "签名", "置信", "延迟", "审计", "巡检", "基线", "状态", "动作", "输出", "下游"]),
    (4, 0.96, ["错误", "故障", "异常", "幻觉", "遗忘", "篡改", "崩溃", "风险", "报警", "丢弃", "断裂", "循环", "超时", "溢出", "损坏", "伪造", "降级", "熔断", "告警", "失败", "冲突", "失效", "噪点", "失真", "黑盒", "雪崩", "拒绝", "危险", "暗雾", "污染", "违反", "低于", "超出", "一级", "二级", "立即"]),
    (5, 0.68, ["时间", "人类", "机器", "未来", "当前", "实时", "局部", "全局", "核心", "底层", "外部", "内部", "上游", "左侧", "右侧", "边界", "过程", "结果", "目标", "方案", "实验", "测试", "报告", "生产", "安全", "精确", "连续", "离散", "实测", "已知", "原始", "关联", "双重", "单项"]),
    (6, 0.60, ["的", "了", "在", "和", "与", "将", "把", "被", "对", "向", "从", "以", "及", "于", "之", "也", "都", "就", "而", "这", "那", "个", "种", "中", "上", "下", "内", "外", "里", "间", "后", "，", "。", "、", "：", "；", "？", "！", "（", "）", "【", "】", "\n", " "]),
]


def gray_encode(n: int) -> int:
    return n ^ (n >> 1)


def crc8(data: bytes) -> int:
    c = 0
    for byte in data:
        c ^= byte
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


class FrozenCodebook:
    def __init__(self) -> None:
        self.tok2id: Dict[str, int] = {}
        self.id2tok: Dict[int, str] = {}
        self.id2hue: Dict[int, Tuple[float, float]] = {}
        for cid, hue, toks in SEMANTIC_CLUSTERS:
            gc = gray_encode(cid) & 0xF
            idx = 0
            for t in toks:
                if t in self.tok2id:
                    continue
                code = (gc << 12) | (gray_encode(idx) & 0xFFF)
                self.tok2id[t] = code
                self.id2tok[code] = t
                self.id2hue[code] = (hue, 0.30 if cid == 6 else 0.85)
                idx += 1


CODEBOOK = FrozenCodebook()


def hilbert_d2xy(n: int, d: int) -> Tuple[int, int]:
    x = y = 0
    s = 1
    while s < n:
        rx = 1 & (d >> 1)
        ry = 1 & (d ^ rx)
        if ry == 0:
            if rx == 1:
                x, y = s - 1 - x, s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        d >>= 2
        s <<= 1
    return x, y


# Precompute 2D Hilbert coordinate map and 2D spatial neighbor index table (for 2D Hilbert Token-Shift!)
_HILBERT_XY = np.array([hilbert_d2xy(GRID, i) for i in range(N_POS)], dtype=np.int32)
_XY_TO_H = np.zeros((GRID, GRID), dtype=np.int32)
for _i, (_x, _y) in enumerate(_HILBERT_XY):
    _XY_TO_H[_y, _x] = _i


def build_spatial_neighbor_table(limit: int) -> torch.Tensor:
    """For each Hilbert index i in [0, limit), return 4 spatial neighbors (up, down, left, right) clamped to [0, limit-1]."""
    nbrs = np.zeros((limit, 4), dtype=np.int64)
    for i in range(limit):
        x, y = int(_HILBERT_XY[i, 0]), int(_HILBERT_XY[i, 1])
        cand = [
            _XY_TO_H[max(0, y - 1), x],
            _XY_TO_H[min(GRID - 1, y + 1), x],
            _XY_TO_H[y, max(0, x - 1)],
            _XY_TO_H[y, min(GRID - 1, x + 1)],
        ]
        for k, c in enumerate(cand):
            nbrs[i, k] = c if c < limit else i
    return torch.from_numpy(nbrs)


def make_val45_v4(gtype: int, payload34: int) -> int:
    v37 = ((gtype & 0x7) << 34) | (payload34 & 0x3FFFFFFFF)
    c8 = crc8((v37 << 3).to_bytes(5, "big"))
    return (v37 << 8) | c8


def split_val45_v4(v45: int) -> Tuple[int, int, int, bool]:
    c8 = v45 & 0xFF
    v37 = v45 >> 8
    ok = crc8((v37 << 3).to_bytes(5, "big")) == c8
    return (v37 >> 34) & 0x7, v37 & 0x3FFFFFFFF, c8, ok


def dynamic_anchor_and_amp(gtype: int, p34: int, text_hint: str = "", entropy: float = 0.05) -> Tuple[np.ndarray, int]:
    """Compute true dynamic RGB semantic Anchor + continuous entropy fog modulation (replaces fixed 128!)."""
    if gtype == GTYPE_EMPTY:
        return np.array([14, 17, 26], dtype=np.int32), 0
    if gtype == GTYPE_POINTER:
        slot = (p34 >> 28) & 0x3F
        base = VAULT_PALETTE[slot % len(VAULT_PALETTE)]
        return np.clip(base, 58, 197), 52

    if gtype in (GTYPE_SEM1, GTYPE_SEM2):
        c0 = (p34 >> 18) & 0xFFFF
        hue, sat = CODEBOOK.id2hue.get(c0, (0.72, 0.72))
    else:
        hd = hashlib.md5(text_hint.encode("utf-8", errors="ignore")).digest()
        hue = (0.64 + (hd[0] / 255.0) * 0.24) % 1.0
        sat = 0.65

    ent = max(0.0, min(1.0, entropy))
    eff_sat = sat * (1.0 - 0.82 * ent)
    eff_val = 0.76 - 0.46 * ent
    amp = int(42 - 18 * ent)
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, eff_sat, eff_val)
    anc = np.array([int(r * 255), int(g * 255), int(b * 255)], dtype=np.int32)
    return np.clip(anc, amp + 6, 249 - amp), amp


def render_v4_patch(v45: int, anchor: np.ndarray, amp: int) -> np.ndarray:
    """Render a 4x4x3 (48-dim flat) KhromA v0.4 glyph with dynamic semantic anchor."""
    if amp == 0:
        out = np.tile(anchor, (16, 1)).astype(np.uint8)
        return out.reshape(48)
    out = np.empty((16, 3), dtype=np.int32)
    out[0] = anchor
    # Vectorized bit unpack for 45 bits -> (15, 3)
    bits = np.array([(v45 >> k) & 1 for k in range(44, -1, -1)], dtype=np.int32).reshape(15, 3)
    out[1:] = anchor[None, :] + np.where(bits == 1, amp, -amp)
    return np.clip(out, 0, 255).astype(np.uint8).reshape(48)


class KhromAV4Codec:
    """Fast vectorized KhromA v0.4 codec supporting Frozen Codebook, Dynamic Anchors & Vault Pointers."""

    def segment(self, text: str, fixed_vault: Optional[List[str]] = None) -> Tuple[List[Tuple[int, int, str]], List[str]]:
        vault = list(fixed_vault) if fixed_vault is not None else []
        v_idx = {v: i for i, v in enumerate(vault)}
        out: List[Tuple[int, int, str]] = []  # (gtype, p34, text_hint)

        def emit_plain(seg: str) -> None:
            items: List[Tuple[str, Optional[int]]] = []
            i, n = 0, len(seg)
            while i < n:
                if i + 2 <= n and seg[i : i + 2] in CODEBOOK.tok2id:
                    t = seg[i : i + 2]
                    items.append((t, CODEBOOK.tok2id[t]))
                    i += 2
                elif seg[i] in CODEBOOK.tok2id:
                    t = seg[i]
                    items.append((t, CODEBOOK.tok2id[t]))
                    i += 1
                else:
                    items.append((seg[i], None))
                    i += 1

            k, m = 0, len(items)
            while k < m:
                txt, cid = items[k]
                if cid is not None:
                    if k + 1 < m and items[k + 1][1] is not None:
                        t2, cid2 = items[k + 1]
                        out.append((GTYPE_SEM2, (cid << 18) | (cid2 << 2), txt + t2))
                        k += 2
                    else:
                        out.append((GTYPE_SEM1, cid << 18, txt))
                        k += 1
                elif 1 <= ord(txt[0]) <= 127:
                    buf = txt
                    k += 1
                    while k < m and items[k][1] is None and len(buf) < 4 and 1 <= ord(items[k][0][0]) <= 127:
                        buf += items[k][0]
                        k += 1
                    p32 = int.from_bytes(buf.encode("ascii").ljust(4, b"\x00"), "big")
                    out.append((GTYPE_ASCII4, p32 << 2, buf))
                else:
                    if k + 1 < m and items[k + 1][1] is None and not (1 <= ord(items[k + 1][0][0]) <= 127):
                        t2 = items[k + 1][0]
                        out.append((GTYPE_BMP2, (ord(txt[0]) << 18) | (ord(t2[0]) << 2), txt + t2))
                        k += 2
                    else:
                        out.append((GTYPE_BMP1, ord(txt[0]) << 18, txt))
                        k += 1

        pos = 0
        for m in EXACT_LITERAL_RE.finditer(text):
            s, e = m.span()
            if s > pos:
                emit_plain(text[pos:s])
            lit = m.group(0)
            if len(lit.encode("utf-8")) <= 40 and (lit in v_idx or len(vault) < VAULT_SLOTS):
                if lit not in v_idx:
                    v_idx[lit] = len(vault)
                    vault.append(lit)
                out.append((GTYPE_POINTER, v_idx[lit] << 28, lit))
            else:
                emit_plain(lit)
            pos = e
        if pos < len(text):
            emit_plain(text[pos:])
        return out, vault

    def encode_patches(
        self,
        text: str,
        limit: int,
        fixed_vault: Optional[List[str]] = None,
        rng: Optional[np.random.Generator] = None,
        fog_prob: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], List[int]]:
        """Encode directly into border-free Hilbert patches (limit, 48) + Corner Vault register tensor (12, 42)."""
        units, vault = self.segment(text, fixed_vault=fixed_vault)
        units = units[:limit]

        X = np.empty((limit, 48), dtype=np.float32)
        Yb = np.zeros((limit, N_BITS), dtype=np.float32)
        Yg = np.zeros(limit, dtype=np.int64)
        vals: List[int] = []

        empty_v45 = make_val45_v4(GTYPE_EMPTY, 0)
        empty_patch = render_v4_patch(empty_v45, np.array([14, 17, 26], dtype=np.int32), 0) / 255.0
        empty_bits = np.array([(empty_v45 >> k) & 1 for k in range(44, -1, -1)], dtype=np.float32)

        for i in range(limit):
            if i < len(units):
                gt, p34, hint = units[i]
                v45 = make_val45_v4(gt, p34)
                vals.append(v45)
                ent = float(rng.uniform(0.55, 0.90)) if (rng is not None and fog_prob > 0 and rng.random() < fog_prob) else 0.05
                anc, amp = dynamic_anchor_and_amp(gt, p34, hint, entropy=ent)
                X[i] = render_v4_patch(v45, anc, amp) / 255.0
                for k in range(N_BITS):
                    Yb[i, k] = (v45 >> (44 - k)) & 1
                Yg[i] = gt
            else:
                X[i] = empty_patch
                Yb[i] = empty_bits
                Yg[i] = GTYPE_EMPTY

        # Corner Exact Vault tensor: (12, 42) normalized bytes in [0, 1] -> fed to RWKV External Registers!
        V_reg = np.zeros((VAULT_SLOTS, 42), dtype=np.float32)
        for k, s in enumerate(vault[:VAULT_SLOTS]):
            raw = s.encode("utf-8")[:40]
            buf = bytearray(42)
            buf[0] = 0x80 | len(raw)
            buf[1 : 1 + len(raw)] = raw
            buf[41] = crc8(bytes(buf[:41]))
            V_reg[k] = np.frombuffer(bytes(buf), dtype=np.uint8).astype(np.float32) / 255.0

        return X, Yb, Yg, V_reg, vault, vals

    def vals_to_text(
        self,
        vals: List[int],
        vault: List[str],
        require_non_empty: bool = True,
    ) -> Tuple[str, int]:
        """Decode glyph sequence strictly without silent early-break loophole.

        - Audits EVERY glyph up to the first valid GTYPE_EMPTY (<EOS>), AND verifies
          trailing positions are also valid empty padding (prevents "output empty first"
          from cheating bad_crc == 0).
        - If `require_non_empty=True` and decoded text is empty, flags bad_crc += 1.
        """
        parts: List[str] = []
        bad_crc = 0
        ended = False
        for v in vals:
            gt, p34, _, ok = split_val45_v4(v)
            if not ok:
                bad_crc += 1
                if not ended:
                    parts.append("□□")
                continue
            if ended:
                # Any non-empty glyph appearing after <EOS> is a structural format violation!
                if gt != GTYPE_EMPTY:
                    bad_crc += 1
                continue
            if gt == GTYPE_EMPTY:
                ended = True
                continue
            elif gt == GTYPE_SEM2:
                c0, c1 = (p34 >> 18) & 0xFFFF, (p34 >> 2) & 0xFFFF
                parts.append(CODEBOOK.id2tok.get(c0, "□") + CODEBOOK.id2tok.get(c1, "□"))
            elif gt == GTYPE_SEM1:
                c0 = (p34 >> 18) & 0xFFFF
                parts.append(CODEBOOK.id2tok.get(c0, "□"))
            elif gt == GTYPE_BMP2:
                c0, c1 = (p34 >> 18) & 0xFFFF, (p34 >> 2) & 0xFFFF
                if 0xD800 <= c0 <= 0xDFFF or 0xD800 <= c1 <= 0xDFFF:
                    parts.append("□□")
                else:
                    parts.append(chr(c0) + chr(c1))
            elif gt == GTYPE_BMP1:
                c0 = (p34 >> 18) & 0xFFFF
                parts.append("□" if 0xD800 <= c0 <= 0xDFFF else chr(c0))
            elif gt == GTYPE_ASCII4:
                raw = ((p34 >> 2) & 0xFFFFFFFF).to_bytes(4, "big").rstrip(b"\x00")
                parts.append(raw.decode("ascii", errors="replace"))
            elif gt == GTYPE_POINTER:
                slot = (p34 >> 28) & 0x3F
                parts.append(vault[slot] if slot < len(vault) else f"<?BAD:{slot}?>")
        text = "".join(parts)
        if require_non_empty and len(text) == 0:
            bad_crc += 1
        return text, bad_crc


# ============================================================
# 2. 原创专属架构：KhromARWKV（Hilbert-2D 线性状态演化 + 外部寄存器）
# ============================================================
class KhromADifferentialStem(nn.Module):
    """动态语义锚点差分前端：显式解耦 [锚点RGB(3), 15像素相对锚点差(45)] -> 零样本免疫动态色与连续暗雾。"""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(48, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: (B, T, 48) -> anchor=(B, T, 3), pixels=(B, T, 15, 3)
        anchor = patches[:, :, :3]
        constell = patches[:, :, 3:].view(patches.shape[0], patches.shape[1], 15, 3)
        diff = (constell - anchor.unsqueeze(2)).reshape(patches.shape[0], patches.shape[1], 45)
        feats = torch.cat([anchor, diff * 2.5], dim=-1)  # 放大相对星座信号
        return self.proj(feats)


class ChunkedHilbertWKV(nn.Module):
    """分块并行门控线性递归（RWKV-6/7 风格）：严格 O(N) 线性复杂度 + 高速 GPU 分块矩阵乘。"""

    def __init__(self, dim: int, heads: int = 8, chunk_size: int = 32, bidirectional: bool = True):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.chunk_size = chunk_size
        self.bidirectional = bidirectional

        # 2D 空间 + 1D 希尔伯特 Token-Shift 可学习混合系数
        self.mu_time = nn.Parameter(torch.full((1, 1, dim), 0.35))
        self.mu_spatial = nn.Parameter(torch.full((1, 1, dim), 0.15))

        self.r_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.w_proj = nn.Linear(dim, heads, bias=True)
        nn.init.constant_(self.w_proj.bias, -1.2)  # 初始温和衰减

        self.gn = nn.GroupNorm(heads, dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _wkv_scan(self, r: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_w: torch.Tensor) -> torch.Tensor:
        """Exact chunk-parallel linear recurrence: S_t = exp(log_w_t) * S_{t-1} + k_t^T v_t."""
        B, T, H, D = r.shape
        C = self.chunk_size
        pad = (C - (T % C)) % C
        if pad:
            r = F.pad(r, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            log_w = F.pad(log_w, (0, 0, 0, pad), value=-10.0)
        Tp = r.shape[1]
        n_chunks = Tp // C

        # Reshape to (B, n_chunks, H, C, D)
        r_c = r.view(B, n_chunks, C, H, D).permute(0, 1, 3, 2, 4)
        k_c = k.view(B, n_chunks, C, H, D).permute(0, 1, 3, 2, 4)
        v_c = v.view(B, n_chunks, C, H, D).permute(0, 1, 3, 2, 4)
        lw_c = log_w.view(B, n_chunks, C, H).permute(0, 1, 3, 2)  # (B, n_chunks, H, C)

        cs = torch.cumsum(lw_c, dim=-1)  # (B, n_chunks, H, C)
        # Intra-chunk causal decay matrix M[i, j] = exp(cs[i] - cs[j]) for i >= j
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)  # (B, n_chunks, H, C, C)
        causal_mask = torch.tril(torch.ones(C, C, device=r.device, dtype=torch.bool))
        M = torch.exp(diff.clamp(max=0.0)) * causal_mask

        # 1. Parallel intra-chunk output via batched matmul
        qk = torch.matmul(r_c, k_c.transpose(-1, -2)) * M
        y_intra = torch.matmul(qk, v_c)  # (B, n_chunks, H, C, D)

        # 2. Fast inter-chunk state propagation (only T/C steps!)
        S = torch.zeros(B, H, D, D, device=r.device, dtype=r.dtype)
        outs = []
        for c in range(n_chunks):
            cs_i = cs[:, c]  # (B, H, C)
            decay_from_start = torch.exp(cs_i).unsqueeze(-1)  # (B, H, C, 1)
            y_inter = torch.matmul(r_c[:, c], S) * decay_from_start
            outs.append(y_intra[:, c] + y_inter)

            # Update state S to end of chunk c
            cs_end = cs_i[:, :, -1:]  # (B, H, 1)
            decay_to_end = torch.exp((cs_end - cs_i).clamp(max=0.0)).unsqueeze(-1)  # (B, H, C, 1)
            k_scaled = k_c[:, c] * decay_to_end
            chunk_decay = torch.exp(cs_end).unsqueeze(-1)  # (B, H, 1, 1)
            S = S * chunk_decay + torch.matmul(k_scaled.transpose(-1, -2), v_c[:, c])

        y = torch.stack(outs, dim=1).permute(0, 1, 3, 2, 4).reshape(B, Tp, H * D)
        return y[:, :T, :]

    def forward(self, x: torch.Tensor, spatial_nbrs: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        # 1D Hilbert previous step shift
        x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        # 2D Spatial neighbor pooling along the 64x64 canvas!
        if spatial_nbrs is not None:
            # spatial_nbrs: (T, 4)
            x_sp = x[:, spatial_nbrs, :].mean(dim=2)
            xm = x + self.mu_time * (x_prev - x) + self.mu_spatial * (x_sp - x)
        else:
            xm = x + self.mu_time * (x_prev - x)

        r = self.r_proj(xm).view(B, T, self.heads, self.head_dim)
        k = F.normalize(self.k_proj(xm).view(B, T, self.heads, self.head_dim), dim=-1)
        v = self.v_proj(xm).view(B, T, self.heads, self.head_dim)
        g = F.silu(self.g_proj(xm))
        log_w = -F.softplus(self.w_proj(xm)) - 0.05  # strictly negative -> stable decay in (0, 0.95)

        if self.bidirectional:
            # Bidirectional Hilbert scan: forward + backward (O(N) global 2D receptive field!)
            y_fwd = self._wkv_scan(r, k, v, log_w)
            y_bwd = torch.flip(
                self._wkv_scan(
                    torch.flip(r, [1]), torch.flip(k, [1]), torch.flip(v, [1]), torch.flip(log_w, [1])
                ),
                [1],
            )
            y = 0.5 * (y_fwd + y_bwd)
        else:
            y = self._wkv_scan(r, k, v, log_w)

        y = self.gn(y.transpose(1, 2)).transpose(1, 2)
        return self.out_proj(y * g)


class RWKVChannelMix(nn.Module):
    """标准 RWKV Channel-Mixing：Token-Shift + Squared-ReLU 门控前馈。"""

    def __init__(self, dim: int, mult: int = 3):
        super().__init__()
        hidden = dim * mult
        self.mu = nn.Parameter(torch.full((1, 1, dim), 0.3))
        self.k_proj = nn.Linear(dim, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, dim, bias=False)
        self.r_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        xm = x + self.mu * (x_prev - x)
        k = F.relu(self.k_proj(xm)) ** 2
        return torch.sigmoid(self.r_proj(xm)) * self.v_proj(k)


class VaultRegisterAccess(nn.Module):
    """角落精确标注区外部硬件寄存器访问层：仅对 12 个精确槽位做 O(12*N)=O(N) 线性 Cross-Attention！"""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor, vault_emb: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), vault_emb: (B, 12, D) -> strict O(12 * T) linear cost!
        B, T, D = x.shape
        M = vault_emb.shape[1]
        q = self.q(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(vault_emb).view(B, M, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(vault_emb).view(B, M, self.heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        w = F.softmax(attn, dim=-1)
        y = torch.matmul(w, v).transpose(1, 2).reshape(B, T, D)
        return torch.tanh(self.gate) * self.out(y)


class KhromARWKVBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, chunk_size: int = 32, use_vault: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.wkv = ChunkedHilbertWKV(dim, heads=heads, chunk_size=chunk_size, bidirectional=True)
        self.use_vault = use_vault
        if use_vault:
            self.ln_v = nn.LayerNorm(dim)
            self.vault_reg = VaultRegisterAccess(dim, heads=max(2, heads // 2))
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = RWKVChannelMix(dim, mult=3)

    def forward(self, x: torch.Tensor, vault_emb: Optional[torch.Tensor], spatial_nbrs: Optional[torch.Tensor]) -> torch.Tensor:
        x = x + self.wkv(self.ln1(x), spatial_nbrs=spatial_nbrs)
        if self.use_vault and vault_emb is not None:
            x = x + self.vault_reg(self.ln_v(x), vault_emb)
        x = x + self.ffn(self.ln2(x))
        return x


class KhromARWKV(nn.Module):
    """KhromA v0.4 原生类 RWKV 视觉推理架构（纯 O(N) 线性 + 外部精确寄存器）。"""

    def __init__(self, dim: int = 256, depth: int = 6, heads: int = 8, max_len: int = N_POS, chunk_size: int = 32):
        super().__init__()
        self.stem = KhromADifferentialStem(dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        # 外部角落精确寄存器编码器（12 个 42-byte 槽位 + 槽位编号嵌入）
        self.vault_enc = nn.Sequential(
            nn.Linear(42, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.vault_pos = nn.Parameter(torch.zeros(1, VAULT_SLOTS, dim))
        nn.init.trunc_normal_(self.vault_pos, std=0.02)

        self.blocks = nn.ModuleList([
            KhromARWKVBlock(dim, heads=heads, chunk_size=chunk_size, use_vault=True)
            for _ in range(depth)
        ])
        self.ln_out = nn.LayerNorm(dim)
        self.bit_head = nn.Linear(dim, N_BITS)
        self.gtype_head = nn.Linear(dim, 8)
        self.register_buffer("_nbr_cache", torch.empty(0, dtype=torch.long), persistent=False)

    def _get_nbrs(self, T: int, device: torch.device) -> torch.Tensor:
        if self._nbr_cache.numel() != T * 4 or self._nbr_cache.device != device:
            self._nbr_cache = build_spatial_neighbor_table(T).to(device)
        return self._nbr_cache

    def forward(self, patches: torch.Tensor, vault_tensor: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = patches.shape
        h = self.stem(patches) + self.pos[:, :T, :]
        v_emb = (self.vault_enc(vault_tensor) + self.vault_pos) if vault_tensor is not None else None
        nbrs = self._get_nbrs(T, patches.device)
        for blk in self.blocks:
            h = blk(h, v_emb, nbrs)
        h = self.ln_out(h)
        return self.bit_head(h), self.gtype_head(h)


class GlyphMLP(nn.Module):
    """对照组：带动态锚点差分前端的 0.32M per-patch MLP（仅能做无上下文读图）。"""

    def __init__(self, dim: int = 192, depth: int = 4):
        super().__init__()
        self.stem = KhromADifferentialStem(dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in range(depth)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.bit_head = nn.Linear(dim, N_BITS)
        self.gtype_head = nn.Linear(dim, 8)

    def forward(self, patches: torch.Tensor, vault_tensor: Optional[torch.Tensor] = None):
        h = self.stem(patches)
        for blk, ln in zip(self.blocks, self.norms):
            h = h + blk(ln(h))
        return self.bit_head(h), self.gtype_head(h)


class GlyphViT(nn.Module):
    """对照组：标准 O(N^2) Transformer (ViT) + 角落槽位拼接。"""

    def __init__(self, dim: int = 256, depth: int = 6, heads: int = 8, max_len: int = N_POS):
        super().__init__()
        self.stem = KhromADifferentialStem(dim)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.vault_enc = nn.Linear(42, dim)
        self.vault_pos = nn.Parameter(torch.zeros(1, VAULT_SLOTS, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, batch_first=True, norm_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.bit_head = nn.Linear(dim, N_BITS)
        self.gtype_head = nn.Linear(dim, 8)

    def forward(self, patches: torch.Tensor, vault_tensor: Optional[torch.Tensor] = None):
        B, T, _ = patches.shape
        h = self.stem(patches) + self.pos[:, :T, :]
        if vault_tensor is not None:
            v = self.vault_enc(vault_tensor) + self.vault_pos
            h_all = self.enc(torch.cat([h, v], dim=1))
            h = h_all[:, :T, :]
        else:
            h = self.enc(h)
        return self.bit_head(h), self.gtype_head(h)


# ============================================================
# 3. 合成数据生成器：任务 A (v0.4 读图) 与 任务 B (端到端问题图->回答图)
# ============================================================
_ZH = "的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感"


def make_read_corpus(n: int, seed: int = 0) -> List[str]:
    rng = np.random.default_rng(seed)
    keys = ["AUTH_KEY_907", "NODE_A9", "SHA-256", "SHA-512", "2026-12-03", "0.55", "12ms", "0x7F00"]
    out = []
    for _ in range(n):
        m = int(rng.integers(100, 320))
        s1 = "".join(rng.choice(list(_ZH), m // 3))
        s2 = f" 系统验证 {rng.choice(keys)} 阈值 {rng.choice(keys)} "
        s3 = "".join(chr(int(c)) for c in rng.integers(0x4E00, 0x9FA5, m // 3))
        out.append("模型视觉架构推理" + s1 + s2 + s3)
    return out


def make_qa_pairs(n: int, seed: int = 0) -> List[Tuple[str, str]]:
    """生成真实逻辑判定 + 多精确密钥指针搬运的「问题图 -> 回答图」配对语料。

    模型必须同时：
      1) 从问题帧与角落精确寄存器中读出动态数值 (conf vs thr_c, lat vs thr_l)
      2) 做出 4 分支逻辑判定（正常放行 / 置信度熔断 / 延迟熔断 / 双重一级熔断）
      3) 在生成的回答帧里，精准复现全部原始节点名、校验协议、密钥与阈值指针（gtype=6）！
    """
    rng = np.random.default_rng(seed)
    hashes = ["SHA-256", "SHA-512", "BLAKE3-256"]
    pairs: List[Tuple[str, str]] = []
    for _ in range(n):
        date = f"2026-{int(rng.integers(1,13)):02d}-{int(rng.integers(1,29)):02d}"
        node = f"NODE_{chr(int(rng.integers(65,91)))}{int(rng.integers(1,10))}"
        conf = round(float(rng.choice([0.31, 0.42, 0.48, 0.62, 0.78, 0.91])), 2)
        thr_c = round(float(rng.choice([0.50, 0.55, 0.60])), 2)
        lat = int(rng.choice([6, 9, 11, 15, 19, 24]))
        thr_l = int(rng.choice([10, 12, 16]))
        h_alg = str(rng.choice(hashes))
        key = f"AUTH_KEY_{int(rng.integers(100, 999))}"

        q = (
            f"【系统审计问题】在 {date} 的巡检中，节点 {node} 测得置信度 {conf:.2f}，"
            f"延迟 {lat}ms，校验签名 {h_alg}，密钥 {key}。"
            f"安全基线要求置信度下限 {thr_c:.2f}、延迟上限 {thr_l}ms。请问是否触发熔断并保留密钥？"
        )

        bad_c = conf < thr_c
        bad_l = lat > thr_l
        if bad_c and bad_l:
            verdict = "双重一级熔断：立刻阻断输出并隔离回滚"
            reason = f"实测置信度 {conf:.2f} 低于下限 {thr_c:.2f} 且延迟 {lat}ms 超出上限 {thr_l}ms"
        elif bad_c:
            verdict = "置信度二级熔断：标记暗雾故障区并拦截"
            reason = f"实测置信度 {conf:.2f} 低于下限 {thr_c:.2f}，延迟 {lat}ms 正常"
        elif bad_l:
            verdict = "延迟二级熔断：触发降级限流并告警"
            reason = f"实测延迟 {lat}ms 超出上限 {thr_l}ms，置信度 {conf:.2f} 正常"
        else:
            verdict = "全部通过：允许正常放行并同步下游"
            reason = f"实测置信度 {conf:.2f} 高于下限 {thr_c:.2f} 且延迟 {lat}ms 低于上限 {thr_l}ms"

        a = (
            f"【系统审计回答】判定结论：{verdict}。依据 {date} 基线比对，节点 {node} "
            f"{reason}。使用 {h_alg} 完成存证，原样锁存密钥 {key}。"
        )
        pairs.append((q, a))
    return pairs


def build_read_dataset(codec: KhromAV4Codec, texts: List[str], limit: int, seed: int, fog_prob: float = 0.25):
    rng = np.random.default_rng(seed)
    N = len(texts)
    X = np.empty((N, limit, 48), dtype=np.float32)
    Yb = np.empty((N, limit, N_BITS), dtype=np.float32)
    Yg = np.empty((N, limit), dtype=np.int64)
    V = np.empty((N, VAULT_SLOTS, 42), dtype=np.float32)
    meta = []
    for i, t in enumerate(texts):
        x, yb, yg, vr, vault, vals = codec.encode_patches(t, limit, rng=rng, fog_prob=fog_prob)
        X[i], Yb[i], Yg[i], V[i] = x, yb, yg, vr
        meta.append((t, vault, vals))
    return torch.from_numpy(X), torch.from_numpy(V), torch.from_numpy(Yb), torch.from_numpy(Yg), meta


def build_qa_dataset(codec: KhromAV4Codec, pairs: List[Tuple[str, str]], limit: int):
    N = len(pairs)
    Xq = np.empty((N, limit, 48), dtype=np.float32)
    Vq = np.empty((N, VAULT_SLOTS, 42), dtype=np.float32)
    Yb_a = np.empty((N, limit, N_BITS), dtype=np.float32)
    Yg_a = np.empty((N, limit), dtype=np.int64)
    meta = []
    for i, (q, a) in enumerate(pairs):
        xq, _, _, vq, q_vault, _ = codec.encode_patches(q, limit)
        # Answer Frame inherits Question's Corner Vault ordering!
        _, yba, yga, _, a_vault, a_vals = codec.encode_patches(a, limit, fixed_vault=q_vault)
        Xq[i], Vq[i], Yb_a[i], Yg_a[i] = xq, vq, yba, yga
        meta.append((q, a, a_vault, a_vals))
    return torch.from_numpy(Xq), torch.from_numpy(Vq), torch.from_numpy(Yb_a), torch.from_numpy(Yg_a), meta


# ============================================================
# 4. 训练与端到端评测（含 CRC 校验）
# ============================================================
def train_loop(model, X, V, Yb, Yg, epochs: int, batch: int, lr: float, device: str, tag: str):
    model.to(device)
    if X.numel() * 4 < 3.5e9:
        X, V, Yb, Yg = X.to(device), V.to(device), Yb.to(device), Yg.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * max(1, (len(X) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)

    n = len(X)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        t0, loss_sum, steps = time.time(), 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            pb, pg = model(X[idx], V[idx])
            # DeepSeek 验证过的核心技巧：空块降权 0.05，防梯度稀释
            w = torch.where(Yg[idx].unsqueeze(-1) == 0, 0.05, 1.0)
            bce = F.binary_cross_entropy_with_logits(pb, Yb[idx], reduction="none")
            loss = (bce * w).sum() / w.sum() + 0.15 * F.cross_entropy(pg.reshape(-1, 8), Yg[idx].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
            steps += 1
        if (ep + 1) in (1, 5, 10, 15, 20, 25, 30, 35, 40, epochs) or ep == epochs - 1:
            print(f"  [{tag}] ep{ep+1:02d}/{epochs} loss={loss_sum/steps:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return model


@torch.no_grad()
def eval_model(model, codec: KhromAV4Codec, X, V, Yb, Yg, meta, device: str, is_qa: bool = False):
    model.eval()
    bit_ok = glyph_ok = tot = 0
    vbit = vglyph = vtot = 0
    exact_frames = crc_pass_frames = 0
    ptr_ok = ptr_tot = 0

    for i in range(0, len(X), 16):
        x = X[i : i + 16].to(device)
        v = V[i : i + 16].to(device)
        yb = Yb[i : i + 16].to(device)
        yg = Yg[i : i + 16].to(device)
        pb, _ = model(x, v)
        pred = (pb > 0).float()
        hit = (pred == yb)

        bit_ok += hit.sum().item()
        glyph_ok += hit.all(-1).sum().item()
        tot += yb.shape[0] * yb.shape[1]

        m = yg != 0
        vbit += hit[m].sum().item()
        vglyph += hit[m].all(-1).sum().item()
        vtot += int(m.sum())

        mp = yg == GTYPE_POINTER
        ptr_ok += hit[mp].all(-1).sum().item() if mp.any() else 0
        ptr_tot += int(mp.sum())

        # End-to-end exact text & CRC reconstruction check
        pred_np = pred.cpu().numpy().astype(np.int64)
        weights = (1 << np.arange(N_BITS - 1, -1, -1, dtype=np.int64))
        for b_idx in range(pred_np.shape[0]):
            g_idx = i + b_idx
            target_text = meta[g_idx][1] if is_qa else meta[g_idx][0]
            vault = meta[g_idx][2] if is_qa else meta[g_idx][1]
            pred_vals = (pred_np[b_idx] * weights[None, :]).sum(axis=-1).tolist()
            rec_text, bad_crc = codec.vals_to_text(pred_vals, vault)
            if bad_crc == 0:
                crc_pass_frames += 1
            if rec_text == target_text:
                exact_frames += 1

    n_frames = len(X)
    print("\n=== 评测结果 (Test Set) ===")
    print(f"  全图 bit 准确率       : {bit_ok/(tot*N_BITS)*100:.2f}%")
    print(f"  有效图腾 bit 准确率   : {vbit/max(1,vtot*N_BITS)*100:.2f}%")
    print(f"  有效图腾 45b 全中率   : {vglyph/max(1,vtot)*100:.2f}%  (n={vtot})")
    if ptr_tot > 0:
        print(f"  角落指针(gtype=6)全中 : {ptr_ok/ptr_tot*100:.2f}%  (n={ptr_tot})")
    print(f"  逐图腾 CRC 全通过帧   : {crc_pass_frames}/{n_frames} ({crc_pass_frames/n_frames*100:.1f}%)")
    print(f"  端到端全文逐字完全匹配: {exact_frames}/{n_frames} ({exact_frames/n_frames*100:.1f}%)")
    return exact_frames / n_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["read", "qa"], default="qa")
    ap.add_argument("--model", choices=["rwkv", "vit", "mlp"], default="rwkv")
    ap.add_argument("--frames", type=int, default=800)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    print(f"KhromA v0.4 + {args.model.upper()} | task={args.task} | device={dev} ({gpu_name})")

    codec = KhromAV4Codec()
    # 1. Self-check v0.4 codec closed-loop
    probe_q, probe_a = make_qa_pairs(1, seed=99)[0]
    _, yb_p, _, _, p_vault, p_vals = codec.encode_patches(probe_q, 128)
    rec_p, bad_p = codec.vals_to_text(p_vals, p_vault)
    assert rec_p == probe_q and bad_p == 0, "v0.4 Codec self-check failed!"
    print(f"v0.4 闭环自检: PASS | 样本图腾数={len(p_vals)} | 角落槽位={p_vault}")

    n_tr = 32 if args.smoke else args.frames
    n_te = 8 if args.smoke else max(32, args.frames // 10)
    limit = 128 if args.smoke else args.limit
    epochs = 2 if args.smoke else args.epochs

    t0 = time.time()
    if args.task == "read":
        tr_txt = make_read_corpus(n_tr, seed=1)
        te_txt = make_read_corpus(n_te, seed=2)
        Xtr, Vtr, Ybtr, Ygtr, _ = build_read_dataset(codec, tr_txt, limit, seed=11, fog_prob=0.25)
        Xte, Vte, Ybte, Ygte, te_meta = build_read_dataset(codec, te_txt, limit, seed=22, fog_prob=0.25)
    else:
        tr_pairs = make_qa_pairs(n_tr, seed=101)
        te_pairs = make_qa_pairs(n_te, seed=202)
        Xtr, Vtr, Ybtr, Ygtr, _ = build_qa_dataset(codec, tr_pairs, limit)
        Xte, Vte, Ybte, Ygte, te_meta = build_qa_dataset(codec, te_pairs, limit)
    print(f"数据构建完成 ({time.time()-t0:.1f}s) | train={n_tr} test={n_te} X={tuple(Xtr.shape)} V={tuple(Vtr.shape)}")

    if args.model == "rwkv":
        model = KhromARWKV(dim=args.dim, depth=args.depth, heads=6 if args.dim == 192 else 8, max_len=limit, chunk_size=32)
    elif args.model == "vit":
        model = GlyphViT(dim=args.dim, depth=args.depth, heads=6 if args.dim == 192 else 8, max_len=limit)
    else:
        model = GlyphMLP(dim=args.dim, depth=args.depth)

    n_par = sum(p.numel() for p in model.parameters())
    print(f"模型={args.model.upper()} | 参数量={n_par/1e6:.2f}M")

    t0 = time.time()
    train_loop(model, Xtr, Vtr, Ybtr, Ygtr, epochs, args.batch, args.lr, dev, f"{args.task}-{args.model}")
    print(f"训练耗时: {time.time()-t0:.1f}s")

    eval_model(model, codec, Xte, Vte, Ybte, Ygte, te_meta, dev, is_qa=(args.task == "qa"))


if __name__ == "__main__":
    main()

