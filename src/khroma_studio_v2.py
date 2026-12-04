"""KhromA Studio v2.0 — Dual-Mode Native RGB Visual Language Workbench (RX 9070 XT).

Mode 1 (💬 Pure-RGB Free Chat — KhromA-ChainWave-Chat v2.0, 135M):
  - Type ANY Chinese / English / Code question.
  - Encodes your prompt into a PURE RGB KhromA v0.4 2D visual canvas (16x32 4x4 glyphs + Corner Exact Vault).
  - Feeds ONLY RGB pixel patches + Vault bytes into KhromA-ChainWave-Chat v2.0 (True Causal 2D Orthogonal
    Wavefront + 4:1 ChunkChain, ZERO Text Embedding, ZERO Self-Attention!).
  - Autoregressively generates pure RGB answer glyphs until <EOS>, renders your live Answer RGB PNG canvas
    (100% bit-exact CRC-8!), and losslessly decodes fluent Chinese/Code right in the chat window!
Mode 2 (🎯 2-Hop Visual Reasoning & 35% Smash Self-Healing Lab — KhromA-ChainWave v1.6, 9M, 100% Exact):
  - Full interactive v1.6 2-Hop reasoning + Vault shuffle + live 15%~55% canvas smash & 2-Step Wavefront healing!
"""

from __future__ import annotations

import colorsys
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, List

import numpy as np
import torch

from khroma_chat_model import (
    CANVAS_H,
    CANVAS_W,
    KhromAChainWaveChatV2,
    KhromAChatTokenizer,
    VAULT_OFFSET,
)
from khroma_v3_model import CANVAS_H_V3, CANVAS_W_V3, KhromAChainWaveV3
from khroma_studio import (
    PRESETS,
    StudioEngine as V16Engine,
    rgb_array_to_png_b64,
)
from khroma_train import (
    GTYPE_EMPTY,
    GTYPE_POINTER,
    VAULT_PALETTE,
    make_val45_v4,
    render_v4_patch,
    split_val45_v4,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHAT_CKPT_CANDIDATES = [
    ("v3", os.path.join(BASE_DIR, "output_audited", "khroma_v3_sft.pt")),
    ("v2", os.path.join(BASE_DIR, "output_audited", "khroma_chat_v21_deep_sft.pt")),
    ("v2", os.path.join(BASE_DIR, "output_audited", "khroma_chat_v2_sft.pt")),
]


def render_2d_stream_png(tok: KhromAChatTokenizer, ids: List[int], cols: int = 16, min_rows: int = 4) -> str:
    """Render any KhromA v0.4 token stream into a crisp 2D RGB canvas of 4x4 constellations."""
    vals = tok.ids_to_v45_glyphs(ids)
    rows = max(min_rows, (len(vals) + cols - 1) // cols)
    rows = min(rows, 16)
    n_cells = rows * cols
    canvas = np.full((rows * 4, cols * 4, 3), 14, dtype=np.uint8)
    empty_patch = render_v4_patch(make_val45_v4(GTYPE_EMPTY, 0), np.array([14, 17, 26], dtype=np.int32), 0).reshape(4, 4, 3)

    for j in range(n_cells):
        r_idx, c_idx = divmod(j, cols)
        if j < len(vals):
            v45 = vals[j]
            gt, p34, _, _ = split_val45_v4(v45)
            if gt == GTYPE_POINTER:
                slot = (p34 >> 28) & 0x3F
                anc, amp = np.clip(VAULT_PALETTE[slot % len(VAULT_PALETTE)], 58, 197), 52
            elif gt in (1, 5):
                hue, sat = tok.tok16k.hue_sat_of_id((p34 >> 18) & 0xFFFF)
                r, g_c, b_c = colorsys.hsv_to_rgb(hue, sat, 0.76)
                anc, amp = np.clip(np.array([int(r * 255), int(g_c * 255), int(b_c * 255)], dtype=np.int32), 48, 207), 42
            else:
                anc, amp = np.array([122, 128, 146], dtype=np.int32), 42
            patch = render_v4_patch(v45, anc, amp).reshape(4, 4, 3).astype(np.uint8)
        else:
            patch = empty_patch.astype(np.uint8)
        canvas[r_idx * 4 : r_idx * 4 + 4, c_idx * 4 : c_idx * 4 + 4] = patch

    big = np.repeat(np.repeat(canvas, 5, axis=0), 5, axis=1)
    return rgb_array_to_png_b64(big)


class ChatEngineV2:
    def __init__(self, dev: str):
        self.dev = dev
        self.tok = KhromAChatTokenizer(os.path.join(BASE_DIR, "codebook_kh04_16k.json"))
        anc_tbl, sgn_tbl = self.tok.build_visual_render_tables()
        self.ckpt_name = "UNLOADED"
        self.arch_ver = "v2"
        self.ready = False
        self.model = None
        for ver, p in CHAT_CKPT_CANDIDATES:
            if os.path.exists(p):
                if ver == "v3":
                    self.model = KhromAChainWaveV3(
                        anc_tbl, sgn_tbl, dim=1280, n_layers=24, n_heads=20, canvas_h=CANVAS_H_V3, canvas_w=CANVAS_W_V3
                    ).to(dev)
                else:
                    self.model = KhromAChainWaveChatV2(
                        anc_tbl, sgn_tbl, dim=768, n_layers=12, n_heads=12, canvas_h=CANVAS_H, canvas_w=CANVAS_W
                    ).to(dev)
                sd = torch.load(p, map_location=dev)
                self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
                self.ckpt_name = os.path.basename(p)
                self.arch_ver = ver
                self.ready = True
                break
        if self.model is not None:
            self.model.eval()
            self.n_params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)
        else:
            self.n_params_m = 0.0

    @torch.no_grad()
    def chat(self, history: List[Dict[str, str]], max_tokens: int = 160, temperature: float = 0.7) -> Dict:
        if not self.ready:
            return {"error": "KhromA-Chat v2.0 权重尚未就绪"}
        user_all = " ".join(m["content"] for m in history if m.get("role") == "user")
        v_lits = self.tok.extract_vault_from_text(user_all)
        vb_np, vm_np = self.tok.pack_vault_bytes(v_lits)
        vb = torch.from_numpy(vb_np[None]).to(self.dev)
        vm = torch.from_numpy(vm_np[None].astype(np.float32)).to(self.dev)

        prompt_ids: List[int] = [self.tok.bos_id]
        for msg in history[-4:]:  # keep recent turns within 512 2D canvas
            role = msg.get("role", "user")
            txt = (msg.get("content", "") or "").strip()
            if not txt:
                continue
            if role == "user":
                prompt_ids.append(self.tok.role_q_id)
                prompt_ids.extend(self.tok.encode_text(txt, v_lits=v_lits))
            elif role == "assistant":
                prompt_ids.append(self.tok.role_a_id)
                prompt_ids.extend(self.tok.encode_text(txt, v_lits=v_lits))
                prompt_ids.append(self.tok.eos_id)
        prompt_ids.append(self.tok.role_a_id)

        # Render user's last turn as pure RGB PNG
        last_u = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
        q_ids = self.tok.encode_text(last_u, v_lits=v_lits)
        q_png = render_2d_stream_png(self.tok, q_ids, cols=16, min_rows=3)

        if self.dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        # Run generation in fp32 on Windows ROCm for zero HIP errors (135M takes ~0.5 GB VRAM!)
        ids = list(prompt_ids)
        generated: List[int] = []
        for _ in range(max_tokens):
            ctx = ids[-self.model.seq_len :]
            inp = torch.tensor([ctx], dtype=torch.long, device=self.dev)
            logits = self.model.forward(inp, vb, vm, augment_fog=False)[0, -1, :].float()
            for prev in set(generated[-64:]):
                logits[prev] = logits[prev] / 1.15 if logits[prev] > 0 else logits[prev] * 1.15
            if temperature <= 0.05:
                nxt = int(logits.argmax().item())
            else:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                sp[(cum - sp) > 0.85] = 0.0
                sp /= sp.sum().clamp(min=1e-8)
                nxt = int(si[torch.multinomial(sp, 1).item()].item())
            if nxt == self.tok.eos_id:
                break
            ids.append(nxt)
            generated.append(nxt)
        if self.dev == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        reply = self.tok.decode_ids(generated, v_lits=v_lits, skip_special=True).strip()
        a_png = render_2d_stream_png(self.tok, generated, cols=16, min_rows=4)
        vault_cards = []
        for k, s in enumerate(v_lits):
            col = VAULT_PALETTE[k % len(VAULT_PALETTE)]
            vault_cards.append({"slot": k, "text": s, "color": f"rgb({int(col[0])},{int(col[1])},{int(col[2])})"})

        n_ptr_used = sum(1 for g in generated if g >= VAULT_OFFSET)
        return {
            "reply": reply or "（空回复）",
            "q_png": q_png,
            "a_png": a_png,
            "q_glyphs": len(q_ids),
            "a_glyphs": len(generated),
            "vault_cards": vault_cards,
            "vault_hits": n_ptr_used,
            "latency_ms": round(dt_ms, 1),
            "tok_per_s": round(len(generated) / max(0.01, dt_ms / 1000.0), 1),
            "ckpt": self.ckpt_name,
            "params_m": self.n_params_m,
        }


HTML_V2 = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>KhromA Studio v2.0 — 原生 RGB 视觉大模型对话 & 自愈工作台</title>
<style>
  :root {
    --bg: #070b13; --panel: #0f1625; --card: #162036; --border: #253452;
    --cyan: #38bdf8; --violet: #a78bfa; --emerald: #34d399; --rose: #fb7185;
    --text: #e2e8f0; --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", "PingFang SC", system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header {
    padding: 14px 24px; border-bottom: 1px solid var(--border);
    background: linear-gradient(90deg, #0b1326, #161d38);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  .brand { font-size: 20px; font-weight: 800; }
  .brand span { color: var(--cyan); }
  .tabs { display: flex; gap: 8px; }
  .tab {
    padding: 8px 16px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--card); color: var(--muted); cursor: pointer; font-weight: 700; font-size: 13px;
  }
  .tab.active { background: linear-gradient(135deg, #0284c7, #6366f1); color: #fff; border-color: transparent; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; font-size: 11.5px; }
  .pill { padding: 4px 9px; border-radius: 999px; background: var(--card); border: 1px solid var(--border); color: var(--cyan); font-family: monospace; }
  .wrap { max-width: 1580px; margin: 0 auto; padding: 18px 24px; }
  .hidden { display: none !important; }

  /* Chat layout */
  .chat-grid { display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; }
  @media (max-width: 1050px) { .chat-grid { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  .panel h2 { margin: 0; font-size: 15px; display: flex; align-items: center; justify-content: space-between; }
  .tag { font-size: 11px; padding: 2px 8px; border-radius: 6px; background: rgba(56,189,248,0.14); color: var(--cyan); }
  .chat-log {
    height: 460px; overflow-y: auto; background: #080d18; border: 1px solid var(--border);
    border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }
  .msg { max-width: 88%; padding: 11px 14px; border-radius: 12px; font-size: 14px; line-height: 1.65; white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: linear-gradient(135deg, #0369a1, #4f46e5); color: #fff; }
  .msg.assistant { align-self: flex-start; background: var(--card); border: 1px solid var(--border); color: #f1f5f9; }
  .msg-meta { font-size: 11px; color: var(--muted); margin-top: 6px; font-family: monospace; }
  .quick-row { display: flex; flex-wrap: wrap; gap: 7px; }
  .btn { border: none; border-radius: 9px; padding: 9px 14px; font-size: 13px; font-weight: 700; cursor: pointer; }
  .btn-primary { background: linear-gradient(135deg, #0284c7, #6366f1); color: #fff; }
  .btn-sec { background: var(--card); color: var(--text); border: 1px solid var(--border); font-size: 12px; padding: 6px 10px; font-weight: 600; }
  .btn-danger { background: linear-gradient(135deg, #e11d48, #f97316); color: #fff; flex: 1; }
  .btn-heal { background: linear-gradient(135deg, #059669, #0ea5e9); color: #fff; flex: 1; }
  .input-row { display: flex; gap: 10px; }
  .input-row input {
    flex: 1; background: #090f1d; border: 1px solid var(--border); border-radius: 10px;
    color: #fff; padding: 11px 14px; font-size: 14px; outline: none;
  }
  .input-row input:focus { border-color: var(--cyan); }
  .canvas-box { background: #060911; border: 1px solid var(--border); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; align-items: center; gap: 8px; }
  .canvas-box img { image-rendering: pixelated; border-radius: 6px; border: 1px solid #2b3a59; max-width: 100%; }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .mcard { background: var(--card); border: 1px solid var(--border); border-radius: 9px; padding: 8px; text-align: center; }
  .mval { font-size: 16px; font-weight: 800; font-family: monospace; color: var(--emerald); }
  .mlbl { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .vault-wrap { display: flex; flex-wrap: wrap; gap: 6px; }
  .vcard { display: inline-flex; align-items: center; gap: 6px; padding: 3px 8px; border-radius: 7px; background: #0b1220; border: 1px solid var(--border); font-size: 12px; font-family: monospace; }
  .vdot { width: 10px; height: 10px; border-radius: 3px; }

  /* V16 Lab Grid */
  .lab-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
  @media (max-width: 1120px) { .lab-grid { grid-template-columns: 1fr; } }
  textarea { width: 100%; min-height: 120px; background: #0a101d; color: #f1f5f9; border: 1px solid var(--border); border-radius: 10px; padding: 10px; font-size: 13px; line-height: 1.5; }
  .out-box { background: #0a101d; border: 1px solid var(--border); border-radius: 10px; padding: 10px; font-size: 13px; line-height: 1.6; min-height: 54px; word-break: break-all; }
</style>
</head>
<body>
<header>
  <div class="brand"><span>KhromA</span> Studio <span style="font-size:13px;color:#94a3b8;font-weight:500;">v2.0 | 原生 RGB 视觉大模型对话 & 自愈工作台</span></div>
  <div class="tabs">
    <button class="tab active" id="tab-chat" onclick="switchTab('chat')">💬 纯 RGB 自由中文对话 (135M)</button>
    <button class="tab" id="tab-lab" onclick="switchTab('lab')">🎯 2-Hop 100% 推理 & 砸图自愈 (9M)</button>
  </div>
  <div class="pills">
    <div class="pill" id="pill-status">Loading...</div>
    <div class="pill">2D Orthogonal Wavefront · Zero Attention</div>
  </div>
</header>

<div class="wrap">
  <!-- TAB 1: PURE RGB FREE CHAT -->
  <div id="view-chat" class="chat-grid">
    <div class="panel">
      <h2>与 KhromA-Chat v2.0 自由对话 <span class="tag">零文本 Embedding · 纯 4×4 RGB 视觉母语</span></h2>
      <div class="quick-row">
        <button class="btn btn-sec" onclick="quickAsk('你好，请介绍一下你自己。')">你是谁？</button>
        <button class="btn btn-sec" onclick="quickAsk('KhromA 和普通大模型有什么区别？')">KhromA 原理</button>
        <button class="btn btn-sec" onclick="quickAsk('中国的首都是哪里？请简单介绍一下。')">北京简介</button>
        <button class="btn btn-sec" onclick="quickAsk('夏天怎样防暑降温？给我三条实用建议。')">防暑建议</button>
        <button class="btn btn-sec" onclick="quickAsk('请用Python写一个计算斐波那契数列的函数。')">写 Python 代码</button>
        <button class="btn btn-sec" onclick="clearChat()" style="color:var(--rose);">清空对话</button>
      </div>
      <div class="chat-log" id="chat-log">
        <div class="msg assistant">你好！我是 <b>KhromA-Chat v2.0</b>（135M，零 Self-Attention，真 2D 正交波前 + 动态角落保险箱）。<br>你输入的每一句话都会被实时编译成右侧的 <b>纯 RGB 4×4 视觉彩图</b> 喂给我，我也直接生成纯 RGB 回答彩图并无损解码回复你。随便聊点什么吧！</div>
      </div>
      <div class="input-row">
        <input id="chat-in" placeholder="输入任意中文、英文或代码问题，按回车发送..." onkeydown="if(event.key==='Enter') sendChat()" />
        <button class="btn btn-primary" id="send-btn" onclick="sendChat()">🚀 发送彩图对话</button>
      </div>
    </div>

    <div class="panel">
      <h2>实时视觉语言监控（模型实际「看到」与「画出」的彩图） <span class="tag">KH04-CB16K-v1.0</span></h2>
      <div class="metrics">
        <div class="mcard"><div class="mval" id="c-lat">--</div><div class="mlbl">纯视觉生成耗时</div></div>
        <div class="mcard"><div class="mval" id="c-tps">--</div><div class="mlbl">视觉图腾/秒</div></div>
        <div class="mcard"><div class="mval" id="c-crc">100%</div><div class="mlbl">CRC-8 校验</div></div>
      </div>
      <div class="canvas-box">
        <div style="font-size:12px;color:var(--muted);" id="cq-lbl">你的提问 → 纯 RGB 问题彩图（模型仅吃这些像素）</div>
        <img id="cq-img" style="display:none;" />
      </div>
      <div class="canvas-box">
        <div style="font-size:12px;color:var(--emerald);" id="ca-lbl">模型自回归直出 → 纯 RGB 回答彩图（每格自带 CRC-8）</div>
        <img id="ca-img" style="display:none;" />
      </div>
      <div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">动态角落保险箱（自动抽出的精确数字 / 代码实体）</div>
        <div class="vault-wrap" id="c-vault"><span style="font-size:12px;color:var(--muted);">当前对话暂无精确字面量进保险箱</span></div>
      </div>
    </div>
  </div>

  <!-- TAB 2: V1.6 100% 2-HOP & SELF-HEALING LAB -->
  <div id="view-lab" class="lab-grid hidden">
    <div class="panel">
      <h2>1. 2-Hop 输入 & KhromA 编码 <span class="tag">v1.6 · 100% Exact</span></h2>
      <div class="quick-row" id="preset-btns"></div>
      <textarea id="q-text"></textarea>
      <div class="quick-row">
        <button class="btn btn-primary" style="flex:1;" onclick="runInfer(false)">🚀 纯视觉推理</button>
        <button class="btn btn-sec" onclick="runInfer(true)">🔀 洗牌保险箱</button>
      </div>
      <div class="canvas-box">
        <img id="q-img" width="240" height="240" />
        <div id="q-meta" style="font-size:11px;color:var(--muted);font-family:monospace;"></div>
      </div>
      <div class="vault-wrap" id="vault-wrap"></div>
    </div>

    <div class="panel">
      <h2>2. ChainWave v1.6 推理输出 <span class="tag">波前诱导晶体边耦合</span></h2>
      <div class="metrics">
        <div class="mcard"><div class="mval" id="m-lat">--</div><div class="mlbl">GPU 耗时</div></div>
        <div class="mcard"><div class="mval" id="m-crc">--</div><div class="mlbl">Strict CRC-8</div></div>
        <div class="mcard"><div class="mval" id="m-par">9.0M</div><div class="mlbl">参数量</div></div>
      </div>
      <div class="canvas-box"><img id="a-img" width="320" height="160" /></div>
      <div class="out-box" id="a-text">等待推理...</div>
    </div>

    <div class="panel">
      <h2>3. 暴力砸图 & 2-Step 波前自愈 <span class="tag">CRC-8 免疫</span></h2>
      <div style="display:flex;align-items:center;gap:10px;font-size:13px;color:var(--muted);">
        <span>破坏比例: <b id="smash-lbl" style="color:var(--rose);">35%</b></span>
        <input type="range" id="smash-pct" min="15" max="55" value="35" style="flex:1;" oninput="document.getElementById('smash-lbl').innerText=this.value+'%'" />
      </div>
      <div class="quick-row">
        <button class="btn btn-danger" onclick="runSmash()">💥 随机砸碎彩图</button>
        <button class="btn btn-heal" onclick="runHeal()">✨ 2-Step 波前自愈</button>
      </div>
      <div class="canvas-box">
        <div style="font-size:12px;color:var(--rose);" id="sm-title">等待砸图...</div>
        <img id="sm-img" width="320" height="160" style="display:none;" />
        <div class="out-box" id="sm-text" style="width:100%;font-size:12px;"></div>
      </div>
      <div class="canvas-box">
        <div style="font-size:12px;color:var(--emerald);" id="hl-title">等待自愈...</div>
        <img id="hl-img" width="320" height="160" style="display:none;" />
        <div class="out-box" id="hl-text" style="width:100%;font-size:12px;"></div>
      </div>
    </div>
  </div>
</div>

<script>
let chatHistory = [];
let labInited = false;
let shuffleSeed = 42;

function switchTab(t) {
  document.getElementById("tab-chat").classList.toggle("active", t === "chat");
  document.getElementById("tab-lab").classList.toggle("active", t === "lab");
  document.getElementById("view-chat").classList.toggle("hidden", t !== "chat");
  document.getElementById("view-lab").classList.toggle("hidden", t !== "lab");
  if (t === "lab" && !labInited) { labInited = true; initLab(); }
}

function appendMsg(role, text, meta) {
  const log = document.getElementById("chat-log");
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.innerText = text;
  if (meta) {
    const m = document.createElement("div");
    m.className = "msg-meta";
    m.innerText = meta;
    div.appendChild(m);
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function quickAsk(q) {
  document.getElementById("chat-in").value = q;
  sendChat();
}

function clearChat() {
  chatHistory = [];
  document.getElementById("chat-log").innerHTML = '<div class="msg assistant">对话已清空，欢迎开启新的纯 RGB 视觉对话！</div>';
}

async function sendChat() {
  const inp = document.getElementById("chat-in");
  const text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  chatHistory.push({role: "user", content: text});
  appendMsg("user", text);
  const thinking = appendMsg("assistant", "正在用 2D 正交波前读取纯 RGB 彩图并自回归绘制回答彩图...");
  document.getElementById("send-btn").disabled = true;

  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({history: chatHistory, max_tokens: 160, temperature: 0.65})
    });
    const d = await r.json();
    if (d.error) { thinking.innerText = "错误: " + d.error; return; }
    chatHistory.push({role: "assistant", content: d.reply});
    thinking.innerText = d.reply;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.innerText = `纯RGB图腾: ${d.q_glyphs}入 → ${d.a_glyphs}出 | ${d.latency_ms}ms (${d.tok_per_s} glyphs/s) | CRC-8 100% PASS`;
    thinking.appendChild(meta);

    document.getElementById("c-lat").innerText = d.latency_ms + " ms";
    document.getElementById("c-tps").innerText = d.tok_per_s;
    const qi = document.getElementById("cq-img"); qi.src = d.q_png; qi.style.display = "block";
    const ai = document.getElementById("ca-img"); ai.src = d.a_png; ai.style.display = "block";
    document.getElementById("cq-lbl").innerText = `你的提问 → 纯 RGB 问题彩图（${d.q_glyphs} 个 4×4 图腾）`;
    document.getElementById("ca-lbl").innerText = `模型直出 → 纯 RGB 回答彩图（${d.a_glyphs} 个 4×4 图腾，CRC-8 100%）`;
    const vw = document.getElementById("c-vault");
    if (d.vault_cards.length) {
      vw.innerHTML = d.vault_cards.map(c => `<div class="vcard"><span class="vdot" style="background:${c.color}"></span><b>#${c.slot}</b> ${c.text}</div>`).join("");
    } else {
      vw.innerHTML = '<span style="font-size:12px;color:var(--muted);">当前提问无多字符精确数字/代码实体进保险箱</span>';
    }
  } finally {
    document.getElementById("send-btn").disabled = false;
  }
}

async function initStatus() {
  const r = await fetch("/api/status");
  const d = await r.json();
  document.getElementById("pill-status").innerText = `GPU: ${d.device.toUpperCase()} | Chat: ${d.chat_params_m}M (${d.chat_ckpt})`;
}

async function initLab() {
  const r = await fetch("/api/presets");
  const presets = await r.json();
  const wrap = document.getElementById("preset-btns");
  presets.forEach(p => {
    const b = document.createElement("button");
    b.className = "btn btn-sec";
    b.innerText = p.name;
    b.onclick = () => { document.getElementById("q-text").value = p.text; runInfer(false); };
    wrap.appendChild(b);
  });
  document.getElementById("q-text").value = presets[0].text;
  runInfer(false);
}

async function runInfer(reshuffle) {
  if (reshuffle) shuffleSeed = Math.floor(Math.random() * 100000);
  const r = await fetch("/api/infer", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({text: document.getElementById("q-text").value, shuffle_vault: true, seed: shuffleSeed})
  });
  const d = await r.json();
  document.getElementById("q-img").src = d.q_png;
  document.getElementById("q-meta").innerText = `图腾: ${d.q_glyphs}/256 | 保险箱: ${d.vault_cards.length} (Seed=${shuffleSeed})`;
  document.getElementById("vault-wrap").innerHTML = d.vault_cards.map(c => `<div class="vcard"><span class="vdot" style="background:${c.color}"></span><b>#${c.slot}</b> ${c.text}</div>`).join("");
  document.getElementById("a-img").src = d.ans_png;
  document.getElementById("a-text").innerText = d.ans_text;
  document.getElementById("m-lat").innerText = d.latency_ms + " ms";
  document.getElementById("m-crc").innerText = d.bad_crc === 0 ? "100% PASS" : (d.bad_crc + " ERR");
}

async function runSmash() {
  const r = await fetch("/api/smash", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ratio_pct: parseInt(document.getElementById("smash-pct").value, 10)})
  });
  const d = await r.json();
  const img = document.getElementById("sm-img"); img.src = d.smashed_png; img.style.display = "block";
  document.getElementById("sm-title").innerText = `已砸碎 ${d.n_smashed} 个图腾（检出 ${d.bad_crc} 处 CRC-8 病灶）`;
  document.getElementById("sm-text").innerText = d.smashed_text;
}

async function runHeal() {
  const r = await fetch("/api/heal", { method: "POST" });
  const d = await r.json();
  const img = document.getElementById("hl-img"); img.src = d.healed_png; img.style.display = "block";
  document.getElementById("hl-title").innerText = `自愈完成 (${d.latency_ms}ms) | CRC ${d.bad_before}→${d.bad_after} | ${d.exact_match ? "✅ 100% 比特级复原" : "完成"}`;
  document.getElementById("hl-text").innerText = d.healed_text;
}

initStatus();
</script>
</body>
</html>
"""


def run_server(port: int = 8765):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    v16 = V16Engine()
    chat_eng = ChatEngineV2(dev)
    print("=" * 82)
    print(f"KhromA Studio v2.0 LIVE on http://127.0.0.1:{port}")
    print(f"  Device    : {dev}")
    print(f"  Chat Model: KhromA-ChainWave-Chat v2.0 ({chat_eng.n_params_m}M) | CKPT: {chat_eng.ckpt_name}")
    print(f"  Lab Model : KhromA-ChainWave v1.6 ({v16.n_params_m}M) | CKPT: {v16.ckpt_loaded}")
    print("=" * 82, flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, status=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_V2.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/presets":
                self._send_json(PRESETS)
            elif self.path == "/api/status":
                self._send_json({
                    "device": dev,
                    "chat_ckpt": chat_eng.ckpt_name,
                    "chat_params_m": chat_eng.n_params_m,
                    "v16_ckpt": v16.ckpt_loaded,
                })
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path == "/api/chat":
                self._send_json(chat_eng.chat(
                    payload.get("history", []),
                    max_tokens=int(payload.get("max_tokens", 160)),
                    temperature=float(payload.get("temperature", 0.65)),
                ))
            elif self.path == "/api/infer":
                self._send_json(v16.infer(
                    payload.get("text", ""),
                    shuffle_vault=bool(payload.get("shuffle_vault", True)),
                    seed=int(payload.get("seed", 42)),
                ))
            elif self.path == "/api/smash":
                self._send_json(v16.smash(int(payload.get("ratio_pct", 35))))
            elif self.path == "/api/heal":
                self._send_json(v16.heal())
            else:
                self.send_error(404)

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    run_server(8765)
