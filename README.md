# KhromA-ChainWave

**Vocabulary-Free, Attention-Free Pure-RGB Visual Language Modeling via Streaming 2D Orthogonal Wavefronts**

[![Architecture](https://img.shields.io/badge/Embedding%20%26%20lm__head-0.00M%20(Zero%20Table)-0B7FAB)]()
[![Attention](https://img.shields.io/badge/Softmax%20Self--Attention-Zero%20(Strictly%20O(N))-16A34A)]()
[![Scale](https://img.shields.io/badge/Flagship%20Scale-1.035B%20Dual%20Pure--Visual-6D28D9)]()
[![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20Only%20(No%20Patent%20Grant)-DC2626)](LICENSE)

**KhromA** (`v0.4 / v0.5`) is an AI-native, error-resilient pure-RGB visual language protocol paired with **KhromA-ChainWave**, a strictly linear-time ($O(N)$) 2D neural architecture that operates directly on physical $4\times 4$ RGB pixel patches ($32\times 32$ glyphs = $128\times 128\times 3$ RGB canvases) with:

- **Zero Text `nn.Embedding`** and **Zero Discrete `lm_head` Table** (`0.00M` vocabulary lookup parameters even at 65,816 glyphs)
- **Zero $O(N^2)$ Softmax Self-Attention** — strictly causal alternating 2D Row/Col Delta-Rule wavefronts with exact BF16 nilpotent WY inversion ($M^{32} \equiv 0$)
- **Bit-Exact Document Reset Gate** (`0.00e+00` cross-document leakage) & **$O(1)$ Streaming 2D Scroll** (algebraically identical `step()` decoder, max diff `5.0e-6`)
- **Crystal Edge-Coupled Dynamic Corner Vault** ($K \le 24$) for zero-hallucination literal recall and multi-hop symbolic reasoning
- **Dual Pure-Visual Output Heads (`v4.1`, 1.035B)**: shared `visual_stem` RGB prototype cosine resonance + MAR-style continuous $4\times 4$ RGB Rectified-Flow pixel denoiser (pixel-in $\to$ 2D canvas $\to$ pixel-out)

---

## Key Verified Results

### 1. Constant $O(1)$ Long-Context Scaling (25.6$\times$ Lower Memory at 16K)

<p align="center">
  <img src="paper/figures/fig1_scaling_o1.png" width="95%" alt="Long-Context Scaling Curve">
</p>

Measured on AMD RX 9070 XT (12 layers, $d=768$, fp32):
- **Cache Memory (512 $\to$ 16,384)**: Standard Transformer KV-cache grows $32\times$ (`36.0 MB -> 1,152.0 MB`), while `KhromA-ChainWave v4.1` remains strictly flat at **`45.1 MB`** (**25.6$\times$ reduction**).
- **Decode Latency at 16K**: Full 12-layer `KhromA v4.1` step (`27.96 ms`) is **1.73$\times$ faster** than Transformer attention alone (`48.29 ms`).

### 2. Exact 2-Hop Reasoning & 35% Physical Pixel Destruction Self-Healing (`v1.6`, 9.0M)

| Audited Metric (`v1.6`, 9.0M, Zero Attention) | Verified Score |
|---|---:|
| Unseen Dynamically Shuffled 2-Hop Reasoning (200 frames) | **100.00%** Full Semantic Exact |
| 35% Random Physical RGB Destruction (50 frames $\times$ 18 active glyphs = 900 glyphs) | **100.00%** CRC-8 Lesion Repair (`298 -> 0`) |
| 35% Destruction Per-Glyph / Full-Frame Semantic Exact | **99.78%** (`898/900`) / **96.00%** (`48/50`) |

<p align="center">
  <img src="paper/figures/nuke_heal_iter0.png" width="31%" alt="35% Destroyed">
  <img src="paper/figures/nuke_heal_iter1.png" width="31%" alt="Pass 1 Healing">
  <img src="paper/figures/nuke_heal_iter2.png" width="31%" alt="100% Restored">
</p>

### 3. Authoritative Public Benchmarks & 1.035B Dual Pure-Visual Scaling

All models were reproduced locally under the identical 0-shot evaluation protocol (`benchmarks/bench_v41_1b.py` & `benchmarks/bench_qwen_peer.py`; raw logs in `results/authoritative_ceval_arc_results.json`):

| Model | Architecture (Vocab Table) | Pretrain Data | C-Eval `norm` (N=1,346) | C-Eval `let` | ARC-Easy `norm` (N=500) |
|---|---|---:|---:|---:|---:|
| `MiniMind2` (104M) | Transformer (Tied Emb) | ~3B | 25.19% $\pm$ 2.32% | 26.45% | 26.60% $\pm$ 3.87% |
| `KhromA v2.1-Deep` (135M) | Pure-RGB 2D (0 Emb) | 3.5h H200 | 25.85% $\pm$ 2.34% | 23.63% | **32.60% $\pm$ 4.11%** |
| `KhromA v3.0` (0.55B) | Pure-RGB 2D (0 Emb) | 2.7h H200 | 26.37% $\pm$ 2.35% | 23.33% | 30.40% $\pm$ 4.03% |
| **`KhromA v4.1` (1.035B, 8h Base)** | **Zero Emb + Zero `lm_head` + Zero Attn** | **0.456B (8h H200)** | **28.60% $\pm$ 2.41%** (`3.05σ`) | **27.93%** | 26.80% $\pm$ 3.88% *(ZH corpus)* |
| `Qwen2.5-1.5B` *(Industrial Ref)* | Transformer (18T tokens) | 18,000B | 41.68% | 67.83% | 32.80% (`let` 89.40%) |

- **MAR Continuous $4\times 4$ RGB Flow Head (`v4.1` 1.035B, 8h Base)**: Flow MSE `0.3175`, 45-bit physical pixel accuracy `68.38%`, exact next-glyph hit from Gaussian noise `15.71%` (**10,336$\times$ above chance** across 65,792 classes), MAR–Resonance top-1 agreement `19.29%`.

<p align="center">
  <img src="paper/figures/fig3_selfheal_ablation.png" width="95%" alt="Self-Healing & Iso-Data Ablation">
</p>

### 4. Honest Trade-Offs (500-Step Iso-Data Cold-Start Ablation)
In our controlled 500-step iso-data ablation (`results/paper_ablation_results.json`), `KhromA v4.1` pays an explicit **`+11.5%` cold-start validation PPL trade-off** (`1396.4` vs.\ Llama Transformer `1252.5`) in exchange for `0.00M` vocabulary table parameters (saving `25.27M`), constant $O(1)$ long-context state, and continuous MAR RGB pixel synthesis, while the **Document Reset Gate** recovers `53.6 PPL`. Scaling `v4.1` toward Chinchilla-optimal token budgets ($20\text{B}+$ glyphs) to evaluate asymptotic parity is ongoing research.

---

## Repository Layout

```text
├── src/                        # Core KhromA v0.4/v0.5 codecs, v1.6/v2/v3/v4.1 models, trainers & Studio UI
│   ├── khroma_v05_codec.py     # 64K Gray-coded 16-plane Pure-RGB codec (45-bit + shadow parity + CRC-8)
│   ├── khroma_v4_model.py      # KhromA-ChainWave v4.1 (1.035B) Zero-lm_head Dual Pure-Visual model
│   ├── verify_khroma_v4.py     # Exact causality (0.00e+00), Reset Gate, streaming & O(1) step() verifier
│   ├── train_khroma_v4_h200.py # BF16 H200 pretraining engine with Triton-compiled WY & WSD annealing
│   └── finetune_khroma_v4_local_rocm.py  # Local 16GB ROCm LoRA + Vault + MAR fine-tuning
├── fast/                       # Accelerated WY merged-GEMM, Cut Cross-Entropy (CCE) & analytical backward
├── benchmarks/                 # Reproducible C-Eval, CMMLU, ARC-Easy & iso-data ablation scripts
├── results/                    # Raw audited JSON outputs for every reported table and figure
└── paper/                      # Publication-ready LaTeX manuscript, BibTeX & vector figure generator
```

## Quick Verification

```bash
# Verify strict causality (0.00e+00), Document Reset Gate (0.00e+00),
# multi-page streaming (~3.5e-6), O(1) step() equivalence, MAR Flow RGB & 1.035B scale:
python src/verify_khroma_v4.py
```

## License & Intellectual Property

This repository is released under the **KhromA-ChainWave Non-Commercial Research License** ([`LICENSE`](LICENSE)):
- **Permitted**: Free academic research, education, personal study, and scientific reproducibility with attribution to `kiraanon`.
- **Prohibited without written authorization**: Any commercial use (paid API/SaaS, commercial product integration, commercial training/deployment).
- **Patent Rights Reserved**: **No patent license is granted.** All patent and proprietary IP rights are expressly reserved by `kiraanon`.

## Paper & Citation

The full technical manuscript is included in [`paper/khroma_chainwave_paper.tex`](paper/khroma_chainwave_paper.tex) with reproducible figure generation via `python paper/generate_paper_figures.py`.

```bibtex
@article{kiraanon2026khroma,
  title={KhromA-ChainWave: Vocabulary-Free, Attention-Free Pure-RGB Visual Language Modeling via Streaming 2D Orthogonal Wavefronts},
  author={kiraanon},
  year={2026}
}
```
