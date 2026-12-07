<h1 align="center">AnchorTS</h1>

<p align="center"><b>Asymmetric Modality Decoupling: Separating Routine Dynamics from Rare Events</b></p>

<p align="center">Anonymous Authors · IJCAI 2027 Double-Blind Submission</p>

<p align="center">
  <a href="https://ai-research-for-industry.github.io/AnchorTS/">Interactive Project Website</a> &nbsp;·&nbsp;
  <a href="https://ai-research-for-industry.github.io/AnchorTS/assets/anchorts-walkthrough.mp4">14-Min Research Film</a> &nbsp;·&nbsp;
  <a href="DATA_CARD.md">FreeTextEventBench Protocol</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a>
</p>

<p align="center">
  <b>3 multimodal benchmarks</b> · <b>7 fusion baselines</b> · <b>4 numeric backbones</b> · <b>+56.5K plug-in params</b> · <b>0 paid APIs</b>
</p>

<p align="center">
  <img src="assets/hero_banner.svg" width="100%" alt="AnchorTS asymmetric modality decoupling overview and ORD cold-front trajectory comparison"/>
</p>

Most hours in real-world forecasting follow steady physical rhythms, while external text bulletins only matter when a sudden front or shock approaches. **AnchorTS** separates forecasting into a protected primary numeric track (`g = 0`) and a counterfactually calibrated text gate (`AnchorFuse`), keeping routine accuracy intact while responding cleanly to genuine regime shifts.

---

## Research Walkthrough Film (1080p · 14:34)

Watch the full animated walkthrough — from why symmetric text fusion degrades calm-day forecasts to how AnchorTS protects Chicago O'Hare runway trajectories under cold fronts and wrong-city bulletins.

<p align="center">
  <a href="https://ai-research-for-industry.github.io/AnchorTS/assets/anchorts-walkthrough.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/video_poster.png"/>
      <img src="assets/video_preview.gif" width="100%" alt="Click to watch the 14-minute AnchorTS research film"/>
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://ai-research-for-industry.github.io/AnchorTS/assets/anchorts-walkthrough.mp4"><b>Watch / Download Research Film (MP4)</b></a> &nbsp;·&nbsp;
  <a href="https://ai-research-for-industry.github.io/AnchorTS/"><b>Open Interactive Project Website</b></a>
</p>

---

## Why does adding text often hurt routine forecasts?

Because most days are calm, yet meteorologists still issue long daily updates. Existing multimodal forecasters blend text into every hour symmetrically, turning routine prose into static noise that dilutes clean numeric autoregression and steers trajectories off-course whenever bulletins are delayed or mismatched.

---

## How does AnchorTS separate routine dynamics from rare events?

**AnchorFuse** (`+56.5K` parameters) plugs into any standard numeric backbone through three decoupled safeguards:

1. **Protected Numeric Anchor (`g = 0`)** — Supervises an explicit text-free fallback trajectory directly on the sensor series and clock phase.
2. **Phase-Aware Gated Bi-FiLM** — Opens only when event text, time of day, and current sensor state jointly confirm a genuine shift.
3. **Stop-Gradient Counterfactual Alignment** — Trains the text branch to retract corrections on shuffled decoy bulletins behind a `0.0` reverse-gradient barrier.

<p align="center">
  <img src="assets/fig1_arch.png" width="100%" alt="AnchorTS and AnchorFuse architecture"/>
</p>

---

## What happens across 3 benchmarks and 7 fusion baselines?

Across `FreeTextEventBench` (8 airport tasks, 5,118 authentic NWS discussions), `EventTSF-7`, and `Time-MMD` (9 real-world domains), **AnchorTS** cuts overall CRPS by **40.9%** over diffusion EventTSF, eliminates the routine-day dilution seen in competing fusion models (**−1.4%** vs. **+6.9%** peer average), and suppresses misalignment drift by **59%–92.4%**.

<p align="center">
  <img src="assets/fig2_universality.png" width="100%" alt="AnchorFuse plug-in universality across four numeric backbones"/>
</p>

<p align="center">
  <img src="assets/fig4_mechanistic.png" width="100%" alt="Mechanistic verification of invariance, steering, and gate retraction"/>
</p>

<details>
<summary><b>Full 3-seed zero-leakage benchmark tables (click to expand)</b></summary>

<br/>

| Model | Overall CRPS ↓ | Routine Temp-4 Δ% ↓ | Mis100 CRPS ↓ | Mismatch Drift (Δ) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| EventTSF (Diffusion, Zero-Leak) | 0.6158 | +278.7% | 0.6723 | +0.0565 |
| Chronos-2 / TimesFM-2.5 (Zero-Shot) | 0.3344 / 0.3390 | +18.6% / +24.6% | — | — |
| HybridTimeMixer (Pure Numeric) | 0.3145 ± .0010 | 0.0% | 0.3145 | +0.0000 |
| + Naive / GMU / CrossAttn / FiLM / CALF | 0.3173–0.3203 | +5.7% to +7.4% | 0.3262–0.3317 | +0.0070–+0.0127 |
| + Modality Dropout (`p = 0.5`) | 0.3153 ± .0008 | +1.8% | 0.3210 | +0.0057 |
| **AnchorTS (HybridTM + AnchorFuse, Ours)** | **0.3138 ± .0008** | **−1.4%** | **0.3172** | **+0.0034 (−64%)** |
| DLinear (Pure Numeric) | 0.3140 ± .0009 | 0.0% | 0.3140 | +0.0000 |
| **DLinear + AnchorFuse (Ours)** | **0.3136 ± .0007** | **−0.4%** | **0.3174** | **+0.0038 (−63%)** |

</details>

---

## Quick start

```bash
# 1. Create environment and verify mathematical invariants (g=0 fallback & 0.0 reverse gradient)
conda env create -f environment.yml && conda activate anchorts
pytest scripts/test_invariants.py

# 2. Reproduce 3-seed zero-leakage benchmarks & verify invariants
bash scripts/reproduce.sh
```

---

## Minimal working example

```python
import torch
from anchorts.anchorfuse import AnchorFuse

# Attach AnchorFuse (+56.5K params) to any numeric backbone latent h_base
fuse = AnchorFuse(d_model=128, d_event=128, d_phase=22, n_quantiles=9)

h_base = torch.randn(4, 128)      # numeric backbone representation
phase  = torch.randn(4, 22)       # cyclic clock harmonics
event  = torch.randn(4, 128)      # local BGE-M3 + train-only 128-d PCA embedding
decoy  = event[torch.randperm(4)] # shuffled wrong-window bulletin

q_pred, q_fallback, gate, align_loss = fuse(h_base, phase, event, decoy=decoy)
# q_fallback is exact g=0 text-free output; align_loss sends 0.0 gradient to h_base
print("Gate mean:", gate.mean().item(), "Quantiles shape:", tuple(q_pred.shape))
```

<details>
<summary><b>Repository layout &amp; data protocol</b></summary>

| Path | Contents |
| :--- | :--- |
| `anchorts/anchorfuse.py` | Drop-in `AnchorFuse` plug-in module (Bi-FiLM gate + stop-gradient alignment) |
| `docs/index.html` | Bilingual (`EN / 中文`) Warm-Parchment website with interactive workbench & real GIS map |
| `scripts/reproduce.sh` | One-command 3-seed benchmark reproduction & invariant test suite |
| `DATA_CARD.md` | Full `FreeTextEventBench` schema, >30 min publication-time causality, and split buffers |

</details>

---

## Citation

```bibtex
@unpublished{anonymous2027anchorts,
  title  = {AnchorTS: Selective Text-Series Fusion for Multimodal Time-Series Forecasting},
  author = {Anonymous},
  year   = {2027},
  note   = {Anonymous IJCAI 2027 submission}
}
```
