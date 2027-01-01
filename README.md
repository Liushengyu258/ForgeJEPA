# ForgeJEPA: Compact Reconstruction-Free World Models via Shared Latent Geometry

[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(20_pages)-b31b1b.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Params](https://img.shields.io/badge/Params-17.08M_(1%2F12_XL)-blue.svg)](#main-crafter-1m-pure-from-scratch-results)
[![Crafter 1M](https://img.shields.io/badge/Crafter_1M_Official-18.27%25_±_1.70%25_(Zero_Pixel_Decoder)-brightgreen.svg)](#main-crafter-1m-pure-from-scratch-results)
[![Single GPU](https://img.shields.io/badge/Hardware-1×_RTX_4060_Ti_(7.53_GiB)-orange.svg)](#reproduction)

Official implementation, compiled 20-page LaTeX preprint ([paper/main.pdf](paper/main.pdf)), SHA256-verified evaluation referee, and full raw episode logs (~105,000 episodes across 23 completed 1M-step runs) for **ForgeJEPA**.

---

## Highlights

Developed strictly under single-consumer-GPU constraints (**one NVIDIA RTX 4060 Ti 16GB**, **$\le 20$M total trainable parameters**, **zero pixel decoder**, **zero simulator `info_gt` leakage**):

- **Stage I — Additive-to-Subtractive Pruning & Shared Latent Geometry (`ForgeJEPA-Core`, 9.64M train / 9.09M inference):**
  - Screened 16 single-axis modules across 6 functional axes from 77 surveyed papers under a SHA256-verified read-only three-tier referee.
  - Five-axis representation diagnostics (singular spectrum, inter-layer CKA, gradient cosine matrices, rollout drift, Wanda-initialized Deletion Tuning) and six leave-one-out (LOO) removal ablations against the full-stack reference exposed **strong negative synergy in a handcrafted HUD pixel-bypass encoder (`HUD-MultiScale-ViT`)** whose removal raised 15-step imagined inventory $R^2$ by `+0.110` (`0.3676 → 0.4776`) and Crafter Dev20 by `+2.11 pp` (`5.46% → 7.57%`).
  - Coupling zero-delta inverse dynamics, an IQE-inspired directed quasipseudometric, and midpoint shortcut supervision onto a single shared latent projection $\psi_\omega: \mathbb{R}^{384} \to \mathbb{R}^{16\times 16}$ (0.55M train-only, **0 inference params**) yields **`ForgeJEPA-Core`**, matching or slightly exceeding the larger 11.74M 6-module stack on 3-seed Held-out Test 50 (`4.36 ± 0.67%` vs. `4.12 ± 0.48%`, `2.83×` over baseline) while cutting mean encoder gradient conflict by **`7.7×`** and speeding up training by **`+22.3%`**.
- **Stage II — Compact Reconstruction-Free Online World Model (`ForgeJEPA-RL v3`, 17.08M total, 7.53 GiB VRAM):**
  - Evaluated strictly **from scratch** (0 offline data, 0 pixel decoder, 5 locked seeds `42/137/2026/777/999`) under the exact official Crafter 1M cumulative episode protocol (`~22,749` training episodes across 5 seeds):
    - **Official Crafter 1M Cumulative Score:** **`18.27% ± 1.70%`** (single-seed peak **`20.36%`**, 20/22 achievements).
    - **Unselected Exact-1M Final Checkpoint Held-out Test 50 (250 blind episodes):** **`26.55% ± 1.45%`** (peak `28.33%`; sliding `Last-100ep = 27.12% ± 1.73%`).
    - Statistically outperforms 200M pixel-reconstructing **DreamerV3 XL** (`14.5%`, `+3.77 pp`, Welch's $p=0.0036$), achieves competitive, numerically higher mean performance than 200M reconstruction-free **Dreamer-CDP XL** (`16.2 ± 2.1%`, `+2.07 pp`, marginally significant at $p=0.090$) at **`1/12×`** parameter scale, and trails 200M pixel-reconstructing **Curious Replay + DreamerV3 XL** (`19.4 ± 1.6%`, `TR=512`) by `1.13 pp` (within overlapping $1\sigma$ intervals).

---

## Visual Overview

![ForgeJEPA Two-Stage Architecture](demos/fig1_architecture.png)

![5-Seed Official Crafter 1M Learning Curves](demos/fig2_sota_curves.png)

![Parameter-Efficiency Pareto Frontier & Stage-I LOO Ablation](demos/fig3_pareto_and_loo.png)

![All 22 Crafter Achievements 5-Seed Unlock Rates](demos/fig4_achievements_22.png)

| `ForgeJEPA-RL v3` (17.08M, Zero Pixel Decoder) Live Held-Out Rollout | Qualitative Milestones, 15-Step Open-Loop Alignment (`0.985 → 0.901`) & Reward Spikes |
| :---: | :---: |
| ![ForgeJEPA-RL v3 Live HUD](demos/forge_jepa_v3_s999_demo.gif) | ![Qualitative & Latent Imagination Verification](demos/fig5_imagination_and_qualitative.png) |

---

## Main Crafter 1M Pure From-Scratch Results

All raw per-episode logs (`*_episodes.jsonl`, ~48,000 episodes across both 5-seed cohorts) are archived under [logs/forge_jepa_sota/](logs/forge_jepa_sota/) so every cumulative score, sliding window, and Held-out Test 50 number can be independently verified.

| Method | Params | Pixel Dec. | Replay | TR | Official Cum 1M (%) | Last-100ep | Test50 (Final) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PPO (Hafner, 2022) | — | No | On-policy | — | `4.6 ± 0.3` | — | — |
| DreamerPro (Deng et al., 2022; Kauvar et al., 2023) | ~20M | **No** | Uniform | — | `4.7 ± 0.5` | — | — |
| IRIS 64-tok (Micheli et al., 2023, 2024) | 48M | Yes | Uniform | — | `6.66` | — | — |
| MuDreamer (Burchi & Timofte, 2024; Hauri & Zenke, 2026) | ~200M | **No** | Uniform | `32` | `7.3 ± 2.6` | — | — |
| Δ-IRIS (Micheli et al., 2024) | 25M | Yes | Uniform | — | `9.30` | — | — |
| DreamerV2 (Hafner et al., 2021, 2022) | ~20M | Yes | Uniform | — | `10.0 ± 1.2` | — | — |
| **`ForgeJEPA-RL v2`** (ViT, 5 seeds) | `18.40M` | **No** | Curious | `32` | `13.43 ± 1.09` | `21.15 ± 2.21` | `20.07 ± 2.00` |
| DreamerV3 XL (Hafner et al., 2025) | ~200M | Yes | Uniform | `512` | `14.5 ± 1.6` | — | — |
| Dreamer-CDP XL (Hauri & Zenke, 2026) | ~200M | **No** | Uniform | `32` | `16.2 ± 2.1` | — | — |
| **`ForgeJEPA-RL v3`** (ResNet, 5 seeds) | **`17.08M`** | **No** | Curious | **`51.2`** | **`18.27 ± 1.70`** | **`27.12 ± 1.73`** | **`26.55 ± 1.45`** |
| Curious Replay + DV3 XL (Kauvar et al., 2023) | ~200M | Yes | Curious | `512` | `19.4 ± 1.6` | — | — |

### Per-Seed Breakdown (`ForgeJEPA-RL v3`, Locked Hyperparameters, 1× RTX 4060 Ti)

| Seed (Episodes) | Official Cum 1M | Cum Reward | Types | Last-100ep | Test50 (Final) | Test50 (Best Dev) | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seed 42 (4,625) | `15.63%` | `8.05` | `19 / 22` | `25.76%` | `25.39%` | `25.26%` | `291.3m` |
| Seed 137 (4,394) | `18.40%` | `8.65` | `19 / 22` | `27.18%` | **`28.33%`** | `24.59%` | `279.0m` |
| Seed 2026 (4,418) | `18.28%` | `8.90` | `19 / 22` | `25.58%` | `24.77%` | `24.10%` | `280.3m` |
| Seed 777 (4,650) | `18.67%` | `8.53` | `19 / 22` | `27.19%` | `27.19%` | `23.61%` | `283.3m` |
| Seed 999 (4,662) | **`20.36%`** | **`8.90`** | **`20 / 22`** | **`29.90%`** | `27.06%` | **`29.12%`** | `280.8m` |
| **Mean ± Std (`ddof=1`)** | **`18.27 ± 1.70%`** | **`8.61 ± 0.35`** | **`19–20`** | **`27.12 ± 1.73%`** | **`26.55 ± 1.45%`** | **`25.34 ± 2.20%`** | **`282.9 ± 4.9m`** |

### Controlled Stage-II Online Ablations: Complete 2×2 Factorial & 5-Seed Shared-Geometry Ablation

All 23 completed 1M-step pure-from-scratch runs (zero pixel decoder, zero offline data, locked seeds `{42, 137, 2026, 777, 999}` for all 5-seed rows and `{42, 137, 2026}` for `B3`) are archived under [logs/forge_jepa_sota/](logs/forge_jepa_sota/):

| Variant (Seeds) | Encoder / TR | Shared Geom. | Official Cum 1M (%) | Cum Rew | Last-100ep (%) | Test50 Final (%) | Wall / Seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2` (5s) | ViT / `32` | Yes | `13.43 ± 1.09` | `7.12 ± 0.27` | `21.15 ± 2.21` | `20.07 ± 2.00` | `240.2m` |
| `B1`: `ResNet@TR=32` (5s) | ResNet / `32` | Yes | `15.06 ± 2.54` | `7.60 ± 0.41` | `21.63 ± 4.82` | `21.37 ± 4.27` | **`199.8m`** |
| `B3`: `ViT@TR=51.2` (3s) | ViT / `51.2` | Yes | `16.18 ± 0.56` | `7.97 ± 0.25` | `25.58 ± 1.51` | `25.39 ± 2.48` | `338.5m` |
| `B2`: `v3` w/o Shared Geom. (5s) | ResNet / `51.2` | **No** | `15.68 ± 1.47` | `7.71 ± 0.32` | `25.18 ± 2.66` | `25.38 ± 1.56` | `282.9m` |
| **`v3` Full (5s)** | **ResNet / `51.2`** | **Yes** | **`18.27 ± 1.70`** | **`8.61 ± 0.35`** | **`27.12 ± 1.73`** | **`26.55 ± 1.45`** | `282.9m` |

> **Key Controlled Ablation Findings:**
> 1. **5-Seed Stage I-to-II Regularization Ablation (`v3` vs. `B2`):** Disabling Stage-I's regularization bundle (`TC-VICReg` + shared projection $\mathcal{L}_{\psi_\omega}$) across all 5 locked seeds reduces official 1M score by **`−2.59 pp`** (`18.27% → 15.68%`; Welch's $p = 0.033$, matched-seed paired $p = 0.071$, paired 95% CI $[-0.36, +5.53]$ pp; cumulative reward **`−0.90`**, Welch's $p = 0.0029$, paired **$p = 0.018$**) at **zero wall-clock savings** (`282.9m` vs. `282.9m`).
> 2. **Complete 2×2 Encoder × Replay-Ratio Decomposition (`v2` / `B1` / `B3` / `v3`):** `ResNetSpatialEncoder` averages **`+1.86 pp`** (`+1.63 pp` at `TR=32`, `+2.09 pp` at `TR=51.2`, $p=0.050$) while cutting wall time by `16%–17%`; raising `TR: 32 → 51.2` averages **`+2.98 pp`** (`+2.75 pp` on ViT, $p=0.0033$; `+3.21 pp` on ResNet, $p=0.051$). The interaction contrast is `+0.46 ± 1.49 pp` ($p=0.77$, 95% CI $[-2.89, +3.80]$ pp). See Section 5.3 & Section 6 of [paper/main.pdf](paper/main.pdf) for full details and remaining component ablations.

---

## Stage I Offline Unification Summary (25-min Pretraining, Held-out Test 50)

| Model | Train / Infer | Step/s | VRAM | EffRank | HUD Inv $R^2$ | Imag $k{=}15$ | Test 50 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Baseline (`exp000`) | `10.57M / 10.57M` | `5.77` | `7.02 GiB` | `372.5` | `0.5744` | `0.5551` | `1.54` |
| Wide Stack (`exp021`) | `18.93M / 17.75M` | `3.19` | `9.47 GiB` | `313.3` | `0.7517` | `0.5737` | `3.16` |
| 6-Module Stack (`exp020`, 3 seeds) | `11.74M / 10.55M` | `4.22` | `8.37 GiB` | `337.0` | `0.7603` | `0.5956` | `4.12 ± 0.48` |
| **`ForgeJEPA-Core` (3 seeds)** | **`9.64M / 9.09M`** | **`5.16`** | **`7.53 GiB`** | **`343.9`** | **`0.7615`** | **`0.5978`** | **`4.36 ± 0.67`** |

---

## Repository Structure

```text
paper/                             Compiled 19-page preprint (main.pdf), LaTeX source (main.tex, references.bib), TikZ & vector figures/
src/
  models/jepa_world_model.py       Stage-I unified JEPA world-model contract
  modules/                         Decoupled encoder, predictor, regularizer, memory, stochastic, and auxiliary registries
  rl/                              Stage-II ForgeJEPA-RL engine (decoupled RSSM, dual-scale JEPA, GPU Curious Replay, 15-step AC)
eval/                              SHA256-locked read-only three-tier referee (L1/L2/L3) + sha256_manifest.json
configs/                           Locked YAML configs for Stage-I screens/ablations/fusion & Stage-II 5-seed runs
scripts/                           Training, 5-seed runner, mechanistic diagnostics, SHA256 verification, and figure generation
logs/                              Full experiment CSVs, Stage-I referee JSONs, mechanistic audits, and raw 5-seed episodes.jsonl
papers/                            Literature survey index (77 papers), notes, and formula extraction reference
demos/                             Live HUD gameplay GIFs and publication figure PNGs
docs/                              Archived initial research design notes
```

---

## Reproduction

### 1. Environment Setup
Tested on Ubuntu 24.04 / WSL2 with Python 3.12, PyTorch (CUDA 12+/13+, BF16 + `torch.compile`), and a single 16GB GPU:
```bash
pip install -r requirements.txt
```

### 2. Verify SHA256-Locked Read-Only Referee
```bash
python scripts/lock_eval.py --verify-only
```

### 3. Reproduce Stage-II `ForgeJEPA-RL v3` (5-Seed Official 1M Pure From-Scratch)
```bash
python scripts/run_forge_jepa_5seed_sota.py \
  --config configs/forge_jepa_sota/forge_jepa_rl_v3_1m_scratch.yaml \
  --prefix forge_jepa_rl_v3_resnet_1m_scratch
```

### 4. Reproduce Stage-I `ForgeJEPA-Core` (Offline 25-min + Held-out Test 50)
```bash
# Collect offline 350k Crafter dataset first (stored locally under data/)
python scripts/collect_dataset.py --config configs/data_and_eval.yaml

# Train & evaluate ForgeJEPA-Core (9.64M train / 9.09M infer)
python train.py --config configs/fusion/exp030_core_jepa_9m.yaml \
  --exp-id repro_core_jepa_9m --max-minutes 25 --run-test-seeds
```

### 5. Regenerate Figures & Compile Paper PDF
```bash
# Regenerate Figures 2–5 from committed raw logs
python scripts/render_paper_figures_pub.py

# Compile TikZ Figure 1 and full 19-page manuscript (Tectonic or TeX Live)
cd paper/figures && tectonic fig1_architecture.tex
cd .. && tectonic main.tex
```

---

## Citation

If you find ForgeJEPA, its mechanistic falsification analysis, or the 5-seed raw Crafter episode logs useful, please cite ([CITATION.bib](CITATION.bib)):

```bibtex
@article{liu2026forgejepa,
  title   = {ForgeJEPA: Compact Reconstruction-Free World Models via Shared Latent Geometry},
  author  = {Liu, Shengyu},
  year    = {2026},
  url     = {https://github.com/Liushengyu258/ForgeJEPA}
}
```
