# Axis 07 — Crafter Benchmarks, Generative World Models & Mathematical Unification Theory (12 Papers)

> **Purpose**: External Crafter score reference benchmarks + architectural lessons from Crafter SOTA models + **Formal Mathematical Unification Foundations for Phase 5 (Subtractive Fusion)**

## 1. Crafter World-Model Benchmark Reference Table

| Model | arXiv | Year | World Model Paradigm | Key Design Lesson for Our 10M–20M JEPA |
| :--- | :--- | :--- | :--- | :--- |
| **Crafter Benchmark** | `2109.06780` | 2021 | Official benchmark (`64×64`, 17 actions, 22 achievements, geometric-mean score) | Human expert ~50.5%, Random ~1.6%, PPO ~4–10%, DreamerV2 ~10% at 1M steps |
| **DreamerV3** | `2301.04104` | 2023 | GRU RSSM + 32×32 categorical stochastic latent + Symlog + Pixel Decoder | ~14.5% Crafter score @ 1M steps; **Symlog + Two-Hot + KL Balancing + Free Bits** are universal stability tricks |
| **IRIS** | `2209.00588` | 2022 | Discrete VQ-VAE tokenizer + Autoregressive Transformer WM | Showed Transformers beat RNNs on sharp visual transitions, but slow token-by-token rollout |
| **STORM** | `2310.09615` | 2023 | **Stochastic Transformer WM** (categorical latents + causal Transformer over `(z_t, a_t)`) | Fast parallel training, strong Crafter score (~12–15% @ 1M), clean Transformer-RSSM hybrid |
| **$\Delta$-IRIS** | `2406.19320` | 2024 | Discrete autoencoder encoding **stochastic deltas** between frames + continuous state summary | Order-of-magnitude faster on Crafter; confirms **predicting temporal deltas** beats predicting full static frames |
| **DIAMOND** | `2405.12399` | 2024 | Pixel-space Diffusion World Model | Proves small visual details (1px bullets / Crafter HUD!) critically govern RL performance |
| **EMERALD** | `2507.04075` | 2025 | **Spatial Latent State + MaskGIT Parallel Masked Prediction** (**Crafter SOTA**, beats human experts & unlocks all 22/22 achievements!) | **HUGE INSIGHT**: Keeping a **2D spatial latent grid** (instead of 1D vector compression) + parallel masked token prediction is the secret to Crafter mastery! |
| **Dreamer 4** | `2509.24527` | 2025 | Efficient Transformer WM + **Shortcut Forcing** objective; gets diamonds in Minecraft **purely from offline data**! | Proves **purely offline world-model training + imagination** can solve full diamond tech trees! |
| **TransDreamerV3** | `2506.17103` | 2025 | Replaces GRU in DreamerV3 with Transformer backbone | Direct controlled study of Transformer vs GRU recurrence in Crafter-like domains |

## 2. Formal Mathematical Unification & Subtractive Fusion Foundations (Phase 5 Goldmine!)

These 3 cutting-edge 2026 papers provide **rigorous mathematical theorems** (including Lean 4 machine-verified proofs!) directly guiding **Phase 5 (Making Subtraction & Mathematical Fusion Falsifiable and Exact)**:

| Tag | arXiv | Year | Mathematical Theorem / Discovery | Direct Application to Phase 5 (Mathematical Fusion) |
| :--- | :--- | :--- | :--- | :--- |
| **SIGReg as Variational Free Energy** | `2607.13612` | 2026 | **Machine-verified in Lean 4!** Proves `JEPA Prediction Loss + SIGReg` is an **exact Active Inference Variational Free Energy & Information Bottleneck** (zero prior-miscalibration gap), whereas **VICReg leaves an irreducible second-order anisotropy gap**! Also identifies the missing AIF term: **State-Epistemic Future Coverage Value**. | **Unifies Objective Functions**: Replaces multi-term heuristic losses (`EMA + Var + Cov + Auxiliary Entropy`) with a single provably exact Variational Free Energy objective (`Prediction + TC-SIGReg + State-Epistemic Term`)! |
| **Topology Governs Steerability (V-JEPA 2)** | `2612.18975` | 2026 | Proves linear probe decodability $\neq$ causal steerability; closed-ring/curved manifolds suffer "ghost states" under straight-line additive updates whereas **on-manifold transport** yields `3.6×` better control & `89%` predictor steering. | **Unifies Manifold & Interface Geometry**: Justifies manifold-locked predictors (`LayerNorm` / spherical / Gaussian-shell / flow-transport) and warns against linear-probe overfitting without checking rollout steering! |
| **Deletion Tuning for JEPA World Models** | `2612.20225` | 2026 | Purely **subtractive adaptation** (learning sparse binary masks $\{0,1\}$ deleting $<1\%$ of predictor MLP up-projections without touching weights) achieves `96.7–98.5%` of full fine-tuning, cuts 15-step rollout error by `14%`, and prevents catastrophic forgetting! | **Direct Inspiration for Phase 5 Subtractive Pruning**: Shows interfering circuits inside stacked JEPA predictors degrade 15-step rollouts — systematic pruning & circuit ablation can *improve* performance while shrinking parameters! |
| **Intrinsic-Energy JEPA → Quasimetric** *(cross-ref Axis 06)* | `2602.12245` | 2026 | Least-action intrinsic energy $E(z_1, z_2)$ unifies JEPA compatibility energy with optimal cost-to-go Value functions $V^*(z, g)$! | **Unifies World Model + Value Head**: Shows predictor energy & value function share the exact same underlying quasimetric operator! |
| **Mamba-2 SSD** *(cross-ref Axis 03)* | `2405.21060` | 2024 | Structured State Space Duality proves linear Attention and diagonal SSMs are **mathematically dual matrix factorizations** of the same semiseparable operator! | **Unifies Memory + Attention Predictor**: Allows merging separate `Memory SSM` + `Transformer Predictor` into a single unified **SSD / Hybrid Block**! |
