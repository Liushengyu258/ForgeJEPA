# Axis 05 — Stochastic Dynamics, Flow Matching, Epistemic Uncertainty & Exploration (8 Papers)

> **Mapped Modular Slots**: `stochastic` (`src/modules/stochastic.py`), predictor uncertainty & exploration bonuses

## 1. Why Deterministic Predictors Hit a Ceiling in Crafter
Crafter has inherent **aleatoric stochasticity**:
- Random sapling drop (`10%` probability when pressing `do` on `grass`);
- Random mob spawns (`Cow`, `Zombie`, `Skeleton` off-screen / at night) and random mob wander directions;
- Unseen terrain tiles scrolling into the `9×7` camera border whenever the player steps Left/Right/Up/Down!
A purely deterministic L1/L2 predictor averages over all possible unseen tiles entering the viewport edge and all possible mob moves, causing **blurring and latent drift** across $k = 5 \to 15$ steps!

## 2. Key Papers & Technical Contributions

| Tag | arXiv | Year | Core Mechanism | Crafter Applicability |
| :--- | :--- | :--- | :--- | :--- |
| **Flow-JEPA (F-JEPA)** | `2608.29029` | 2026 | Replaces deterministic transition regression with **Conditional Flow Matching** transporting Gaussian noise to clean future latent trajectories conditioned on `(z_t, a_{t:t+H-1})` (`86% -> 92%` clean, `67% -> 86%` noisy!) | **Top Stochastic Candidate**: Handles multi-modal future outcomes (mob movement, new viewport edges) cleanly without VAE posterior collapse |
| **Qantara (Bridge-Flow JEPA)** | `2607.04978` | 2026 | ~21M JEPA pairing a **Brownian-bridge interpolant** on the state axis with **flow matching** on the action axis; **1 checkpoint serves 3 inference modes** (planning, BC policy, inverse-video control) | Stunning unified architecture — directly inspires Phase 5 multi-role fusion |
| **Not All World Models Can Doubt** | `2611.34830` | 2026 | Controlled comparison of **Epistemic Uncertainty (EU)** (ensembles & last-layer Laplace) in **LeWM (JEPA) vs DreamerV3 (RSSM)**: proves RSSM attenuates single-frame/small-object perturbations via recurrent averaging & pixel weighting, whereas **JEPA faithfully surfaces small-object EU**! | Huge theoretical justification for JEPA over RSSM on Crafter's tiny 7×7 entities & 1px HUD, and motivates **predictor-ensemble EU** for OOD avoidance |
| **Diffusion-Steering MPC (LeWAM)** | `2610.12407` | 2026 | **Bidirectional 4-mode JEPA** trained end-to-end on forward + backward + inverse dynamics + policy; **planning in policy-head noise space** prevents MPC from exploiting dynamics errors | Solves OOD action exploitation in MPPI/MPC AND strengthens encoder via 4-mode multi-task self-supervision! |
| **JEPA-Shield** | `2611.29609` | 2026 | Split **conformal prediction** over frozen JEPA rollout errors constructs calibrated multi-horizon uncertainty tubes for safe MPC | Formal way to calibrate multi-step rollout risk (avoiding lava/skeletons in Crafter) |
| **Change-Based Intrinsic Motivation (CBET)** | `2503.21047` | 2025 | Adapts **CBET** (rewarding rare *state changes* $z_{t+1} - z_t$) to world models; **explicitly shown to improve Crafter returns**! | Directly validated on Crafter's sparse tech-tree rewards |
| **Enter the Void** | `2505.16787` | 2025 | Test-time hierarchical planner actively seeking **world-model latent entropy** when extrinsic reward is scarce; **explicitly achieves same Crafter reward in 1/3 steps**! | Directly applicable to Crafter exploration without modifying pretraining |
| **Plan2Explore** | `2005.05960` | 2020 | **Latent Ensemble Disagreement** $\text{Var}_m[\hat{z}^{(m)}_{t+1}]$ as self-supervised intrinsic exploration reward in imagination | Lightweight 3–5 head predictor disagreement gives free epistemic uncertainty for both L2/L3 exploration and OOD penalty! |

## 3. Concrete High-Leverage Modules for Phase 4

1. **Discrete Categorical Stochastic Latent (DreamerV3/STORM-style Posterior/Prior inside JEPA)**:
   Infer discrete latent $q_\phi(e_t \mid s_t, a_t, \bar{s}_{t+1})$ (e.g. `16×16` Gumbel-Softmax/Straight-Through categorical with KL balancing + free bits!) during training, and match prior $p_\psi(e_t \mid s_t, a_t)$ — absorbs unseen border tiles & random mob moves cleanly in `1` forward pass!
2. **2-Step Shortcut Conditional Flow Matching Predictor (`Flow-JEPA` + `Dreamer 4` Shortcut Forcing)**:
   Train velocity field $v_\theta(x_\tau, \tau \mid s_t, a_t)$ with 2-step Euler/shortcut sampling during inference (`~2×` predictor FLOPs, handles stochastic futures with crisp non-blurry trajectories).
3. **Lightweight Predictor Ensemble / Dropout Epistemic Uncertainty (`2611.34830` + `Plan2Explore`)**:
   Use $K=4$ lightweight final delta heads on the predictor to estimate epistemic disagreement $\sigma_{\text{EU}}(\hat{z}_{t+1})$ — penalizes hallucinated OOD plans during L3 MPPI OR rewards novel transitions for exploration!
