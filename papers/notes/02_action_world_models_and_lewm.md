# Axis 02 — Action-Conditioned JEPA World Models & LeWorldModel Ecosystem (14 Papers)

> **Mapped Modular Slots**: `predictor`, multi-step loss & training curriculum (`src/modules/predictors.py`, `src/models/jepa_world_model.py`)

## 1. Key Papers & Technical Contributions

| Tag | arXiv | Year | Core Mechanism | Why It Matters for Crafter |
| :--- | :--- | :--- | :--- | :--- |
| **LeWorldModel (LeWM)** | `2603.19312` | 2026 | First stable end-to-end pixel JEPA WM using **only 2 loss terms** (next-embedding prediction + SIGReg), ~15M params, no EMA, 1 tunable weight | Cleanest minimal reference blueprint matching our ~10M–15M single-GPU budget |
| **Fast-LeWM** | `2606.26217` | 2026 | Replaces sequential 1-step rollout with **parallel Action-Prefix Prediction** (encodes prefixes of $a_{0:H-1}$ to directly predict $z_{t+1 \dots t+H}$ in parallel) | Eliminates autoregressive error compounding + speeds up L3 MPPI planning massively |
| **PLDM** | `2502.14819` | 2025 | Reward-free offline JEPA + VICReg + MPC planning; proves latent WM beats model-free RL on OOD layouts & trajectory stitching | Direct ancestor of our Crafter offline-pretraining + L1/L2/L3 protocol |
| **A²-JEPA** | `2612.28528` | 2026 | **Action Excitation** (perturbed offline exploration) + **Action Inference** (auxiliary inverse dynamics $f_{\text{IDM}}(z_t, z_{t+1}) \to a_t$) | Prevents learning "continuation" instead of "action consequences" (`23.9% -> 71.9%` OOD success) |
| **Drift-JEPA** | `2612.22331` | 2026 | **Drift Experience Pool** (buffers self-conditioned noisy rollouts $\hat{z}_{t+k}$) + **Drift Risk Estimator** + recovery training | Directly solves train/inference mismatch on long-horizon $k=5, 15$ rollouts with **zero inference cost** |
| **CALI (Action-Grounding)** | `2612.07779` | 2026 | Predictive equivalence + training-only **inverse-dynamics loss on latent changes** $\Delta z_t = z_{t+1} - z_t \to a_t$ | Stops predictable visual distractors (e.g. Crafter day/night lighting shifts, moving cows) from corrupting action costs |
| **LiND-JEPA** | `2611.40543` | 2026 | Partitions latent $z = [z_{\text{lin}}, z_{\text{nonlin}}]$: action-conditioned **linear dynamics** on $z_{\text{lin}}$ + causal Transformer on $z_{\text{nonlin}}$ | Separates simple additive/grid kinematics (position, inventory increments!) from complex nonlinear mob/combat dynamics |
| **Dreamer-CDP** | `2603.07083` | 2026 | **Continuous Deterministic Representation Prediction** (JEPA-style predictor inside Dreamer, **no pixel decoder**) | **Directly proven on Crafter** — closes the gap to reconstruction-based DreamerV3! |
| **DINO-WM** | `2411.04983` | 2024 | Action-conditioned ViT predictor directly over spatial patch tokens (`[B, N, C]`) | Validates spatial-token prediction (matching our Baseline's `8×8` spatial token grid) |
| **TD-MPC / TD-MPC2** | `2203.04955` / `2310.16828` | 2022–23 | Decoder-free latent WM + **SimNorm** + Reward + Twin-Q + Policy Prior + MPPI | Foundation of our L2/L3 referee & shows how value/reward gradients shape dynamics |
| **LeWM Local Action Geometry** | `2610.31716` | 2026 | Audits action sensitivity via Gram matrices across perturbation scales | Diagnostic tool for Phase 5 mechanistic analysis (checking if discrete actions induce crisp local sensitivity) |
| **Planning from Imitation** | `2612.22322` | 2026 | Slow-feature distance metric + imitation-initialized search + on-policy refinement | Highlights why ambient $L_2$ saturates at long horizons and why policy-warmstarted search wins |
| **SE-JEPA** | `2611.39434` | 2026 | Continual multi-domain slow predictors selected by online prediction error | Useful if extending Crafter to cross-biome / day-night regime specialization |

## 2. High-Leverage Training-Only Auxiliary Modules (Zero Inference Overhead!)

1. **Latent-Change Inverse Dynamics (`A²-JEPA` + `CALI` + `AVL-JEPA`)**:
   $$\mathcal{L}_{\text{IDM}} = \text{CE}\big(g_{\text{IDM}}(\text{concat}[z_t, z_{t+1} - z_t]), \; a_t\big)$$
   Forces `Encoder` to encode **what the agent's 17 actions actually changed** (position step, facing turn, tree chopped, item crafted, water drunk) instead of coasting on static terrain!
2. **Self-Conditioned Drift Recovery (`Drift-JEPA`, `2612.22331`)**:
   With probability $p_{\text{drift}}$, replace clean $s_t$ with a buffered/rolled-out noisy $\hat{s}_t$ (detached) and train Predictor to recover clean EMA target $\bar{s}_{t+1}$ — directly boosts $k = 5, 15$ Imagination Probe & Recall@1!
3. **Structured Linear-Nonlinear Partition (`LiND-JEPA`, `2611.40543`)**:
   $$z^{\text{lin}}_{t+1} = A(a_t) z^{\text{lin}}_t + b(a_t), \qquad z^{\text{nl}}_{t+1} = \text{Transformer}(z^{\text{nl}}_t, z^{\text{lin}}_t, a_t)$$
   Action-conditioned affine dynamics are exact for 2D grid translations & scalar inventory counting!
4. **Parallel Action-Prefix Rollout (`Fast-LeWM`, `2606.26217`)**:
   Feed `[s_t, prefix_emb(a_{t:t+1}), ..., prefix_emb(a_{t:t+H})]` in one single Transformer pass to predict $H$ future states simultaneously without compounding autoregressive errors.
