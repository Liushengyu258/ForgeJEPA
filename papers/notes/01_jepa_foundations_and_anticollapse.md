# Axis 01 — Core JEPA Foundations & Anti-Collapse Regularization (16 Papers)

> **Mapped Modular Slots**: `encoder`, `regularizer`, EMA vs EMA-free training objective (`src/modules/encoders.py`, `src/modules/regularizers.py`)

## 1. Classical & Modern JEPA Lineage

| Tag | arXiv | Year | Core Mechanism | Key Takeaway for Crafter 10M JEPA |
| :--- | :--- | :--- | :--- | :--- |
| **I-JEPA** | `2301.08243` | 2023 | Context block → Predictor predicts EMA target block embeddings (`LayerNorm` targets) | Eliminates pixel-level capacity waste; relies on spatial masking asymmetry + EMA |
| **V-JEPA** | `2404.08471` | 2024 | Spatio-temporal tube masking + L1 feature prediction in video | Pure feature prediction learns motion without hand-crafted augmentations |
| **V-JEPA 2** | `2506.09985` | 2025 | 1M-hr video JEPA + post-trained action-conditioned predictor (**V-JEPA 2-AC**) | Action-conditioned latent predictor over patch tokens enables zero-shot visual planning |
| **V-JEPA 2.1** | `2603.14482` | 2026 | **Dense predictive loss** (both visible + masked tokens supervised) + **deep self-supervision** across intermediate encoder layers | Directly addresses fine-grained spatial/HUD fidelity (1px Crafter inventory & objects) |
| **LeJEPA (SIGReg)** | `2511.08544` | 2025 | Proves isotropic Gaussian $\mathcal{N}(0, I_d)$ minimizes downstream risk; **Sketched Isotropic Gaussian Regularization (SIGReg)** via random 1D Epps-Pulley CF test | **Heuristics-free**: removes EMA, stop-gradient, and schedules; single trade-off weight $\lambda$, $O(NDM)$ linear complexity |
| **LeVJEPA** | `2608.27395` | 2026 | Single video encoder + SIGReg + uniform random token dropping + **block-causal attention** | 5.6–20.8× less compute than V-JEPA 2; causal temporal order baked directly into encoder |
| **When LeJEPA Learns a WM** | `2605.26379` | 2026 | Proves **linear identifiability** of true world latents under stationary additive-noise dynamics iff regularized toward Gaussian | Mathematical proof why isotropic Gaussian latents make linear probes & latent MPC optimal |

## 2. Anti-Collapse & Representation Geometry Breakthroughs (2021–2026)

| Tag | arXiv | Year | Core Mechanism & Equation | Directly Fixes What Crafter Failure Mode? |
| :--- | :--- | :--- | :--- | :--- |
| **VICReg / VICRegL** | `2105.04906` / `2210.01571` | 2021–22 | $\mathcal{L} = \lambda s(Z, Z') + \mu v(Z) + \nu c(Z)$ (Invariance + Hinge Variance + Off-diag Covariance); `VICRegL` adds local patch alignment | Prevents correlated subspace collapse (already raised our Baseline `EffRank` from `12.5 -> 372.5`!) |
| **Temporally Centered SIGReg** | `2607.26924` | 2026 | Applies SIGReg to **temporally centered residuals** $\tilde{z}_t = z_t - \bar{z}_{\text{traj}}$ rather than raw $z_t$ | **CRITICAL**: Raw SIGReg/VICReg dumps variance into static map backgrounds and suppresses dynamic HUD/player changes (`+20%` policy gain on LIBERO!) |
| **$\lambda$-JEPA (SACReg)** | `2609.35288` | 2026 | Spectral Anti-Collapse Regularizer on **backbone** (before projector) enforcing cross-layer $\lambda$-balance | Fixes backbone rank drop hidden behind projector heads; beats LeJEPA/LeVJEPA |
| **AVL-JEPA** | `2610.03587` | 2026 | **Action-Grounded Vision-Invariance Latent**: auxiliary Inverse Dynamics anchor $(z_t, z_{t+1}) \to a_t$ + perturbation alignment | Fixes **Causal Dynamics Information Collapse** (high `EffRank` yet ignoring action consequences) |
| **Rectified LpJEPA** | `2602.01456` | 2026 | **RDMReg**: aligns representations to sparse non-negative **Rectified Generalized Gaussian (RGG)** (max-entropy under $\ell_p$ + $\ell_0$ control) | Sparse disentangled features (ideal for discrete Crafter inventory/entity presence!) |
| **LEF-JEPA** | `2611.08989` | 2026 | Denoising-trained **Latent Energy Fields** (training-only relative-energy constraint) | Sharpens object shapes & tile boundaries with **zero inference overhead** |
| **Barlow Twins / BYOL** | `2103.03230` / `2006.07733` | 2020–21 | Cross-correlation matrix $\to I$ (Barlow); Asymmetric online predictor + EMA target (BYOL) | Historical foundations for EMA & redundancy reduction |

## 3. Core Mathematical Objectives Ready for Codex Implementation

1. **SIGReg (Epps-Pulley 1D Characteristic Function Sketch, `2511.08544`)**:
   Sample $M$ unit directions $u_m \sim \mathbb{S}^{D-1}$, project $p_{b, m} = z_b^\top u_m$, evaluate quadrature over $t_k \in [0, t_{\max}]$:
   $$\mathcal{L}_{\text{SIGReg}}(Z) = \frac{1}{M K} \sum_{m=1}^{M} \sum_{k=1}^{K} w_k \left[ \left(\frac{1}{B}\sum_b \cos(t_k p_{b,m}) - e^{-t_k^2/2}\right)^2 + \left(\frac{1}{B}\sum_b \sin(t_k p_{b,m})\right)^2 \right]$$
2. **Temporally Centered SIGReg (`2607.26924`)**:
   Given a trajectory window $Z \in \mathbb{R}^{B \times T \times D}$, decouple static context $\bar{Z} = \frac{1}{T}\sum_{t=1}^T Z_t$ and dynamic residual $\Delta Z_t = Z_t - \bar{Z}$:
   $$\mathcal{L}_{\text{TC-SIGReg}} = \alpha \mathcal{L}_{\text{SIGReg}}(\bar{Z}) + (1 - \alpha) \mathcal{L}_{\text{SIGReg}}(\Delta Z)$$
   Prevents episode background color from starving player/HUD/mob state variance!
3. **Deep Multi-Layer Supervision (`V-JEPA 2.1`, `2603.14482`)**:
   Apply prediction/regularization loss across intermediate encoder blocks $l \in \{2, 4, L\}$ so spatial stem & mid-layer features preserve 1px HUD digits and local tile semantics.
