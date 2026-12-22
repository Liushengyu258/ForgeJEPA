# Axis 04 — Hierarchical, Object-Centric & Causal JEPA World Models (10 Papers)

> **Mapped Modular Slots**: `encoder` (Slot/Object decomposition), `predictor` (Multi-timescale `H-JEPA` & relational/inertial mixers)

## 1. Key Papers & Technical Contributions

| Tag | arXiv | Year | Core Mechanism | Crafter Relevance (Entities, Tiles & Tech Tree) |
| :--- | :--- | :--- | :--- | :--- |
| **H-JEPA** | `2610.06805` | 2026 | End-to-end **hierarchy of action-conditioned JEPAs** predicting at separated timescales ($k=1$ fast vs $k=5/15$ slow); top-down subgoal planning (`18% -> 73%` Visual AntMaze) | **Directly fits Crafter**: low-level handles 1-step movement/combat; high-level tracks slow tech-tree / inventory milestones |
| **Mid-JEPA** | `2612.03235` | 2026 | Recursively predicts **temporal midpoint latents** $z_{(t+T)/2}$ between start $z_t$ and goal $z_T$ across scales + multi-scale action supervision (`+13.1%` control) | Powerful self-supervised auxiliary objective teaching long-range temporal geometry without needing labels! |
| **ExAbs-JEPA** | `2612.07358` | 2026 | Execution-aware hierarchical abstractions: **Achievability Model (AM)** + **PETAL** source-relative effect representations | Prevents high-level planner from proposing unreachable waypoints |
| **Mind the Gap (Hi-LeWM)** | `2607.12547` | 2026 | Diagnoses why naive hierarchical planning fails on frozen LeWM; constrains high-level search to **encoded training macro-actions** (`+14.7%` long-horizon) | Crucial anti-pitfall warning when designing hierarchical Crafter planners |
| **Slot-JEPA** | `2610.28074` | 2026 | Decomposes dense patches into **semantic slots + time-varying spatial masks**; **Transition Memory Predictor (TMP)** separates slot-self vs cross-slot dynamics + Unbalanced Optimal Transport (UOT) | Crafter is fundamentally object/entity-based (player, trees, cows, zombies, tables, ores); slots compress `64` patches into `8–16` clean entities |
| **Causal-JEPA (C-JEPA)** | `2602.11389` | 2026 | **Object-level latent history masking** (masks entire object slot trajectories, forcing inference from interactions); uses **1% of patch features** with `+20%` counterfactual reasoning | Teaches genuine interaction physics (sword hits zombie, pickaxe mines stone, player drinks water) instead of background shortcuts |
| **Inertial-JEPA (In-JEPA)** | `2612.26477` | 2026 | Linearly extrapolates object state from history (**inertial prior**) and predicts only the **inertial residual** (interaction deviation) via cross-object attention (`-20%` rollout error with 2% data!) | **Super high leverage for Crafter**: static terrain/HUD has zero inertial residual, letting the predictor focus 100% capacity on moving mobs, player actions & resource changes! |
| **Embodied Graph (RWM)** | `2611.24115` | 2026 | Task-aware **Relational Graph World Model** (`Graph RSSM`); **explicitly evaluated on Minecraft & Crafter** (only method getting diamonds within budget!) | Strong empirical proof that sparse entity-relational state abstractions excel on Crafter |
| **Recursive Self-Models (RS-JEPA)** | `2611.39342` | 2026 | Upper level models *where the lower-level planner actually lands* (self-model); achieves exponential horizon reach at linear compute (`44x` fewer evals) | Theoretical blueprint for recursive multi-scale planning |
| **Slot Attention** | `2006.15055` | 2020 | Iterative competitive cross-attention binding spatial feature maps into $K$ object slots | Classic differentiable building block for `Slot-JEPA` / `C-JEPA` |

## 2. Concrete High-Leverage Modules for Phase 4

1. **Dual-Timescale Slow-Fast H-JEPA Predictor (`H-JEPA` + `Mid-JEPA`)**:
   - Fast head predicts $s_{t+1}, \dots, s_{t+5}$ at $\Delta t = 1$;
   - Slow head predicts $s_{t+5}, s_{t+10}, s_{t+15}$ directly from compressed macro-action summary `Pool(a_{t:t+4})` + **midpoint consistency** $\hat{z}_{t+k/2}$ from `(z_t, z_{t+k})`!
   - Directly targets our Baseline's $k = 15$ drop (`Recall@1: 33.5% -> 12.1%`).
2. **Inertial Residual Predictor (`Inertial-JEPA`, `2612.26477`)**:
   When `context_len >= 2`, form an explicit inertial extrapolation $s^{\text{inert}}_{t+1} = s_t + \alpha (s_t - s_{t-1})$ and let the AdaLN Predictor predict **only the interaction residual** $\Delta s^{\text{int}}_{t+1}$!
3. **Lightweight Spatial-to-Slot Bottleneck (`Slot-JEPA` + `C-JEPA`)**:
   Bind the `64` spatial tokens into $K = 12\text{–}16$ entity/HUD slots (e.g., 4 HUD slots + 12 map entity slots) with object-level latent masking during training.
