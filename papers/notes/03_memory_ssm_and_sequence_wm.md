# Axis 03 — Memory, State-Space Models (SSM/Mamba) & Sequence World Models (8 Papers)

> **Mapped Modular Slots**: `memory` (`src/modules/memory.py`) & `predictor` recurrent/causal backbone (`src/modules/predictors.py`)

## 1. Why Memory Is Critical for Crafter (Empirical Diagnosis from Phase 2 Baseline)
In our frozen 10.57M Markov Baseline (`exp000_baseline_10m`), the agent achieved `collect_wood = 45–52%` and `place_table = 5–14%`, yet `make_wood_pickaxe = 0%` and `pos_r2 = 0.013`. Because Crafter only displays a `9×7` ego-centric window out of a `64×64` world, a stateless 1-frame model **immediately forgets where its crafting table, furnace, water source, or cave entrance is** as soon as it walks 5 tiles away!

## 2. Key Papers & Architectural Mechanisms

| Tag | arXiv | Year | Core Mechanism | Crafter Suitability (5M–20M, 30 min) |
| :--- | :--- | :--- | :--- | :--- |
| **LeMémoire** | `2611.38780` | 2026 | **Transition Memory Buffer** storing past `(z_i, a_i, z_{i+1})` pairs; cross-attention reads a **dynamics/world context code** that conditions Predictor without weight updates | **Very High**: Directly solves partial observability & map-specific layouts (remembering table/furnace/biome layout across hundreds of steps!) |
| **SReWAM** | `2611.36798` | 2026 | **JEPA-Written Test-Time-Training (TTT) Fast-Weight Memory**: writes `(k, v)` from JEPA embeddings into a tiny online fast-weight matrix $W_t \leftarrow W_{t-1} - \eta \nabla \ell(W_{t-1} k_t, v_t)$ | **Very High**: Constant $O(1)$ memory size regardless of episode length (10,000 Crafter steps!), sparse integration uses 75% fewer params |
| **Drama (7M Mamba WM)** | `2410.08893` | 2024 | Replaces Transformer/RNN dynamics with **Mamba SSM**; $O(L)$ training & $O(1)$ step inference; achieves Atari-100k SOTA with only **7M params** | **Gold Standard for 4060 Ti**: Proves SSM world models thrive at `7M–12M` params with fast long-sequence training |
| **R2I (Recall to Imagine)** | `2403.04253` | 2024 | Integrates **S4 / SSM** into world model state updates; superhuman on Memory Maze & faster wall-clock convergence than DreamerV3 | Proves linear-recurrence SSMs vastly beat GRUs on spatial 2D maze/world recall (directly analogous to Crafter 64×64 navigation!) |
| **EDELINE** | `2502.00466` | 2025 | Unifies **Linear-Time Sequence Modeling (SSM)** with visual world model; **explicitly beats baselines on Crafter**! | Confirms linear-time SSM memory produces measurable Crafter gains |
| **Mamba / Mamba-2 (SSD)** | `2312.00752` / `2405.21060` | 2023–24 | Input-selective state transitions $h_t = \bar{A}(x_t) h_{t-1} + \bar{B}(x_t) x_t$; **Mamba-2** proves State Space Duality (SSD) unifying linear attention & SSMs via matmuls | **Pure-PyTorch Mamba-2 / Gated Linear Recurrence (GLA/mLSTM/Mamba-2 SSD)** runs natively in `BF16` + `torch.compile()` without custom CUDA kernels! |
| **Decision Mamba** | `2406.05427` | 2024 | Multi-grained SSM combining coarse historical trajectory tracking + fine intra-step `(s, a)` fusion | Good inspiration for combining token-level spatial state with coarse episode memory |

## 3. Practical Pure-PyTorch Memory Modules for RTX 4060 Ti + `torch.compile()`

1. **Gated Recurrent / Mamba-2-Style Diagonal SSM (`SelectiveSSMCell`)**:
   $$g_t = \sigma(W_g [z_t, e_{a_{t-1}}]), \quad h_t = \exp(-\text{softplus}(\Delta_t) A) \odot h_{t-1} + (1 - g_t) \odot W_b [z_t, e_{a_{t-1}}]$$
   Works seamlessly during training over `context_len = 8..16` (parallelizable or fast compiled loop) AND carries exact $O(1)$ state across `10,000` live Crafter steps in `observe_online_step`!
2. **Episodic Transition Ring-Buffer Cross-Attention (`LeMémoire`-style)**:
   Maintain a fixed-size sliding/keyframe bank of $K = 32$ past `(z_i, a_i)` transition tokens; cross-attend from current tokens to retrieve out-of-view landmarks (`table`, `furnace`, `water`)!
3. **Linear Fast-Weight / DeltaNet TTT Memory (`SReWAM`-style)**:
   Update a compact associative key-value matrix $M_t \in \mathbb{R}^{d_k \times d_v}$ online via Delta Rule:
   $$M_t = \gamma_t M_{t-1} + \beta_t (v_t - M_{t-1} k_t) k_t^\top$$
   Zero custom CUDA ops, 100% `torch.compile` friendly, and naturally unifies with Attention in Phase 5 mathematical fusion!
