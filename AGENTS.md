# AGENTS.md — Crafter × JEPA Autonomous Research Rules

This repository runs high-frequency world-model experiments on **Crafter** (`64×64×3`, 17 discrete actions, 22 achievements) under strict hardware and anti-cheating constraints.

## 1. Execution Environment

- **Primary Runtime**: WSL2 (`Ubuntu`) Python 3.12 virtual environment at `/home/lsy/.venvs/jepa/bin/python`.
- **Workspace Path**:
  - Inside WSL2: `/mnt/d/Code/JEPA`
  - From Windows PowerShell: `wsl -d Ubuntu -- /home/lsy/.venvs/jepa/bin/python ...`
- **Hardware Target**: NVIDIA GeForce RTX 4060 Ti 16GB (`BF16` + `SDPA` + `torch.compile()` + VRAM-resident `uint8` offline dataset).

## 2. Hard Budgets

- **Model Parameters**: **5M – 20M total trainable parameters** (Baseline target: **~10M**; single-axis comparisons must keep parameter count within ±10% of their parent baseline and log throughput `steps/sec`).
- **Wall-Clock Budget**:
  - **Fast Screen**: 5 – 8 minutes (catch NaNs, slow throughput, collapse, and weak probe performance early).
  - **Full Run**: 25 – 30 minutes (hard ceiling: 60 minutes including L1/L2/L3 evaluation).
  - **Multi-Seed Verification**: `3 × 30` minutes (mandatory before promoting combined models or claiming mathematical fusion success).

## 3. Non-Negotiable Anti-Cheating & Scientific Rules

1. **Read-Only Referee & Dataset Lock (`SHA256`)**:
   - Files under `eval/` and `configs/data_and_eval.yaml` are **strictly read-only** once locked via `scripts/lock_eval.py`.
   - `eval/run_referee.py` automatically verifies `eval/sha256_manifest.json` before running. Any modification invalidates the experiment.
2. **Zero Ground-Truth Leakage**:
   - `info_gt` fields (`inventory`, `achievements`, `player_pos`, `player_facing`, `semantic`) stored in the offline dataset exist **exclusively for `eval/` probes**.
   - Pretraining and world-model modules may ONLY consume `obs` (`uint8 [64, 64, 3]`), `action` (`int64`), `reward` (`float32`, only for reward heads), and `done` (`bool`, for episode boundary masking and continuation heads).
3. **Never Judge Success by Pretraining Loss Alone**:
   - Raw latent MSE is scale-sensitive and vulnerable to soft representation collapse.
   - An experiment is a net win **only if**:
     1. **Effective Rank** does not collapse relative to Baseline;
     2. **L1 Multi-Step Imagination Probe** ($k=5, 15$) and **Same-Episode Future Retrieval (`Recall@1`)** improve;
     3. **L3 Crafter Dev Score** improves (and **Held-out Test 50-Seed Score** confirms at promotion milestones).
4. **Frozen Baseline Reference**: All comparisons are against `logs/baseline_frozen_reference.json` (`exp000_baseline_10m`, 10.568M params, 5.77 step/s). Log every run to `logs/experiments.csv` (full) or `logs/fastscreen_experiments.csv` (screens).
5. **Literature-Grounded Implementation**: Before implementing a module, read `papers/DEEP_FORMULAS_AND_MODULES.md` (exact equations + 10 pitfalls, e.g. SIGReg needs MLP+BatchNorm projector not LayerNorm; IDM must use encoder `(z_t, z_{t+1})` with zero-delta subtraction; no SIGReg on linear subspaces; keep 2D spatial latents). Candidate queue: `papers/INNOVATION_ROADMAP.md`.
6. **Controlled Additive → Falsifiable Subtractive Protocol**:
   - **Additive phase**: Validate every new module on a single functional axis before combining orthogonal winners.
   - **Mathematical fusion phase**: Run leave-one-out ablations and mechanistic diagnostics (singular spectrum, CKA, gradient cosine similarity, rollout drift) *before* proposing mathematical/architectural unification. A fused core model must match or beat the complex stacked model at **equal or smaller parameter count** and **equal or faster 30-minute training**.
