# Axis 06 — Latent Planning, Action/Skill Spaces, Policy Heads & Quasimetric Control (9 Papers)

> **Mapped Modular Slots**: `value_policy`, `planner`, auxiliary policy/goal/quasimetric heads

## 1. Key Papers & Technical Contributions

| Tag | arXiv | Year | Core Mechanism | Insight for Crafter Planning & Control |
| :--- | :--- | :--- | :--- | :--- |
| **Skill-JEPA** | `2611.26825` | 2026 | State-conditioned **Action-Chunk VAE** encodes short action sequences $a_{t:t+k-1}$ into a Gaussian latent skill $w \sim \mathcal{N}(0, I)$; world model predicts skill outcomes (`42% -> 62%` at 80 steps, AntMaze `0.4% -> 38%`!) | **Huge for Crafter**: Turning raw 17 discrete actions into temporal skill chunks (e.g. "turn+chop tree", "walk+craft pickaxe") bridges Crafter's multi-step crafting chains |
| **JEPA Policy** | `2609.09630` | 2026 | **Diffusion-free paired prediction**: action chunk tokens & future representation tokens interact in a **shared Transformer** (2 passes); outperforms Diffusion Policy at `0.29 ms` overhead | Shows joint training of action-chunk prediction + future JEPA state shapes superior control representations |
| **LeShell** | `2612.27309` | 2026 | Proves SIGReg embeddings concentrate on a thin **Gaussian shell of radius $\sqrt{d_z}$** where ambient $\ell_2$ saturates; combines **Action-Proposal Beam Search** + **Remaining-Step Estimator $V_\phi$** (`+15–38%` over LeWM+CEM, `49×` faster!) | Explains **mathematically** why pure $\ell_2$ latent planning saturates on isotropic latents and why learned Progress/Value $V_\phi$ + Beam/Policy proposals crush raw CEM |
| **Beyond Single Goal Images** | `2612.01869` | 2026 | Learns a frozen-backbone **Goal Projector Metric** trained with compactness + temporal ordering + trajectory preference (`90.8%` PushT, `100%` Two-Rooms) | Clean blueprint for multi-outcome achievement goals (many visual states correspond to "holding a stone pickaxe"!) |
| **Preplay Planner** | `2612.21260` | 2026 | **World-Model-Consistent Feasibility Test**: lightweight IDM proposes action for a latent jump, frozen WM verifies reachability → stitches offline graph (`8% -> 85%` long detour, `1,400×` fewer WM calls!) | Solves Crafter detour navigation (going around water/lava/walls back to crafting table!) |
| **Short Hops, Long Plans** | `2612.11606` | 2026 | Plans over an **offline latent transition graph** (edge cost 1 for real transition, 2 for k-NN neighbor) and lets JEPA plan only short hops (`15% -> 63%` at 75 steps, training-free!) | Confirms combining short-horizon JEPA precision with graph/value long-horizon guidance prevents long-rollout exploitation |
| **Intrinsic-Energy JEPA → Quasimetric** | `2602.12245` | 2026 | Proves **least-action intrinsic JEPA energy** $E(z_1, z_2) = \inf_\gamma \int c(\gamma)$ is mathematically a **Quasimetric** (asymmetric directed reachability cost-to-go!) | **Essential for Crafter**: Crafter's tech tree & death are strictly **asymmetric / irreversible** ($d(\text{wood}, \text{iron}) \neq d(\text{iron}, \text{wood})$); symmetric L2 energy is structurally wrong! |
| **QRL (Quasimetric RL)** | `2304.01203` | 2023 | Learns **Interval Quasimetric Embeddings (IQE)** satisfying triangle inequality $d(x, z) \le d(x, y) + d(y, z)$ with asymmetric directed distances | Drop-in mathematical head for directed Crafter reachability & goal-conditioned planning |
| **IQL (Implicit Q-Learning)** | `2110.06169` | 2021 | Expectile Value regression $V(z)$ + in-sample Q-learning + Advantage-Weighted Regression (AWR) policy prior | Already powers our locked L2 referee (`eval/l2_policy_value.py`) for zero-OOD offline policy adaptation |

## 2. Key Structural Takeaways for Our JEPA World Model
1. **Why our L2/L3 Referee Choice Was Validated by 2026 Literature**: Both `LeShell (2612.27309)` and `Planning from Imitation (2612.22322)` independently proved in Dec 2026 that on isotropic (VICReg/SIGReg) JEPA latents, embeddings concentrate on a thin $\sqrt{d}$ shell where raw CEM/MPPI fails, and **Policy-Prior-guided search + learned Value $V_\phi$** is strictly required!
2. **Representation Shaping via Multi-Task Auxiliary Heads (Training-Only or Joint)**:
   - Adding **4-Mode Bidirectional JEPA** (`LeWAM`: Forward + Backward + Inverse Dynamics + Action-Prior) or **Quasimetric Temporal Distance** (`QRL / Intrinsic-Energy JEPA`, predicting asymmetric step distance $d_\theta(z_t, z_{t+k}) \approx k$!) directly reshapes `z_t` so that **L2's frozen-backbone IQL/MPPI immediately jumps in Crafter Score without changing a single line of `eval/`**!
   - **Remember `AGENTS.md` Rule #1**: `eval/` is read-only! Therefore, the cleanest way for Axis 5/6 modules to lift `L3 Crafter Score` is by shaping the **representation geometry (`z_t`)** and **multi-step rollout fidelity (`imagine_step`)** via:
     - Temporal/Quasimetric Distance shaping (`d(z_t, z_{t+k})`)
     - Inverse Dynamics & Action-Prior shaping (`LeWAM` / `JEPA Policy` / `A²-JEPA`)
     - Skill-chunk / multi-step prefix prediction (`Fast-LeWM` / `Skill-JEPA`)
     - Optional reward/continuation auxiliary representation shaping (explicitly allowed by `AGENTS.md` Rule #2 for reward/continuation heads!).
