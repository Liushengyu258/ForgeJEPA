"""Training-Only Auxiliary Representation-Shaping Heads (Discarded at Inference -> Zero Runtime Cost).

Implements:
- `none`: Zero overhead default.
- `avl_idm` (`2610.03587` + `2612.28528`): Zero-subtracted transition-attributed Inverse Dynamics on
  consecutive ONLINE encoder embeddings `(z_t, z_{t+1} - z_t)`, preventing Causal Dynamics Information Collapse.
- `quasimetric_iqe` (`2602.12245` + `2304.01203` + `2612.27309`): Asymmetric Interval Quasimetric Embedding
  shaping directed irreversible tech-tree reachability on the Gaussian shell.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.registry import AUXILIARIES


def _symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


@AUXILIARIES.register("none")
class ZeroAuxiliary(nn.Module):
    needs_sequence: bool = False

    def forward(
        self,
        z_online_seq: torch.Tensor,
        tokens_online_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target_fut: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return z_online_seq.new_zeros((), dtype=torch.float32), {}


@AUXILIARIES.register("avl_idm")
class AVLZeroSubtractedIDM(nn.Module):
    """AVL-JEPA (`2610.03587`) + A^2-JEPA (`2612.28528`) Transition-Attributed Inverse Dynamics Anchor.

    Key Anti-Shortcut Guarantees:
    1. Consumes ONLY consecutive online-encoded real observations `(z_t, z_{t+1})`, NEVER predicted `z_hat`!
    2. Subtracts zero-delta baseline: `r(z_t, dz) = phi([z_t, dz]) - phi([z_t, 0])` + bias-free `W_o`,
       guaranteeing `r(z_t, 0) === 0` so static state `z_t` alone cannot leak expert continuation actions.
    """

    needs_sequence: bool = True

    def __init__(
        self,
        latent_dim: int = 384,
        hidden_dim: int = 256,
        num_actions: int = 17,
        weight: float = 0.25,
        multistep_weight: float = 0.10,
        min_online_frames: int = 3,
    ) -> None:
        super().__init__()
        self.weight = float(weight)
        self.multistep_weight = float(multistep_weight)
        self.min_online_frames = 4 if self.multistep_weight > 0.0 else max(2, int(min_online_frames))

        self.trunk = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head_1step = nn.Linear(hidden_dim, num_actions, bias=False)
        self.head_kstep = nn.Linear(hidden_dim, num_actions, bias=False)

    def _attributed_features(self, z_src: torch.Tensor, delta_z: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(delta_z)
        inp_real = torch.cat([z_src, delta_z], dim=-1)
        inp_zero = torch.cat([z_src, zeros], dim=-1)
        return self.trunk(inp_real) - self.trunk(inp_zero)

    def forward(
        self,
        z_online_seq: torch.Tensor,
        tokens_online_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target_fut: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # z_online_seq: [B, T, D], action_seq: [B, T] where action_seq[:, t] transitions t -> t+1
        zf = z_online_seq.to(torch.float32)
        z_t = zf[:, :-1, :]  # [B, T-1, D]
        dz_1 = zf[:, 1:, :] - z_t  # [B, T-1, D]

        feat_1 = self._attributed_features(z_t, dz_1)
        logits_1 = self.head_1step(feat_1)  # [B, T-1, 17]
        targets_1 = action_seq[:, :-1]

        ce_1 = F.cross_entropy(logits_1.reshape(-1, logits_1.shape[-1]), targets_1.reshape(-1))
        idm_acc = (logits_1.argmax(dim=-1) == targets_1).to(torch.float32).mean()
        loss = self.weight * ce_1

        if self.multistep_weight > 0.0 and zf.shape[1] >= 4:
            # 3-step displacement grounds medium-range action consequences (predict initial action of 3-step jump)
            z_s = zf[:, :-3, :]
            dz_3 = zf[:, 3:, :] - z_s
            feat_3 = self._attributed_features(z_s, dz_3)
            logits_3 = self.head_kstep(feat_3)
            targets_3 = action_seq[:, :-3]
            ce_3 = F.cross_entropy(logits_3.reshape(-1, logits_3.shape[-1]), targets_3.reshape(-1))
            loss = loss + self.multistep_weight * ce_3

        return loss, {
            "aux_idm_ce": ce_1.detach(),
            "aux_idm_acc": idm_acc.detach(),
        }


@AUXILIARIES.register("quasimetric_iqe")
class IntervalQuasimetricAuxiliary(nn.Module):
    """Asymmetric Interval Quasimetric Embedding (`2602.12245` + `2304.01203` + `2612.27309`).

    Satisfies reflexivity `d(x,x)=0`, non-negativity `d(x,y)>=0`, and triangle inequality
    `d(x,z) <= d(x,y) + d(y,z)` by construction while allowing strict asymmetry `d(x,y) != d(y,x)`!
    """

    needs_sequence: bool = True
    min_online_frames: int = 2

    def __init__(
        self,
        latent_dim: int = 384,
        num_components: int = 16,
        comp_dim: int = 16,
        weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.num_components = int(num_components)
        self.comp_dim = int(comp_dim)
        self.weight = float(weight)
        out_d = self.num_components * self.comp_dim
        self.proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, out_d),
        )
        self.raw_alpha = nn.Parameter(torch.tensor(0.0))

    def quasimetric_dist(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        """Compute asymmetric IQE distance `d(u -> v) >= 0` on `[N, D]` pairs."""
        u = self.proj(z_u).reshape(-1, self.num_components, self.comp_dim)
        v = self.proj(z_v).reshape(-1, self.num_components, self.comp_dim)
        # Positive asymmetric exceedance max(0, v - u) satisfies triangle inequality identically!
        pos_diff = F.relu(v - u)  # [N, K, M]
        max_term = pos_diff.max(dim=-1).values.mean(dim=-1)
        mean_term = pos_diff.mean(dim=(-1, -2))
        alpha = torch.sigmoid(self.raw_alpha)
        return (alpha * max_term + (1.0 - alpha) * mean_term) * math.sqrt(self.comp_dim)

    def forward(
        self,
        z_online_seq: torch.Tensor,
        tokens_online_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target_fut: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zf = z_online_seq.to(torch.float32)
        b, t_len, d = zf.shape

        # 1. Local 1-step forward admissibility: d(z_t -> z_{t+1}) <= 1.0
        z_curr = zf[:, :-1, :].reshape(-1, d)
        z_next = zf[:, 1:, :].reshape(-1, d)
        d_step1 = self.quasimetric_dist(z_curr, z_next)
        loss_local = F.relu(d_step1 - 1.0).square().mean()

        # 2. Multi-step log-progress alignment (LeShell log(1 + dt)) using terminal horizon target if available
        if z_target_fut is not None and z_target_fut.shape[1] >= 2:
            z_end = z_target_fut[:, -1, :].detach().to(torch.float32)
            k_max = int(z_target_fut.shape[1])
        else:
            z_end = zf[:, -1, :]
            k_max = t_len - 1
        d_fwd_k = self.quasimetric_dist(zf[:, 0, :], z_end)
        target_k = math.log(1.0 + float(k_max))
        loss_prog = (d_fwd_k - target_k).square().mean()

        # 3. Cross-episode random unreachable push-apart (concave saturation at margin=5.0)
        z_rand = torch.roll(z_end, shifts=1, dims=0)
        d_neg = self.quasimetric_dist(zf[:, 0, :], z_rand)
        loss_push = F.softplus(4.5 - d_neg).mean()

        total = self.weight * (loss_local + 0.5 * loss_prog + 0.5 * loss_push)
        return total, {
            "aux_qm_d1": d_step1.mean().detach(),
            "aux_qm_dneg": d_neg.mean().detach(),
        }


@AUXILIARIES.register("mid_hjepa")
class MidpointHierarchicalAuxiliary(nn.Module):
    """Dual-Timescale Macro-Jump + Geodesic Temporal Midpoint Auxiliary (`H-JEPA 2610.06805` + `Mid-JEPA 2612.03235`).

    Operates at `needs_sequence=False` (ZERO extra ViT forward passes, zero inference latency):
    1. Level-2 Macro-Step Predictor (`stride=4`): predicts `z_{t+4}` directly from `(z_t, A^(2)(a_{t:t+3}))`.
    2. Geodesic Midpoint Bridge (`Mid-JEPA`): predicts intermediate waypoint `z_{t+2}` from `(z_t, z_{t+4}, A^(2))`,
       enforcing smooth convex interpolation along multi-step planning horizons.
    """

    needs_sequence: bool = False

    def __init__(
        self,
        latent_dim: int = 384,
        macro_dim: int = 128,
        hidden_dim: int = 256,
        num_actions: int = 17,
        macro_stride: int = 4,
        macro_weight: float = 0.50,
        mid_weight: float = 0.40,
    ) -> None:
        super().__init__()
        self.macro_stride = int(macro_stride)
        self.macro_weight = float(macro_weight)
        self.mid_weight = float(mid_weight)

        self.act_emb = nn.Embedding(num_actions, 48)
        self.step_pos = nn.Parameter(torch.randn(1, self.macro_stride, 48) * 0.02)
        self.macro_pool = nn.Sequential(
            nn.Linear(self.macro_stride * 48, macro_dim),
            nn.LayerNorm(macro_dim),
            nn.GELU(),
            nn.Linear(macro_dim, macro_dim),
            nn.LayerNorm(macro_dim),
            nn.GELU(),
        )
        self.macro_jump = nn.Sequential(
            nn.Linear(latent_dim + macro_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.mid_bridge = nn.Sequential(
            nn.Linear(latent_dim * 2 + macro_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self,
        z_online_seq: torch.Tensor,
        tokens_online_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target_fut: torch.Tensor | None = None,
        fut_actions: torch.Tensor | None = None,
        context_len: int = 1,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if z_target_fut is None or z_target_fut.shape[1] < self.macro_stride or fut_actions is None:
            return z_online_seq.new_zeros((), dtype=torch.float32), {}

        idx_curr = min(z_online_seq.shape[1] - 1, max(0, context_len - 1))
        z_curr = z_online_seq[:, idx_curr, :].to(torch.float32)
        b = z_curr.shape[0]

        a_chunk = fut_actions[:, : self.macro_stride]  # [B, 4]
        a_feat = (self.act_emb(a_chunk).to(torch.float32) + self.step_pos).reshape(b, -1)
        macro_code = self.macro_pool(a_feat)

        z_macro_targ = z_target_fut[:, self.macro_stride - 1, :].detach().to(torch.float32)
        z_macro_pred = z_curr + self.macro_jump(torch.cat([z_curr, macro_code], dim=-1))
        loss_macro = F.smooth_l1_loss(z_macro_pred, z_macro_targ, beta=0.1)

        mid_idx = (self.macro_stride // 2) - 1
        z_mid_targ = z_target_fut[:, mid_idx, :].detach().to(torch.float32)
        z_mid_pred = 0.5 * (z_curr + z_macro_targ) + self.mid_bridge(
            torch.cat([z_curr, z_macro_targ, macro_code], dim=-1)
        )
        loss_mid = F.smooth_l1_loss(z_mid_pred, z_mid_targ, beta=0.1)

        total = self.macro_weight * loss_macro + self.mid_weight * loss_mid
        return total, {
            "aux_macro_l1": loss_macro.detach(),
            "aux_mid_l1": loss_mid.detach(),
        }


@AUXILIARIES.register("reward_epistemic")
class SymlogRewardContinuationEpistemicAuxiliary(nn.Module):
    """Value-Aware Symlog Reward + Survival Continuation + 4-Head Epistemic Future Shaping
    (`Dreamer-CDP 2603.07083` + `SIGReg-VFE 2607.13612`).

    Strictly complies with AGENTS.md Rule 2: consumes ONLY `reward` (exclusively for reward head) and `done`
    (exclusively for continuation head), NEVER `info_gt`. Discarded at inference -> zero runtime overhead.
    """

    needs_sequence: bool = False

    def __init__(
        self,
        latent_dim: int = 384,
        hidden_dim: int = 192,
        ensemble_heads: int = 4,
        num_actions: int = 17,
        reward_weight: float = 0.80,
        cont_weight: float = 0.30,
        epistemic_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.reward_weight = float(reward_weight)
        self.cont_weight = float(cont_weight)
        self.epistemic_weight = float(epistemic_weight)
        self.ensemble_heads = int(ensemble_heads)

        self.act_emb = nn.Embedding(num_actions, 48)
        self.rew_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + 48, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.cont_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Orthogonal-initialized diverse predictor ensemble for parameter-epistemic state coverage
        self.ensemble = nn.ModuleList()
        for h_idx in range(self.ensemble_heads):
            l1 = nn.Linear(latent_dim + 48, hidden_dim)
            l2 = nn.Linear(hidden_dim, latent_dim)
            nn.init.orthogonal_(l1.weight, gain=1.0 + 0.1 * h_idx)
            nn.init.orthogonal_(l2.weight, gain=0.8)
            self.ensemble.append(
                nn.Sequential(
                    l1,
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    l2,
                )
            )

    def forward(
        self,
        z_online_seq: torch.Tensor,
        tokens_online_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target_fut: torch.Tensor | None = None,
        pred_z_seq: torch.Tensor | None = None,
        fut_actions: torch.Tensor | None = None,
        fut_rewards: torch.Tensor | None = None,
        fut_dones: torch.Tensor | None = None,
        context_len: int = 1,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        idx_curr = min(z_online_seq.shape[1] - 1, max(0, context_len - 1))
        z_curr = z_online_seq[:, idx_curr, :].to(torch.float32)
        total = z_curr.new_zeros((), dtype=torch.float32)
        metrics: dict[str, torch.Tensor] = {}

        if z_target_fut is not None and fut_actions is not None and z_target_fut.shape[1] >= 1:
            a0_emb = self.act_emb(fut_actions[:, 0]).to(torch.float32)
            z1_targ = z_target_fut[:, 0, :].detach().to(torch.float32)

            # 1. 4-Head Epistemic Ensemble on (z_curr, a_0) -> z1_targ
            if self.epistemic_weight > 0.0:
                ens_in = torch.cat([z_curr, a0_emb], dim=-1)
                preds = torch.stack([z_curr + head(ens_in) for head in self.ensemble], dim=0)  # [K, B, D]
                ens_loss = F.smooth_l1_loss(
                    preds, z1_targ.unsqueeze(0).expand_as(preds), beta=0.1
                )
                epistemic_std = preds.detach().std(dim=0).mean()
                total = total + self.epistemic_weight * ens_loss
                metrics["aux_epistemic_std"] = epistemic_std

            # 2. Symlog Reward Supervision on step-1 online + multi-step imagined rollouts
            if fut_rewards is not None and self.reward_weight > 0.0:
                r_symlog = _symlog(fut_rewards.to(torch.float32))  # [B, H]
                r0_pred = self.rew_head(torch.cat([z_curr, a0_emb, z1_targ], dim=-1)).squeeze(-1)
                rew_loss = F.smooth_l1_loss(r0_pred, r_symlog[:, 0], beta=0.05)

                if pred_z_seq is not None and pred_z_seq.shape[1] >= 1:
                    pz = pred_z_seq.to(torch.float32)
                    h_len = min(pz.shape[1], fut_actions.shape[1], r_symlog.shape[1])
                    prev_zs = torch.cat([z_curr.unsqueeze(1), pz[:, : h_len - 1, :]], dim=1)
                    act_embs = self.act_emb(fut_actions[:, :h_len]).to(torch.float32)
                    rh_pred = self.rew_head(torch.cat([prev_zs, act_embs, pz[:, :h_len, :]], dim=-1)).squeeze(-1)
                    rew_loss = 0.5 * rew_loss + 0.5 * F.smooth_l1_loss(rh_pred, r_symlog[:, :h_len], beta=0.05)

                total = total + self.reward_weight * rew_loss
                metrics["aux_rew_l1"] = rew_loss.detach()

            # 3. Continuation (1 - done) Supervision on imagined rollouts (5x weight on terminal mortality events)
            if fut_dones is not None and pred_z_seq is not None and self.cont_weight > 0.0:
                pz = pred_z_seq.to(torch.float32)
                h_len = min(pz.shape[1], fut_dones.shape[1])
                cont_targ = 1.0 - fut_dones[:, :h_len].to(torch.float32)
                cont_logits = self.cont_head(pz[:, :h_len, :]).squeeze(-1)
                sample_w = torch.where(fut_dones[:, :h_len], 5.0, 1.0).to(torch.float32)
                bce_raw = F.binary_cross_entropy_with_logits(cont_logits, cont_targ, reduction="none")
                cont_loss = (bce_raw * sample_w).mean()
                total = total + self.cont_weight * cont_loss
                metrics["aux_cont_bce"] = cont_loss.detach()

        return total, metrics


@AUXILIARIES.register("combo")
class CompositeAuxiliary(nn.Module):
    """Declarative Compositional Combiner for stacking orthogonal winning training-only auxiliary heads."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        super().__init__()
        built: list[nn.Module] = []
        for item_cfg in items:
            sub = dict(item_cfg)
            sub_type = sub.pop("type")
            built.append(AUXILIARIES.build(sub_type, **sub))
        self.mods = nn.ModuleList(built)
        self.needs_sequence = any(bool(getattr(m, "needs_sequence", False)) for m in self.mods)
        seq_frames = [
            int(getattr(m, "min_online_frames", 2))
            for m in self.mods
            if bool(getattr(m, "needs_sequence", False))
        ]
        self.min_online_frames = max(seq_frames) if seq_frames else 1

    def forward(
        self,
        z_online_seq: torch.Tensor,
        tokens_online_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target_fut: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        total = z_online_seq.new_zeros((), dtype=torch.float32)
        merged_metrics: dict[str, torch.Tensor] = {}
        for mod in self.mods:
            l_i, m_i = mod(
                z_online_seq,
                tokens_online_seq,
                action_seq,
                z_target_fut=z_target_fut,
                **kwargs,
            )
            total = total + l_i.to(torch.float32)
            merged_metrics.update(m_i)
        return total, merged_metrics


@AUXILIARIES.register("core_unified_potential")
class CoreUnifiedTangentQuasimetricPotential(nn.Module):
    """Unified Action-Attributed Tangent-Quasimetric-Geodesic Potential for Phase-5 `Core-JEPA`.

    Mathematically unifies the 3 load-bearing auxiliary modules validated by Leave-One-Out ablations
    (`AVL-IDM` + `Quasimetric-IQE` + `Mid-HJEPA` = `1.188M` params / 6 separate MLPs / 7 weights) into
    ONE single shared coordinate chart `psi(z): R^D -> R^{K x M}` (`~0.48M` train-only params, 0 inference cost):
      1. Algebraic Zero-Subtracted Causal Tangent Action Generator:
         `r(u_t, du) = phi(U u_t + V du) - phi(U u_t)` (`r(u_t, 0) === 0` identically, computing `U u_t` once).
      2. Directed Irreversible Interval Quasimetric Cone on the SAME chart coordinates `u = psi(z) in R^{16 x 16}`:
         `d_+(u -> v) = ||ReLU(v - u)||_{1, alpha}` satisfying triangle inequality & strict asymmetry.
      3. Shared-Chart Geodesic Macro-Transport & Chord-Curvature Midpoint Rectification (`stride = 4`).
    """

    needs_sequence: bool = True
    min_online_frames: int = 2

    def __init__(
        self,
        latent_dim: int = 384,
        num_components: int = 16,
        comp_dim: int = 16,
        act_hidden: int = 192,
        geo_hidden: int = 160,
        macro_dim: int = 96,
        num_actions: int = 17,
        macro_stride: int = 4,
        act_weight: float = 0.28,
        cone_weight: float = 0.16,
        geo_weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.num_components = int(num_components)
        self.comp_dim = int(comp_dim)
        self.chart_dim = self.num_components * self.comp_dim
        self.macro_stride = int(macro_stride)
        self.act_weight = float(act_weight)
        self.cone_weight = float(cone_weight)
        self.geo_weight = float(geo_weight)

        # Single shared coordinate chart psi: R^D -> R^{256}
        self.chart = nn.Sequential(
            nn.Linear(latent_dim, self.chart_dim),
            nn.LayerNorm(self.chart_dim),
            nn.SiLU(),
            nn.Linear(self.chart_dim, self.chart_dim),
        )
        self.raw_alpha = nn.Parameter(torch.tensor(0.0))

        # 1. Algebraic zero-subtracted tangent action generator on chart (u_0, du_1)
        self.act_u = nn.Linear(self.chart_dim, act_hidden, bias=True)
        self.act_v = nn.Linear(self.chart_dim, act_hidden, bias=False)
        self.act_phi = nn.Sequential(
            nn.LayerNorm(act_hidden),
            nn.GELU(),
            nn.Linear(act_hidden, act_hidden),
            nn.LayerNorm(act_hidden),
            nn.GELU(),
        )
        self.act_head = nn.Linear(act_hidden, num_actions, bias=False)

        # 3. Shared-chart geodesic macro jump & chord-midpoint rectification
        self.act_emb = nn.Embedding(num_actions, 32)
        self.step_pos = nn.Parameter(torch.randn(1, self.macro_stride, 32) * 0.02)
        self.macro_act = nn.Sequential(
            nn.Linear(self.macro_stride * 32, macro_dim),
            nn.LayerNorm(macro_dim),
            nn.GELU(),
        )
        in_geo = self.chart_dim + macro_dim
        self.geo_macro = nn.Sequential(
            nn.Linear(in_geo, geo_hidden),
            nn.LayerNorm(geo_hidden),
            nn.GELU(),
            nn.Linear(geo_hidden, latent_dim),
        )
        self.geo_mid = nn.Sequential(
            nn.Linear(in_geo, geo_hidden),
            nn.LayerNorm(geo_hidden),
            nn.GELU(),
            nn.Linear(geo_hidden, latent_dim),
        )

    def _cone_dist(self, u_src: torch.Tensor, u_dst: torch.Tensor) -> torch.Tensor:
        ua = u_src.reshape(-1, self.num_components, self.comp_dim)
        ub = u_dst.reshape(-1, self.num_components, self.comp_dim)
        pos_diff = F.relu(ub - ua)
        max_term = pos_diff.max(dim=-1).values.mean(dim=-1)
        mean_term = pos_diff.mean(dim=(-1, -2))
        alpha = torch.sigmoid(self.raw_alpha)
        return (alpha * max_term + (1.0 - alpha) * mean_term) * math.sqrt(self.comp_dim)

    def forward(
        self,
        z_online_seq: torch.Tensor,
        tokens_online_seq: torch.Tensor,
        action_seq: torch.Tensor,
        z_target_fut: torch.Tensor | None = None,
        fut_actions: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zf = z_online_seq.to(torch.float32)
        b, t_len, d = zf.shape
        u_seq = self.chart(zf.reshape(b * t_len, d)).reshape(b, t_len, self.chart_dim)

        u_prev = u_seq[:, :-1, :].reshape(-1, self.chart_dim)
        u_next = u_seq[:, 1:, :].reshape(-1, self.chart_dim)
        du_1 = u_next - u_prev

        # Term 1: Algebraic zero-subtracted causal action attribution
        base_h = self.act_u(u_prev)
        r_act = self.act_phi(base_h + self.act_v(du_1)) - self.act_phi(base_h)
        logits_a = self.act_head(r_act)
        targets_a = action_seq[:, : t_len - 1].reshape(-1)
        loss_act = F.cross_entropy(logits_a, targets_a)
        idm_acc = (logits_a.argmax(dim=-1) == targets_a).to(torch.float32).mean()

        # Term 2: Asymmetric interval quasimetric cone on the exact same chart u
        d_step1 = self._cone_dist(u_prev, u_next)
        loss_local = F.relu(d_step1 - 1.0).square().mean()

        u_0 = u_seq[:, 0, :]
        if z_target_fut is not None and z_target_fut.shape[1] >= 2:
            z_end = z_target_fut[:, -1, :].detach().to(torch.float32)
            u_end = self.chart(z_end)
            k_max = int(z_target_fut.shape[1])
        else:
            u_end = u_seq[:, -1, :]
            k_max = t_len - 1

        d_fwd_k = self._cone_dist(u_0, u_end)
        loss_prog = (d_fwd_k - math.log(1.0 + float(k_max))).square().mean()
        d_neg = self._cone_dist(u_0, torch.roll(u_end, shifts=1, dims=0))
        loss_push = F.softplus(4.5 - d_neg).mean()
        loss_cone = loss_local + 0.5 * loss_prog + 0.5 * loss_push

        # Term 3: Shared-chart geodesic macro-jump & midpoint rectification
        loss_geo = zf.new_zeros((), dtype=torch.float32)
        if (
            self.geo_weight > 0.0
            and z_target_fut is not None
            and fut_actions is not None
            and z_target_fut.shape[1] >= self.macro_stride
        ):
            a_chunk = fut_actions[:, : self.macro_stride]
            a_feat = (self.act_emb(a_chunk).to(torch.float32) + self.step_pos).reshape(b, -1)
            m_code = self.macro_act(a_feat)

            z_0 = zf[:, 0, :]
            z4_targ = z_target_fut[:, self.macro_stride - 1, :].detach().to(torch.float32)
            z2_targ = z_target_fut[:, (self.macro_stride // 2) - 1, :].detach().to(torch.float32)
            u4_targ = self.chart(z4_targ)

            z4_pred = z_0 + self.geo_macro(torch.cat([u_0, m_code], dim=-1))
            u_chord = 0.5 * (u_0 + u4_targ)
            z2_pred = 0.5 * (z_0 + z4_targ) + self.geo_mid(torch.cat([u_chord, m_code], dim=-1))
            loss_geo = F.smooth_l1_loss(z4_pred, z4_targ, beta=0.1) + 0.75 * F.smooth_l1_loss(z2_pred, z2_targ, beta=0.1)

        total = self.act_weight * loss_act + self.cone_weight * loss_cone + self.geo_weight * loss_geo
        return total, {
            "core_act_ce": loss_act.detach(),
            "core_act_acc": idm_acc.detach(),
            "core_cone_d1": d_step1.mean().detach(),
            "core_geo_l1": loss_geo.detach(),
        }


