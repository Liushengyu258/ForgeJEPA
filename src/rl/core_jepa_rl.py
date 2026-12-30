"""Core-JEPA-RL: Reconstruction-Free Spatial JEPA + Decoupled Long-Horizon Memory + DreamerV3 Imagination RL.

Combines:
1. Pretrained/Online `Core-JEPA` 4-layer `ConvStem-ViT` (`8x8` spatial grid -> `z_t in R^384`, `5.75M`) +
   EMA `target_encoder` + `TC-VICReg` + `CoreUnifiedTangentQuasimetricPotential` (zero pixel decoder!).
2. Decoupled Recurrent Episodic Memory & Stochastic Latent RSSM (`h_t in R^512`, `stoch_t in {0,1}^{16x16}`):
   - Never overwrites single-frame `z_t`, preserving sharp HUD digits while tracking crafting tables/furnaces/caves.
   - Continuous latent alignment `latent_pred(h_t, stoch_t) -> z_t^{EMA}` (`Dreamer-CDP 2603.07083`) +
     KL Balancing (`0.5 / 0.1`) + Free Bits (`1.0` nat).
   - Post-action `h_next` predicts Symlog Two-Hot Reward & Continuation `(1 - done)` cleanly even on death steps.
3. DreamerV3-Stabilized Imagination Actor-Critic (`H = 15` parallel latent rollouts):
   - 255-bin Symlog Two-Hot Critic + Slow EMA Target Critic (`tau = 0.98`).
   - `1%` Unimix Discrete Actor + `RetNorm` (5th-95th percentile return scaling) + Lambda Returns (`gamma=0.997, lam=0.95`).
   - 4-Head Epistemic Disagreement Ensemble (pessimistic offline penalty -> optimistic online exploration bonus).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.auxiliaries import CoreUnifiedTangentQuasimetricPotential
from src.modules.encoders import ConvStemViTEncoder, ResNetSpatialEncoder
from src.modules.regularizers import StatelessTemporalResidualVICReg
from src.rl.distributions import RetNorm, TwoHotSymlogHead, compute_lambda_returns, unimix_probs


class LayerNormGRUCell(nn.Module):
    """DreamerV3-style Block/LayerNorm GRUCell with -1.0 update bias for long-horizon memory stability."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.proj = nn.Linear(input_dim + hidden_dim, hidden_dim * 3, bias=False)
        self.norm = nn.LayerNorm(hidden_dim * 3)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gates = self.norm(self.proj(torch.cat([x, h], dim=-1)))
        reset, cand, update = gates.chunk(3, dim=-1)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1.0)
        return update * cand + (1.0 - update) * h


class CoreJEPARLAgent(nn.Module):
    """Unified Stage-6 Reconstruction-Free JEPA World Model + Imagination RL Agent (~11.8M params)."""

    def __init__(
        self,
        num_actions: int = 17,
        latent_dim: int = 384,
        deter_dim: int = 512,
        stoch_groups: int = 16,
        stoch_classes: int = 16,
        hidden_dim: int = 512,
        unimix: float = 0.01,
        free_bits: float = 1.0,
        kl_dyn_weight: float = 0.5,
        kl_rep_weight: float = 0.1,
        latent_pred_weight: float = 10.0,
        spatial_pred_weight: float = 0.0,
        reward_weight: float = 1.0,
        cont_weight: float = 1.0,
        core_reg_weight: float = 0.25,
        core_aux_weight: float = 0.35,
        ensemble_heads: int = 4,
        encoder_type: str = "conv_vit",
    ) -> None:
        super().__init__()
        self.num_actions = int(num_actions)
        self.latent_dim = int(latent_dim)
        self.deter_dim = int(deter_dim)
        self.stoch_groups = int(stoch_groups)
        self.stoch_classes = int(stoch_classes)
        self.stoch_dim = self.stoch_groups * self.stoch_classes
        self.feat_dim = self.deter_dim + self.stoch_dim  # 768
        self.unimix = float(unimix)
        self.free_bits = float(free_bits)
        self.kl_dyn_weight = float(kl_dyn_weight)
        self.kl_rep_weight = float(kl_rep_weight)
        self.latent_pred_weight = float(latent_pred_weight)
        self.spatial_pred_weight = float(spatial_pred_weight)
        self.reward_weight = float(reward_weight)
        self.cont_weight = float(cont_weight)
        self.core_reg_weight = float(core_reg_weight)
        self.core_aux_weight = float(core_aux_weight)
        self.ensemble_heads = int(ensemble_heads)

        # 1. Visual Encoder + EMA Target Encoder (`conv_vit` 5.75M or fast `resnet_spatial` ~4.0M)
        self.encoder_type = str(encoder_type)
        if self.encoder_type == "resnet_spatial":
            self.encoder: nn.Module = ResNetSpatialEncoder(
                embed_dim=320,
                summary_dim=self.latent_dim,
                channels=(64, 128, 256),
                pool_bottleneck=16,
                pool_norm="layernorm",
            )
        elif self.encoder_type == "conv_vit":
            self.encoder = ConvStemViTEncoder(
                embed_dim=320,
                summary_dim=self.latent_dim,
                depth=4,
                num_heads=5,
                mlp_ratio=3.0,
                stem_channels=(64, 160),
                pool_bottleneck=16,
                pool_norm="layernorm",
            )
        else:
            raise ValueError(f"Unknown encoder_type='{self.encoder_type}'")
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # Core-JEPA representation protection (TC-VICReg + Unified Tangent-Quasimetric-Geodesic Potential)
        self.core_reg = StatelessTemporalResidualVICReg(
            var_weight=1.0,
            cov_weight=0.25,
            target_std=0.75,
            vel_var_weight=1.0,
            vel_corr_weight=0.12,
            target_vel_std=0.26,
            dynamic_fraction=0.5,
            token_var_weight=0.5,
            patch_decorr_weight=0.15,
        )
        self.core_potential = CoreUnifiedTangentQuasimetricPotential(
            latent_dim=self.latent_dim,
            num_components=16,
            comp_dim=16,
            act_hidden=192,
            geo_hidden=160,
            macro_dim=96,
            num_actions=self.num_actions,
            macro_stride=4,
            act_weight=0.28,
            cone_weight=0.16,
            geo_weight=0.20,
        )

        # 2. Decoupled Episodic Sequence World Model (RSSM-JEPA, NO pixel decoder!)
        self.act_emb = nn.Embedding(self.num_actions, 64)
        self.rnn_in_proj = nn.Sequential(
            nn.Linear(self.stoch_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = LayerNormGRUCell(hidden_dim, self.deter_dim)

        self.prior_net = nn.Sequential(
            nn.Linear(self.deter_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(self.deter_dim + self.latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.stoch_dim),
        )

        # Continuous JEPA Latent Target Predictor (replaces pixel decoder per Dreamer-CDP 2603.07083!)
        self.latent_pred = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.latent_dim),
        )
        # Optional 4x4 Spatial Latent Grid Predictor (ZERO pixel decoder: predicts 2x2-pooled ViT target tokens!)
        # Gives from-scratch ViT strong 2D spatial grounding for crafting tables, mobs, ores, and bottom HUD.
        self.spatial_pred: Optional[nn.Module] = None
        if self.spatial_pred_weight > 0.0:
            self.spatial_pred = nn.Sequential(
                nn.Linear(self.feat_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 16 * 128),
            )
            self.spatial_targ_proj = nn.Linear(320, 128, bias=False)
            for p in self.spatial_targ_proj.parameters():
                p.requires_grad_(False)
            nn.init.orthogonal_(self.spatial_targ_proj.weight)

        # Post-action Reward (Symlog Two-Hot 255-bin) & Continuation (1 - done) Heads
        # Consume `[h_after, s_t, act_emb(a_t)]` so they see crisp current state + action + updated memory
        # while staying 100% uncontaminated by episode-reset `obs[t+1]` on terminal death steps!
        self.post_act_dim = self.deter_dim + self.stoch_dim + 64
        self.reward_head = TwoHotSymlogHead(in_dim=self.post_act_dim, hidden_dim=hidden_dim, num_layers=2, num_bins=255)
        self.cont_head = nn.Sequential(
            nn.Linear(self.post_act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        # 4-Head Lightweight Epistemic Ensemble on (h_next -> z_next_target) for offline pessimism / online curiosity
        self.epistemic_ensemble = nn.ModuleList()
        for idx in range(self.ensemble_heads):
            l1 = nn.Linear(self.deter_dim, 192)
            l2 = nn.Linear(192, self.latent_dim)
            nn.init.orthogonal_(l1.weight, gain=1.0 + 0.1 * idx)
            nn.init.orthogonal_(l2.weight, gain=0.8)
            self.epistemic_ensemble.append(nn.Sequential(l1, nn.LayerNorm(192), nn.SiLU(), l2))
        self.register_buffer("intr_ema_std", torch.tensor(0.25, dtype=torch.float32))

        # 3. DreamerV3 Imagination Actor & Symlog Two-Hot Critic + Slow Target Critic
        self.actor = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.num_actions),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

        self.critic = TwoHotSymlogHead(in_dim=self.feat_dim, hidden_dim=hidden_dim, num_layers=2, num_bins=255)
        self.slow_critic = copy.deepcopy(self.critic)
        for p in self.slow_critic.parameters():
            p.requires_grad_(False)
        self.ret_norm = RetNorm(decay=0.99, min_scale=1.0)

        # Offline behavior prior head (only used if bc_kl_weight > 0 in pure Stage 6.1 offline RL)
        self.bc_prior = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.num_actions),
        )

    def load_core_jepa_checkpoint(self, ckpt_path: str | Path, device: torch.device) -> None:
        """Warm-start visual encoder, EMA target_encoder, and unified potential from Phase-5 Core-JEPA checkpoint."""
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = payload["model_state_dict"]
        enc_sd = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
        aux_sd = {k[len("auxiliary_mod.") :]: v for k, v in sd.items() if k.startswith("auxiliary_mod.")}
        self.encoder.load_state_dict(enc_sd, strict=True)
        if payload.get("target_encoder_state_dict") is not None:
            self.target_encoder.load_state_dict(payload["target_encoder_state_dict"], strict=True)
        else:
            self.target_encoder.load_state_dict(enc_sd, strict=True)
        if aux_sd:
            self.core_potential.load_state_dict(aux_sd, strict=True)

    def parameter_breakdown(self) -> dict[str, float]:
        def _m(mod: nn.Module) -> float:
            return sum(p.numel() for p in mod.parameters() if p.requires_grad) / 1e6

        enc_m = _m(self.encoder)
        aux_m = _m(self.core_potential)
        wm_m = (
            _m(self.act_emb)
            + _m(self.rnn_in_proj)
            + _m(self.gru)
            + _m(self.prior_net)
            + _m(self.post_net)
            + _m(self.latent_pred)
            + (_m(self.spatial_pred) if self.spatial_pred is not None else 0.0)
            + _m(self.reward_head)
            + _m(self.cont_head)
            + _m(self.epistemic_ensemble)
            + _m(self.bc_prior)
        )
        ac_m = _m(self.actor) + _m(self.critic)
        total_m = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        return {
            "total_M": round(total_m, 3),
            "encoder_M": round(enc_m, 3),
            "wm_memory_M": round(wm_m, 3),
            "actor_critic_M": round(ac_m, 3),
            "aux_train_only_M": round(aux_m, 3),
        }

    @torch.no_grad()
    def update_ema(self, enc_momentum: float = 0.995, critic_momentum: float = 0.98) -> None:
        for po, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(enc_momentum).add_(po.data, alpha=1.0 - enc_momentum)
        for pc, ps in zip(self.critic.parameters(), self.slow_critic.parameters()):
            ps.data.mul_(critic_momentum).add_(pc.data, alpha=1.0 - critic_momentum)

    def init_carry(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros((batch_size, self.deter_dim), device=device, dtype=torch.float32)
        s = torch.zeros((batch_size, self.stoch_dim), device=device, dtype=torch.float32)
        return h, s

    @staticmethod
    def _gumbel_sample_idx(probs: torch.Tensor) -> torch.Tensor:
        """Graph-break-free exact categorical sampling via Gumbel-Max trick."""
        u = torch.rand_like(probs).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        return (torch.log(probs.clamp(min=1e-7)) + gumbel).argmax(dim=-1)

    def _sample_stoch(self, logits: torch.Tensor, sample: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        logits_g = logits.reshape(-1, self.stoch_groups, self.stoch_classes)
        probs = unimix_probs(logits_g, unimix=self.unimix)
        if sample:
            idx = self._gumbel_sample_idx(probs.detach())
        else:
            idx = probs.argmax(dim=-1)
        one_hot = F.one_hot(idx, num_classes=self.stoch_classes).to(probs.dtype)
        st = (one_hot + probs - probs.detach()).reshape(-1, self.stoch_dim)
        return st, probs

    @staticmethod
    def _cat_kl(q_probs: torch.Tensor, p_probs: torch.Tensor) -> torch.Tensor:
        q = q_probs.clamp(min=1e-7)
        p = p_probs.clamp(min=1e-7)
        return (q * (torch.log(q) - torch.log(p))).sum(dim=(-1, -2))  # [N]

    def _rssm_step_deter(self, h_prev: torch.Tensor, stoch_prev: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        a_vec = self.act_emb(action).to(h_prev.dtype)
        rnn_in = self.rnn_in_proj(torch.cat([stoch_prev.to(h_prev.dtype), a_vec], dim=-1))
        return self.gru(rnn_in, h_prev)

    @torch.no_grad()
    def act_online(
        self,
        obs_t: torch.Tensor,
        prev_action: Optional[torch.Tensor],
        carry: tuple[torch.Tensor, torch.Tensor],
        is_first: torch.Tensor,
        sample: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Fast vectorized live Crafter step (`[B, 3, 64, 64]` -> actions `[B]` & updated `(h, stoch)`)."""
        h_prev, s_prev = carry
        keep = (~is_first).to(h_prev.dtype).unsqueeze(-1)
        h_prev = h_prev * keep
        s_prev = s_prev * keep
        if prev_action is None:
            pa = torch.zeros((obs_t.shape[0],), dtype=torch.int64, device=obs_t.device)
        else:
            pa = torch.where(is_first, torch.zeros_like(prev_action), prev_action)

        h_t = self._rssm_step_deter(h_prev, s_prev, pa)
        # On episode first step, zero out GRU input dependence by using clean initial h_t from zero state
        z_t, _ = self.encoder(obs_t)
        post_logits = self.post_net(torch.cat([h_t, z_t.to(h_t.dtype)], dim=-1))
        s_t, _ = self._sample_stoch(post_logits, sample=sample)

        feat = torch.cat([h_t, s_t.to(h_t.dtype)], dim=-1)
        act_logits = self.actor(feat)
        act_probs = unimix_probs(act_logits, unimix=self.unimix)
        if sample:
            action = self._gumbel_sample_idx(act_probs)
        else:
            action = act_probs.argmax(dim=-1)
        return action, (h_t, s_t)

    def compute_world_model_loss(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        is_first: torch.Tensor,
        train_encoder: bool = True,
        train_bc_prior: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Joint World-Model + Decoupled Memory + Core-JEPA Representation Update over `[B, T]` clips.

        Returns `(wm_loss, metrics, (all_h_detached, all_s_detached))` where `(all_h, all_s)` seed
        parallel 15-step imagination rollouts!
        """
        b, t_len, c, h_img, w_img = obs.shape
        obs_flat = obs.reshape(b * t_len, c, h_img, w_img)

        # 1. Visual Encoding (online encoder + EMA target encoder)
        if train_encoder:
            tok_flat = self.encoder.encode_tokens(obs_flat)
            z_flat = self.encoder.pool_tokens(tok_flat)
        else:
            with torch.no_grad():
                tok_flat = self.encoder.encode_tokens(obs_flat)
                z_flat = self.encoder.pool_tokens(tok_flat)

        with torch.no_grad():
            targ_tok_flat = self.target_encoder.encode_tokens(obs_flat)
            targ_z_flat = self.target_encoder.pool_tokens(targ_tok_flat)

        tokens_bt = tok_flat.reshape(b, t_len, tok_flat.shape[1], tok_flat.shape[2])
        z_bt = z_flat.reshape(b, t_len, self.latent_dim)
        targ_z_bt = targ_z_flat.reshape(b, t_len, self.latent_dim).detach()

        # 2. Unroll Decoupled Memory RSSM across `t = 0 .. T-1` with exact `is_first` resets
        h_curr, s_curr = self.init_carry(b, obs.device)
        zeros_act = torch.zeros((b,), dtype=torch.int64, device=obs.device)

        h_list: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []
        h_after_list: list[torch.Tensor] = []
        prior_probs_list: list[torch.Tensor] = []
        post_probs_list: list[torch.Tensor] = []

        for t in range(t_len):
            first_t = is_first[:, t]
            keep = (~first_t).to(torch.float32).unsqueeze(-1)
            if t == 0:
                h_in = h_curr * 0.0
                s_in = s_curr * 0.0
                pa = zeros_act
            else:
                h_in = h_curr * keep
                s_in = s_curr * keep
                pa = torch.where(first_t, zeros_act, action[:, t - 1])

            h_t = self._rssm_step_deter(h_in, s_in, pa)
            prior_logits = self.prior_net(h_t)
            _, p_probs = self._sample_stoch(prior_logits, sample=False)

            post_logits = self.post_net(torch.cat([h_t, z_bt[:, t].to(h_t.dtype)], dim=-1))
            s_t, q_probs = self._sample_stoch(post_logits, sample=True)

            # Compute post-action deterministic state `h_after_t` BEFORE any next-step episode reset
            # so `reward[:, t]` and `done[:, t]` are ALWAYS supervised cleanly even on terminal death frames!
            h_after_t = self._rssm_step_deter(h_t, s_t, action[:, t])

            h_list.append(h_t)
            s_list.append(s_t)
            h_after_list.append(h_after_t)
            prior_probs_list.append(p_probs)
            post_probs_list.append(q_probs)

            h_curr, s_curr = h_t, s_t

        h_bt = torch.stack(h_list, dim=1)  # [B, T, D_h]
        s_bt = torch.stack(s_list, dim=1)  # [B, T, D_s]
        h_after_bt = torch.stack(h_after_list, dim=1)  # [B, T, D_h]
        p_probs_bt = torch.stack(prior_probs_list, dim=1)  # [B, T, G, K]
        q_probs_bt = torch.stack(post_probs_list, dim=1)  # [B, T, G, K]

        feat_bt = torch.cat([h_bt, s_bt.to(h_bt.dtype)], dim=-1)  # [B, T, 768]

        # 3. Continuous JEPA Latent Target Alignment (Dreamer-CDP: replaces pixel decoder!)
        z_pred_bt = self.latent_pred(feat_bt).to(torch.float32)
        tz_f = targ_z_bt.to(torch.float32)
        l_lat_mse_bt = F.smooth_l1_loss(z_pred_bt, tz_f, beta=0.1, reduction="none").mean(dim=-1)  # [B, T]
        l_lat_cos_bt = 1.0 - F.cosine_similarity(z_pred_bt, tz_f, dim=-1)  # [B, T]
        loss_latent = self.latent_pred_weight * (0.5 * l_lat_mse_bt.mean() + 0.5 * l_lat_cos_bt.mean())

        # Optional 4x4 Spatial Latent Grid Prediction (predicts 2x2-pooled target ViT tokens — ZERO pixel decoder!)
        loss_spatial = obs.new_zeros((), dtype=torch.float32)
        if self.spatial_pred is not None and self.spatial_pred_weight > 0.0:
            # targ_tok_flat: [B*T, 64, 320] -> [B*T, 320, 8, 8] -> avg_pool2d(2) -> [B*T, 16, 320] -> [B, T, 16, 128]
            t_grid = targ_tok_flat.reshape(b * t_len, 8, 8, 320).permute(0, 3, 1, 2)
            t_4x4 = F.avg_pool2d(t_grid, kernel_size=2, stride=2).flatten(2).transpose(1, 2)  # [B*T, 16, 320]
            t_4x4_p = self.spatial_targ_proj(t_4x4).detach().to(torch.float32).reshape(b, t_len, 16, 128)
            sp_pred = self.spatial_pred(feat_bt).to(torch.float32).reshape(b, t_len, 16, 128)
            l_sp_mse = F.smooth_l1_loss(sp_pred, t_4x4_p, beta=0.1)
            l_sp_cos = (1.0 - F.cosine_similarity(sp_pred, t_4x4_p, dim=-1)).mean()
            loss_spatial = self.spatial_pred_weight * (0.5 * l_sp_mse + 0.5 * l_sp_cos)

        # 4. KL Balancing with Free Bits (`t >= 1` where not episode reset!)
        valid_kl = (~is_first[:, 1:]).to(torch.float32)  # [B, T-1]
        kl_dyn_raw = self._cat_kl(q_probs_bt[:, 1:].detach(), p_probs_bt[:, 1:])  # [B, T-1]
        kl_rep_raw = self._cat_kl(q_probs_bt[:, 1:], p_probs_bt[:, 1:].detach())
        kl_dyn = torch.clamp(kl_dyn_raw, min=self.free_bits)
        kl_rep = torch.clamp(kl_rep_raw, min=self.free_bits)
        denom_kl = valid_kl.sum().clamp(min=1.0)
        loss_kl = (
            self.kl_dyn_weight * (kl_dyn * valid_kl).sum() / denom_kl
            + self.kl_rep_weight * (kl_rep * valid_kl).sum() / denom_kl
        )

        # 5. Unbiased Post-Action Symlog Two-Hot Reward & Continuation (`1 - done`) Supervision
        # (Strictly unweighted so predicted E[r] and p(cont) are unbiased probability expectations!)
        act_emb_bt = self.act_emb(action).to(h_after_bt.dtype)  # [B, T, 64]
        post_act_bt = torch.cat([h_after_bt, s_bt.to(h_after_bt.dtype), act_emb_bt], dim=-1)
        post_act_flat = post_act_bt.reshape(b * t_len, self.post_act_dim)
        rew_flat = reward.reshape(-1)
        rew_logits = self.reward_head(post_act_flat).to(torch.float32)
        rew_target_dist = self.reward_head.twohot_encode(rew_flat.detach())
        rew_ce_flat = -(rew_target_dist * F.log_softmax(rew_logits, dim=-1)).sum(dim=-1)
        rew_ce_bt = rew_ce_flat.reshape(b, t_len)
        loss_rew = self.reward_weight * rew_ce_bt.mean()

        cont_logits = self.cont_head(post_act_flat).squeeze(-1).to(torch.float32)
        cont_targ = 1.0 - done.reshape(-1).to(torch.float32)
        cont_bce_bt = F.binary_cross_entropy_with_logits(cont_logits, cont_targ, reduction="none").reshape(b, t_len)
        loss_cont = self.cont_weight * cont_bce_bt.mean()

        # Per-timestep self-supervised surprise signal for Curious Replay (ZERO info_gt!)
        # Sharpened weighting highlights novel achievements/combat/biome transitions cleanly.
        kl_pad_bt = torch.zeros((b, t_len), device=obs.device, dtype=torch.float32)
        kl_pad_bt[:, 1:] = kl_dyn_raw.detach() * valid_kl
        per_step_surprise_bt = (
            5.0 * (0.5 * l_lat_mse_bt.detach() + 0.5 * l_lat_cos_bt.detach())
            + 0.5 * kl_pad_bt
            + 3.0 * rew_ce_bt.detach()
            + 2.0 * cont_bce_bt.detach()
        )

        # 6. 4-Head Epistemic Ensemble on valid transitions `h_after[:, :-1] -> targ_z[:, 1:]`
        valid_next = (~done[:, :-1]).to(torch.float32)  # [B, T-1]
        h_ens_in = h_after_bt[:, :-1].detach().reshape(-1, self.deter_dim)
        z_ens_targ = targ_z_bt[:, 1:].detach().to(torch.float32).reshape(-1, self.latent_dim)
        ens_preds = torch.stack([head(h_ens_in).to(torch.float32) for head in self.epistemic_ensemble], dim=0)
        ens_err = F.smooth_l1_loss(ens_preds, z_ens_targ.unsqueeze(0).expand_as(ens_preds), beta=0.1, reduction="none").mean(dim=(0, -1))
        loss_ens = 0.5 * (ens_err * valid_next.reshape(-1)).sum() / valid_next.sum().clamp(min=1.0)

        # 7. Core-JEPA Representation Protection (`TC-VICReg` + `CoreUnifiedTangentQuasimetricPotential`)
        loss_core_reg = obs.new_zeros((), dtype=torch.float32)
        loss_core_aux = obs.new_zeros((), dtype=torch.float32)
        if train_encoder and t_len >= 6 and (self.core_reg_weight > 0.0 or self.core_aux_weight > 0.0):
            w0 = 0
            clip_valid = (~done[:, w0 : w0 + 5]).all(dim=1)  # [B]
            valid_frac = clip_valid.to(torch.float32).mean().clamp(min=0.1)
            if self.core_reg_weight > 0.0:
                reg_l, _ = self.core_reg(z_bt[:, w0 : w0 + 2], spatial_tokens=tokens_bt[:, w0])
                loss_core_reg = self.core_reg_weight * reg_l * valid_frac
            if self.core_aux_weight > 0.0:
                aux_l, _ = self.core_potential(
                    z_online_seq=z_bt[:, w0 : w0 + 2],
                    tokens_online_seq=tokens_bt[:, w0 : w0 + 2],
                    action_seq=action[:, w0 : w0 + 2],
                    z_target_fut=targ_z_bt[:, w0 + 1 : w0 + 6],
                    fut_actions=action[:, w0 : w0 + 5],
                )
                loss_core_aux = self.core_aux_weight * aux_l * valid_frac

        # 8. Optional Offline Behavioral Prior (used only in pure offline Stage 6.1)
        loss_bc = obs.new_zeros((), dtype=torch.float32)
        if train_bc_prior:
            bc_logits = self.bc_prior(feat_bt.detach().reshape(-1, self.feat_dim))
            loss_bc = F.cross_entropy(bc_logits, action.reshape(-1))

        total_wm_loss = loss_latent + loss_spatial + loss_kl + loss_rew + loss_cont + loss_ens + loss_core_reg + loss_core_aux + loss_bc

        metrics: dict[str, torch.Tensor] = {
            "wm_total": total_wm_loss.detach(),
            "wm_lat": (loss_latent + loss_spatial).detach(),
            "wm_kl": kl_dyn_raw.mean().detach(),
            "wm_rew": loss_rew.detach(),
            "wm_cont": loss_cont.detach(),
            "wm_core_aux": loss_core_aux.detach(),
            "per_step_surprise": per_step_surprise_bt,
        }
        # Flatten `(h, s)` across valid non-terminal states to seed parallel 15-step imagination rollouts
        return total_wm_loss, metrics, (h_bt.detach(), s_bt.detach())

    def compute_imagination_ac_loss(
        self,
        start_h: torch.Tensor,
        start_s: torch.Tensor,
        horizon: int = 15,
        gamma: float = 0.997,
        lam: float = 0.95,
        entropy_weight: float = 3e-4,
        intrinsic_weight: float = 0.0,
        bc_kl_weight: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Parallel `H`-step Imagination Actor-Critic Update (`DreamerV3` + `Dreamer-CDP` exact stabilization).

        - `intrinsic_weight < 0`: MOPO-style offline conservatism against OOD reward hallucination (Stage 6.1).
        - `intrinsic_weight > 0`: Plan2Explore-style epistemic curiosity bonus for deep mining/caves (Stage 6.3).
        """
        h_k = start_h.detach()
        s_k = start_s.detach()
        b_img = h_k.shape[0]

        feats: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        bc_kls: list[torch.Tensor] = []
        rewards: list[torch.Tensor] = []
        conts: list[torch.Tensor] = []
        intr_vals: list[torch.Tensor] = []

        # Freeze world-model params during imagination rollout without breaking autograd through Actor
        for _ in range(horizon):
            feat_k = torch.cat([h_k, s_k.to(h_k.dtype)], dim=-1)
            feats.append(feat_k)

            logits_a = self.actor(feat_k)
            probs_a = unimix_probs(logits_a, unimix=self.unimix)
            log_p_all = torch.log(probs_a.clamp(min=1e-7))
            act_k = self._gumbel_sample_idx(probs_a.detach())
            actions.append(act_k)
            log_probs.append(log_p_all.gather(-1, act_k.unsqueeze(-1)).squeeze(-1))
            entropies.append(-(probs_a * log_p_all).sum(dim=-1))

            if bc_kl_weight > 0.0:
                with torch.no_grad():
                    bc_p = unimix_probs(self.bc_prior(feat_k), unimix=self.unimix)
                kl_bc = (probs_a * (torch.log(probs_a.clamp(min=1e-7)) - torch.log(bc_p.clamp(min=1e-7)))).sum(dim=-1)
                bc_kls.append(kl_bc)

            with torch.no_grad():
                h_next = self._rssm_step_deter(h_k, s_k, act_k)
                prior_logits = self.prior_net(h_next)
                s_next, _ = self._sample_stoch(prior_logits, sample=True)
                post_act_k = torch.cat([h_next, s_k.to(h_next.dtype), self.act_emb(act_k).to(h_next.dtype)], dim=-1)
                r_ext = self.reward_head.predict_mean(post_act_k)
                c_next = torch.sigmoid(self.cont_head(post_act_k).squeeze(-1).to(torch.float32))

                if intrinsic_weight != 0.0:
                    ep_preds = torch.stack([head(h_next).to(torch.float32) for head in self.epistemic_ensemble], dim=0)
                    ep_std = ep_preds.std(dim=0).mean(dim=-1)  # [B_img]
                    self.intr_ema_std.mul_(0.99).add_(ep_std.mean(), alpha=0.01)
                    norm_intr = (ep_std / self.intr_ema_std.clamp(min=1e-4)).clamp(max=5.0)
                    r_tot = r_ext + float(intrinsic_weight) * norm_intr
                    intr_vals.append(norm_intr.mean())
                else:
                    r_tot = r_ext

            rewards.append(r_tot)
            conts.append(c_next)
            h_k, s_k = h_next, s_next

        feat_last = torch.cat([h_k, s_k.to(h_k.dtype)], dim=-1)
        feats_hb = torch.stack(feats, dim=0)  # [H, B_img, F]
        rewards_hb = torch.stack(rewards, dim=0)  # [H, B_img]
        conts_hb = torch.stack(conts, dim=0)  # [H, B_img]
        logp_hb = torch.stack(log_probs, dim=0)  # [H, B_img]
        ent_hb = torch.stack(entropies, dim=0)  # [H, B_img]

        # Cumulative trajectory discount weights `w_0 = 1, w_t = prod_{j<t} (gamma * c_j)`
        with torch.no_grad():
            ones_w = torch.ones((1, b_img), device=h_k.device, dtype=torch.float32)
            weights_hb = torch.cumprod(torch.cat([ones_w, float(gamma) * conts_hb[:-1]], dim=0), dim=0)
            slow_vals = self.slow_critic.predict_mean(feats_hb.reshape(horizon * b_img, -1)).reshape(horizon, b_img)
            boot_val = self.slow_critic.predict_mean(feat_last)
            lambda_ret = compute_lambda_returns(
                rewards=rewards_hb,
                values=slow_vals,
                conts=conts_hb,
                bootstrap_value=boot_val,
                gamma=gamma,
                lam=lam,
            )
            scale = self.ret_norm.update(lambda_ret)
            adv = (lambda_ret - slow_vals) / scale

        # Actor Loss: DreamerV3 RetNorm-Scaled Reinforce + Entropy + optional Offline BC KL
        actor_pg = -(logp_hb * adv.detach() * weights_hb).mean()
        actor_ent = -(float(entropy_weight) * ent_hb * weights_hb).mean()
        actor_loss = actor_pg + actor_ent
        if bc_kl_weight > 0.0 and bc_kls:
            bc_kl_hb = torch.stack(bc_kls, dim=0)
            actor_loss = actor_loss + float(bc_kl_weight) * (bc_kl_hb * weights_hb).mean()

        # Critic Loss: Symlog Two-Hot against lambda_ret + DreamerV3 slow-critic stability anchor
        feats_flat = feats_hb.detach().reshape(horizon * b_img, -1)
        w_flat = weights_hb.reshape(-1)
        critic_loss = self.critic.loss(feats_flat, lambda_ret.detach().reshape(-1), weight=w_flat) + 0.5 * self.critic.loss(
            feats_flat, slow_vals.detach().reshape(-1), weight=w_flat
        )

        metrics: dict[str, torch.Tensor] = {
            "ac_actor": actor_loss.detach(),
            "ac_critic": critic_loss.detach(),
            "ac_ent": ent_hb.mean().detach(),
            "ac_ret_mean": lambda_ret.mean().detach(),
            "ac_ret_scale": scale.detach(),
            "ac_imag_rew": rewards_hb.mean().detach(),
        }
        if intr_vals:
            metrics["ac_intr"] = torch.stack(intr_vals).mean().detach()
        return actor_loss, critic_loss, metrics
