"""Stochastic Latent Variable Modules (`deterministic`, `categorical_cdp`).

Implements Iron Rule 9 (`Dreamer-CDP 2603.07083` + `EMERALD 2507.04075`):
Reconstruction-free Crafter requires continuous deterministic prediction + discrete categorical KL balancing jointly;
pure discrete KL collapses without the continuous anchor.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.registry import STOCHASTIC_MODULES


@STOCHASTIC_MODULES.register("deterministic")
class DeterministicLatent(nn.Module):
    """Zero stochastic latent perturbation for deterministic JEPA Baseline."""

    def sample_prior(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens

    def forward_train(
        self, pred_tokens: torch.Tensor, target_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        zero = pred_tokens.new_zeros((), dtype=torch.float32)
        return pred_tokens, zero, {}


@STOCHASTIC_MODULES.register("categorical_cdp")
class CategoricalCDPLatent(nn.Module):
    """Continuous-Deterministic + Straight-Through Categorical Hybrid Latent (`Dreamer-CDP 2603.07083`).

    Models stochastic Crafter events (zombie/skeleton movement, arrow spawns, procedural cave/ore reveals) via
    `num_groups x num_classes` categorical variables with 1% DreamerV3 unimix, KL Balancing (`0.5 / 0.1`),
    and Free Bits (`1.0` nat), modulated onto the `8x8` continuous spatial token grid.
    """

    def __init__(
        self,
        token_dim: int = 320,
        num_tokens: int = 64,
        num_groups: int = 16,
        num_classes: int = 16,
        hidden_dim: int = 256,
        spatial_bottleneck: int = 6,
        unimix: float = 0.01,
        kl_weight: float = 0.06,
        dyn_balance: float = 0.5,
        rep_balance: float = 0.1,
        free_bits: float = 1.0,
        alpha_init: float = 0.10,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        self.num_groups = int(num_groups)
        self.num_classes = int(num_classes)
        self.code_dim = self.num_groups * self.num_classes
        self.unimix = float(unimix)
        self.kl_weight = float(kl_weight)
        self.dyn_balance = float(dyn_balance)
        self.rep_balance = float(rep_balance)
        self.free_bits = float(free_bits)

        self.sp_compress = nn.Linear(token_dim, spatial_bottleneck)
        feat_dim = num_tokens * spatial_bottleneck + token_dim

        self.prior_net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.code_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.code_dim),
        )

        self.dec_global = nn.Linear(self.code_dim, token_dim)
        self.dec_spatial = nn.Linear(self.code_dim, num_tokens * spatial_bottleneck)
        self.dec_expand = nn.Linear(spatial_bottleneck, token_dim)
        self.alpha_gate = nn.Parameter(torch.full((1, 1, token_dim), float(alpha_init)))
        self.out_norm = nn.LayerNorm(token_dim, elementwise_affine=False)

    def _summarize(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        sp = F.gelu(self.sp_compress(tokens)).reshape(b, -1)
        return torch.cat([sp, tokens.mean(dim=1)], dim=-1)

    def _logits_to_probs(self, logits: torch.Tensor) -> torch.Tensor:
        raw = F.softmax(logits.to(torch.float32), dim=-1)
        return (1.0 - self.unimix) * raw + (self.unimix / float(self.num_classes))

    def _inject(self, tokens: torch.Tensor, code_flat: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        c_cast = code_flat.to(tokens.dtype)
        sp_delta = self.dec_expand(F.gelu(self.dec_spatial(c_cast).reshape(b, self.num_tokens, -1)))
        delta = self.dec_global(c_cast).unsqueeze(1) + sp_delta
        return self.out_norm(tokens + torch.tanh(self.alpha_gate.to(tokens.dtype)) * delta)

    def sample_prior(self, tokens: torch.Tensor) -> torch.Tensor:
        """Deterministic prior expectation during eval/planning (variance-free for MPPI & L1 probes)."""
        feat_p = self._summarize(tokens)
        logits_p = self.prior_net(feat_p).reshape(-1, self.num_groups, self.num_classes)
        probs_p = self._logits_to_probs(logits_p)
        if self.training:
            # Straight-through categorical draw during training rollouts
            idx = torch.distributions.Categorical(probs=probs_p).sample()
            one_hot = F.one_hot(idx, num_classes=self.num_classes).to(probs_p.dtype)
            st_code = (one_hot + probs_p - probs_p.detach()).reshape(-1, self.code_dim)
        else:
            st_code = probs_p.reshape(-1, self.code_dim)
        return self._inject(tokens, st_code)

    @staticmethod
    def _categorical_kl(q_probs: torch.Tensor, p_probs: torch.Tensor) -> torch.Tensor:
        """Sum over `num_groups` of `KL(q || p)`, averaged over batch `B`."""
        q = q_probs.clamp(min=1e-7)
        p = p_probs.clamp(min=1e-7)
        kl_per_group = (q * (torch.log(q) - torch.log(p))).sum(dim=-1)  # [B, G]
        return kl_per_group.sum(dim=-1).mean()

    def forward_train(
        self, pred_tokens: torch.Tensor, target_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        feat_pred = self._summarize(pred_tokens)
        feat_targ = self._summarize(target_tokens.detach())

        logits_prior = self.prior_net(feat_pred).reshape(-1, self.num_groups, self.num_classes)
        logits_post = self.post_net(torch.cat([feat_pred, feat_targ], dim=-1)).reshape(
            -1, self.num_groups, self.num_classes
        )

        p_prior = self._logits_to_probs(logits_prior)
        q_post = self._logits_to_probs(logits_post)

        # Straight-through categorical sample from posterior q_post
        sample_idx = torch.distributions.Categorical(probs=q_post.detach()).sample()
        one_hot = F.one_hot(sample_idx, num_classes=self.num_classes).to(q_post.dtype)
        st_post = (one_hot + q_post - q_post.detach()).reshape(-1, self.code_dim)

        # DreamerV3 / Dreamer-CDP KL Balancing with Free Bits
        kl_dyn = torch.clamp(self._categorical_kl(q_post.detach(), p_prior), min=self.free_bits)
        kl_rep = torch.clamp(self._categorical_kl(q_post, p_prior.detach()), min=self.free_bits)
        kl_loss = self.kl_weight * (self.dyn_balance * kl_dyn + self.rep_balance * kl_rep)

        out_tokens = self._inject(pred_tokens, st_post)
        return out_tokens, kl_loss, {"stoch_kl": kl_dyn.detach()}

