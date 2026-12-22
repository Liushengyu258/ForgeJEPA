"""Action-Conditioned Latent Predictor Modules (`adaln_transformer`, `lind_inertial`, `fast_prefix`).

Implements:
- `adaln_transformer`: Baseline manifold-locked AdaLN Spatial Transformer Predictor.
- `lind_inertial` (`2611.40543` + `2612.26477`): Structured Linear-Nonlinear Subspace Predictor with
  identity-initialized bilinear spatial/channel kinematics + 49k-param Cross-Token Inertial Residual Mixer.
- `fast_prefix` (`2606.26217`): Fast-LeWM Causal Action-Prefix Encoder + Parallel Multi-Horizon AdaLN Predictor.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.registry import PREDICTORS


class AdaLNPredictorBlock(nn.Module):
    """DiT / V-JEPA-AC style Transformer block conditioned on vector `cond` via AdaLN."""

    def __init__(self, dim: int, cond_dim: int, num_heads: int, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, dim * 6, bias=True),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        with torch.no_grad():
            self.adaLN[1].bias[2 * dim : 3 * dim].fill_(0.2)
            self.adaLN[1].bias[5 * dim : 6 * dim].fill_(0.2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond).unsqueeze(1).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        qkv = self.qkv(h1).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.0
        )
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + torch.tanh(gate_msa) * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + torch.tanh(gate_mlp) * self.mlp(h2)
        return x


@PREDICTORS.register("adaln_transformer")
class AdaLNActionPredictor(nn.Module):
    """Manifold-locked Action-Conditioned Spatial Token Predictor (`[B, N, C] x action[B] -> [B, N, C]`)."""

    supports_parallel_rollout: bool = False

    def __init__(
        self,
        token_dim: int = 320,
        pred_dim: int = 256,
        depth: int = 3,
        num_heads: int = 4,
        mlp_ratio: float = 3.0,
        num_tokens: int = 64,
        num_actions: int = 17,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.pred_dim = pred_dim
        self.num_tokens = num_tokens

        self.in_proj = nn.Identity() if token_dim == pred_dim else nn.Linear(token_dim, pred_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, pred_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.act_embed = nn.Embedding(num_actions, pred_dim)
        self.act_mlp = nn.Sequential(
            nn.Linear(pred_dim, pred_dim),
            nn.SiLU(),
            nn.Linear(pred_dim, pred_dim),
        )
        self.act_token = nn.Linear(pred_dim, pred_dim)

        self.blocks = nn.ModuleList(
            [
                AdaLNPredictorBlock(dim=pred_dim, cond_dim=pred_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(pred_dim),
            nn.Linear(pred_dim, token_dim),
        )
        self.out_norm = nn.LayerNorm(token_dim, elementwise_affine=False)

    def forward(
        self,
        tokens: torch.Tensor,
        action: torch.Tensor,
        prev_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cond = self.act_mlp(self.act_embed(action))
        a_tok = self.act_token(cond).unsqueeze(1)
        h = self.in_proj(tokens) + self.pos_embed
        seq = torch.cat([a_tok, h], dim=1)

        for blk in self.blocks:
            seq = blk(seq, cond)

        delta = self.delta_head(seq[:, 1:, :])
        return self.out_norm(tokens + delta)


class CrossTokenInertialMixer(nn.Module):
    """49k-Parameter Bias-Free Cross-Token Attention Residual Mixer (`Inertial-JEPA 2612.26477`)."""

    def __init__(self, dim: int = 256, mixer_dim: int = 128) -> None:
        super().__init__()
        self.down = nn.Linear(dim, mixer_dim, bias=False)
        self.wq = nn.Linear(mixer_dim, mixer_dim, bias=False)
        self.wk = nn.Linear(mixer_dim, mixer_dim, bias=False)
        self.wv = nn.Linear(mixer_dim, mixer_dim, bias=False)
        self.up = nn.Linear(mixer_dim, dim, bias=False)
        self.res_tag = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, residual_tokens: torch.Tensor) -> torch.Tensor:
        # Robust RMS + L2 unit normalization across tokens (`2612.26477` Sec 3.2)
        rf = residual_tokens.to(torch.float32)
        med = rf.mean(dim=(0, 1), keepdim=True)
        rms = torch.sqrt((rf - med).square().mean(dim=(0, 1), keepdim=True) + 1e-6)
        r_bar = (rf - med) / rms
        u = r_bar / torch.clamp(r_bar.norm(dim=-1, keepdim=True), min=1e-6)

        h = self.down(u.to(residual_tokens.dtype))
        q = self.wq(h)
        k = self.wk(h)
        v = self.wv(h)
        mixed = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.up(mixed) + self.res_tag.to(residual_tokens.dtype)


@PREDICTORS.register("lind_inertial")
class LiNDInertialPredictor(nn.Module):
    """Structured Linear-Nonlinear Predictor + Inertial Residual Concatenation (`2611.40543` + `2612.26477`).

    - First `token_linear_dim` channels evolve via action-conditioned spatial/channel bilinear operator
      initialized to exact identity (`T_0 = I, K_0 = I, B_0 = 0`) WITHOUT spherical LayerNorm.
    - Remaining `nlin_dim` channels evolve via AdaLN Transformer augmented during training with `k` randomly
      appended cross-token inertial residual tokens (discarded after attention; zero inference overhead!).
    """

    supports_parallel_rollout: bool = False

    def __init__(
        self,
        token_dim: int = 320,
        token_linear_dim: int = 64,
        pred_dim: int = 256,
        depth: int = 3,
        num_heads: int = 4,
        mlp_ratio: float = 3.0,
        num_tokens: int = 64,
        num_actions: int = 17,
        max_inertial_tokens: int = 8,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.lin_dim = int(token_linear_dim)
        self.nlin_dim = self.token_dim - self.lin_dim
        self.pred_dim = int(pred_dim)
        self.num_tokens = int(num_tokens)
        self.max_inertial_tokens = int(max_inertial_tokens)

        # Action-conditioned linear spatial shift T(a) [17, 64, 64], channel map K(a) [17, C_l, C_l], bias B(a)
        self.delta_t_spatial = nn.Parameter(torch.zeros(num_actions, num_tokens, num_tokens))
        self.delta_k_chan = nn.Parameter(torch.zeros(num_actions, self.lin_dim, self.lin_dim))
        self.lin_bias = nn.Parameter(torch.zeros(num_actions, num_tokens, self.lin_dim))
        self.register_buffer("eye_spatial", torch.eye(num_tokens))
        self.register_buffer("eye_chan", torch.eye(self.lin_dim))

        # Nonlinear branch + 49k inertial residual mixer
        self.in_proj = nn.Identity() if self.nlin_dim == pred_dim else nn.Linear(self.nlin_dim, pred_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, pred_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.inertial_mixer = CrossTokenInertialMixer(dim=pred_dim, mixer_dim=128)

        self.act_embed = nn.Embedding(num_actions, pred_dim)
        self.act_mlp = nn.Sequential(
            nn.Linear(pred_dim, pred_dim),
            nn.SiLU(),
            nn.Linear(pred_dim, pred_dim),
        )
        self.act_token = nn.Linear(pred_dim, pred_dim)

        self.blocks = nn.ModuleList(
            [
                AdaLNPredictorBlock(dim=pred_dim, cond_dim=pred_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(pred_dim),
            nn.Linear(pred_dim, self.nlin_dim),
        )
        self.nlin_out_norm = nn.LayerNorm(self.nlin_dim, elementwise_affine=False)

    def forward(
        self,
        tokens: torch.Tensor,
        action: torch.Tensor,
        prev_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t_lin = tokens[:, :, : self.lin_dim]  # [B, N, C_lin]
        t_nlin = tokens[:, :, self.lin_dim :]  # [B, N, C_nlin]

        # 1. Exact identity-initialized action-conditioned bilinear evolution on linear subspace
        t_mat = self.eye_spatial.unsqueeze(0) + self.delta_t_spatial[action]  # [B, N, N]
        k_mat = self.eye_chan.unsqueeze(0) + self.delta_k_chan[action]  # [B, C_l, C_l]
        b_mat = self.lin_bias[action]  # [B, N, C_l]
        next_lin = torch.bmm(torch.bmm(t_mat.to(t_lin.dtype), t_lin), k_mat.to(t_lin.dtype)) + b_mat.to(t_lin.dtype)

        # 2. Nonlinear interaction branch with stochastic inertial residual token concatenation
        cond = self.act_mlp(self.act_embed(action))
        a_tok = self.act_token(cond).unsqueeze(1)
        h_nlin = self.in_proj(t_nlin)
        seq = torch.cat([a_tok, h_nlin + self.pos_embed], dim=1)  # [B, 1 + N, D_p]

        if self.training and prev_tokens is not None and self.max_inertial_tokens > 0:
            prev_nlin = self.in_proj(prev_tokens[:, :, self.lin_dim :])
            inert_res = h_nlin - prev_nlin
            mixed_res = self.inertial_mixer(inert_res)  # [B, N, D_p]
            perm = torch.randperm(self.num_tokens, device=tokens.device)[: self.max_inertial_tokens]
            seq = torch.cat([seq, mixed_res[:, perm, :]], dim=1)

        for blk in self.blocks:
            seq = blk(seq, cond)

        # Slice strictly the 64 spatial tokens (discarding leading action token & any trailing inertial tokens)
        delta_nl = self.delta_head(seq[:, 1 : 1 + self.num_tokens, :])
        next_nlin = self.nlin_out_norm(t_nlin + delta_nl)
        return torch.cat([next_lin, next_nlin], dim=-1)


class CausalPrefixBlock(nn.Module):
    """Causal Self-Attention block for Fast-LeWM Action-Prefix Encoder (`2606.26217`)."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, l, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.proj(attn.transpose(1, 2).reshape(b, l, d))
        x = x + self.mlp(self.norm2(x))
        return x


def _exp_sinusoidal_pos(max_len: int, dim: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    freqs = torch.exp(torch.linspace(0.0, -math.log(1000.0), half))
    angles = pos * freqs.unsqueeze(0)
    return torch.cat([angles.sin(), angles.cos()], dim=-1).unsqueeze(0)  # [1, L, D]


@PREDICTORS.register("fast_prefix")
class FastActionPrefixPredictor(nn.Module):
    """Fast-LeWM Parallel Action-Prefix Predictor (`2606.26217`).

    Encodes `[MLP_state(anchor), Emb(a_0), ..., Emb(a_{H-1})]` in ONE causal Transformer pass,
    and predicts ALL `H` future spatial token grids in parallel directly from `anchor_tokens`
    without recursive autoregressive error compounding!
    """

    supports_parallel_rollout: bool = True

    def __init__(
        self,
        token_dim: int = 320,
        pred_dim: int = 256,
        prefix_depth: int = 3,
        spatial_depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 3.0,
        num_tokens: int = 64,
        num_actions: int = 17,
        max_horizon: int = 32,
        chunk_horizon: int = 5,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.pred_dim = int(pred_dim)
        self.num_tokens = int(num_tokens)
        self.chunk_horizon = int(chunk_horizon)

        # Action-Prefix Encoder E_psi (state anchor token + causal action prefixes)
        self.state_anchor_mlp = nn.Sequential(
            nn.Linear(token_dim, pred_dim * 2),
            nn.GELU(),
            nn.Linear(pred_dim * 2, pred_dim),
        )
        self.act_embed = nn.Embedding(num_actions, pred_dim)
        self.register_buffer("prefix_pos", _exp_sinusoidal_pos(max_horizon + 2, pred_dim))
        self.prefix_blocks = nn.ModuleList(
            [CausalPrefixBlock(dim=pred_dim, num_heads=num_heads, mlp_ratio=2.0) for _ in range(prefix_depth)]
        )
        self.prefix_norm = nn.LayerNorm(pred_dim)

        # Parallel Spatial Predictor G_phi conditioned on prefix token p_{t, k}
        self.in_proj = nn.Identity() if token_dim == pred_dim else nn.Linear(token_dim, pred_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, pred_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.prefix_token_proj = nn.Linear(pred_dim, pred_dim)

        self.blocks = nn.ModuleList(
            [
                AdaLNPredictorBlock(dim=pred_dim, cond_dim=pred_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
                for _ in range(spatial_depth)
            ]
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(pred_dim),
            nn.Linear(pred_dim, token_dim),
        )
        self.out_norm = nn.LayerNorm(token_dim, elementwise_affine=False)

    def predict_multi_horizon(self, anchor_tokens: torch.Tensor, future_actions: torch.Tensor) -> torch.Tensor:
        """Predict `[B, H, N, C]` in parallel from `anchor_tokens: [B, N, C]` and `future_actions: [B, H]`."""
        b, h_steps = future_actions.shape
        s0 = self.state_anchor_mlp(anchor_tokens.mean(dim=1)).unsqueeze(1)  # [B, 1, D_p]
        a_emb = self.act_embed(future_actions)  # [B, H, D_p]
        p_in = torch.cat([s0, a_emb], dim=1) + self.prefix_pos[:, : 1 + h_steps, :].to(s0.dtype)
        for pblk in self.prefix_blocks:
            p_in = pblk(p_in)
        p_tokens = self.prefix_norm(p_in[:, 1:, :])  # [B, H, D_p]

        # Parallel spatial prediction across all B * H horizons simultaneously
        cond_flat = p_tokens.reshape(b * h_steps, self.pred_dim)
        p_tok_flat = self.prefix_token_proj(cond_flat).unsqueeze(1)  # [B*H, 1, D_p]

        h_anchor = self.in_proj(anchor_tokens) + self.pos_embed  # [B, N, D_p]
        h_rep = h_anchor.unsqueeze(1).expand(b, h_steps, self.num_tokens, self.pred_dim).reshape(
            b * h_steps, self.num_tokens, self.pred_dim
        )
        seq = torch.cat([p_tok_flat, h_rep], dim=1)
        for blk in self.blocks:
            seq = blk(seq, cond_flat)

        delta = self.delta_head(seq[:, 1:, :]).reshape(b, h_steps, self.num_tokens, self.token_dim)
        out = self.out_norm(anchor_tokens.unsqueeze(1) + delta)
        return out

    def forward(
        self,
        tokens: torch.Tensor,
        action: torch.Tensor,
        prev_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.predict_multi_horizon(tokens, action.unsqueeze(1))[:, 0, :, :]
