"""Temporal & Episodic Memory Modules (`identity`, `gated_ssm`, `le_memoire`).

All memory states strictly keep `batch_size B` on dimension 0 so locked `eval/` batched MPPI
and shrinking-episode online rollouts (`10,000` steps) work seamlessly in O(1) memory.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.registry import MEMORIES


@MEMORIES.register("identity")
class IdentityMemory(nn.Module):
    """Stateless pass-through memory slot for Markov Baseline JEPA."""

    def init_state(self, batch_size: int, device: torch.device) -> None:
        return None

    def step(
        self,
        tokens: torch.Tensor,
        prev_action: Optional[torch.Tensor],
        mem_state: Any,
    ) -> tuple[torch.Tensor, Any]:
        return tokens, None


@MEMORIES.register("gated_ssm")
class ActionGatedSSMMemory(nn.Module):
    """Pure-PyTorch Selective Diagonal State-Space Memory (`Drama 2410.08893` + `R2I 2403.04253` + `Mamba-2`).

    Maintains bounded multi-timescale hidden state `h_t in [-1, 1]^{B x mem_dim}` (half-lives 2..256 steps)
    with spatial-layout-preserving write and zero-initialized gated token injection (`SReWAM` / `LeMemoire`).
    """

    def __init__(
        self,
        token_dim: int = 320,
        num_tokens: int = 64,
        mem_dim: int = 384,
        num_actions: int = 17,
        spatial_bottleneck: int = 8,
        token_linear_dim: int = 0,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        self.mem_dim = int(mem_dim)
        self.token_linear_dim = int(token_linear_dim)

        act_dim = 64
        self.act_emb = nn.Embedding(num_actions, act_dim)
        self.spatial_compress = nn.Linear(token_dim, spatial_bottleneck)
        in_dim = num_tokens * spatial_bottleneck + token_dim + act_dim

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, mem_dim),
            nn.LayerNorm(mem_dim),
            nn.SiLU(),
        )
        self.delta_proj = nn.Linear(mem_dim, mem_dim)
        self.val_proj = nn.Linear(mem_dim, mem_dim)

        # Initialize delta bias so initial decay exp(-softplus(b)) spans half-lives from 2 to 256 steps
        half_lives = torch.exp(torch.linspace(math.log(2.0), math.log(256.0), mem_dim))
        rates = math.log(2.0) / half_lives  # in (0.0027, 0.346)
        inv_softplus = torch.log(torch.expm1(rates))
        nn.init.zeros_(self.delta_proj.weight)
        with torch.no_grad():
            self.delta_proj.bias.copy_(inv_softplus)

        # Spatial broadcast read back into 8x8 tokens with zero-init residual gate
        self.read_global = nn.Linear(mem_dim, token_dim)
        self.read_spatial = nn.Linear(mem_dim, num_tokens * spatial_bottleneck)
        self.read_expand = nn.Linear(spatial_bottleneck, token_dim)
        self.alpha_gate = nn.Parameter(torch.zeros(1, 1, token_dim))

        nlin_dim = token_dim - self.token_linear_dim
        self.out_norm = nn.LayerNorm(nlin_dim, elementwise_affine=False)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, self.mem_dim), device=device, dtype=torch.float32)

    def step(
        self,
        tokens: torch.Tensor,
        prev_action: Optional[torch.Tensor],
        mem_state: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = tokens.shape[0]
        h_prev = (
            self.init_state(b, tokens.device)
            if mem_state is None
            else mem_state.to(dtype=torch.float32, device=tokens.device)
        )
        if prev_action is None:
            a_vec = tokens.new_zeros((b, self.act_emb.embedding_dim))
        else:
            a_vec = self.act_emb(prev_action)

        sp_flat = F.gelu(self.spatial_compress(tokens)).reshape(b, -1)
        u_in = torch.cat([sp_flat, tokens.mean(dim=1), a_vec], dim=-1)
        u = self.in_proj(u_in).to(torch.float32)

        dt = F.softplus(self.delta_proj(u))
        a_bar = torch.exp(-torch.clamp(dt, max=10.0))
        candidate = torch.tanh(self.val_proj(u))
        h_next = a_bar * h_prev + (1.0 - a_bar) * candidate  # strictly in [-1, 1]

        h_cast = h_next.to(tokens.dtype)
        sp_read = self.read_expand(F.gelu(self.read_spatial(h_cast).reshape(b, self.num_tokens, -1)))
        mem_delta = self.read_global(h_cast).unsqueeze(1) + sp_read
        gated = tokens + torch.tanh(self.alpha_gate.to(tokens.dtype)) * mem_delta

        if self.token_linear_dim > 0:
            t_lin = gated[:, :, : self.token_linear_dim]
            t_nlin = self.out_norm(gated[:, :, self.token_linear_dim :])
            return torch.cat([t_lin, t_nlin], dim=-1), h_next
        return self.out_norm(gated), h_next


@MEMORIES.register("le_memoire")
class SurpriseSlidingWindowMemory(nn.Module):
    """Surprise-Augmented Sliding Transition Memory (`LeMemoire 2611.38780`).

    Stores a sliding buffer of the last `window_len` transitions `[state_code, act_emb, surprise_residual]`,
    reads a compact 16-d world context code via looped weight-tied cross-attention, and injects via zero-init gate.
    """

    def __init__(
        self,
        token_dim: int = 320,
        num_tokens: int = 64,
        window_len: int = 24,
        mem_width: int = 192,
        bottleneck_dim: int = 16,
        num_loops: int = 2,
        num_actions: int = 17,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        self.window_len = int(window_len)
        self.mem_width = int(mem_width)
        self.num_loops = int(num_loops)

        state_code_dim = 128
        self.state_code_dim = state_code_dim
        self.spatial_to_code = nn.Sequential(
            nn.Linear(token_dim, 8),
            nn.GELU(),
        )
        self.code_proj = nn.Sequential(
            nn.Linear(num_tokens * 8, state_code_dim),
            nn.LayerNorm(state_code_dim),
        )
        self.act_emb = nn.Embedding(num_actions, 32)
        # Lightweight internal 1-step default predictor P_0 to measure transition surprise s_t = c_t - P_0(c_{t-1}, a_{t-1})
        self.default_pred = nn.Sequential(
            nn.Linear(state_code_dim + 32, state_code_dim),
            nn.SiLU(),
            nn.Linear(state_code_dim, state_code_dim),
        )

        row_in_dim = state_code_dim * 2 + 32
        self.row_mlp = nn.Sequential(
            nn.Linear(row_in_dim, mem_width),
            nn.LayerNorm(mem_width),
            nn.GELU(),
        )
        self.query_init = nn.Linear(state_code_dim, mem_width)

        # Weight-tied looped cross-attention refinement block (4 heads)
        self.q_norm = nn.LayerNorm(mem_width)
        self.kv_norm = nn.LayerNorm(mem_width)
        self.q_proj = nn.Linear(mem_width, mem_width)
        self.kv_proj = nn.Linear(mem_width, mem_width * 2)
        self.attn_out = nn.Linear(mem_width, mem_width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(mem_width),
            nn.Linear(mem_width, mem_width * 2),
            nn.GELU(),
            nn.Linear(mem_width * 2, mem_width),
        )

        # 16-d latent code bottleneck -> zero-initialized output projection (exact LeMemoire design!)
        self.code_bottleneck = nn.Sequential(
            nn.LayerNorm(mem_width),
            nn.Linear(mem_width, bottleneck_dim),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, mem_width),
            nn.SiLU(),
            nn.Linear(mem_width, token_dim),
        )
        nn.init.zeros_(self.code_bottleneck[-1].weight)
        nn.init.zeros_(self.code_bottleneck[-1].bias)

        self.out_norm = nn.LayerNorm(token_dim, elementwise_affine=False)

    def init_state(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "rows": torch.zeros((batch_size, self.window_len, self.mem_width), device=device, dtype=torch.float32),
            "prev_exp": torch.zeros((batch_size, self.state_code_dim), device=device, dtype=torch.float32),
        }

    def step(
        self,
        tokens: torch.Tensor,
        prev_action: Optional[torch.Tensor],
        mem_state: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b = tokens.shape[0]
        if mem_state is None:
            st = self.init_state(b, tokens.device)
        else:
            st = {
                "rows": mem_state["rows"].to(dtype=torch.float32, device=tokens.device),
                "prev_exp": mem_state["prev_exp"].to(dtype=torch.float32, device=tokens.device),
            }

        c_t = self.code_proj(self.spatial_to_code(tokens).reshape(b, -1)).to(torch.float32)
        if prev_action is None:
            a_vec = c_t.new_zeros((b, 32))
        else:
            a_vec = self.act_emb(prev_action).to(torch.float32)

        surprise = c_t - st["prev_exp"]
        new_row = self.row_mlp(torch.cat([c_t, surprise, a_vec], dim=-1))  # [B, W_m]
        rows = torch.cat([st["rows"][:, 1:, :], new_row.unsqueeze(1)], dim=1)  # [B, M, W_m]

        # Looped cross-attention read
        q_vec = self.query_init(c_t).unsqueeze(1)  # [B, 1, W_m]
        kv = self.kv_proj(self.kv_norm(rows)).reshape(b, self.window_len, 2, 4, self.mem_width // 4)
        k_m, v_m = kv.unbind(dim=2)
        k_m = k_m.transpose(1, 2)  # [B, 4, M, Dh]
        v_m = v_m.transpose(1, 2)

        for _ in range(self.num_loops):
            q_h = self.q_proj(self.q_norm(q_vec)).reshape(b, 1, 4, self.mem_width // 4).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q_h, k_m, v_m, dropout_p=0.0)
            q_vec = q_vec + self.attn_out(attn.transpose(1, 2).reshape(b, 1, self.mem_width))
            q_vec = q_vec + self.ffn(q_vec)

        e_hat = self.code_bottleneck(q_vec.squeeze(1)).to(tokens.dtype)  # [B, C], zero at init!
        next_exp = self.default_pred(torch.cat([c_t.detach(), a_vec], dim=-1))
        out_tokens = self.out_norm(tokens + e_hat.unsqueeze(1))
        return out_tokens, {"rows": rows, "prev_exp": next_exp}


@MEMORIES.register("deltanet_ttt")
class DeltaNetFastWeightMemory(nn.Module):
    """Fast-Weight Associative Test-Time-Training Memory (`SReWAM 2611.36798` + `DeltaNet / Mamba-2 SSD Dual`).

    Maintains an O(1) associative key-value fast-weight matrix `M_t in R^{B x H x D_k x D_v}` updated via the
    exact inner-loop Delta Rule `M_t = gamma_t M_{t-1} + beta_t k_t (v_t - M_{t-1}^T k_t)^T`.
    Uses warm-small gate initialization (`alpha_init = 0.08`) so fast-weight write/read pathways receive
    non-zero gradients from step 1 while leaving step-0 spatial tokens close to identity.
    """

    def __init__(
        self,
        token_dim: int = 320,
        num_tokens: int = 64,
        num_heads: int = 4,
        head_dim: int = 32,
        hidden_dim: int = 256,
        spatial_bottleneck: int = 6,
        num_actions: int = 17,
        alpha_init: float = 0.08,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        kv_total = self.num_heads * self.head_dim

        self.act_emb = nn.Embedding(num_actions, 48)
        self.spatial_compress = nn.Linear(token_dim, spatial_bottleneck)
        in_dim = num_tokens * spatial_bottleneck + token_dim + 48
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.q_proj = nn.Linear(hidden_dim, kv_total, bias=False)
        self.k_proj = nn.Linear(hidden_dim, kv_total, bias=False)
        self.v_proj = nn.Linear(hidden_dim, kv_total, bias=True)
        self.beta_proj = nn.Linear(hidden_dim, self.num_heads, bias=True)
        self.gamma_proj = nn.Linear(hidden_dim, self.num_heads, bias=True)

        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, -1.0)
        nn.init.zeros_(self.gamma_proj.weight)
        with torch.no_grad():
            # Multi-timescale head retention spanning ~6 steps to ~180 steps
            self.gamma_proj.bias.copy_(torch.linspace(-0.5, 2.5, self.num_heads))

        self.read_global = nn.Linear(kv_total, token_dim)
        self.read_spatial = nn.Linear(kv_total, num_tokens * spatial_bottleneck)
        self.read_expand = nn.Linear(spatial_bottleneck, token_dim)
        self.alpha_gate = nn.Parameter(torch.full((1, 1, token_dim), float(alpha_init)))
        self.out_norm = nn.LayerNorm(token_dim, elementwise_affine=False)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(
            (batch_size, self.num_heads, self.head_dim, self.head_dim),
            device=device,
            dtype=torch.float32,
        )

    def step(
        self,
        tokens: torch.Tensor,
        prev_action: Optional[torch.Tensor],
        mem_state: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = tokens.shape[0]
        m_prev = (
            self.init_state(b, tokens.device)
            if mem_state is None
            else mem_state.to(dtype=torch.float32, device=tokens.device)
        )
        if prev_action is None:
            a_vec = tokens.new_zeros((b, 48))
        else:
            a_vec = self.act_emb(prev_action)

        sp_flat = F.gelu(self.spatial_compress(tokens)).reshape(b, -1)
        u = self.in_proj(torch.cat([sp_flat, tokens.mean(dim=1), a_vec], dim=-1)).to(torch.float32)

        q = F.normalize(self.q_proj(u).reshape(b, self.num_heads, self.head_dim), dim=-1)
        k = F.normalize(self.k_proj(u).reshape(b, self.num_heads, self.head_dim), dim=-1)
        v = torch.tanh(self.v_proj(u).reshape(b, self.num_heads, self.head_dim))

        beta = torch.sigmoid(self.beta_proj(u)).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        gamma = (0.80 + 0.195 * torch.sigmoid(self.gamma_proj(u))).unsqueeze(-1).unsqueeze(-1)

        # Delta-Rule inner-loop fast-weight associative write: M_t = gamma * M_{t-1} + beta * k_t (v_t - M_{t-1}^T k_t)^T
        v_pred = torch.einsum("bhkv,bhk->bhv", m_prev, k)
        err = v - v_pred
        m_next = gamma * m_prev + beta * torch.einsum("bhk,bhv->bhkv", k, err)

        # Associative query readout
        read_vec = torch.einsum("bhkv,bhk->bhv", m_next, q).reshape(b, -1).to(tokens.dtype)
        sp_read = self.read_expand(F.gelu(self.read_spatial(read_vec).reshape(b, self.num_tokens, -1)))
        mem_delta = self.read_global(read_vec).unsqueeze(1) + sp_read
        out_tokens = self.out_norm(tokens + torch.tanh(self.alpha_gate.to(tokens.dtype)) * mem_delta)
        return out_tokens, m_next

