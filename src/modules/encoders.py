"""Encoder Modules for Crafter (64x64x3 -> Spatial Tokens [B, N, C] + Summary [B, D])."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.registry import ENCODERS


class ResConvBlock(nn.Module):
    """Residual 3x3 Conv block preserving fine-grained 1px HUD digits & tile edges."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block using native PyTorch Flash/Memory-Efficient SDPA."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} must be divisible by num_heads={num_heads}"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, N, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class SpatialPreservingPooler(nn.Module):
    """Maps spatial tokens `[B, N, C]` -> summary vector `z_t: [B, D]` preserving 2D & HUD layout.

    Supports:
    - `norm_type="layernorm"`: Parameterless LayerNorm (Baseline VICReg mode).
    - `norm_type="batchnorm"`: 1-layer MLP + BatchNorm1d projector (LeWorldModel requirement for SIGReg!).
    - `linear_subspace_dim > 0`: Leaves first `d_lin` channels unconstrained for LiND-JEPA linear kinematics.
    """

    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        summary_dim: int,
        bottleneck_dim: int = 16,
        norm_type: str = "layernorm",
        linear_subspace_dim: int = 0,
    ) -> None:
        super().__init__()
        self.summary_dim = summary_dim
        self.norm_type = norm_type
        self.linear_subspace_dim = int(linear_subspace_dim)
        nlin_dim = summary_dim - self.linear_subspace_dim
        assert nlin_dim > 0, "nonlinear subspace dimension must be positive"

        self.token_bottleneck = nn.Linear(token_dim, bottleneck_dim)
        self.spatial_proj = nn.Linear(num_tokens * bottleneck_dim, summary_dim)
        self.global_proj = nn.Linear(token_dim, summary_dim)

        if norm_type == "batchnorm":
            self.nlin_norm: nn.Module = nn.BatchNorm1d(nlin_dim, affine=True)
        elif norm_type == "layernorm":
            self.nlin_norm = nn.LayerNorm(nlin_dim, elementwise_affine=False)
        elif norm_type == "none":
            self.nlin_norm = nn.Identity()
        else:
            raise ValueError(f"Unknown pooler norm_type='{norm_type}'")

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        flat_spatial = F.gelu(self.token_bottleneck(tokens)).reshape(b, -1)
        raw_z = self.spatial_proj(flat_spatial) + self.global_proj(tokens.mean(dim=1))
        if self.linear_subspace_dim > 0:
            z_lin = raw_z[:, : self.linear_subspace_dim]
            z_nlin = self.nlin_norm(raw_z[:, self.linear_subspace_dim :])
            return torch.cat([z_lin, z_nlin], dim=-1)
        return self.nlin_norm(raw_z)


@ENCODERS.register("conv_vit")
class ConvStemViTEncoder(nn.Module):
    """Hybrid Residual-Conv-Stem + ViT Encoder tailored for 64x64 Crafter (8x8 = 64 spatial tokens)."""

    def __init__(
        self,
        embed_dim: int = 320,
        summary_dim: int = 384,
        depth: int = 5,
        num_heads: int = 5,
        mlp_ratio: float = 4.0,
        stem_channels: tuple[int, int] = (64, 160),
        pool_bottleneck: int = 16,
        pool_norm: str = "layernorm",
        linear_subspace_dim: int = 0,
        token_linear_dim: int = 0,
    ) -> None:
        super().__init__()
        c1, c2 = stem_channels
        self.embed_dim = embed_dim
        self.summary_dim = summary_dim
        self.num_tokens = 64  # 8 x 8 spatial grid
        self.token_linear_dim = int(token_linear_dim)

        # 64x64 -> 32x32 -> 16x16 -> 8x8 with residual 3x3 blocks before final downsampling so 1px HUD survives!
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),  # 32x32
            ResConvBlock(c1, groups=8),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
            ResConvBlock(c2, groups=8),
            nn.GroupNorm(8, c2),
            nn.GELU(),
            nn.Conv2d(c2, embed_dim, kernel_size=3, stride=2, padding=1, bias=True),  # 8x8
        )

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        nlin_tok_dim = embed_dim - self.token_linear_dim
        self.token_out_norm = nn.LayerNorm(nlin_tok_dim, elementwise_affine=False)
        self.pooler = SpatialPreservingPooler(
            num_tokens=self.num_tokens,
            token_dim=embed_dim,
            summary_dim=summary_dim,
            bottleneck_dim=pool_bottleneck,
            norm_type=pool_norm,
            linear_subspace_dim=linear_subspace_dim,
        )

    def encode_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 3, 64, 64]` float in `[0, 1]` -> normalized spatial tokens `[B, 64, C]`."""
        x = obs * 2.0 - 1.0
        feat = self.stem(x)  # [B, C, 8, 8]
        tokens = feat.flatten(2).transpose(1, 2) + self.pos_embed  # [B, 64, C]
        for blk in self.blocks:
            tokens = blk(tokens)
        if self.token_linear_dim > 0:
            t_lin = tokens[:, :, : self.token_linear_dim]
            t_nlin = self.token_out_norm(tokens[:, :, self.token_linear_dim :])
            return torch.cat([t_lin, t_nlin], dim=-1)
        return self.token_out_norm(tokens)

    def pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool spatial tokens `[B, 64, C]` -> summary latent `[B, D]`."""
        return self.pooler(tokens)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.encode_tokens(obs)
        z = self.pool_tokens(tokens)
        return z, tokens


@ENCODERS.register("hud_multiscale_vit")
class HUDMultiScaleViTEncoder(nn.Module):
    """Multi-Scale Sprite-Detail + Lossless HUD Sub-Patch + V-JEPA 2.1 Deep-Skip Encoder (`2603.14482` + `2507.04075`).

    Pure pixel-geometry inductive bias for 64x64 Crafter (ZERO ground-truth leakage):
    1. Lossless PixelUnshuffle sub-patch branch on the bottom 16x64 pixel band (32x32 feat rows 24..32 -> bottom 16 tokens)
       so 1px-2px inventory digit counters & tool icons survive without stride-2 pooling blur.
    2. 16x16 -> 8x8 MaxPool high-contrast sprite skip alongside stride-2 conv (preserves arrows, diamonds, saplings).
    3. V-JEPA 2.1 (`2603.14482`) gated intermediate-layer feature aggregation from mid-ViT block to final tokens.
    """

    def __init__(
        self,
        embed_dim: int = 320,
        summary_dim: int = 384,
        depth: int = 5,
        num_heads: int = 5,
        mlp_ratio: float = 3.0,
        stem_channels: tuple[int, int] = (64, 160),
        hud_bottleneck: int = 64,
        pool_bottleneck: int = 16,
        pool_norm: str = "layernorm",
    ) -> None:
        super().__init__()
        c1, c2 = stem_channels
        self.embed_dim = int(embed_dim)
        self.summary_dim = int(summary_dim)
        self.num_tokens = 64
        self.mid_block_idx = max(0, (int(depth) // 2) - 1)

        self.stem32 = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),  # 32x32
            ResConvBlock(c1, groups=8),
        )
        self.stem16 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
            ResConvBlock(c2, groups=8),
        )
        self.stem8 = nn.Sequential(
            nn.GroupNorm(8, c2),
            nn.GELU(),
            nn.Conv2d(c2, embed_dim, kernel_size=3, stride=2, padding=1, bias=True),  # 8x8
        )

        # 16x16 -> 8x8 high-contrast sprite peak skip
        self.sprite_max_skip = nn.Sequential(
            nn.GroupNorm(8, c2),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(c2, embed_dim, kernel_size=1, bias=False),
        )
        self.sprite_skip_scale = nn.Parameter(torch.tensor(0.25))

        # Lossless 4x4 sub-patch unshuffle on bottom 8 rows of 32x32 feature map -> bottom 2x8=16 HUD tokens
        self.hud_subpatch_proj = nn.Sequential(
            nn.Linear(c1 * 16, hud_bottleneck),
            nn.LayerNorm(hud_bottleneck),
            nn.GELU(),
            nn.Linear(hud_bottleneck, embed_dim),
        )
        self.hud_skip_scale = nn.Parameter(torch.tensor(0.35))

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )

        # V-JEPA 2.1 multi-layer deep feature aggregation
        self.mid_norm = nn.LayerNorm(embed_dim)
        self.mid_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mid_gate = nn.Parameter(torch.full((1, 1, embed_dim), 0.15))

        self.token_out_norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.pooler = SpatialPreservingPooler(
            num_tokens=self.num_tokens,
            token_dim=embed_dim,
            summary_dim=summary_dim,
            bottleneck_dim=pool_bottleneck,
            norm_type=pool_norm,
        )

    def encode_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        x = obs * 2.0 - 1.0
        feat32 = self.stem32(x)  # [B, C1, 32, 32]
        feat16 = self.stem16(feat32)  # [B, C2, 16, 16]
        feat8 = self.stem8(feat16) + self.sprite_skip_scale.to(feat16.dtype) * self.sprite_max_skip(feat16)

        # Extract bottom 8x32 band of feat32 -> [B, C1, 2, 4, 8, 4] -> [B, 16, C1*16]
        c1 = feat32.shape[1]
        hud_band = feat32[:, :, 24:32, :].reshape(b, c1, 2, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(b, 16, c1 * 16)
        hud_tok = self.hud_subpatch_proj(hud_band) * self.hud_skip_scale.to(feat32.dtype)
        top_pad = hud_tok.new_zeros((b, 48, self.embed_dim))
        hud_residual = torch.cat([top_pad, hud_tok], dim=1)

        tokens = feat8.flatten(2).transpose(1, 2) + hud_residual + self.pos_embed
        mid_tokens = tokens
        for idx, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if idx == self.mid_block_idx:
                mid_tokens = tokens

        tokens = tokens + torch.tanh(self.mid_gate.to(tokens.dtype)) * self.mid_proj(self.mid_norm(mid_tokens))
        return self.token_out_norm(tokens)

    def pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.pooler(tokens)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.encode_tokens(obs)
        z = self.pool_tokens(tokens)
        return z, tokens


class DepthwiseConvNeXtBlock(nn.Module):
    """Lightweight 5x5 depthwise ConvNeXt block for wide neighbor-tile context on 8x8 Crafter grid."""

    def __init__(self, dim: int, expand_ratio: int = 2) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        hidden = dim * expand_ratio
        self.pw1 = nn.Linear(dim, hidden)
        self.pw2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x).permute(0, 2, 3, 1)  # [B, H, W, C]
        h = self.pw2(F.gelu(self.pw1(self.norm(h)))).permute(0, 3, 1, 2)
        return x + h


@ENCODERS.register("resnet_spatial")
class ResNetSpatialEncoder(nn.Module):
    """Fast translation-equivariant ResNet+ConvNeXt spatial encoder for 64x64 Crafter (8x8 = 64 tokens).

    Designed for rapid 0->300k from-scratch convergence while keeping exact drop-in compatibility
    with `ConvStemViTEncoder` (`encode_tokens -> [B, 64, 320]`, `pool_tokens -> [B, 384]`).
    """

    def __init__(
        self,
        embed_dim: int = 320,
        summary_dim: int = 384,
        channels: tuple[int, int, int] = (64, 128, 256),
        pool_bottleneck: int = 16,
        pool_norm: str = "layernorm",
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.embed_dim = embed_dim
        self.summary_dim = summary_dim
        self.num_tokens = 64

        self.backbone = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            ResConvBlock(c1, groups=8),
            # 32x32 -> 16x16
            nn.GroupNorm(8, c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            ResConvBlock(c2, groups=8),
            ResConvBlock(c2, groups=8),
            # 16x16 -> 8x8
            nn.GroupNorm(8, c2),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            ResConvBlock(c3, groups=8),
            ResConvBlock(c3, groups=8),
            # Channel projection + 5x5 wide tile-context ConvNeXt block
            nn.GroupNorm(8, c3),
            nn.GELU(),
            nn.Conv2d(c3, embed_dim, kernel_size=1, bias=True),
            DepthwiseConvNeXtBlock(embed_dim, expand_ratio=2),
        )
        self.token_out_norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.pooler = SpatialPreservingPooler(
            num_tokens=self.num_tokens,
            token_dim=embed_dim,
            summary_dim=summary_dim,
            bottleneck_dim=pool_bottleneck,
            norm_type=pool_norm,
        )

    def encode_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs * 2.0 - 1.0
        feat8 = self.backbone(x)  # [B, embed_dim, 8, 8]
        tokens = feat8.flatten(2).transpose(1, 2)  # [B, 64, embed_dim]
        return self.token_out_norm(tokens)

    def pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.pooler(tokens)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.encode_tokens(obs)
        z = self.pool_tokens(tokens)
        return z, tokens


