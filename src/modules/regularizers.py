"""Anti-Collapse & Variational Free Energy Regularizers (`none`, `var_hinge`, `vicreg`, `sigreg`, `tc_sigreg`, `lind_reg`).

Implements exact equations from:
- LeJEPA (`2511.08544`): Epps-Pulley 1D characteristic-function test with 17 trapezoidal knots on `[-5, 5]` and resampled unit slices.
- TC-LeWM (`2607.26924`): Temporally Centered SIGReg evaluated on local-window centered residuals `r_t = z_t - mean_W(z)`.
- LiND-JEPA (`2611.40543`): Subspace-specific `LinReg` (squared-hinge variance + off-diagonal correlation) on linear subspace + `TC-SIGReg`/`VICReg` on nonlinear subspace.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.registry import REGULARIZERS


def _epps_pulley_sigreg_2d(
    x: torch.Tensor,
    num_slices: int,
    t_grid: torch.Tensor,
    exp_f: torch.Tensor,
) -> torch.Tensor:
    """Exact Epps-Pulley trapezoidal quadrature on `x: [N, D]` (gradient scales as `1 / (N * D)`)."""
    xf = x.to(torch.float32)
    d = xf.shape[-1]
    dirs = F.normalize(torch.randn(d, num_slices, device=xf.device, dtype=torch.float32), dim=0)  # [D, M]
    proj = xf @ dirs  # [N, M]
    angles = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)  # [N, M, K]
    re_diff = angles.cos().mean(dim=0) - exp_f.view(1, -1)  # [M, K]
    im_diff = angles.sin().mean(dim=0)  # [M, K]
    integrand = (re_diff.square() + im_diff.square()) * exp_f.view(1, -1)  # [M, K]
    return torch.trapezoid(integrand, t_grid, dim=-1).mean()


@REGULARIZERS.register("none")
class ZeroRegularizer(nn.Module):
    """Pure EMA JEPA baseline with zero extra auxiliary regularizer."""

    needs_sequence: bool = False

    def forward(
        self, z: torch.Tensor, spatial_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zero = z.new_zeros((), dtype=torch.float32)
        return zero, {}


@REGULARIZERS.register("var_hinge")
class VarianceHingeRegularizer(nn.Module):
    """Lightweight batch-variance floor (per summary dim & per spatial patch) preventing collapse."""

    needs_sequence: bool = False

    def __init__(self, target_std: float = 0.75, weight: float = 1.0, token_weight: float = 0.5) -> None:
        super().__init__()
        self.target_std = float(target_std)
        self.weight = float(weight)
        self.token_weight = float(token_weight)

    def forward(
        self, z: torch.Tensor, spatial_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zf = z.reshape(-1, z.shape[-1]).to(torch.float32)
        std_z = torch.sqrt(zf.var(dim=0, unbiased=False) + 1e-4)
        var_z = F.relu(self.target_std - std_z).mean()
        loss = self.weight * var_z
        metrics: dict[str, torch.Tensor] = {"reg_var_z": var_z.detach()}

        if spatial_tokens is not None and self.token_weight > 0.0:
            tf = spatial_tokens.reshape(-1, spatial_tokens.shape[-2], spatial_tokens.shape[-1]).to(torch.float32)
            std_tok = torch.sqrt(tf.var(dim=0, unbiased=False) + 1e-4)
            var_tok = F.relu(0.60 - std_tok).mean()
            loss = loss + self.token_weight * var_tok
            metrics["reg_var_tok"] = var_tok.detach()

        return loss, metrics


@REGULARIZERS.register("vicreg")
class VICRegRegularizer(nn.Module):
    """Variance + Off-Diagonal Covariance Regularizer (Bardes et al., 2022) + Per-Patch Spatial Variance."""

    needs_sequence: bool = False

    def __init__(
        self,
        var_weight: float = 2.5,
        cov_weight: float = 1.0,
        target_std: float = 0.75,
        token_var_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.target_std = float(target_std)
        self.token_var_weight = float(token_var_weight)

    def forward(
        self, z: torch.Tensor, spatial_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zf = z.reshape(-1, z.shape[-1]).to(torch.float32)
        n, d = zf.shape
        zc = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(self.target_std - std).mean()

        cov = (zc.T @ zc) / max(1, n - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.square().sum() / d

        total = self.var_weight * var_loss + self.cov_weight * cov_loss
        metrics: dict[str, torch.Tensor] = {
            "reg_var": var_loss.detach(),
            "reg_cov": cov_loss.detach(),
        }

        if spatial_tokens is not None and self.token_var_weight > 0.0:
            tf = spatial_tokens.reshape(-1, spatial_tokens.shape[-2], spatial_tokens.shape[-1]).to(torch.float32)
            std_tok = torch.sqrt(tf.var(dim=0, unbiased=False) + 1e-4)
            var_tok = F.relu(0.60 - std_tok).mean()
            total = total + self.token_var_weight * var_tok
            metrics["reg_var_tok"] = var_tok.detach()

        return total, metrics


@REGULARIZERS.register("sigreg")
class SIGRegRegularizer(nn.Module):
    """Exact Epps-Pulley Sketched Isotropic Gaussian Regularizer (`2511.08544` / `2603.19312`)."""

    needs_sequence: bool = False

    def __init__(
        self,
        num_slices: int = 1024,
        weight: float = 1.5,
        num_knots: int = 17,
        t_max: float = 5.0,
        token_var_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        self.weight = float(weight)
        self.token_var_weight = float(token_var_weight)
        t_grid = torch.linspace(-float(t_max), float(t_max), int(num_knots))
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("exp_f", torch.exp(-0.5 * t_grid.square()))

    def forward(
        self, z: torch.Tensor, spatial_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zf = z.reshape(-1, z.shape[-1]).to(torch.float32)
        ep_stat = _epps_pulley_sigreg_2d(zf, self.num_slices, self.t_grid, self.exp_f)
        loss = self.weight * ep_stat
        metrics: dict[str, torch.Tensor] = {"reg_sig": ep_stat.detach()}

        if spatial_tokens is not None and self.token_var_weight > 0.0:
            tf = spatial_tokens.reshape(-1, spatial_tokens.shape[-2], spatial_tokens.shape[-1]).to(torch.float32)
            std_tok = torch.sqrt(tf.var(dim=0, unbiased=False) + 1e-4)
            var_tok = F.relu(0.60 - std_tok).mean()
            loss = loss + self.token_var_weight * var_tok
            metrics["reg_var_tok"] = var_tok.detach()

        return loss, metrics


@REGULARIZERS.register("tc_sigreg")
class TemporallyCenteredSIGRegRegularizer(nn.Module):
    """Temporally Centered SIGReg (`2607.26924`): prevents static map background from starving dynamic HUD/entity variance.

    Given `z: [B, T, D]` (`T >= 2`), decomposes `z_t = z_bar + r_t` over window `W` and applies
    Epps-Pulley SIGReg to the dynamic residuals `r_t` independently at each step across batch `B`.
    """

    needs_sequence: bool = True

    def __init__(
        self,
        num_slices: int = 1024,
        weight: float = 1.5,
        persistent_weight: float = 0.0,
        window_size: int = 4,
        num_knots: int = 17,
        t_max: float = 5.0,
        token_var_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        self.weight = float(weight)
        self.persistent_weight = float(persistent_weight)
        self.window_size = int(window_size)
        self.token_var_weight = float(token_var_weight)
        t_grid = torch.linspace(-float(t_max), float(t_max), int(num_knots))
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("exp_f", torch.exp(-0.5 * t_grid.square()))

    def forward(
        self, z: torch.Tensor, spatial_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert z.ndim == 3, f"tc_sigreg expects sequence z of shape [B, T, D], got {z.shape}"
        zf = z.to(torch.float32)
        b, t_len, d = zf.shape
        w = min(self.window_size, t_len)
        z_win = zf[:, :w, :]  # [B, W, D]
        z_bar = z_win.mean(dim=1, keepdim=True)  # [B, 1, D]
        residuals = z_win - z_bar  # [B, W, D]

        # Rescale residual by sqrt(W / (W - 1)) so if z_t were i.i.d. N(0, I), r_t also has unit variance 1.0
        scale = (w / max(1.0, float(w - 1))) ** 0.5
        r_scaled = residuals * scale

        # Evaluate Epps-Pulley independently at each temporal position s in 0..W-1 across batch B (vectorized!)
        dirs = F.normalize(torch.randn(d, self.num_slices, device=zf.device, dtype=torch.float32), dim=0)  # [D, M]
        proj = torch.matmul(r_scaled, dirs)  # [B, W, M]
        angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, 1, -1)  # [B, W, M, K]
        re_diff = angles.cos().mean(dim=0) - self.exp_f.view(1, 1, -1)  # [W, M, K]
        im_diff = angles.sin().mean(dim=0)  # [W, M, K]
        integrand = (re_diff.square() + im_diff.square()) * self.exp_f.view(1, 1, -1)  # [W, M, K]
        ep_res = torch.trapezoid(integrand, self.t_grid, dim=-1).mean()

        loss = self.weight * ep_res
        var_pers = z_bar.squeeze(1).var(dim=0, unbiased=False).mean()
        var_res = residuals.reshape(b * w, d).var(dim=0, unbiased=False).mean()
        pers_share = var_pers / (var_pers + var_res + 1e-8)

        metrics: dict[str, torch.Tensor] = {
            "reg_tc_sig": ep_res.detach(),
            "pers_var_share": pers_share.detach(),
        }

        if self.persistent_weight > 0.0:
            ep_pers = _epps_pulley_sigreg_2d(z_bar.squeeze(1), self.num_slices // 2, self.t_grid, self.exp_f)
            loss = loss + self.persistent_weight * ep_pers

        if spatial_tokens is not None and self.token_var_weight > 0.0:
            tf = spatial_tokens.reshape(-1, spatial_tokens.shape[-2], spatial_tokens.shape[-1]).to(torch.float32)
            std_tok = torch.sqrt(tf.var(dim=0, unbiased=False) + 1e-4)
            var_tok = F.relu(0.60 - std_tok).mean()
            loss = loss + self.token_var_weight * var_tok
            metrics["reg_var_tok"] = var_tok.detach()

        return loss, metrics


@REGULARIZERS.register("lind_reg")
class LiNDSubspaceRegularizer(nn.Module):
    """Subspace-Specific Regularizer (`2611.40543`): LinReg on `z_lin` (NO SIGReg!) + VICReg/TC-SIGReg on `z_nlin`."""

    needs_sequence: bool = True

    def __init__(
        self,
        linear_dim: int = 64,
        lin_var_weight: float = 0.5,
        lin_corr_weight: float = 0.1,
        nlin_var_weight: float = 1.0,
        nlin_cov_weight: float = 0.25,
        token_var_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.linear_dim = int(linear_dim)
        self.lin_var_weight = float(lin_var_weight)
        self.lin_corr_weight = float(lin_corr_weight)
        self.nlin_var_weight = float(nlin_var_weight)
        self.nlin_cov_weight = float(nlin_cov_weight)
        self.token_var_weight = float(token_var_weight)

    def forward(
        self, z: torch.Tensor, spatial_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zf = z.reshape(-1, z.shape[-1]).to(torch.float32)
        n = zf.shape[0]
        z_lin = zf[:, : self.linear_dim]
        z_nlin = zf[:, self.linear_dim :]

        # 1. LinReg on z_lin: squared hinge variance (gamma=1.0) + standardized off-diagonal correlation
        zc_lin = z_lin - z_lin.mean(dim=0, keepdim=True)
        std_lin = torch.sqrt(zc_lin.var(dim=0, unbiased=False) + 1e-4)
        lin_var_loss = F.relu(1.0 - std_lin).square().mean()

        znorm_lin = zc_lin / std_lin.unsqueeze(0)
        corr_lin = (znorm_lin.T @ znorm_lin) / max(1, n - 1)
        off_corr_lin = corr_lin - torch.diag(torch.diag(corr_lin))
        lin_corr_loss = off_corr_lin.square().sum() / max(1, self.linear_dim * (self.linear_dim - 1))

        # 2. VICReg on z_nlin
        d_nl = z_nlin.shape[-1]
        zc_nl = z_nlin - z_nlin.mean(dim=0, keepdim=True)
        std_nl = torch.sqrt(zc_nl.var(dim=0, unbiased=False) + 1e-4)
        nl_var_loss = F.relu(0.75 - std_nl).mean()
        cov_nl = (zc_nl.T @ zc_nl) / max(1, n - 1)
        off_cov_nl = cov_nl - torch.diag(torch.diag(cov_nl))
        nl_cov_loss = off_cov_nl.square().sum() / d_nl

        total = (
            self.lin_var_weight * lin_var_loss
            + self.lin_corr_weight * lin_corr_loss
            + self.nlin_var_weight * nl_var_loss
            + self.nlin_cov_weight * nl_cov_loss
        )
        metrics: dict[str, torch.Tensor] = {
            "reg_lin_var": lin_var_loss.detach(),
            "reg_lin_corr": lin_corr_loss.detach(),
            "reg_nl_cov": nl_cov_loss.detach(),
        }

        if spatial_tokens is not None and self.token_var_weight > 0.0:
            tf = spatial_tokens.reshape(-1, spatial_tokens.shape[-2], spatial_tokens.shape[-1]).to(torch.float32)
            std_tok = torch.sqrt(tf.var(dim=0, unbiased=False) + 1e-4)
            var_tok = F.relu(0.60 - std_tok).mean()
            total = total + self.token_var_weight * var_tok

        return total, metrics


@REGULARIZERS.register("tc_vicreg")
class StatelessTemporalResidualVICReg(nn.Module):
    """Stateless Temporal-Residual VICReg + Spatial Patch Decorrelation (`TC-LeWM 2607.26924` + `SACReg 2609.35288`).

    Fixes the stateful `BatchNorm1d` rollout-stats pollution discovered in `fs003a_tc_sigreg_ema`:
    1. Keeps stateless `LayerNorm(elementwise_affine=False)` in `pool_tokens` so multi-step rollout stats never drift.
    2. Applies standard `VICReg` across all `D` summary dims (`EffRank > 360/384`), PLUS a dedicated
       within-episode Temporal-Velocity Variance & Correlation penalty on `dz_t = z_{t+1} - z_t` over the dynamic half
       (`dynamic_dims = D // 2`) so static procedural terrain cannot starve dynamic entity/HUD channels.
    3. Adds `SACReg` spatial-patch cosine decorrelation across the `8x8` spatial tokens so patches stay distinct.
    """

    needs_sequence: bool = True
    min_online_frames: int = 2

    def __init__(
        self,
        var_weight: float = 1.0,
        cov_weight: float = 0.25,
        target_std: float = 0.75,
        vel_var_weight: float = 1.2,
        vel_corr_weight: float = 0.15,
        target_vel_std: float = 0.28,
        dynamic_fraction: float = 0.5,
        token_var_weight: float = 0.5,
        patch_decorr_weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.target_std = float(target_std)
        self.vel_var_weight = float(vel_var_weight)
        self.vel_corr_weight = float(vel_corr_weight)
        self.target_vel_std = float(target_vel_std)
        self.dynamic_fraction = float(dynamic_fraction)
        self.token_var_weight = float(token_var_weight)
        self.patch_decorr_weight = float(patch_decorr_weight)

    def forward(
        self, z: torch.Tensor, spatial_tokens: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert z.ndim == 3 and z.shape[1] >= 2, f"tc_vicreg expects [B, T>=2, D], got {z.shape}"
        zf = z.to(torch.float32)
        b, t_len, d = zf.shape

        # 1. Global full-space VICReg on z[:, 0]
        z0 = zf[:, 0, :]
        z0c = z0 - z0.mean(dim=0, keepdim=True)
        std0 = torch.sqrt(z0c.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(self.target_std - std0).mean()
        cov0 = (z0c.T @ z0c) / max(1, b - 1)
        off0 = cov0 - torch.diag(torch.diag(cov0))
        cov_loss = off0.square().sum() / d

        # 2. Temporal-velocity variance & correlation on dynamic subspace dz = z_{t+1} - z_t
        d_dyn = max(16, int(round(d * self.dynamic_fraction)))
        dz = (zf[:, 1:, :d_dyn] - zf[:, :-1, :d_dyn]).reshape(-1, d_dyn)
        n_dz = dz.shape[0]
        dzc = dz - dz.mean(dim=0, keepdim=True)
        std_vel = torch.sqrt(dzc.var(dim=0, unbiased=False) + 1e-5)
        vel_var_loss = F.relu(self.target_vel_std - std_vel).mean()

        dz_norm = dzc / std_vel.unsqueeze(0)
        corr_vel = (dz_norm.T @ dz_norm) / max(1, n_dz - 1)
        off_vel = corr_vel - torch.diag(torch.diag(corr_vel))
        vel_corr_loss = off_vel.square().sum() / max(1, d_dyn * (d_dyn - 1))

        total = (
            self.var_weight * var_loss
            + self.cov_weight * cov_loss
            + self.vel_var_weight * vel_var_loss
            + self.vel_corr_weight * vel_corr_loss
        )
        metrics: dict[str, torch.Tensor] = {
            "reg_var": var_loss.detach(),
            "reg_cov": cov_loss.detach(),
            "reg_vel_var": vel_var_loss.detach(),
            "reg_vel_std": std_vel.mean().detach(),
        }

        if spatial_tokens is not None:
            tf = spatial_tokens.reshape(-1, spatial_tokens.shape[-2], spatial_tokens.shape[-1]).to(torch.float32)
            if self.token_var_weight > 0.0:
                std_tok = torch.sqrt(tf.var(dim=0, unbiased=False) + 1e-4)
                var_tok = F.relu(0.60 - std_tok).mean()
                total = total + self.token_var_weight * var_tok
            if self.patch_decorr_weight > 0.0:
                n_tok = tf.shape[1]
                tn = F.normalize(tf - tf.mean(dim=1, keepdim=True), dim=-1)
                gram = torch.matmul(tn, tn.transpose(1, 2))  # [B, N, N]
                eye = torch.eye(n_tok, device=tf.device, dtype=torch.float32).unsqueeze(0)
                patch_decorr = ((gram - eye * gram).square().sum(dim=(-1, -2)) / max(1, n_tok * (n_tok - 1))).mean()
                total = total + self.patch_decorr_weight * patch_decorr
                metrics["reg_patch_decorr"] = patch_decorr.detach()

        return total, metrics

