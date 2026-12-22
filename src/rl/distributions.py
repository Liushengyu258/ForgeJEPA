"""DreamerV3 / Dreamer-CDP Mathematical Primitives: Symlog Two-Hot, Unimix Categorical, RetNorm, Lambda Returns."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x).clamp(max=20.0))


class TwoHotSymlogHead(nn.Module):
    """DreamerV3 255-bin Symlog Two-Hot categorical regression head with zero-initialized output layer."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 2,
        num_bins: int = 255,
        low: float = -20.0,
        high: float = 20.0,
    ) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        self.low = float(low)
        self.high = float(high)
        self.register_buffer("bins", torch.linspace(self.low, self.high, self.num_bins, dtype=torch.float32))

        layers: list[nn.Module] = []
        d_prev = int(in_dim)
        for _ in range(num_layers):
            layers.extend([nn.Linear(d_prev, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()])
            d_prev = hidden_dim
        out_lin = nn.Linear(d_prev, self.num_bins)
        nn.init.zeros_(out_lin.weight)
        nn.init.zeros_(out_lin.bias)
        layers.append(out_lin)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_mean(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x).to(torch.float32)
        probs = F.softmax(logits, dim=-1)
        expected_sym = (probs * self.bins).sum(dim=-1)
        return symexp(expected_sym)

    def twohot_encode(self, target_real: torch.Tensor) -> torch.Tensor:
        y = symlog(target_real.to(torch.float32)).clamp(self.low, self.high)
        # Map [-20, 20] -> [0, num_bins - 1]
        pos = (y - self.low) / (self.high - self.low) * float(self.num_bins - 1)
        below = torch.floor(pos).to(torch.int64).clamp(0, self.num_bins - 1)
        above = (below + 1).clamp(0, self.num_bins - 1)
        w_above = pos - below.to(torch.float32)
        w_below = 1.0 - w_above

        oh_below = F.one_hot(below, num_classes=self.num_bins).to(torch.float32)
        oh_above = F.one_hot(above, num_classes=self.num_bins).to(torch.float32)
        return oh_below * w_below.unsqueeze(-1) + oh_above * w_above.unsqueeze(-1)

    def loss(self, x: torch.Tensor, target_real: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.forward(x).to(torch.float32)
        target_dist = self.twohot_encode(target_real.detach())
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -(target_dist * log_probs).sum(dim=-1)
        if weight is not None:
            return (ce * weight.to(torch.float32)).sum() / weight.to(torch.float32).sum().clamp(min=1.0)
        return ce.mean()


class RetNorm(nn.Module):
    """DreamerV3 EMA 5th-95th percentile return normalizer (`S = max(1.0, EMA(Per95 - Per05))`)."""

    def __init__(self, decay: float = 0.99, min_scale: float = 1.0) -> None:
        super().__init__()
        self.decay = float(decay)
        self.min_scale = float(min_scale)
        self.register_buffer("lo", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def update(self, returns: torch.Tensor) -> torch.Tensor:
        flat = returns.detach().to(torch.float32).reshape(-1)
        q_lo = torch.quantile(flat, 0.05)
        q_hi = torch.quantile(flat, 0.95)
        new_lo = torch.where(self.initialized, self.decay * self.lo + (1.0 - self.decay) * q_lo, q_lo)
        new_hi = torch.where(self.initialized, self.decay * self.hi + (1.0 - self.decay) * q_hi, q_hi)
        self.lo.copy_(new_lo)
        self.hi.copy_(new_hi)
        self.initialized.fill_(True)
        return torch.clamp(self.hi - self.lo, min=self.min_scale)

    def scale(self) -> torch.Tensor:
        return torch.clamp(self.hi - self.lo, min=self.min_scale)


def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    raw = F.softmax(logits.to(torch.float32), dim=-1)
    k = float(logits.shape[-1])
    return (1.0 - unimix) * raw + (unimix / k)


def compute_lambda_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    conts: torch.Tensor,
    bootstrap_value: torch.Tensor,
    gamma: float = 0.997,
    lam: float = 0.95,
) -> torch.Tensor:
    """Compute DreamerV3 lambda-returns along horizon dimension 0: `[H, B]`.

    - `rewards[t]`: reward received when transitioning `s_t -> s_{t+1}`
    - `conts[t]`: continuation probability `p(not done)` at `s_{t+1}`
    - `values[t]`: V(s_t), and `bootstrap_value`: V(s_H)
    """
    h_len = rewards.shape[0]
    next_vals = torch.cat([values[1:], bootstrap_value.unsqueeze(0)], dim=0)  # [H, B]
    ret = bootstrap_value
    returns: list[torch.Tensor] = [torch.empty_like(bootstrap_value)] * h_len
    for t in range(h_len - 1, -1, -1):
        disc = float(gamma) * conts[t]
        ret = rewards[t] + disc * ((1.0 - float(lam)) * next_vals[t] + float(lam) * ret)
        returns[t] = ret
    return torch.stack(returns, dim=0)
