"""Standardized World-Model Interface Contract between Models (src/) and Referee (eval/).

Every JEPA variant (Baseline Conv-ViT, VICReg/SIGReg, RNN/SSM Memory, H-JEPA, Stochastic Latent,
or Fused Core Model) MUST implement `JEPAWorldModel` so `eval/run_referee.py` can evaluate it
without modifying a single line of `eval/`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import torch
import torch.nn as nn


class JEPAWorldModel(nn.Module, ABC):
    """Abstract contract for Action-Conditioned JEPA World Models on Crafter (64x64x3, 17 actions)."""

    @property
    @abstractmethod
    def latent_dim(self) -> int:
        """Dimensionality D of the flat per-step summary embedding z_t in R^D used by probes/value heads."""

    @property
    def num_actions(self) -> int:
        return 17

    @abstractmethod
    def encode_observations(
        self,
        obs_seq: torch.Tensor,
        prev_actions: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any]:
        """Encode an observation sequence into per-step summary latents and recurrent/internal carry state.

        Args:
            obs_seq: Float tensor `[B, T, 3, 64, 64]` normalized to `[0.0, 1.0]`.
            prev_actions: Optional `int64` tensor `[B, T]` of actions taken prior to each frame
                (0 = noop when `t == 0`), useful for recurrent / SSM / memory world models.

        Returns:
            z_seq: Summary representation `[B, T, D]` (`float32` or `bfloat16`).
            carry_state: Arbitrary internal state at the final context step `T - 1` (e.g., spatial patch
                tokens `[B, N, C]`, memory slots, RNN/SSM hidden state) consumed by `imagine_step`.
        """

    @abstractmethod
    def imagine_step(
        self,
        carry_state: Any,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, Any]:
        """Predict one step forward in latent space WITHOUT pixel observations.

        Args:
            carry_state: Internal latent/memory state at step `t` (from `encode_observations` or prior `imagine_step`).
            action: Discrete action `int64` tensor `[B]` in `{0, ..., 16}` taken at step `t`.

        Returns:
            next_z: Predicted flat summary representation `[B, D]` at step `t + 1`.
            next_carry_state: Updated internal state at step `t + 1` for continued open-loop rollouts.
        """

    def imagine_rollout(
        self,
        obs_context: torch.Tensor,
        future_actions: torch.Tensor,
        context_prev_actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Closed-eyes multi-step latent rollout from real context frames + future action sequence.

        Args:
            obs_context: `[B, T_ctx, 3, 64, 64]` float in `[0, 1]`. (`T_ctx >= 1`).
            future_actions: `[B, H]` `int64` actions `a_{t}, ..., a_{t+H-1}`.
            context_prev_actions: Optional `[B, T_ctx]` `int64` past actions for memory warmup.

        Returns:
            z_hat_seq: `[B, H, D]` predicted future summary latents for steps `t+1, ..., t+H`.
        """
        _, state = self.encode_observations(obs_context, prev_actions=context_prev_actions)
        preds: list[torch.Tensor] = []
        for h in range(future_actions.shape[1]):
            z_next, state = self.imagine_step(state, future_actions[:, h])
            preds.append(z_next)
        return torch.stack(preds, dim=1)

    def init_online_state(self, batch_size: int, device: torch.device) -> Any:
        """Optional hook for stateful online gameplay (L3 rollout). Returns initial memory carry."""
        return None

    def observe_online_step(
        self,
        obs: torch.Tensor,
        prev_action: Optional[torch.Tensor],
        online_state: Any,
    ) -> tuple[torch.Tensor, Any]:
        """Process one live frame `[B, 3, 64, 64]` during online gameplay.

        Default implementation works out-of-the-box for stateless / Markov models by wrapping
        `encode_observations` on `T=1`. Memory/SSM models can override this to maintain O(1)
        incremental state across an entire 10,000-step Crafter episode.
        """
        pa = prev_action.unsqueeze(1) if prev_action is not None else None
        z_seq, carry = self.encode_observations(obs.unsqueeze(1), prev_actions=pa)
        return z_seq[:, -1, :], carry
