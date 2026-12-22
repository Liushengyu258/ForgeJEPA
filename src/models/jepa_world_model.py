"""Modular Action-Conditioned JEPA World Model implementing `JEPAWorldModel` contract."""

from __future__ import annotations

import copy
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.interfaces import JEPAWorldModel
from src.modules import (
    AUXILIARIES,
    ENCODERS,
    MEMORIES,
    PREDICTORS,
    REGULARIZERS,
    STOCHASTIC_MODULES,
)


class ConfigurableJEPAWorldModel(JEPAWorldModel):
    """Composable 6-slot JEPA World Model (`encoder` + `memory` + `predictor` + `stochastic` + `regularizer` + `auxiliary`)."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        regularizer: nn.Module,
        memory_mod: nn.Module,
        stochastic_mod: nn.Module,
        auxiliary_mod: Optional[nn.Module] = None,
        use_ema: bool = True,
        token_loss_weight: float = 1.0,
        summary_loss_weight: float = 1.0,
        rollout_step_decay: float = 0.9,
        drift_recovery_weight: float = 0.0,
        detach_prefix_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.regularizer = regularizer
        self.memory_mod = memory_mod
        self.stochastic_mod = stochastic_mod
        self.auxiliary_mod = auxiliary_mod if auxiliary_mod is not None else AUXILIARIES.build("none")

        self.use_ema = bool(use_ema)
        self.token_loss_weight = float(token_loss_weight)
        self.summary_loss_weight = float(summary_loss_weight)
        self.rollout_step_decay = float(rollout_step_decay)
        self.drift_recovery_weight = float(drift_recovery_weight)
        self.detach_prefix_encoder = bool(detach_prefix_encoder)

        if self.use_ema:
            self.target_encoder: Optional[nn.Module] = copy.deepcopy(self.encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
        else:
            self.target_encoder = None

    @property
    def latent_dim(self) -> int:
        return int(self.encoder.summary_dim)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        if not self.use_ema or self.target_encoder is None:
            return
        for p_online, p_target in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_target.data.mul_(momentum).add_(p_online.data, alpha=1.0 - momentum)
        for b_online, b_target in zip(self.encoder.buffers(), self.target_encoder.buffers()):
            if b_online.dtype.is_floating_point:
                b_target.data.copy_(b_online.data)

    def _make_carry(
        self,
        tokens: torch.Tensor,
        mem_state: Any,
        prev_tokens: Optional[torch.Tensor] = None,
        anchor_tokens: Optional[torch.Tensor] = None,
        act_hist: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        b = tokens.shape[0]
        is_parallel = bool(getattr(self.predictor, "supports_parallel_rollout", False))
        return {
            "tokens": tokens,
            "prev_tokens": prev_tokens,
            "anchor": (anchor_tokens if anchor_tokens is not None else tokens) if is_parallel else None,
            "act_hist": (
                act_hist
                if act_hist is not None
                else torch.empty((b, 0), dtype=torch.int64, device=tokens.device)
            )
            if is_parallel
            else None,
            "mem": mem_state,
        }

    def encode_observations(
        self,
        obs_seq: torch.Tensor,
        prev_actions: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any]:
        """Encode `[B, T, 3, 64, 64]` -> `(z_seq [B, T, D], carry_state)`."""
        b, t, c, h, w = obs_seq.shape
        tokens_flat = self.encoder.encode_tokens(obs_seq.reshape(b * t, c, h, w))
        tokens_bt = tokens_flat.reshape(b, t, tokens_flat.shape[1], tokens_flat.shape[2])

        mem_state = self.memory_mod.init_state(b, obs_seq.device)
        z_steps: list[torch.Tensor] = []
        prev_tok: Optional[torch.Tensor] = None
        last_tokens = tokens_bt[:, -1]

        for step_idx in range(t):
            pa = prev_actions[:, step_idx] if prev_actions is not None else None
            tok_t, mem_state = self.memory_mod.step(tokens_bt[:, step_idx], pa, mem_state)
            z_steps.append(self.encoder.pool_tokens(tok_t))
            if step_idx == t - 2:
                prev_tok = tok_t
            last_tokens = tok_t

        z_seq = torch.stack(z_steps, dim=1)
        return z_seq, self._make_carry(last_tokens, mem_state, prev_tokens=prev_tok)

    def imagine_step(
        self,
        carry_state: Any,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, Any]:
        """Predict 1 step forward in latent space without pixels."""
        curr_tokens = carry_state["tokens"]
        prev_tokens = carry_state.get("prev_tokens")
        mem_state = carry_state["mem"]

        if getattr(self.predictor, "supports_parallel_rollout", False) and carry_state.get("anchor") is not None:
            anchor = carry_state["anchor"]
            act_hist = torch.cat([carry_state["act_hist"], action.unsqueeze(1)], dim=1)
            max_chunk = int(getattr(self.predictor, "chunk_horizon", 5))
            if act_hist.shape[1] > max_chunk:
                anchor = curr_tokens
                act_hist = action.unsqueeze(1)
            pred_tokens = self.predictor.predict_multi_horizon(anchor, act_hist)[:, -1, :, :]
            pred_tokens = self.stochastic_mod.sample_prior(pred_tokens)
            pred_tokens, next_mem = self.memory_mod.step(pred_tokens, action, mem_state)
            next_z = self.encoder.pool_tokens(pred_tokens)
            return next_z, self._make_carry(
                pred_tokens,
                next_mem,
                prev_tokens=curr_tokens,
                anchor_tokens=anchor,
                act_hist=act_hist,
            )

        pred_tokens = self.predictor(curr_tokens, action, prev_tokens=prev_tokens)
        pred_tokens = self.stochastic_mod.sample_prior(pred_tokens)
        pred_tokens, next_mem = self.memory_mod.step(pred_tokens, action, mem_state)
        next_z = self.encoder.pool_tokens(pred_tokens)
        return next_z, self._make_carry(pred_tokens, next_mem, prev_tokens=curr_tokens)

    def imagine_rollout(
        self,
        obs_context: torch.Tensor,
        future_actions: torch.Tensor,
        context_prev_actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast parallel chunked action-prefix rollout when supported (no untrained prefix extrapolation), else step loop."""
        _, carry = self.encode_observations(obs_context, prev_actions=context_prev_actions)
        if getattr(self.predictor, "supports_parallel_rollout", False):
            max_chunk = int(getattr(self.predictor, "chunk_horizon", 5))
            total_h = future_actions.shape[1]
            anchor_tok = carry["tokens"]
            mem_state = carry["mem"]
            z_preds: list[torch.Tensor] = []
            for start_h in range(0, total_h, max_chunk):
                end_h = min(total_h, start_h + max_chunk)
                act_chunk = future_actions[:, start_h:end_h]
                pred_tok_seq = self.predictor.predict_multi_horizon(anchor_tok, act_chunk)
                last_tok = anchor_tok
                for sub_h in range(act_chunk.shape[1]):
                    tok_h = self.stochastic_mod.sample_prior(pred_tok_seq[:, sub_h])
                    tok_h, mem_state = self.memory_mod.step(tok_h, act_chunk[:, sub_h], mem_state)
                    z_preds.append(self.encoder.pool_tokens(tok_h))
                    last_tok = tok_h
                anchor_tok = last_tok
            return torch.stack(z_preds, dim=1)

        preds: list[torch.Tensor] = []
        for h in range(future_actions.shape[1]):
            z_next, carry = self.imagine_step(carry, future_actions[:, h])
            preds.append(z_next)
        return torch.stack(preds, dim=1)

    def init_online_state(self, batch_size: int, device: torch.device) -> Any:
        return {"tokens": None, "prev_tokens": None, "mem": self.memory_mod.init_state(batch_size, device)}

    def observe_online_step(
        self,
        obs: torch.Tensor,
        prev_action: Optional[torch.Tensor],
        online_state: Any,
    ) -> tuple[torch.Tensor, Any]:
        mem_prev = online_state["mem"] if isinstance(online_state, dict) else None
        prev_tok = online_state.get("tokens") if isinstance(online_state, dict) else None
        tok = self.encoder.encode_tokens(obs)
        tok, mem_next = self.memory_mod.step(tok, prev_action, mem_prev)
        z = self.encoder.pool_tokens(tok)
        return z, self._make_carry(tok, mem_next, prev_tokens=prev_tok)

    def compute_pretrain_loss(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
        context_len: int = 1,
        reward_seq: Optional[torch.Tensor] = None,
        done_seq: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-step Action-Conditioned JEPA pretraining loss (100% torch.compile graph-break-free)."""
        b, total_t, c, h_img, w_img = obs_seq.shape
        horizon = total_t - context_len
        assert horizon >= 1, f"Sequence length {total_t} must exceed context_len {context_len}"

        zeros = torch.zeros((b, 1), dtype=action_seq.dtype, device=action_seq.device)
        prev_actions_all = torch.cat([zeros, action_seq[:, :-1]], dim=1)

        need_full_online = not self.use_ema
        reg_min_frames = (
            int(getattr(self.regularizer, "min_online_frames", total_t))
            if bool(getattr(self.regularizer, "needs_sequence", False))
            else 0
        )
        aux_min_frames = (
            int(getattr(self.auxiliary_mod, "min_online_frames", total_t))
            if bool(getattr(self.auxiliary_mod, "needs_sequence", False))
            else 0
        )
        online_t = total_t if need_full_online else min(total_t, max(context_len, reg_min_frames, aux_min_frames))

        # 1. Online Encoding (supports EMERALD-style no-grad ViT prefix + full-BPTT memory when detach_prefix_encoder=True)
        if self.detach_prefix_encoder and context_len > 1 and not need_full_online:
            n_det = context_len - 1
            with torch.no_grad():
                tok_pre_flat = self.encoder.encode_tokens(obs_seq[:, :n_det].reshape(b * n_det, c, h_img, w_img))
            tok_pre_bt = tok_pre_flat.reshape(b, n_det, tok_pre_flat.shape[1], tok_pre_flat.shape[2])
            n_grad = online_t - n_det
            tok_grd_flat = self.encoder.encode_tokens(
                obs_seq[:, n_det:online_t].reshape(b * n_grad, c, h_img, w_img)
            )
            tok_grd_bt = tok_grd_flat.reshape(b, n_grad, tok_grd_flat.shape[1], tok_grd_flat.shape[2])
            tok_sub_bt = torch.cat([tok_pre_bt, tok_grd_bt], dim=1)
        else:
            tok_sub_flat = self.encoder.encode_tokens(obs_seq[:, :online_t].reshape(b * online_t, c, h_img, w_img))
            tok_sub_bt = tok_sub_flat.reshape(b, online_t, tok_sub_flat.shape[1], tok_sub_flat.shape[2])

        mem_run = self.memory_mod.init_state(b, obs_seq.device)
        z_all_list: list[torch.Tensor] = []
        tok_mem_list: list[torch.Tensor] = []
        ctx_mem_snapshot: Any = None
        for s_idx in range(online_t):
            t_s, mem_run = self.memory_mod.step(tok_sub_bt[:, s_idx], prev_actions_all[:, s_idx], mem_run)
            tok_mem_list.append(t_s)
            z_all_list.append(self.encoder.pool_tokens(t_s))
            if s_idx == context_len - 1:
                ctx_mem_snapshot = mem_run
        tokens_online_all = torch.stack(tok_mem_list, dim=1)  # [B, online_t, N, C]
        z_online_all = torch.stack(z_all_list, dim=1)  # [B, online_t, D]
        curr_tok = tokens_online_all[:, context_len - 1]
        prev_tok_ctx = tokens_online_all[:, context_len - 2] if context_len >= 2 else None
        mem_state = ctx_mem_snapshot
        z_curr = z_online_all[:, context_len - 1]

        # 2. Target Future Encoding
        if self.use_ema and self.target_encoder is not None:
            obs_fut_flat = obs_seq[:, context_len:].reshape(b * horizon, c, h_img, w_img)
            with torch.no_grad():
                targ_tok_flat = self.target_encoder.encode_tokens(obs_fut_flat)
                targ_z_flat = self.target_encoder.pool_tokens(targ_tok_flat)
            targ_tokens = targ_tok_flat.reshape(b, horizon, targ_tok_flat.shape[1], targ_tok_flat.shape[2])
            targ_z = targ_z_flat.reshape(b, horizon, -1)
        else:
            targ_tokens = tokens_online_all[:, context_len:]
            targ_z = z_online_all[:, context_len:]

        # 3. Multi-Step Prediction (Parallel Action-Prefix OR Autoregressive Rollout)
        step_weights = [self.rollout_step_decay**step_h for step_h in range(horizon)]
        w_sum = sum(step_weights)

        tok_loss_acc = obs_seq.new_zeros((), dtype=torch.float32)
        sum_loss_acc = obs_seq.new_zeros((), dtype=torch.float32)
        stoch_loss_acc = obs_seq.new_zeros((), dtype=torch.float32)
        step1_tok_l1 = obs_seq.new_zeros((), dtype=torch.float32)
        stepH_tok_l1 = obs_seq.new_zeros((), dtype=torch.float32)

        fut_actions = action_seq[:, context_len - 1 : context_len - 1 + horizon]
        fut_rewards = (
            reward_seq[:, context_len - 1 : context_len - 1 + horizon] if reward_seq is not None else None
        )
        fut_dones = (
            done_seq[:, context_len - 1 : context_len - 1 + horizon] if done_seq is not None else None
        )
        ar_pred_history: list[torch.Tensor] = []
        pred_z_history: list[torch.Tensor] = []

        if getattr(self.predictor, "supports_parallel_rollout", False):
            par_tokens = self.predictor.predict_multi_horizon(curr_tok, fut_actions)  # [B, H, N, C]
            for step_h in range(horizon):
                p_tok, kl_loss, _ = self.stochastic_mod.forward_train(par_tokens[:, step_h], targ_tokens[:, step_h])
                p_tok, mem_state = self.memory_mod.step(p_tok, fut_actions[:, step_h], mem_state)
                ar_pred_history.append(p_tok)
                pred_z = self.encoder.pool_tokens(p_tok)
                pred_z_history.append(pred_z)

                w_h = step_weights[step_h] / w_sum
                l_tok = F.smooth_l1_loss(p_tok.to(torch.float32), targ_tokens[:, step_h].to(torch.float32), beta=0.1)
                l_sum = F.smooth_l1_loss(pred_z.to(torch.float32), targ_z[:, step_h].to(torch.float32), beta=0.1)

                tok_loss_acc = tok_loss_acc + w_h * l_tok
                sum_loss_acc = sum_loss_acc + w_h * l_sum
                stoch_loss_acc = stoch_loss_acc + w_h * kl_loss.to(torch.float32)
                if step_h == 0:
                    step1_tok_l1 = l_tok.detach()
                if step_h == horizon - 1:
                    stepH_tok_l1 = l_tok.detach()
        else:
            pred_tok = curr_tok
            prev_tok_run = prev_tok_ctx
            for step_h in range(horizon):
                act_h = fut_actions[:, step_h]
                next_pred_tok = self.predictor(pred_tok, act_h, prev_tokens=prev_tok_run)
                next_pred_tok, kl_loss, _ = self.stochastic_mod.forward_train(next_pred_tok, targ_tokens[:, step_h])
                next_pred_tok, mem_state = self.memory_mod.step(next_pred_tok, act_h, mem_state)

                prev_tok_run = pred_tok
                pred_tok = next_pred_tok
                ar_pred_history.append(pred_tok)
                pred_z = self.encoder.pool_tokens(pred_tok)
                pred_z_history.append(pred_z)

                w_h = step_weights[step_h] / w_sum
                l_tok = F.smooth_l1_loss(pred_tok.to(torch.float32), targ_tokens[:, step_h].to(torch.float32), beta=0.1)
                l_sum = F.smooth_l1_loss(pred_z.to(torch.float32), targ_z[:, step_h].to(torch.float32), beta=0.1)

                tok_loss_acc = tok_loss_acc + w_h * l_tok
                sum_loss_acc = sum_loss_acc + w_h * l_sum
                stoch_loss_acc = stoch_loss_acc + w_h * kl_loss.to(torch.float32)
                if step_h == 0:
                    step1_tok_l1 = l_tok.detach()
                if step_h == horizon - 1:
                    stepH_tok_l1 = l_tok.detach()

        # 4. Optional Self-Conditioned Drift Recovery Loss (`Drift-JEPA 2612.22331`, zero inference overhead!)
        drift_loss = obs_seq.new_zeros((), dtype=torch.float32)
        if self.drift_recovery_weight > 0.0 and horizon >= 3:
            # Take detached step h=2 drifted rollout state, emphasize top-25% high-drift tokens, recover h=3 clean state
            h_src = horizon - 2
            drifted_src = ar_pred_history[h_src].detach()  # [B, N, C]
            clean_src = targ_tokens[:, h_src].detach()
            tok_err = (drifted_src - clean_src).to(torch.float32).square().mean(dim=-1)  # [B, N]
            k_top = max(1, drifted_src.shape[1] // 4)
            topk_idx = tok_err.topk(k=k_top, dim=-1).indices  # [B, K]
            mask = torch.zeros_like(tok_err)
            mask.scatter_(1, topk_idx, 1.0)
            noise = torch.randn_like(drifted_src) * 0.15
            corrupted = drifted_src + mask.unsqueeze(-1).to(drifted_src.dtype) * (
                0.5 * (drifted_src - clean_src) + noise
            )
            recovered = self.predictor(corrupted, fut_actions[:, h_src + 1])
            rec_z = self.encoder.pool_tokens(recovered)
            drift_loss = self.drift_recovery_weight * (
                F.smooth_l1_loss(recovered.to(torch.float32), targ_tokens[:, h_src + 1].to(torch.float32), beta=0.1)
                + 0.5 * F.smooth_l1_loss(rec_z.to(torch.float32), targ_z[:, h_src + 1].to(torch.float32), beta=0.1)
            )

        # 5. Anti-Collapse Regularizer & Training-Only Auxiliary Shaping Heads
        pred_z_seq = torch.stack(pred_z_history, dim=1)
        reg_input = z_online_all if getattr(self.regularizer, "needs_sequence", False) else z_curr
        reg_loss, reg_metrics = self.regularizer(reg_input, spatial_tokens=curr_tok)
        aux_loss, aux_metrics = self.auxiliary_mod(
            z_online_all,
            tokens_online_all,
            action_seq[:, : z_online_all.shape[1]],
            z_target_fut=targ_z,
            pred_z_seq=pred_z_seq,
            fut_actions=fut_actions,
            fut_rewards=fut_rewards,
            fut_dones=fut_dones,
            context_len=context_len,
        )

        total_loss = (
            self.token_loss_weight * tok_loss_acc
            + self.summary_loss_weight * sum_loss_acc
            + stoch_loss_acc
            + drift_loss
            + reg_loss.to(torch.float32)
            + aux_loss.to(torch.float32)
        )

        metrics: dict[str, torch.Tensor] = {
            "loss_total": total_loss.detach(),
            "loss_token": tok_loss_acc.detach(),
            "loss_summary": sum_loss_acc.detach(),
            "tok_l1_h1": step1_tok_l1,
            f"tok_l1_h{horizon}": stepH_tok_l1,
        } | reg_metrics | aux_metrics
        if self.drift_recovery_weight > 0.0:
            metrics["loss_drift_rec"] = drift_loss.detach()
        return total_loss, metrics


def build_world_model_from_config(model_cfg: dict[str, Any]) -> ConfigurableJEPAWorldModel:
    enc_cfg = dict(model_cfg["encoder"])
    enc_type = enc_cfg.pop("type")
    encoder = ENCODERS.build(enc_type, **enc_cfg)

    pred_cfg = dict(model_cfg["predictor"])
    pred_type = pred_cfg.pop("type")
    predictor = PREDICTORS.build(pred_type, **pred_cfg)

    reg_cfg = dict(model_cfg.get("regularizer", {"type": "var_hinge"}))
    reg_type = reg_cfg.pop("type")
    regularizer = REGULARIZERS.build(reg_type, **reg_cfg)

    mem_cfg = dict(model_cfg.get("memory", {"type": "identity"}))
    mem_type = mem_cfg.pop("type")
    memory_mod = MEMORIES.build(mem_type, **mem_cfg)

    stoch_cfg = dict(model_cfg.get("stochastic", {"type": "deterministic"}))
    stoch_type = stoch_cfg.pop("type")
    stochastic_mod = STOCHASTIC_MODULES.build(stoch_type, **stoch_cfg)

    aux_cfg = dict(model_cfg.get("auxiliary", {"type": "none"}))
    aux_type = aux_cfg.pop("type")
    auxiliary_mod = AUXILIARIES.build(aux_type, **aux_cfg)

    loss_cfg = model_cfg.get("loss", {})
    return ConfigurableJEPAWorldModel(
        encoder=encoder,
        predictor=predictor,
        regularizer=regularizer,
        memory_mod=memory_mod,
        stochastic_mod=stochastic_mod,
        auxiliary_mod=auxiliary_mod,
        use_ema=bool(model_cfg.get("use_ema", True)),
        token_loss_weight=float(loss_cfg.get("token_loss_weight", 1.0)),
        summary_loss_weight=float(loss_cfg.get("summary_loss_weight", 1.0)),
        rollout_step_decay=float(loss_cfg.get("rollout_step_decay", 0.9)),
        drift_recovery_weight=float(loss_cfg.get("drift_recovery_weight", 0.0)),
        detach_prefix_encoder=bool(model_cfg.get("detach_prefix_encoder", False)),
    )
