"""Tier-2 Referee (L2): Fixed-Budget TD-MPC2 Style Latent Adapter (Reward, Done, IQL Twin-Q, Policy Prior + MPPI).

Solves long-horizon credit assignment (via learned Value/Policy Prior) and prevents OOD reward exploitation
(via in-sample Expectile IQL + Policy-Prior-regularized discrete MPPI).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.gpu_dataset import VRAMResidentDataset
from src.interfaces import JEPAWorldModel


def _symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def _symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


def _repeat_carry_state(state: Any, repeats: int) -> Any:
    """Recursively repeat batch dimension 0 of arbitrary carry_state (`Tensor`, `tuple`, `list`, `dict`, `None`)."""
    if state is None:
        return None
    if torch.is_tensor(state):
        return state.repeat_interleave(repeats, dim=0)
    if isinstance(state, tuple):
        return tuple(_repeat_carry_state(s, repeats) for s in state)
    if isinstance(state, list):
        return [_repeat_carry_state(s, repeats) for s in state]
    if isinstance(state, dict):
        return {k: _repeat_carry_state(v, repeats) for k, v in state.items()}
    raise TypeError(f"Unsupported carry_state type for batched MPPI: {type(state)}. Use Tensor/tuple/list/dict/None.")


def _slice_carry_state(state: Any, start: int, end: int) -> Any:
    if state is None:
        return None
    if torch.is_tensor(state):
        return state[start:end]
    if isinstance(state, tuple):
        return tuple(_slice_carry_state(s, start, end) for s in state)
    if isinstance(state, list):
        return [_slice_carry_state(s, start, end) for s in state]
    if isinstance(state, dict):
        return {k: _slice_carry_state(v, start, end) for k, v in state.items()}
    raise TypeError(f"Unsupported carry_state type: {type(state)}")


def _concat_carry_states(states: list[Any]) -> Any:
    first = states[0]
    if first is None:
        return None
    if torch.is_tensor(first):
        return torch.cat(states, dim=0)
    if isinstance(first, tuple):
        return tuple(_concat_carry_states([s[i] for s in states]) for i in range(len(first)))
    if isinstance(first, list):
        return [_concat_carry_states([s[i] for s in states]) for i in range(len(first))]
    if isinstance(first, dict):
        return {k: _concat_carry_states([s[k] for s in states]) for k in first}
    raise TypeError(f"Unsupported carry_state type: {type(first)}")


class LatentTDMPC2Heads(nn.Module):
    """Scale-normalized latent heads: Reward R(z,a), Continuation C(z,a), Value V(z), Twin Q(z,a), Prior pi(a|z)."""

    def __init__(self, latent_dim: int, num_actions: int = 17, hidden_dim: int = 512) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_actions = num_actions
        self.register_buffer("z_mean", torch.zeros(1, latent_dim))
        self.register_buffer("z_std", torch.ones(1, latent_dim))

        def mlp(in_d: int, out_d: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, out_d),
            )

        self.reward_net = mlp(latent_dim, num_actions)  # symlog reward per action
        self.cont_net = mlp(latent_dim, num_actions)  # logits for (1 - done) per action
        self.v_net = mlp(latent_dim, 1)
        self.q1_net = mlp(latent_dim, num_actions)
        self.q2_net = mlp(latent_dim, num_actions)
        self.pi_net = mlp(latent_dim, num_actions)

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.z_mean.copy_(mean.detach().reshape(1, -1))
        self.z_std.copy_(torch.clamp(std.detach().reshape(1, -1), min=1e-5))

    def norm_z(self, z: torch.Tensor) -> torch.Tensor:
        return torch.clamp((z.to(torch.float32) - self.z_mean) / self.z_std, -10.0, 10.0)

    def predict_reward(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        r_all = _symexp(self.reward_net(self.norm_z(z)))
        if action is None:
            return r_all
        return r_all.gather(1, action.unsqueeze(1)).squeeze(1)

    def predict_cont_prob(self, z: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        c_all = torch.sigmoid(self.cont_net(self.norm_z(z)))
        if action is None:
            return c_all
        return c_all.gather(1, action.unsqueeze(1)).squeeze(1)

    def min_q(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm_z(z)
        return torch.minimum(self.q1_net(zn), self.q2_net(zn))

    def policy_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.pi_net(self.norm_z(z))


class TDMPC2LatentPlanner:
    """Discrete Action-Space TD-MPC2 Planner combining Policy Prior + Twin-Q Bootstrap + World-Model MPPI."""

    def __init__(
        self,
        world_model: JEPAWorldModel,
        heads: LatentTDMPC2Heads,
        mppi_cfg: dict[str, Any],
        gamma: float = 0.99,
        device: torch.device | str = "cuda:0",
    ) -> None:
        self.world_model = world_model
        self.heads = heads
        self.gamma = float(gamma)
        self.device = torch.device(device)

        self.horizon = int(mppi_cfg.get("horizon", 5))
        self.num_samples = int(mppi_cfg.get("num_samples", 64))
        self.num_elites = int(mppi_cfg.get("num_elites", 12))
        self.iterations = int(mppi_cfg.get("iterations", 2))
        self.temperature = float(mppi_cfg.get("temperature", 0.5))
        self.prior_frac = float(mppi_cfg.get("policy_prior_fraction", 0.5))
        self.max_chunk = 512

    def _chunked_imagine_step(self, carry: Any, action: torch.Tensor) -> tuple[torch.Tensor, Any]:
        total = action.shape[0]
        if total <= self.max_chunk:
            return self.world_model.imagine_step(carry, action)
        z_parts: list[torch.Tensor] = []
        c_parts: list[Any] = []
        for s in range(0, total, self.max_chunk):
            e = min(total, s + self.max_chunk)
            z_p, c_p = self.world_model.imagine_step(_slice_carry_state(carry, s, e), action[s:e])
            z_parts.append(z_p)
            c_parts.append(c_p)
        return torch.cat(z_parts, dim=0), _concat_carry_states(c_parts)

    @torch.no_grad()
    def act_policy_only(self, z_t: torch.Tensor, temperature: float = 0.25) -> torch.Tensor:
        logits = self.heads.policy_logits(z_t)
        if temperature <= 1e-4:
            return logits.argmax(dim=-1)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @torch.no_grad()
    def plan_actions(self, z_t: torch.Tensor, carry_state: Any, use_mppi: bool = True) -> torch.Tensor:
        """Select discrete actions `[B]` for `B` parallel environments."""
        if not use_mppi or self.horizon <= 0:
            return self.act_policy_only(z_t, temperature=0.2)

        bsz = z_t.shape[0]
        n_act = self.heads.num_actions
        k = self.num_samples
        k_prior = max(1, int(round(k * self.prior_frac)))
        k_mppi = max(1, k - k_prior)
        k_total = k_prior + k_mppi

        # Initialize time-dependent categorical proposal probs [B, H, A] from current policy prior + uniform floor
        init_prior = F.softmax(self.heads.policy_logits(z_t), dim=-1)  # [B, A]
        q_probs = 0.85 * init_prior.unsqueeze(1).expand(bsz, self.horizon, n_act) + (0.15 / n_act)
        q_probs = q_probs / q_probs.sum(dim=-1, keepdim=True)

        best_actions_seq: torch.Tensor | None = None
        best_returns: torch.Tensor | None = None

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            for _it in range(self.iterations):
                # 1. Pre-sample MPPI candidate actions [B, K_mppi, H]
                mppi_acts = torch.zeros((bsz, k_mppi, self.horizon), dtype=torch.int64, device=self.device)
                for h in range(self.horizon):
                    mppi_acts[:, :, h] = torch.multinomial(q_probs[:, h, :], num_samples=k_mppi, replacement=True)

                # 2. Rollout all K_total = K_prior + K_mppi trajectories simultaneously in world model
                z_curr = z_t.repeat_interleave(k_total, dim=0)  # [B * K, D]
                c_curr = _repeat_carry_state(carry_state, k_total)

                all_acts = torch.zeros((bsz, k_total, self.horizon), dtype=torch.int64, device=self.device)
                all_acts[:, k_prior:, :] = mppi_acts

                cum_return = torch.zeros((bsz * k_total,), dtype=torch.float32, device=self.device)
                alive_discount = torch.ones((bsz * k_total,), dtype=torch.float32, device=self.device)

                for h in range(self.horizon):
                    # Sample policy-prior actions dynamically from imagined state z_curr!
                    z_view = z_curr.reshape(bsz, k_total, -1)
                    z_prior_slice = z_view[:, :k_prior, :].reshape(bsz * k_prior, -1)
                    pi_probs = F.softmax(self.heads.policy_logits(z_prior_slice) / 0.8, dim=-1)
                    act_prior = torch.multinomial(pi_probs, num_samples=1).reshape(bsz, k_prior)
                    all_acts[:, :k_prior, h] = act_prior

                    act_flat = all_acts[:, :, h].reshape(bsz * k_total)
                    r_pred = self.heads.predict_reward(z_curr, act_flat)
                    c_prob = self.heads.predict_cont_prob(z_curr, act_flat)

                    cum_return = cum_return + alive_discount * r_pred
                    alive_discount = alive_discount * self.gamma * c_prob

                    z_curr, c_curr = self._chunked_imagine_step(c_curr, act_flat)

                # Bootstrap terminal value at step H using policy-expected Twin-Q
                q_term = self.heads.min_q(z_curr)  # [B*K, A]
                pi_term = F.softmax(self.heads.policy_logits(z_curr), dim=-1)
                v_boot = (pi_term * q_term).sum(dim=-1)
                cum_return = cum_return + alive_discount * v_boot

                returns = cum_return.reshape(bsz, k_total)
                num_el = min(self.num_elites, k_total)
                elite_vals, elite_idx = torch.topk(returns, k=num_el, dim=1)  # [B, E]
                idx_exp = elite_idx.unsqueeze(-1).expand(bsz, num_el, self.horizon)
                elite_acts = torch.gather(all_acts, dim=1, index=idx_exp)  # [B, E, H]

                # Softmax elite weights
                adv = elite_vals - elite_vals.max(dim=1, keepdim=True).values
                weights = F.softmax(adv / max(self.temperature, 1e-3), dim=1)  # [B, E]

                # Update categorical distribution q_probs [B, H, A]
                one_hot = F.one_hot(elite_acts, num_classes=n_act).to(torch.float32)  # [B, E, H, A]
                new_probs = (weights.unsqueeze(-1).unsqueeze(-1) * one_hot).sum(dim=1)  # [B, H, A]
                q_probs = 0.7 * new_probs + 0.25 * q_probs + (0.05 / n_act)
                q_probs = q_probs / q_probs.sum(dim=-1, keepdim=True)

                best_returns = elite_vals[:, 0]
                best_actions_seq = elite_acts[:, 0, :]

        assert best_actions_seq is not None and best_returns is not None
        # Sample from top refined step-0 distribution with low temperature for slight tie-breaking
        step0_probs = q_probs[:, 0, :].pow(2.0)
        step0_probs = step0_probs / step0_probs.sum(dim=-1, keepdim=True)
        return torch.multinomial(step0_probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def _precompute_split_latents(
    model: JEPAWorldModel,
    dataset: VRAMResidentDataset,
    split: str,
    chunk_len: int = 64,
    batch_episodes: int = 32,
) -> dict[str, torch.Tensor]:
    """Encode transitions `(z_t, a_t, r_t, done_t, z_{t+1})` across `split` episodes cleanly on GPU."""
    episodes = dataset.get_episodes_for_split(split=split, min_len=4)
    z_t_list: list[torch.Tensor] = []
    z_next_list: list[torch.Tensor] = []
    act_list: list[torch.Tensor] = []
    rew_list: list[torch.Tensor] = []
    done_list: list[torch.Tensor] = []

    # Slice episodes into contiguous sub-windows up to `chunk_len` for fast batched GPU forward passes
    segments_by_len: dict[int, list[int]] = {}
    for ep_s, ep_e in episodes:
        pos = ep_s
        while pos + 2 <= ep_e:
            seg_len = min(chunk_len, ep_e - pos)
            if seg_len < 2:
                break
            segments_by_len.setdefault(seg_len, []).append(pos)
            # Overlap by 1 frame so transition across chunk boundary is NOT lost!
            if pos + seg_len >= ep_e:
                break
            pos += seg_len - 1

    for seg_len, starts_py in segments_by_len.items():
        starts_all = torch.tensor(starts_py, device=dataset.device, dtype=torch.int64)
        for off in range(0, starts_all.shape[0], batch_episodes):
            st = starts_all[off : off + batch_episodes]
            batch = dataset.fetch_sequences_by_starts(st, seq_len=seg_len, dtype=torch.bfloat16)
            zeros = torch.zeros((batch.action.shape[0], 1), dtype=batch.action.dtype, device=dataset.device)
            prev_act = torch.cat([zeros, batch.action[:, :-1]], dim=1)
            with torch.amp.autocast(
                device_type=dataset.device.type, dtype=torch.bfloat16, enabled=(dataset.device.type == "cuda")
            ):
                z_seq, _ = model.encode_observations(batch.obs, prev_actions=prev_act)
            z_seq_f = z_seq.to(torch.float32)

            z_t_list.append(z_seq_f[:, :-1, :].reshape(-1, z_seq_f.shape[-1]))
            z_next_list.append(z_seq_f[:, 1:, :].reshape(-1, z_seq_f.shape[-1]))
            act_list.append(batch.action[:, :-1].reshape(-1))
            rew_list.append(batch.reward[:, :-1].reshape(-1))
            done_list.append(batch.done[:, :-1].reshape(-1))

    return {
        "z_t": torch.cat(z_t_list, dim=0),
        "z_next": torch.cat(z_next_list, dim=0),
        "action": torch.cat(act_list, dim=0),
        "reward": torch.cat(rew_list, dim=0),
        "done": torch.cat(done_list, dim=0),
    }


def _expectile_loss(diff: torch.Tensor, expectile: float = 0.75) -> torch.Tensor:
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return (weight * diff.square()).mean()


def train_l2_adapter(
    model: JEPAWorldModel,
    dataset: VRAMResidentDataset,
    cfg_l2: dict[str, Any],
    seed: int = 42,
) -> tuple[TDMPC2LatentPlanner, dict[str, float]]:
    """Train fixed-budget TD-MPC2 latent heads (Reward, Continuation, IQL Value/Twin-Q, Policy Prior)."""
    was_training = model.training
    model.eval()

    torch.manual_seed(seed)
    dev = dataset.device

    tr_trans = _precompute_split_latents(model, dataset, split="train")
    va_trans = _precompute_split_latents(model, dataset, split="val_id")

    heads = LatentTDMPC2Heads(
        latent_dim=model.latent_dim,
        num_actions=model.num_actions,
        hidden_dim=int(cfg_l2.get("hidden_dim", 512)),
    ).to(dev)
    heads.set_stats(
        mean=tr_trans["z_t"].mean(dim=0),
        std=tr_trans["z_t"].std(dim=0, unbiased=False),
    )

    target_heads = copy.deepcopy(heads).to(dev)
    for p in target_heads.parameters():
        p.requires_grad_(False)

    train_steps = int(cfg_l2.get("train_steps", 3000))
    batch_size = int(cfg_l2.get("batch_size", 256))
    gamma = float(cfg_l2.get("gamma", 0.99))
    lr = float(cfg_l2.get("lr", 3e-4))
    tau_ema = 0.01

    optimizer = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=1e-4)
    n_tr = tr_trans["z_t"].shape[0]
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    for _step in range(train_steps):
        idx = torch.randint(0, n_tr, (batch_size,), device=dev, generator=gen)
        zt = tr_trans["z_t"][idx]
        zn = tr_trans["z_next"][idx]
        act = tr_trans["action"][idx]
        rew = tr_trans["reward"][idx]
        done = tr_trans["done"][idx].to(torch.float32)
        cont = 1.0 - done

        zt_norm = heads.norm_z(zt)
        zn_norm = heads.norm_z(zn)

        # 1. Reward & Continuation supervision
        r_pred_symlog = heads.reward_net(zt_norm).gather(1, act.unsqueeze(1)).squeeze(1)
        loss_reward = F.smooth_l1_loss(r_pred_symlog, _symlog(rew))

        c_logits = heads.cont_net(zt_norm).gather(1, act.unsqueeze(1)).squeeze(1)
        loss_cont = F.binary_cross_entropy_with_logits(c_logits, cont)

        # 2. Implicit Q-Learning (IQL) for Twin-Q & Expectile V (zero OOD overestimation)
        with torch.no_grad():
            q_targ_min = target_heads.min_q(zt).gather(1, act.unsqueeze(1)).squeeze(1)
            v_next = heads.v_net(zn_norm).squeeze(1)
            td_target = rew + gamma * cont * v_next

        v_pred = heads.v_net(zt_norm).squeeze(1)
        loss_v = _expectile_loss(q_targ_min - v_pred, expectile=0.75)

        q1_a = heads.q1_net(zt_norm).gather(1, act.unsqueeze(1)).squeeze(1)
        q2_a = heads.q2_net(zt_norm).gather(1, act.unsqueeze(1)).squeeze(1)
        loss_q = F.smooth_l1_loss(q1_a, td_target) + F.smooth_l1_loss(q2_a, td_target)

        # 3. Advantage-Weighted Regression (AWR) Policy Prior pi(a|z)
        with torch.no_grad():
            adv = q_targ_min - v_pred
            adv_std = torch.clamp(adv.std(unbiased=False), min=0.1)
            awr_weights = torch.clamp(torch.exp(2.0 * adv / adv_std), max=20.0)
        pi_logits = heads.pi_net(zt_norm)
        ce = F.cross_entropy(pi_logits, act, reduction="none")
        loss_pi = (awr_weights * ce).mean()

        loss = 2.0 * loss_reward + 0.5 * loss_cont + loss_v + loss_q + loss_pi
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 5.0)
        optimizer.step()

        with torch.no_grad():
            for p, tp in zip(heads.parameters(), target_heads.parameters()):
                tp.data.mul_(1.0 - tau_ema).add_(p.data, alpha=tau_ema)

    # Evaluate L2 metrics on val_id
    heads.eval()
    with torch.no_grad():
        v_zt = va_trans["z_t"]
        v_act = va_trans["action"]
        v_rew = va_trans["reward"]
        v_cont = 1.0 - va_trans["done"].to(torch.float32)

        r_hat = heads.predict_reward(v_zt, v_act)
        rew_mae = float((r_hat - v_rew).abs().mean().item())
        pos_mask = v_rew > 0.5
        pos_rew_mae = float((r_hat[pos_mask] - v_rew[pos_mask]).abs().mean().item()) if bool(pos_mask.any()) else 0.0

        c_hat = heads.predict_cont_prob(v_zt, v_act)
        cont_acc = float(((c_hat > 0.5).to(torch.float32) == v_cont).to(torch.float32).mean().item())

        pi_pred = heads.policy_logits(v_zt).argmax(dim=-1)
        pi_top1 = float((pi_pred == v_act).to(torch.float32).mean().item())

        q_vals = heads.min_q(v_zt)
        q_spread = float((q_vals.max(dim=-1).values - q_vals.mean(dim=-1)).mean().item())

    if was_training:
        model.train()

    planner = TDMPC2LatentPlanner(
        world_model=model,
        heads=heads,
        mppi_cfg=cfg_l2.get("mppi", {}),
        gamma=gamma,
        device=dev,
    )
    metrics = {
        "num_train_transitions": int(n_tr),
        "val_reward_mae": round(rew_mae, 5),
        "val_pos_reward_mae": round(pos_rew_mae, 4),
        "val_continuation_acc": round(cont_acc, 4),
        "val_policy_prior_top1": round(pi_top1, 4),
        "val_q_advantage_spread": round(q_spread, 4),
    }
    return planner, metrics
