"""Tier-3 Referee (L3): Real Crafter Gameplay Evaluation on Isolated Dev (20) & Held-out Test (50) Seeds.

Computes official Crafter Score (geometric mean of 1 + unlock_percentage across all 22 achievements)
using batched GPU inference + parallel CPU Crafter environments.
"""

from __future__ import annotations

import math
import time
from typing import Any

import crafter
import numpy as np
import torch

from eval.l2_policy_value import TDMPC2LatentPlanner
from src.interfaces import JEPAWorldModel


def _mask_online_state(state: Any, keep_mask: torch.Tensor) -> Any:
    """Filter batch dimension 0 of arbitrary `online_state` when a subset of episodes terminate."""
    if state is None:
        return None
    if torch.is_tensor(state):
        return state[keep_mask]
    if isinstance(state, tuple):
        return tuple(_mask_online_state(s, keep_mask) for s in state)
    if isinstance(state, list):
        return [_mask_online_state(s, keep_mask) for s in state]
    if isinstance(state, dict):
        return {k: _mask_online_state(v, keep_mask) for k, v in state.items()}
    raise TypeError(f"Unsupported online_state type: {type(state)}")


def compute_official_crafter_score(episode_achievements: list[dict[str, int]]) -> tuple[float, dict[str, float]]:
    """Official Crafter Score (Hafner 2021): exp(mean(ln(1 + s_i))) - 1, where s_i in [0, 100]."""
    assert len(episode_achievements) > 0
    ach_names = sorted(episode_achievements[0].keys())
    n_ep = len(episode_achievements)
    unlock_rates_pct: dict[str, float] = {}
    for name in ach_names:
        unlocked = sum(1 for ep in episode_achievements if ep.get(name, 0) >= 1)
        unlock_rates_pct[name] = round(100.0 * unlocked / n_ep, 2)

    log_terms = [math.log(1.0 + s_i) for s_i in unlock_rates_pct.values()]
    score = math.exp(sum(log_terms) / len(log_terms)) - 1.0
    return round(score, 4), unlock_rates_pct


@torch.no_grad()
def evaluate_crafter_rollouts(
    model: JEPAWorldModel,
    planner: TDMPC2LatentPlanner,
    seeds: list[int],
    max_episode_steps: int = 10000,
    use_mppi: bool = True,
    max_parallel_envs: int = 25,
) -> dict[str, Any]:
    """Run batched online Crafter episodes across exact deterministic `seeds`."""
    was_training = model.training
    model.eval()
    dev = planner.device
    t0 = time.perf_counter()

    all_rewards: list[float] = []
    all_lengths: list[int] = []
    all_achievements: list[dict[str, int]] = []

    for chunk_start in range(0, len(seeds), max_parallel_envs):
        chunk_seeds = seeds[chunk_start : chunk_start + max_parallel_envs]
        envs = [crafter.Env(reward=True, length=max_episode_steps, seed=int(s)) for s in chunk_seeds]
        obs_list = [env.reset() for env in envs]

        alive_envs = list(envs)
        ep_rews = [0.0 for _ in alive_envs]
        ep_lens = [0 for _ in alive_envs]

        online_state = model.init_online_state(batch_size=len(alive_envs), device=dev)
        prev_actions: torch.Tensor | None = None

        while len(alive_envs) > 0:
            obs_np = np.stack(obs_list, axis=0)  # [B_alive, 64, 64, 3] uint8
            obs_t = (
                torch.from_numpy(obs_np)
                .to(dev, non_blocking=True)
                .permute(0, 3, 1, 2)
                .to(torch.bfloat16)
                .mul_(1.0 / 255.0)
            )

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                z_t, carry_state = model.observe_online_step(
                    obs=obs_t,
                    prev_action=prev_actions,
                    online_state=online_state,
                )

            actions_gpu = planner.plan_actions(z_t.to(torch.float32), carry_state, use_mppi=use_mppi)
            actions_cpu = actions_gpu.cpu().numpy().tolist()

            next_envs = []
            next_obs_list = []
            next_rews = []
            next_lens = []
            keep_flags: list[bool] = []
            kept_actions: list[int] = []

            for i, (env, act) in enumerate(zip(alive_envs, actions_cpu)):
                obs_next, rew, done, info = env.step(int(act))
                new_r = ep_rews[i] + float(rew)
                new_l = ep_lens[i] + 1
                if done or new_l >= max_episode_steps:
                    all_rewards.append(new_r)
                    all_lengths.append(new_l)
                    all_achievements.append({k: int(v) for k, v in info["achievements"].items()})
                    keep_flags.append(False)
                else:
                    next_envs.append(env)
                    next_obs_list.append(obs_next)
                    next_rews.append(new_r)
                    next_lens.append(new_l)
                    keep_flags.append(True)
                    kept_actions.append(int(act))

            alive_envs = next_envs
            obs_list = next_obs_list
            ep_rews = next_rews
            ep_lens = next_lens

            if len(alive_envs) > 0:
                if not all(keep_flags):
                    keep_mask = torch.tensor(keep_flags, dtype=torch.bool, device=dev)
                    online_state = _mask_online_state(carry_state, keep_mask)
                else:
                    online_state = carry_state
                prev_actions = torch.tensor(kept_actions, dtype=torch.int64, device=dev)

    crafter_score, unlock_rates = compute_official_crafter_score(all_achievements)
    nonzero_achs = sum(1 for v in unlock_rates.values() if v > 0.0)
    mean_ach_per_ep = float(np.mean([sum(1 for v in ep.values() if v >= 1) for ep in all_achievements]))
    elapsed = time.perf_counter() - t0

    if was_training:
        model.train()

    return {
        "num_episodes": len(seeds),
        "use_mppi": use_mppi,
        "crafter_score": crafter_score,
        "mean_reward": round(float(np.mean(all_rewards)), 4),
        "std_reward": round(float(np.std(all_rewards)), 4),
        "mean_episode_length": round(float(np.mean(all_lengths)), 1),
        "achievements_unlocked_types": int(nonzero_achs),
        "mean_achievements_per_episode": round(mean_ach_per_ep, 3),
        "wall_clock_sec": round(elapsed, 2),
        "unlock_rates_pct": unlock_rates,
    }
