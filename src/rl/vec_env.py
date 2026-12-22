"""Multiprocessing Vectorized Crafter Environment Pool (16-24 workers on 28 WSL2 CPU threads).

Enforces strict seed isolation:
- Online training seeds strictly live in `[20000, 89999]`, NEVER overlapping Dev (`10000..10019`) or Test (`90000..90049`).
- Exposes only raw pixels `obs [64, 64, 3] uint8`, `reward`, `done` to the RL agent (ZERO `info_gt` leakage).
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Any

import crafter
import numpy as np


def _worker_loop(remote: Connection, parent_remote: Connection, seed_start: int, seed_stride: int, max_steps: int) -> None:
    parent_remote.close()
    next_seed = int(seed_start)
    env = crafter.Env(reward=True, length=max_steps, seed=next_seed)
    obs = env.reset()
    ep_ret = 0.0
    ep_len = 0

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                if data is not None:
                    next_seed = int(data)
                env = crafter.Env(reward=True, length=max_steps, seed=next_seed)
                obs = env.reset()
                ep_ret = 0.0
                ep_len = 0
                remote.send(obs)
            elif cmd == "step":
                act = int(data)
                next_obs, rew, done, info = env.step(act)
                ep_ret += float(rew)
                ep_len += 1
                ep_summary: dict[str, Any] | None = None
                if done:
                    ach = dict(info.get("achievements", {}))
                    ep_summary = {
                        "return": ep_ret,
                        "length": ep_len,
                        "achievements": ach,
                        "num_unlocked": sum(1 for v in ach.values() if v >= 1),
                    }
                    next_seed += int(seed_stride)
                    if next_seed >= 89999:
                        next_seed = 20000 + (next_seed % 1000)
                    env = crafter.Env(reward=True, length=max_steps, seed=next_seed)
                    next_obs = env.reset()
                    ep_ret = 0.0
                    ep_len = 0
                obs = next_obs
                remote.send((obs, float(rew), bool(done), ep_summary))
            elif cmd == "close":
                remote.close()
                break
    except EOFError:
        pass


class ParallelCrafterVecEnv:
    """Fast multiprocessing Crafter pool for online training collection."""

    def __init__(
        self,
        num_envs: int = 16,
        seed_base: int = 20000,
        max_episode_steps: int = 10000,
    ) -> None:
        assert 20000 <= seed_base < 80000, f"Training seed_base={seed_base} must stay in disjoint [20000, 89999]!"
        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)

        ctx = mp.get_context("fork")
        self.remotes: list[Connection] = []
        self.work_remotes: list[Connection] = []
        self.procs: list[mp.Process] = []

        for idx in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_loop,
                args=(child_conn, parent_conn, seed_base + idx, self.num_envs, self.max_episode_steps),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self.remotes.append(parent_conn)
            self.procs.append(p)

    def reset(self) -> np.ndarray:
        for r in self.remotes:
            r.send(("reset", None))
        obs_list = [r.recv() for r in self.remotes]
        return np.stack(obs_list, axis=0)  # [N, 64, 64, 3] uint8

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for r, act in zip(self.remotes, actions.tolist()):
            r.send(("step", int(act)))
        next_obs_list = []
        rews = np.empty(self.num_envs, dtype=np.float32)
        dones = np.empty(self.num_envs, dtype=np.bool_)
        finished_episodes: list[dict[str, Any]] = []
        for i, r in enumerate(self.remotes):
            obs_i, rew_i, done_i, summary_i = r.recv()
            next_obs_list.append(obs_i)
            rews[i] = rew_i
            dones[i] = done_i
            if summary_i is not None:
                finished_episodes.append(summary_i)
        return np.stack(next_obs_list, axis=0), rews, dones, finished_episodes

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
