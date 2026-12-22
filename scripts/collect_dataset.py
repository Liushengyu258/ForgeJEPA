"""Parallel Multi-Skill Crafter Offline Dataset Collector (Step 2 of Phase 1).

Generates episode-split (`train` / `val_id` / `val_ood`) trajectories covering all 17 actions and
the full 22-achievement Crafter tech tree, saved as uncompressed contiguous `.npy` files for
<1 second direct loading into RTX 4060 Ti 16GB VRAM.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONHASHSEED", "0")

import crafter
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.crafter_bots import MultiSkillCrafterBot
from src.data.gpu_dataset import SPLIT_CODES

INVENTORY_KEYS = [
    "health",
    "food",
    "drink",
    "energy",
    "sapling",
    "wood",
    "stone",
    "coal",
    "iron",
    "diamond",
    "wood_pickaxe",
    "stone_pickaxe",
    "iron_pickaxe",
    "wood_sword",
    "stone_sword",
    "iron_sword",
]

ACHIEVEMENT_KEYS = [
    "collect_coal",
    "collect_diamond",
    "collect_drink",
    "collect_iron",
    "collect_sapling",
    "collect_stone",
    "collect_wood",
    "defeat_skeleton",
    "defeat_zombie",
    "eat_cow",
    "eat_plant",
    "make_iron_pickaxe",
    "make_iron_sword",
    "make_stone_pickaxe",
    "make_stone_sword",
    "make_wood_pickaxe",
    "make_wood_sword",
    "place_furnace",
    "place_plant",
    "place_stone",
    "place_table",
    "wake_up",
]


def _extract_frame_gt(
    sem_grid: np.ndarray,
    px: int,
    py: int,
    fx: int,
    fy: int,
    inv_dict: dict[str, int],
    ach_dict: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    inv = np.array([int(inv_dict[k]) for k in INVENTORY_KEYS], dtype=np.int16)
    ach = np.array([min(255, int(ach_dict[k])) for k in ACHIEVEMENT_KEYS], dtype=np.uint8)
    pos = np.array([px, py], dtype=np.int16)
    facing = np.array([fx, fy], dtype=np.int8)

    tx, ty = px + fx, py + fy
    facing_tile = int(sem_grid[tx, ty]) if (0 <= tx < 64 and 0 <= ty < 64) else 0

    # Extract 9x7 local semantic window centered at (px, py) matching Crafter LocalView
    padded = np.pad(sem_grid.astype(np.uint8), ((4, 4), (3, 3)), mode="constant", constant_values=0)
    local_sem = padded[px : px + 9, py : py + 7].copy()  # [9, 7] uint8
    return inv, ach, pos, facing, facing_tile, local_sem


def _rollout_single_episode(task: dict[str, Any]) -> dict[str, Any]:
    seed = int(task["seed"])
    tier = str(task["tier"])
    epsilon = float(task["epsilon"])
    max_steps = int(task["max_steps"])
    split_code = int(task["split_code"])

    env = crafter.Env(area=(64, 64), view=(9, 9), size=(64, 64), reward=True, length=max_steps, seed=seed)
    obs0 = env.reset()
    rng = np.random.default_rng(seed * 2654435761 % (2**32 - 1))
    bot = MultiSkillCrafterBot(tier=tier, epsilon=epsilon, rng=rng)

    obs_list = [obs0]
    act_list: list[int] = []
    rew_list: list[float] = []
    done_list: list[bool] = []

    p0 = env._player
    sem0 = env._sem_view()
    inv0, ach0, pos0, fac0, ft0, lsem0 = _extract_frame_gt(
        sem0,
        int(p0.pos[0]),
        int(p0.pos[1]),
        int(p0.facing[0]),
        int(p0.facing[1]),
        p0.inventory,
        p0.achievements,
    )
    inv_list = [inv0]
    ach_list = [ach0]
    pos_list = [pos0]
    fac_list = [fac0]
    ft_list = [ft0]
    lsem_list = [lsem0]

    steps = 0
    while steps < max_steps:
        act = bot.act(env)
        obs_next, rew, done, info = env.step(act)
        steps += 1
        is_end = bool(done) or (steps >= max_steps)

        act_list.append(int(act))
        rew_list.append(float(rew))
        done_list.append(bool(done))
        obs_list.append(obs_next)

        p = env._player
        inv_t, ach_t, pos_t, fac_t, ft_t, lsem_t = _extract_frame_gt(
            info["semantic"],
            int(info["player_pos"][0]),
            int(info["player_pos"][1]),
            int(p.facing[0]),
            int(p.facing[1]),
            info["inventory"],
            info["achievements"],
        )
        inv_list.append(inv_t)
        ach_list.append(ach_t)
        pos_list.append(pos_t)
        fac_list.append(fac_t)
        ft_list.append(ft_t)
        lsem_list.append(lsem_t)

        if is_end:
            break

    # Append sentinel values on terminal frame T (never used as transition source since episode_id changes at T+1)
    act_list.append(0)
    rew_list.append(0.0)
    done_list.append(True)

    n_frames = len(obs_list)
    return {
        "seed": seed,
        "tier": tier,
        "split_code": split_code,
        "n_frames": n_frames,
        "obs": np.stack(obs_list, axis=0).astype(np.uint8),
        "action": np.array(act_list, dtype=np.int64),
        "reward": np.array(rew_list, dtype=np.float32),
        "done": np.array(done_list, dtype=np.bool_),
        "gt_inventory": np.stack(inv_list, axis=0),
        "gt_achievements": np.stack(ach_list, axis=0),
        "gt_player_pos": np.stack(pos_list, axis=0),
        "gt_player_facing": np.stack(fac_list, axis=0),
        "gt_facing_tile": np.array(ft_list, dtype=np.uint8),
        "gt_local_semantic": np.stack(lsem_list, axis=0),
        "final_achievements": {k: int(ach_list[-1][i]) for i, k in enumerate(ACHIEVEMENT_KEYS)},
    }


def _sample_tier_for_split(split_name: str, skill_cfg: dict[str, Any], rng: np.random.Generator) -> tuple[str, float]:
    if split_name == "val_ood":
        # Distinct OOD behavioral shift: half ultra-low-noise expert, half high-entropy explorer
        if rng.random() < 0.5:
            return "expert_techtree", 0.05
        return "novice_survival", 0.55

    tiers = list(skill_cfg.keys())
    probs = np.array([float(skill_cfg[t]["episode_share"]) for t in tiers], dtype=np.float64)
    probs = probs / probs.sum()
    chosen = str(rng.choice(tiers, p=probs))
    return chosen, float(skill_cfg[chosen]["epsilon"])


def collect_split_episodes(
    split_name: str,
    target_frames: int,
    base_seed: int,
    skill_cfg: dict[str, Any],
    max_ep_steps: int,
    pool: mp.Pool,
) -> list[dict[str, Any]]:
    split_code = SPLIT_CODES[split_name]
    rng = np.random.default_rng(base_seed)
    collected: list[dict[str, Any]] = []
    frames_so_far = 0
    next_ep_offset = 0

    while frames_so_far < target_frames:
        rem = target_frames - frames_so_far
        est_eps = max(4, min(64, int(np.ceil(rem / 220.0)) + 4))
        tasks = []
        for _ in range(est_eps):
            tier, eps = _sample_tier_for_split(split_name, skill_cfg, rng)
            tasks.append(
                {
                    "seed": base_seed + next_ep_offset,
                    "tier": tier,
                    "epsilon": eps,
                    "max_steps": max_ep_steps,
                    "split_code": split_code,
                }
            )
            next_ep_offset += 1

        for ep_res in pool.imap(_rollout_single_episode, tasks):
            collected.append(ep_res)
            frames_so_far += int(ep_res["n_frames"])
            if frames_so_far >= target_frames:
                break

    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect multi-skill offline Crafter dataset.")
    parser.add_argument("--config", type=str, default="configs/data_and_eval.yaml")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--target-frames", type=int, default=None, help="Override total target frames.")
    parser.add_argument("--max-ep-steps", type=int, default=1000, help="Max steps per offline episode.")
    parser.add_argument("--workers", type=int, default=max(2, min(20, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    total_target = int(args.target_frames or ds_cfg["target_frames"])
    out_dir = REPO_ROOT / (args.out_dir or ds_cfg["path"])
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_cfg = ds_cfg["splits"]
    targets = {
        "train": int(round(total_target * float(splits_cfg["train_ratio"]))),
        "val_id": int(round(total_target * float(splits_cfg["val_id_ratio"]))),
        "val_ood": int(round(total_target * float(splits_cfg["val_ood_ratio"]))),
    }
    # Strictly disjoint seed bases (Referee uses 10000..10019 for dev and 90000..90049 for test!)
    seed_bases = {"train": 100_000, "val_id": 500_000, "val_ood": 700_000}

    t0 = time.perf_counter()
    print(f"[Collector] Launching {args.workers} workers for target={total_target} frames -> {out_dir}")

    all_episodes: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
    with ctx.Pool(processes=args.workers) as pool:
        for split_name in ("train", "val_id", "val_ood"):
            t_s = time.perf_counter()
            eps = collect_split_episodes(
                split_name=split_name,
                target_frames=targets[split_name],
                base_seed=seed_bases[split_name],
                skill_cfg=ds_cfg["skill_mixture"],
                max_ep_steps=args.max_ep_steps,
                pool=pool,
            )
            f_cnt = sum(e["n_frames"] for e in eps)
            print(
                f"  [{split_name}] {len(eps)} episodes, {f_cnt:,} frames in {time.perf_counter() - t_s:.1f}s"
            )
            all_episodes.extend(eps)

    # Concatenate and assign unique monotonic episode_id
    obs = np.concatenate([e["obs"] for e in all_episodes], axis=0)
    action = np.concatenate([e["action"] for e in all_episodes], axis=0)
    reward = np.concatenate([e["reward"] for e in all_episodes], axis=0)
    done = np.concatenate([e["done"] for e in all_episodes], axis=0)

    episode_id = np.concatenate(
        [np.full((e["n_frames"],), idx, dtype=np.int32) for idx, e in enumerate(all_episodes)],
        axis=0,
    )
    split_arr = np.concatenate(
        [np.full((e["n_frames"],), e["split_code"], dtype=np.uint8) for e in all_episodes],
        axis=0,
    )

    gt_inventory = np.concatenate([e["gt_inventory"] for e in all_episodes], axis=0)
    gt_achievements = np.concatenate([e["gt_achievements"] for e in all_episodes], axis=0)
    gt_player_pos = np.concatenate([e["gt_player_pos"] for e in all_episodes], axis=0)
    gt_player_facing = np.concatenate([e["gt_player_facing"] for e in all_episodes], axis=0)
    gt_facing_tile = np.concatenate([e["gt_facing_tile"] for e in all_episodes], axis=0)
    gt_local_semantic = np.concatenate([e["gt_local_semantic"] for e in all_episodes], axis=0)

    # Save contiguous .npy arrays for instant <1s GPU VRAM loading
    np.save(out_dir / "obs.npy", obs)
    np.save(out_dir / "action.npy", action)
    np.save(out_dir / "reward.npy", reward)
    np.save(out_dir / "done.npy", done)
    np.save(out_dir / "episode_id.npy", episode_id)
    np.save(out_dir / "split.npy", split_arr)
    np.save(out_dir / "gt_inventory.npy", gt_inventory)
    np.save(out_dir / "gt_achievements.npy", gt_achievements)
    np.save(out_dir / "gt_player_pos.npy", gt_player_pos)
    np.save(out_dir / "gt_player_facing.npy", gt_player_facing)
    np.save(out_dir / "gt_facing_tile.npy", gt_facing_tile)
    np.save(out_dir / "gt_local_semantic.npy", gt_local_semantic)

    # Compute dataset audit stats (excluding terminal sentinel frame from action distribution)
    non_terminal_mask = np.ones(len(obs), dtype=bool)
    ep_ends = np.cumsum([e["n_frames"] for e in all_episodes]) - 1
    non_terminal_mask[ep_ends] = False
    valid_actions = action[non_terminal_mask]

    env_tmp = crafter.Env(seed=0)
    act_names = list(env_tmp.action_names)
    act_counts = {act_names[a]: int((valid_actions == a).sum()) for a in range(17)}

    ach_episode_unlocks: dict[str, int] = {k: 0 for k in ACHIEVEMENT_KEYS}
    tier_counts: dict[str, int] = {}
    for e in all_episodes:
        tier_counts[e["tier"]] = tier_counts.get(e["tier"], 0) + 1
        for k, v in e["final_achievements"].items():
            if v >= 1:
                ach_episode_unlocks[k] += 1

    n_eps = len(all_episodes)
    ach_unlock_pct = {k: round(100.0 * v / max(1, n_eps), 2) for k, v in ach_episode_unlocks.items()}

    split_summary = {
        name: {
            "frames": int((split_arr == code).sum()),
            "episodes": int(sum(1 for e in all_episodes if e["split_code"] == code)),
        }
        for name, code in SPLIT_CODES.items()
    }

    elapsed = time.perf_counter() - t0
    metadata = {
        "total_frames": int(len(obs)),
        "total_transitions": int(non_terminal_mask.sum()),
        "total_episodes": n_eps,
        "image_shape": [64, 64, 3],
        "num_actions": 17,
        "num_semantic_classes": 19,
        "action_names": act_names,
        "inventory_keys": INVENTORY_KEYS,
        "achievement_keys": ACHIEVEMENT_KEYS,
        "splits": split_summary,
        "tier_episode_counts": tier_counts,
        "action_counts": act_counts,
        "achievement_episode_unlock_counts": ach_episode_unlocks,
        "achievement_episode_unlock_pct": ach_unlock_pct,
        "achievements_covered_out_of_22": int(sum(1 for v in ach_episode_unlocks.values() if v > 0)),
        "collection_wall_clock_sec": round(elapsed, 2),
        "collection_fps": round(len(obs) / max(elapsed, 1e-6), 1),
    }

    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Done] Saved {len(obs):,} frames ({n_eps} episodes) in {elapsed:.1f}s ({metadata['collection_fps']:.0f} FPS). "
        f"Achievements covered: {metadata['achievements_covered_out_of_22']}/22."
    )


if __name__ == "__main__":
    main()
