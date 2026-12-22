"""Stage-6 Core-JEPA-RL Training & Evaluation Runner (Offline Imagination RL + Online Closed-Loop RL).

Strictly isolated from read-only Phases 1-5 referee (`eval/` and `configs/data_and_eval.yaml` untouched):
- Verifies `eval/sha256_manifest.json` integrity before starting.
- Online collection strictly uses disjoint training seeds `[20000, 89999]`.
- Evaluates using official `eval.l3_crafter_rollout.compute_official_crafter_score` on exact:
  * Dev Seeds `10000..10019` (20 episodes)
  * Held-out Test Seeds `90000..90049` (50 episodes)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONHASHSEED", "0")

import crafter
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.integrity import verify_integrity
from eval.l3_crafter_rollout import compute_official_crafter_score
from src.rl.core_jepa_rl import CoreJEPARLAgent
from src.rl.replay_buffer import VRAMMultiLaneReplayBuffer
from src.rl.vec_env import ParallelCrafterVecEnv


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_agent_crafter(
    agent: CoreJEPARLAgent,
    seeds: list[int],
    device: torch.device,
    max_episode_steps: int = 10000,
    max_parallel_envs: int = 25,
    sample_actions: bool = True,
) -> dict[str, Any]:
    """Deterministic batched Crafter evaluation on exact seed list (zero `info_gt` fed to agent)."""
    was_training = agent.training
    agent.eval()
    t0 = time.perf_counter()

    all_returns: list[float] = []
    all_lengths: list[int] = []
    all_achievements: list[dict[str, int]] = []

    for chunk_start in range(0, len(seeds), max_parallel_envs):
        chunk_seeds = seeds[chunk_start : chunk_start + max_parallel_envs]
        envs = [crafter.Env(reward=True, length=max_episode_steps, seed=int(s)) for s in chunk_seeds]
        obs_list = [env.reset() for env in envs]
        alive_envs = list(envs)
        ep_rets = [0.0 for _ in alive_envs]
        ep_lens = [0 for _ in alive_envs]

        carry = agent.init_carry(len(alive_envs), device)
        prev_actions: torch.Tensor | None = None
        is_first = torch.ones((len(alive_envs),), dtype=torch.bool, device=device)

        while len(alive_envs) > 0:
            obs_np = np.stack(obs_list, axis=0)
            obs_t = (
                torch.from_numpy(obs_np)
                .to(device, non_blocking=True)
                .permute(0, 3, 1, 2)
                .to(torch.bfloat16)
                .mul_(1.0 / 255.0)
            )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                actions_t, carry = agent.act_online(
                    obs_t=obs_t,
                    prev_action=prev_actions,
                    carry=carry,
                    is_first=is_first,
                    sample=sample_actions,
                )

            actions_np = actions_t.cpu().numpy()
            is_first = torch.zeros((len(alive_envs),), dtype=torch.bool, device=device)

            next_alive_envs = []
            next_obs_list = []
            next_ep_rets = []
            next_ep_lens = []
            keep_indices: list[int] = []

            for i, env in enumerate(alive_envs):
                obs_n, rew, done, info = env.step(int(actions_np[i]))
                ep_rets[i] += float(rew)
                ep_lens[i] += 1
                if done:
                    all_returns.append(ep_rets[i])
                    all_lengths.append(ep_lens[i])
                    all_achievements.append(dict(info.get("achievements", {})))
                else:
                    next_alive_envs.append(env)
                    next_obs_list.append(obs_n)
                    next_ep_rets.append(ep_rets[i])
                    next_ep_lens.append(ep_lens[i])
                    keep_indices.append(i)

            if len(next_alive_envs) < len(alive_envs) and len(next_alive_envs) > 0:
                keep_t = torch.tensor(keep_indices, dtype=torch.int64, device=device)
                carry = (carry[0][keep_t], carry[1][keep_t])
                prev_actions = actions_t[keep_t]
                is_first = torch.zeros((len(next_alive_envs),), dtype=torch.bool, device=device)
            elif len(next_alive_envs) > 0:
                prev_actions = actions_t

            alive_envs = next_alive_envs
            obs_list = next_obs_list
            ep_rets = next_ep_rets
            ep_lens = next_ep_lens

    if was_training:
        agent.train()

    score, unlock_rates = compute_official_crafter_score(all_achievements)
    n_types = sum(1 for v in unlock_rates.values() if v > 0.0)
    mean_ach = float(np.mean([sum(1 for v in ep.values() if v >= 1) for ep in all_achievements]))
    return {
        "num_episodes": len(seeds),
        "crafter_score": score,
        "mean_reward": round(float(np.mean(all_returns)), 4),
        "std_reward": round(float(np.std(all_returns)), 4),
        "mean_episode_length": round(float(np.mean(all_lengths)), 1),
        "achievements_unlocked_types": n_types,
        "mean_achievements_per_episode": round(mean_ach, 3),
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
        "unlock_rates_pct": unlock_rates,
    }


def build_optimizers(agent: CoreJEPARLAgent, tr_cfg: dict[str, Any]) -> tuple[torch.optim.AdamW, torch.optim.AdamW]:
    enc_lr = float(tr_cfg.get("encoder_lr", 3e-5))
    wm_lr = float(tr_cfg.get("wm_lr", 3e-4))
    ac_lr = float(tr_cfg.get("ac_lr", 1e-4))
    wd = float(tr_cfg.get("weight_decay", 1e-4))

    enc_params = [p for p in agent.encoder.parameters() if p.requires_grad]
    wm_modules = [
        agent.core_potential,
        agent.act_emb,
        agent.rnn_in_proj,
        agent.gru,
        agent.prior_net,
        agent.post_net,
        agent.latent_pred,
        agent.reward_head,
        agent.cont_head,
        agent.epistemic_ensemble,
        agent.bc_prior,
    ]
    if agent.spatial_pred is not None:
        wm_modules.append(agent.spatial_pred)
    wm_params = [p for m in wm_modules for p in m.parameters() if p.requires_grad]
    ac_params = [p for m in (agent.actor, agent.critic) for p in m.parameters() if p.requires_grad]

    use_fused = torch.cuda.is_available()
    wm_opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": enc_lr, "weight_decay": wd},
            {"params": wm_params, "lr": wm_lr, "weight_decay": wd},
        ],
        betas=(0.9, 0.999),
        eps=1e-6,
        fused=use_fused,
    )
    ac_opt = torch.optim.AdamW(
        ac_params,
        lr=ac_lr,
        betas=(0.9, 0.999),
        eps=1e-5,
        weight_decay=wd,
        fused=use_fused,
    )
    return wm_opt, ac_opt


def append_stage6_csv(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "exp_id",
        "mode",
        "seed",
        "params_M",
        "env_steps",
        "grad_steps",
        "wall_min",
        "official_cum_1m_score",
        "official_cum_1m_reward",
        "last100_ep_score",
        "dev_score",
        "dev_ach_types",
        "dev_mean_ach",
        "test50_final_score",
        "test50_score",
        "test50_ach_types",
        "test50_mean_ach",
        "notes",
    ]
    exists = csv_path.exists()
    if exists:
        with csv_path.open("r", encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        if header and header != fields:
            fields = header
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-6 / ForgeJEPA-RL Trainer (Offline Imagination & Online RL).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-seed-base", type=int, default=None)
    parser.add_argument("--log-subdir", type=str, default=None)
    parser.add_argument("--csv-name", type=str, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--total-env-steps", type=int, default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--run-test-seeds", action="store_true")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--resume-every-env-steps", type=int, default=50000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # 1. Verify Phases 1-5 read-only referee integrity is untouched!
    verify_integrity(REPO_ROOT, strict=True)

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    exp_id = args.exp_id or str(cfg["exp_id"])
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_all_seeds(seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    tr_cfg = cfg["train"]
    m_cfg = cfg["model"]
    mode = str(tr_cfg.get("mode", "offline"))  # "offline" or "online"

    agent = CoreJEPARLAgent(**m_cfg).to(device)
    pinfo = agent.parameter_breakdown()
    print(f"[{exp_id}] Mode={mode} | Params: {pinfo} | Device={device}", flush=True)
    assert 5.0 <= pinfo["total_M"] <= 20.0, f"Total params {pinfo['total_M']}M outside [5M, 20M]!"

    pretrained_ckpt = cfg.get("pretrained_core_jepa")
    if pretrained_ckpt:
        agent.load_core_jepa_checkpoint(REPO_ROOT / pretrained_ckpt, device=device)
        print(f"[{exp_id}] Warm-started Encoder/Target/Potential from {pretrained_ckpt}", flush=True)

    resume_rl_ckpt = cfg.get("resume_rl_checkpoint")
    if resume_rl_ckpt:
        payload = torch.load(REPO_ROOT / resume_rl_ckpt, map_location=device, weights_only=False)
        agent.load_state_dict(payload["agent_state_dict"], strict=True)
        print(f"[{exp_id}] Resumed full CoreJEPARLAgent weights from {resume_rl_ckpt}", flush=True)

    if args.dry_run:
        return

    # 2. Setup VRAM-Resident Multi-Lane Replay Buffer (with optional GPU Curious Replay)
    num_envs = int(tr_cfg.get("num_envs", 16))
    lane_capacity = int(tr_cfg.get("lane_capacity", 32768))
    curious_replay = bool(tr_cfg.get("curious_replay", False))
    replay = VRAMMultiLaneReplayBuffer(
        num_lanes=num_envs,
        lane_capacity=lane_capacity,
        device=device,
        curious_replay=curious_replay,
        curious_c=float(tr_cfg.get("curious_c", 1e4)),
        curious_beta=float(tr_cfg.get("curious_beta", 0.7)),
        curious_alpha=float(tr_cfg.get("curious_alpha", 0.7)),
        curious_eps=float(tr_cfg.get("curious_eps", 0.01)),
    )
    print(
        f"[{exp_id}] Allocated VRAM Replay Buffer: {num_envs}x{lane_capacity} = {num_envs*lane_capacity:,} frames "
        f"({replay.vram_gib:.2f} GiB, curious_replay={curious_replay})",
        flush=True,
    )

    offline_ds = tr_cfg.get("prefill_offline_dataset")
    if offline_ds:
        t0 = time.perf_counter()
        n_loaded = replay.load_offline_crafter_split(REPO_ROOT / offline_ds, split_code=0)
        print(f"[{exp_id}] Pre-loaded {n_loaded:,} offline train frames from {offline_ds} in {time.perf_counter()-t0:.2f}s", flush=True)

    wm_opt, ac_opt = build_optimizers(agent, tr_cfg)

    use_compile = bool(tr_cfg.get("compile", True)) and not args.no_compile
    wm_fn = torch.compile(agent.compute_world_model_loss) if use_compile else agent.compute_world_model_loss
    ac_fn = torch.compile(agent.compute_imagination_ac_loss) if use_compile else agent.compute_imagination_ac_loss

    batch_size = int(tr_cfg.get("batch_size", 24))
    seq_len = int(tr_cfg.get("seq_len", 24))
    imag_batch = int(tr_cfg.get("imag_batch_size", 384))
    imag_horizon = int(tr_cfg.get("imag_horizon", 15))
    gamma = float(tr_cfg.get("gamma", 0.997))
    lam = float(tr_cfg.get("lambda", 0.95))
    entropy_weight = float(tr_cfg.get("entropy_weight", 3e-4))
    entropy_weight_end = float(tr_cfg.get("entropy_weight_end", entropy_weight))
    intrinsic_weight = float(tr_cfg.get("intrinsic_weight", 0.0))
    bc_kl_weight = float(tr_cfg.get("bc_kl_weight", 0.0))
    train_encoder = bool(tr_cfg.get("train_encoder", True))
    wm_warmup_steps = int(tr_cfg.get("wm_warmup_steps", 400))
    grad_clip = float(tr_cfg.get("grad_clip", 100.0))
    enc_ema = float(tr_cfg.get("encoder_ema", 0.995))
    critic_ema = float(tr_cfg.get("critic_ema", 0.98))
    recent_bias = float(tr_cfg.get("recent_bias", 0.30 if mode == "online" else 0.0))
    ac_updates_per_wm = int(tr_cfg.get("ac_updates_per_wm", 1))
    imag_burn_in = int(tr_cfg.get("imag_burn_in", 0))
    env_steps_offset = int(tr_cfg.get("env_steps_offset", 0))

    log_subdir = str(args.log_subdir or tr_cfg.get("log_subdir", "stage6_rl"))
    csv_name = str(args.csv_name or tr_cfg.get("csv_name", "stage6_rl_experiments.csv"))

    dev_seeds = list(range(10000, 10020))
    test_seeds = list(range(90000, 90050))
    ckpt_dir = REPO_ROOT / "checkpoints" / log_subdir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = REPO_ROOT / "logs" / log_subdir
    log_dir.mkdir(parents=True, exist_ok=True)
    episodes_jsonl_path = log_dir / f"{exp_id}_episodes.jsonl"

    eval_history: list[dict[str, Any]] = []
    all_train_achievements: list[dict[str, int]] = []
    all_train_returns: list[float] = []
    all_train_lengths: list[int] = []
    best_dev_score = -1.0
    best_ckpt_path = ckpt_dir / f"{exp_id}_best.pt"
    resume_ckpt_path = ckpt_dir / f"{exp_id}_resume.pt"
    prior_wall_sec = 0.0
    resumed_from_checkpoint = False

    if args.auto_resume and resume_ckpt_path.exists():
        res_payload = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        agent.load_state_dict(res_payload["agent_state_dict"], strict=True)
        wm_opt.load_state_dict(res_payload["wm_opt_state_dict"])
        ac_opt.load_state_dict(res_payload["ac_opt_state_dict"])
        env_steps_offset = int(res_payload["env_steps"])
        best_dev_score = float(res_payload.get("best_dev_score", -1.0))
        eval_history = list(res_payload.get("eval_history", []))
        all_train_achievements = list(res_payload.get("all_train_achievements", []))
        all_train_returns = list(res_payload.get("all_train_returns", []))
        all_train_lengths = list(res_payload.get("all_train_lengths", []))
        prior_wall_sec = float(res_payload.get("elapsed_wall_sec", 0.0))
        resumed_from_checkpoint = True
        print(
            f"[{exp_id}] AUTO-RESUMED from {resume_ckpt_path} @ env={env_steps_offset:,} "
            f"(eps={len(all_train_achievements):,}, best_dev={best_dev_score:.4f}%, prior={prior_wall_sec/60.0:.1f}m)",
            flush=True,
        )

    def _one_grad_step(do_ac: bool, intr_w_now: float, ent_w_now: float | None = None) -> dict[str, torch.Tensor]:
        ent_use = entropy_weight if ent_w_now is None else ent_w_now
        agent.train()
        batch = replay.sample_sequences(batch_size=batch_size, seq_len=seq_len, dtype=torch.bfloat16, recent_bias=recent_bias)
        wm_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            wm_loss, wm_m, (all_h, all_s) = wm_fn(
                batch.obs,
                batch.action,
                batch.reward,
                batch.done,
                batch.is_first,
                train_encoder=train_encoder,
                train_bc_prior=(bc_kl_weight > 0.0),
            )
        wm_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), grad_clip)
        wm_opt.step()

        if curious_replay and "per_step_surprise" in wm_m:
            replay.update_curious_priorities(batch.lanes, batch.indices, wm_m["per_step_surprise"])

        metrics_out = dict(wm_m)
        if do_ac:
            b_cut = min(imag_burn_in, max(0, seq_len - 4))
            flat_h = all_h[:, b_cut:].reshape(-1, agent.deter_dim)
            flat_s = all_s[:, b_cut:].reshape(-1, agent.stoch_dim)
            valid_roots = (~batch.done[:, b_cut:].reshape(-1)).nonzero(as_tuple=False).squeeze(-1)
            for _ in range(max(1, ac_updates_per_wm)):
                if valid_roots.numel() >= imag_batch:
                    perm = valid_roots[torch.randperm(valid_roots.numel(), device=device)[:imag_batch]]
                else:
                    perm = torch.randint(0, flat_h.shape[0], (imag_batch,), device=device)

                ac_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    act_l, crit_l, ac_m = ac_fn(
                        flat_h[perm],
                        flat_s[perm],
                        horizon=imag_horizon,
                        gamma=gamma,
                        lam=lam,
                        entropy_weight=ent_use,
                        intrinsic_weight=intr_w_now,
                        bc_kl_weight=bc_kl_weight,
                    )
                    ac_total = act_l + crit_l
                ac_total.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), grad_clip)
                ac_opt.step()
                metrics_out.update(ac_m)

        agent.update_ema(enc_momentum=enc_ema, critic_momentum=critic_ema)
        return metrics_out

    def _run_dev_eval(env_steps: int, grad_steps: int, t_start: float) -> dict[str, Any]:
        nonlocal best_dev_score
        ev = evaluate_agent_crafter(agent, seeds=dev_seeds, device=device, sample_actions=True)
        el_min = (time.perf_counter() - t_start) / 60.0
        rec = {
            "env_steps": env_steps,
            "grad_steps": grad_steps,
            "elapsed_min": round(el_min, 2),
            "crafter_dev": ev["crafter_score"],
            "mean_reward": ev["mean_reward"],
            "ach_types": ev["achievements_unlocked_types"],
            "mean_ach": ev["mean_achievements_per_episode"],
            "mean_len": ev["mean_episode_length"],
            "unlock_rates_pct": ev["unlock_rates_pct"],
        }
        eval_history.append(rec)
        top_ach = {k: v for k, v in ev["unlock_rates_pct"].items() if v > 0.0}
        print(
            f"  [DEV EVAL @ env={env_steps:,}, grad={grad_steps:,}, {el_min:.1f}m] "
            f"Crafter Dev20 = {ev['crafter_score']:.4f}% | types={ev['achievements_unlocked_types']}/22 | "
            f"mean_ach={ev['mean_achievements_per_episode']:.2f} | len={ev['mean_episode_length']:.0f} | "
            f"({ev['wall_clock_sec']:.1f}s)\n    Unlocked: {top_ach}",
            flush=True,
        )
        if ev["crafter_score"] >= best_dev_score:
            best_dev_score = ev["crafter_score"]
            torch.save(
                {
                    "exp_id": exp_id,
                    "config": cfg,
                    "env_steps": env_steps,
                    "grad_steps": grad_steps,
                    "best_dev_score": best_dev_score,
                    "agent_state_dict": agent.state_dict(),
                },
                best_ckpt_path,
            )
        return ev

    t_wall_start = time.perf_counter()
    grad_steps = int(res_payload["grad_steps"]) if resumed_from_checkpoint else 0
    env_steps = env_steps_offset

    def _save_resume_ckpt(cur_env_steps: int, cur_grad_steps: int) -> None:
        tmp_path = resume_ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "exp_id": exp_id,
                "env_steps": cur_env_steps,
                "grad_steps": cur_grad_steps,
                "best_dev_score": best_dev_score,
                "eval_history": eval_history,
                "all_train_achievements": all_train_achievements,
                "all_train_returns": all_train_returns,
                "all_train_lengths": all_train_lengths,
                "elapsed_wall_sec": prior_wall_sec + (time.perf_counter() - t_wall_start),
                "agent_state_dict": agent.state_dict(),
                "wm_opt_state_dict": wm_opt.state_dict(),
                "ac_opt_state_dict": ac_opt.state_dict(),
            },
            tmp_path,
        )
        tmp_path.replace(resume_ckpt_path)

    if mode == "offline":
        max_minutes = float(args.max_minutes if args.max_minutes is not None else tr_cfg.get("max_minutes", 18.0))
        eval_every_steps = int(tr_cfg.get("eval_every_grad_steps", 1500))
        log_every = int(tr_cfg.get("log_every_steps", 250))

        # Compile warmup
        _ = _one_grad_step(do_ac=True, intr_w_now=intrinsic_weight)
        if device.type == "cuda":
            torch.cuda.synchronize()
        compile_sec = time.perf_counter() - t_wall_start
        print(f"[{exp_id}] Warmup/compile done in {compile_sec:.1f}s (compile={use_compile}).", flush=True)

        t_loop = time.perf_counter()
        budget_sec = max(30.0, max_minutes * 60.0 - compile_sec)
        pure_t = 0.0
        pure_n = 0

        while (time.perf_counter() - t_loop) < budget_sec:
            ts0 = time.perf_counter()
            grad_steps += 1
            do_ac = grad_steps > wm_warmup_steps
            m = _one_grad_step(do_ac=do_ac, intr_w_now=intrinsic_weight)
            pure_t += time.perf_counter() - ts0
            pure_n += 1

            if grad_steps % log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                sps = pure_n / max(pure_t, 1e-6)
                vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                ac_str = (
                    f"ret={m['ac_ret_mean'].item():.2f} ent={m['ac_ent'].item():.2f} S={m['ac_ret_scale'].item():.2f}"
                    if do_ac
                    else "WM-warmup"
                )
                print(
                    f"  grad={grad_steps:6d} | {(time.perf_counter()-t_wall_start)/60.0:5.2f}m | {sps:5.1f} step/s | "
                    f"wm={m['wm_total'].item():.3f} (lat={m['wm_lat'].item():.3f} kl={m['wm_kl'].item():.2f} rew={m['wm_rew'].item():.3f}) | "
                    f"{ac_str} | vram={vram:.2f}GiB",
                    flush=True,
                )

            if grad_steps % eval_every_steps == 0 and do_ac:
                _run_dev_eval(env_steps=0, grad_steps=grad_steps, t_start=t_wall_start)

    elif mode == "online":
        total_env_steps = int(args.total_env_steps if args.total_env_steps is not None else tr_cfg.get("total_env_steps", 250000))
        prefill_random_steps = int(tr_cfg.get("prefill_random_steps", 16000))
        env_steps_per_grad = int(tr_cfg.get("env_steps_per_grad", 16))
        eval_every_env_steps = int(tr_cfg.get("eval_every_env_steps", 50000))
        log_every_env_steps = int(tr_cfg.get("log_every_env_steps", 10000))
        base_cfg = int(args.train_seed_base if args.train_seed_base is not None else tr_cfg.get("train_seed_base", 20000))
        seed_base = base_cfg + (seed % 1000) * 32
        if seed_base >= 79000:
            seed_base = 20000 + (seed_base % 50000)

        # Episode JSONL log for exact third-party official Crafter cumulative score verification
        if resumed_from_checkpoint:
            # Rewrite JSONL strictly up to the resumed checkpoint's exact episode list to eliminate partial tail duplicates
            with episodes_jsonl_path.open("w", encoding="utf-8") as fh_init:
                for ach_i, ret_i, len_i in zip(all_train_achievements, all_train_returns, all_train_lengths):
                    fh_init.write(
                        json.dumps({"length": int(len_i), "return": round(float(ret_i), 4), "achievements": ach_i})
                        + "\n"
                    )
            episodes_fh = episodes_jsonl_path.open("a", encoding="utf-8")
        else:
            episodes_fh = episodes_jsonl_path.open("w", encoding="utf-8")

        def _record_finished_episodes(fin_list: list[dict[str, Any]], cur_env_steps: int) -> None:
            for ep in fin_list:
                recent_ep_returns.append(ep["return"])
                recent_ep_achs.append(ep["num_unlocked"])
                if len(recent_ep_returns) > 100:
                    recent_ep_returns.pop(0)
                    recent_ep_achs.pop(0)
                all_train_achievements.append(ep["achievements"])
                all_train_returns.append(float(ep["return"]))
                all_train_lengths.append(int(ep["length"]))
                episodes_fh.write(
                    json.dumps(
                        {
                            "env_step": cur_env_steps,
                            "length": int(ep["length"]),
                            "return": round(float(ep["return"]), 4),
                            "achievements": ep["achievements"],
                        }
                    )
                    + "\n"
                )
            if fin_list:
                episodes_fh.flush()

        vec_env = ParallelCrafterVecEnv(num_envs=num_envs, seed_base=seed_base, max_episode_steps=10000)
        try:
            obs_curr = vec_env.reset()
            is_first_curr = np.ones(num_envs, dtype=np.bool_)
            carry = agent.init_carry(num_envs, device)
            prev_action_t: torch.Tensor | None = None

            recent_ep_returns: list[float] = []
            recent_ep_achs: list[int] = []

            # Initial online seed fill if buffer has fewer than prefill_random_steps
            if replay.size < max(prefill_random_steps, seq_len * num_envs * 2):
                n_needed = max(prefill_random_steps, seq_len * num_envs * 2) - replay.size
                print(f"[{exp_id}] Collecting {n_needed:,} initial online warm-up env steps across {num_envs} workers...", flush=True)
                collected = 0
                while collected < n_needed:
                    if resume_rl_ckpt or resumed_from_checkpoint:
                        obs_t = (
                            torch.from_numpy(np.ascontiguousarray(obs_curr))
                            .to(device, non_blocking=True)
                            .permute(0, 3, 1, 2)
                            .to(torch.bfloat16)
                            .mul_(1.0 / 255.0)
                        )
                        is_first_t = torch.from_numpy(is_first_curr).to(device, non_blocking=True)
                        with torch.amp.autocast(
                            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                        ):
                            act_t, carry = agent.act_online(obs_t, prev_action_t, carry, is_first_t, sample=True)
                        act_np = act_t.cpu().numpy()
                        prev_action_t = act_t
                    else:
                        act_np = np.random.randint(0, agent.num_actions, size=num_envs, dtype=np.int64)
                    obs_next, rew_np, done_np, fin = vec_env.step(act_np)
                    replay.add_vectorized_step(obs_curr, act_np, rew_np, done_np, is_first_curr)
                    obs_curr = obs_next
                    is_first_curr = done_np.copy()
                    collected += num_envs
                    env_steps += num_envs
                    _record_finished_episodes(fin, env_steps)

            # Optional initial WM pre-alignment steps (skip warmup if auto-resumed, still run 1 compile step)
            warmup_now = 1 if resumed_from_checkpoint else wm_warmup_steps
            if warmup_now > 0:
                print(f"[{exp_id}] Running {warmup_now} WM/Memory warm-alignment steps (compile={use_compile})...", flush=True)
                for wi in range(warmup_now):
                    grad_steps += 1
                    _ = _one_grad_step(do_ac=(wi == warmup_now - 1), intr_w_now=intrinsic_weight)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                print(f"[{exp_id}] Warm-alignment & compile finished at {(time.perf_counter()-t_wall_start)/60.0:.2f}m.", flush=True)

            next_eval_at = ((env_steps // eval_every_env_steps) + 1) * eval_every_env_steps
            next_log_at = env_steps + log_every_env_steps
            resume_every = max(10000, int(args.resume_every_env_steps))
            next_resume_at = ((env_steps // resume_every) + 1) * resume_every
            grad_accum_env = 0
            last_metrics: dict[str, torch.Tensor] = {}

            while env_steps < total_env_steps:
                # 1. Step 16 parallel Crafter environments with live policy
                obs_t = (
                    torch.from_numpy(np.ascontiguousarray(obs_curr))
                    .to(device, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .to(torch.bfloat16)
                    .mul_(1.0 / 255.0)
                )
                is_first_t = torch.from_numpy(is_first_curr).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    act_t, carry = agent.act_online(obs_t, prev_action_t, carry, is_first_t, sample=True)
                act_np = act_t.cpu().numpy()

                obs_next, rew_np, done_np, fin = vec_env.step(act_np)
                replay.add_vectorized_step(obs_curr, act_np, rew_np, done_np, is_first_curr)
                obs_curr = obs_next
                is_first_curr = done_np.copy()
                prev_action_t = act_t
                env_steps += num_envs
                grad_accum_env += num_envs
                _record_finished_episodes(fin, env_steps)

                # 2. Gradient updates matching target replay ratio
                orig_offset = int(tr_cfg.get("env_steps_offset", 0))
                progress = min(1.0, max(0.0, (env_steps - orig_offset) / max(1, total_env_steps - orig_offset)))
                # Smoothly anneal positive intrinsic curiosity down to 20% and entropy from start -> end
                intr_w_now = intrinsic_weight * (1.0 - 0.8 * progress) if intrinsic_weight > 0.0 else intrinsic_weight
                ent_w_now = entropy_weight + (entropy_weight_end - entropy_weight) * progress

                while grad_accum_env >= env_steps_per_grad:
                    grad_accum_env -= env_steps_per_grad
                    grad_steps += 1
                    last_metrics = _one_grad_step(do_ac=True, intr_w_now=intr_w_now, ent_w_now=ent_w_now)

                # 3. Periodic logging (with live EXACT Official Cumulative Crafter Score!)
                if env_steps >= next_log_at and last_metrics:
                    next_log_at = env_steps + log_every_env_steps
                    el_min = (time.perf_counter() - t_wall_start) / 60.0
                    env_sps = env_steps / max(1e-6, time.perf_counter() - t_wall_start)
                    vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    ep_r = float(np.mean(recent_ep_returns)) if recent_ep_returns else 0.0
                    ep_a = float(np.mean(recent_ep_achs)) if recent_ep_achs else 0.0
                    cum_sc = compute_official_crafter_score(all_train_achievements)[0] if all_train_achievements else 0.0
                    l100_sc = (
                        compute_official_crafter_score(all_train_achievements[-100:])[0] if all_train_achievements else 0.0
                    )
                    print(
                        f"  env={env_steps:7d}/{total_env_steps:,} | grad={grad_steps:6d} | {el_min:5.1f}m | "
                        f"{env_sps:5.0f} env/s | CumScore={cum_sc:5.2f}% (L100={l100_sc:5.2f}%, eps={len(all_train_achievements)}) | "
                        f"ret100={ep_r:.2f} ach100={ep_a:.2f} | "
                        f"wm={last_metrics['wm_total'].item():.2f} kl={last_metrics['wm_kl'].item():.2f} "
                        f"rew={last_metrics['wm_rew'].item():.2f} | "
                        f"V={last_metrics['ac_ret_mean'].item():.2f} ent={last_metrics['ac_ent'].item():.2f} "
                        f"S={last_metrics['ac_ret_scale'].item():.2f} | vram={vram:.2f}GiB",
                        flush=True,
                    )

                # 4. Periodic Dev20 Evaluation
                if env_steps >= next_eval_at:
                    next_eval_at += eval_every_env_steps
                    _run_dev_eval(env_steps=env_steps, grad_steps=grad_steps, t_start=t_wall_start)

                # 5. Periodic atomic auto-resume checkpoint (survives server/power restarts with <=12m loss)
                if args.auto_resume and env_steps >= next_resume_at:
                    next_resume_at += resume_every
                    _save_resume_ckpt(env_steps, grad_steps)
        finally:
            vec_env.close()
            episodes_fh.close()
    else:
        raise ValueError(f"Unknown Stage-6 mode='{mode}'")

    # Final Dev20 Evaluation (skip duplicate if already evaluated at exact final env_steps)
    if eval_history and eval_history[-1]["env_steps"] == env_steps:
        last_ev = eval_history[-1]
        final_dev = {
            "num_episodes": len(dev_seeds),
            "crafter_score": last_ev["crafter_dev"],
            "mean_reward": last_ev["mean_reward"],
            "mean_episode_length": last_ev["mean_len"],
            "achievements_unlocked_types": last_ev["ach_types"],
            "mean_achievements_per_episode": last_ev["mean_ach"],
            "unlock_rates_pct": last_ev["unlock_rates_pct"],
        }
    else:
        final_dev = _run_dev_eval(env_steps=env_steps, grad_steps=grad_steps, t_start=t_wall_start)
    final_ckpt_path = ckpt_dir / f"{exp_id}_final.pt"
    torch.save(
        {
            "exp_id": exp_id,
            "config": cfg,
            "env_steps": env_steps,
            "grad_steps": grad_steps,
            "final_dev_score": final_dev["crafter_score"],
            "agent_state_dict": agent.state_dict(),
        },
        final_ckpt_path,
    )

    # Official Hafner (2021) Cumulative Score across ALL training episodes [0 .. total_env_steps]
    official_cum_res: dict[str, Any] = {}
    last100_res: dict[str, Any] = {}
    if all_train_achievements:
        cum_score, cum_rates = compute_official_crafter_score(all_train_achievements)
        official_cum_res = {
            "num_episodes": len(all_train_achievements),
            "crafter_score": cum_score,
            "mean_reward": round(float(np.mean(all_train_returns)), 4),
            "mean_episode_length": round(float(np.mean(all_train_lengths)), 1),
            "achievements_unlocked_types": sum(1 for v in cum_rates.values() if v > 0.0),
            "mean_achievements_per_episode": round(
                float(np.mean([sum(1 for v in ep.values() if v >= 1) for ep in all_train_achievements])), 3
            ),
            "unlock_rates_pct": cum_rates,
            "episodes_jsonl": str(episodes_jsonl_path.relative_to(REPO_ROOT)),
        }
        l100_score, l100_rates = compute_official_crafter_score(all_train_achievements[-100:])
        last100_res = {
            "num_episodes": min(100, len(all_train_achievements)),
            "crafter_score": l100_score,
            "mean_reward": round(float(np.mean(all_train_returns[-100:])), 4),
            "achievements_unlocked_types": sum(1 for v in l100_rates.values() if v > 0.0),
            "unlock_rates_pct": l100_rates,
        }
        print(
            f"[{exp_id}] OFFICIAL CUMULATIVE 1M SCORE (all {official_cum_res['num_episodes']:,} episodes): "
            f"{cum_score:.4f}% | mean_reward={official_cum_res['mean_reward']:.2f} | "
            f"types={official_cum_res['achievements_unlocked_types']}/22 | "
            f"Last-100ep={l100_score:.4f}%",
            flush=True,
        )

    test50_final_res: dict[str, Any] = {}
    test50_res: dict[str, Any] = {}
    if args.run_test_seeds or bool(tr_cfg.get("run_test_seeds", False)):
        # 1) Evaluate EXACT FINAL checkpoint (ZERO cherry-picking!)
        test50_final_res = evaluate_agent_crafter(agent, seeds=test_seeds, device=device, sample_actions=True)
        print(
            f"[{exp_id}] HELD-OUT TEST 50 (EXACT FINAL CKPT): Crafter Test50 = {test50_final_res['crafter_score']:.4f}% | "
            f"types={test50_final_res['achievements_unlocked_types']}/22 | mean_ach={test50_final_res['mean_achievements_per_episode']:.2f}",
            flush=True,
        )
        # 2) Also evaluate BEST Dev checkpoint on Held-out Test 50 Seeds (`90000..90049`)
        if best_ckpt_path.exists():
            best_payload = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            agent.load_state_dict(best_payload["agent_state_dict"], strict=True)
            print(
                f"[{exp_id}] Loaded best Dev checkpoint (Dev20={best_payload['best_dev_score']:.4f}% @ env={best_payload['env_steps']:,}) for Held-out Test 50 evaluation...",
                flush=True,
            )
        test50_res = evaluate_agent_crafter(agent, seeds=test_seeds, device=device, sample_actions=True)
        print(
            f"[{exp_id}] HELD-OUT TEST 50 (BEST DEV CKPT): Crafter Test50 = {test50_res['crafter_score']:.4f}% | "
            f"types={test50_res['achievements_unlocked_types']}/22 | mean_ach={test50_res['mean_achievements_per_episode']:.2f} | "
            f"len={test50_res['mean_episode_length']:.1f}",
            flush=True,
        )

    total_wall_min = (prior_wall_sec + (time.perf_counter() - t_wall_start)) / 60.0
    if resume_ckpt_path.exists():
        resume_ckpt_path.unlink(missing_ok=True)
    report = {
        "exp_id": exp_id,
        "mode": mode,
        "seed": seed,
        "params": pinfo,
        "env_steps": env_steps,
        "grad_steps": grad_steps,
        "total_wall_min": round(total_wall_min, 2),
        "official_cumulative_1m": official_cum_res,
        "last_100ep": last100_res,
        "best_dev_score": best_dev_score,
        "final_dev": final_dev,
        "held_out_test50_final": test50_final_res,
        "held_out_test50": test50_res,
        "eval_history": eval_history,
        "notes": str(cfg.get("notes", "")),
    }
    report_path = log_dir / f"{exp_id}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    append_stage6_csv(
        REPO_ROOT / "logs" / csv_name,
        {
            "exp_id": exp_id,
            "mode": mode,
            "seed": seed,
            "params_M": pinfo["total_M"],
            "env_steps": env_steps,
            "grad_steps": grad_steps,
            "wall_min": round(total_wall_min, 2),
            "official_cum_1m_score": official_cum_res.get("crafter_score", ""),
            "official_cum_1m_reward": official_cum_res.get("mean_reward", ""),
            "last100_ep_score": last100_res.get("crafter_score", ""),
            "dev_score": best_dev_score,
            "dev_ach_types": final_dev["achievements_unlocked_types"],
            "dev_mean_ach": final_dev["mean_achievements_per_episode"],
            "test50_final_score": test50_final_res.get("crafter_score", ""),
            "test50_score": test50_res.get("crafter_score", ""),
            "test50_ach_types": test50_res.get("achievements_unlocked_types", ""),
            "test50_mean_ach": test50_res.get("mean_achievements_per_episode", ""),
            "notes": str(cfg.get("notes", "")),
        },
    )
    print(f"[{exp_id}] Saved report to {report_path} (Total time: {total_wall_min:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
