"""Unified Wall-Clock Budgeted JEPA Pretraining & Automatic Referee Evaluation Runner.

Supports:
- Fast Screen (`--max-minutes 5 --skip-l2-l3` or full L1/L2/L3)
- Full 25-30 min Baseline & Module Exploration Runs (`--max-minutes 25`)
- Milestone Held-out 50-Seed Verification (`--run-test-seeds`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.integrity import verify_integrity
from eval.l1_representation import compute_representation_health
from eval.run_referee import evaluate_world_model
from src.data.gpu_dataset import VRAMResidentDataset
from src.models.jepa_world_model import ConfigurableJEPAWorldModel, build_world_model_from_config


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_adamw(model: ConfigurableJEPAWorldModel, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "pos_embed" in name or "act_embed" in name or "norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = torch.cuda.is_available()
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=use_fused)


def cosine_schedule(progress: float, base_val: float, end_val: float, warmup_frac: float = 0.0) -> float:
    p = max(0.0, min(1.0, progress))
    if warmup_frac > 0.0 and p < warmup_frac:
        return base_val * (p / warmup_frac)
    denom = max(1e-6, 1.0 - warmup_frac)
    cp = (p - warmup_frac) / denom
    return end_val + 0.5 * (base_val - end_val) * (1.0 + math.cos(math.pi * cp))


@torch.no_grad()
def quick_val_snapshot(
    model: ConfigurableJEPAWorldModel,
    dataset: VRAMResidentDataset,
    context_len: int,
    horizon: int,
    batch_size: int = 256,
) -> dict[str, float]:
    """<0.4s online health & dynamics snapshot on `val_id` to record clear convergence curve."""
    was_training = model.training
    model.eval()
    seq_len = context_len + horizon
    valid_starts = dataset.get_valid_start_indices("val_id", seq_len=seq_len)
    step_stride = max(1, valid_starts.shape[0] // batch_size)
    starts = valid_starts[::step_stride][:batch_size]
    batch = dataset.fetch_sequences_by_starts(starts, seq_len=seq_len, dtype=torch.bfloat16)

    zeros = torch.zeros((starts.shape[0], 1), dtype=batch.action.dtype, device=dataset.device)
    prev_act = torch.cat([zeros, batch.action[:, :-1]], dim=1)

    with torch.amp.autocast(device_type=dataset.device.type, dtype=torch.bfloat16, enabled=(dataset.device.type == "cuda")):
        _, val_metrics = model.compute_pretrain_loss(
            batch.obs, batch.action, context_len=context_len, reward_seq=batch.reward, done_seq=batch.done
        )
        z_full, _ = model.encode_observations(batch.obs, prev_actions=prev_act)
        z_hat = model.imagine_rollout(
            obs_context=batch.obs[:, :context_len],
            future_actions=batch.action[:, context_len - 1 : context_len - 1 + horizon],
            context_prev_actions=prev_act[:, :context_len],
        )

    z0 = z_full[:, context_len - 1, :].to(torch.float32)
    z1_true = z_full[:, context_len, :].to(torch.float32)
    z1_hat = z_hat[:, 0, :].to(torch.float32)
    zh_true = z_full[:, context_len + horizon - 1, :].to(torch.float32)
    zh_hat = z_hat[:, horizon - 1, :].to(torch.float32)

    health = compute_representation_health(z0)

    d1_denom = (z1_true - z0).square().sum(dim=-1).mean().item()
    d1_num = (z1_hat - z1_true).square().sum(dim=-1).mean().item()
    delta_r2_k1 = 1.0 - (d1_num / max(d1_denom, 1e-12))

    dh_denom = (zh_true - z0).square().sum(dim=-1).mean().item()
    dh_num = (zh_hat - zh_true).square().sum(dim=-1).mean().item()
    delta_r2_kh = 1.0 - (dh_num / max(dh_denom, 1e-12))

    if was_training:
        model.train()

    return {
        "val_loss_total": round(float(val_metrics["loss_total"].item()), 5),
        "val_tok_l1_h1": round(float(val_metrics["tok_l1_h1"].item()), 5),
        "val_eff_rank": health["effective_rank"],
        "val_mean_std": health["mean_std"],
        "val_delta_r2_k1": round(delta_r2_k1, 4),
        f"val_delta_r2_k{horizon}": round(delta_r2_kh, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Action-Conditioned JEPA World Model on Crafter.")
    parser.add_argument("--config", type=str, default="configs/baseline_10m.yaml")
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--max-minutes", type=float, default=None, help="Override pretraining wall-clock minutes.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--skip-l2-l3", action="store_true", help="Fast screen L1-only evaluation.")
    parser.add_argument("--run-test-seeds", action="store_true", help="Also evaluate Held-out 50 Test Seeds.")
    parser.add_argument("--dry-run", action="store_true", help="Print parameter breakdown and exit.")
    parser.add_argument("--csv-path", type=str, default="logs/experiments.csv")
    args = parser.parse_args()

    # 1. Verify Referee Integrity BEFORE spending GPU compute!
    verify_integrity(REPO_ROOT, strict=True)

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    exp_id = args.exp_id or str(cfg["exp_id"])
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_all_seeds(seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    tr_cfg = cfg["train"]
    max_minutes = float(args.max_minutes if args.max_minutes is not None else tr_cfg.get("max_minutes", 25.0))
    batch_size = int(args.batch_size if args.batch_size is not None else tr_cfg.get("batch_size", 192))
    context_len = int(tr_cfg.get("context_len", 1))
    horizon = int(tr_cfg.get("rollout_horizon", 5))
    seq_len = context_len + horizon

    # 2. Build Model & Check Hard 5M - 20M Parameter Budget
    model = build_world_model_from_config(cfg["model"]).to(device)
    n_trainable = model.trainable_parameter_count()
    params_m = n_trainable / 1e6
    enc_m = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad) / 1e6
    pred_m = sum(p.numel() for p in model.predictor.parameters() if p.requires_grad) / 1e6
    mem_m = sum(p.numel() for p in model.memory_mod.parameters() if p.requires_grad) / 1e6
    stoch_m = sum(p.numel() for p in model.stochastic_mod.parameters() if p.requires_grad) / 1e6
    aux_m = sum(p.numel() for p in model.auxiliary_mod.parameters() if p.requires_grad) / 1e6
    print(
        f"[{exp_id}] Params: Total={params_m:.3f}M (Encoder={enc_m:.3f}M, Predictor={pred_m:.3f}M, "
        f"Memory={mem_m:.3f}M, Stochastic={stoch_m:.3f}M, AuxTrainOnly={aux_m:.3f}M) | Device: {device}",
        flush=True,
    )
    if not (5.0 <= params_m <= 20.0):
        raise ValueError(f"Hard parameter budget violated: {params_m:.3f}M not in [5.0M, 20.0M]!")
    if args.dry_run:
        return

    # 3. Load VRAM-Resident Dataset WITHOUT ground truth during pretraining (zero leakage!)
    ds_path = REPO_ROOT / tr_cfg["dataset_path"]
    t_load = time.perf_counter()
    dataset = VRAMResidentDataset(ds_path, device=device, load_gt_for_eval=False)
    print(
        f"[{exp_id}] Loaded {dataset.num_frames:,} frames into VRAM ({dataset.vram_gib:.2f} GiB) "
        f"in {time.perf_counter() - t_load:.2f}s"
    )

    base_lr = float(tr_cfg.get("lr", 4e-4))
    min_lr = float(tr_cfg.get("min_lr", 4e-5))
    warmup_frac = float(tr_cfg.get("warmup_fraction", 0.05))
    weight_decay = float(tr_cfg.get("weight_decay", 0.02))
    grad_clip = float(tr_cfg.get("grad_clip", 3.0))
    ema_start = float(tr_cfg.get("ema_start", 0.990))
    ema_end = float(tr_cfg.get("ema_end", 0.9985))
    use_compile = bool(tr_cfg.get("compile", True)) and not args.no_compile

    optimizer = build_adamw(model, lr=base_lr, weight_decay=weight_decay)

    loss_fn = torch.compile(model.compute_pretrain_loss) if use_compile else model.compute_pretrain_loss

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 777)

    total_budget_sec = max_minutes * 60.0
    t_wall_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None

    # Warmup / compile step (1 step)
    model.train()
    warm_batch = dataset.sample_sequences(batch_size=batch_size, seq_len=seq_len, split="train", generator=gen)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        w_loss, _ = loss_fn(warm_batch.obs, warm_batch.action, context_len, warm_batch.reward, warm_batch.done)
    w_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    model.update_ema(ema_start)
    if device.type == "cuda":
        torch.cuda.synchronize()
    compile_sec = time.perf_counter() - t_wall_start
    print(f"[{exp_id}] Warmup/compile step complete in {compile_sec:.1f}s (compile={use_compile}).")

    curve_logs: list[dict[str, Any]] = []
    init_snap = quick_val_snapshot(model, dataset, context_len=context_len, horizon=horizon)
    curve_logs.append({"step": 1, "elapsed_sec": round(compile_sec, 1)} | init_snap)
    print(f"  [Init Val] {init_snap}")

    t_loop_start = time.perf_counter()
    loop_budget_sec = max(10.0, total_budget_sec - compile_sec)
    last_val_time = t_loop_start
    val_every_sec = float(tr_cfg.get("val_check_every_sec", 240.0))
    log_every_steps = int(tr_cfg.get("log_every_steps", 250))

    step = 1
    pure_train_time = 0.0
    pure_train_steps = 0

    while True:
        now = time.perf_counter()
        elapsed_loop = now - t_loop_start
        if elapsed_loop >= loop_budget_sec:
            break

        t_step0 = time.perf_counter()
        progress = min(1.0, elapsed_loop / loop_budget_sec)
        lr_now = cosine_schedule(progress, base_lr, min_lr, warmup_frac=warmup_frac)
        ema_tau = ema_end - 0.5 * (ema_end - ema_start) * (1.0 + math.cos(math.pi * progress))

        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch = dataset.sample_sequences(batch_size=batch_size, seq_len=seq_len, split="train", generator=gen)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, step_metrics = loss_fn(batch.obs, batch.action, context_len, batch.reward, batch.done)

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        model.update_ema(ema_tau)

        step += 1
        pure_train_steps += 1
        pure_train_time += time.perf_counter() - t_step0

        if step % log_every_steps == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            loss_val = float(step_metrics["loss_total"].item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"NaN/Inf loss encountered at step {step}")
            h1_val = float(step_metrics["tok_l1_h1"].item())
            hH_val = float(step_metrics[f"tok_l1_h{horizon}"].item())
            gn_val = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
            sps = pure_train_steps / max(pure_train_time, 1e-6)
            el_min = (time.perf_counter() - t_wall_start) / 60.0
            vram_peak = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"  step={step:6d} | {el_min:5.2f}m | {sps:5.1f} step/s | "
                f"loss={loss_val:.4f} (h1={h1_val:.4f}, "
                f"h{horizon}={hH_val:.4f}) | "
                f"gnorm={gn_val:.2f} | lr={lr_now:.2e} | ema={ema_tau:.4f} | vram={vram_peak:.2f}GiB",
                flush=True,
            )

        if (time.perf_counter() - last_val_time) >= val_every_sec:
            snap = quick_val_snapshot(model, dataset, context_len=context_len, horizon=horizon)
            el_sec = round(time.perf_counter() - t_wall_start, 1)
            sps = round(pure_train_steps / max(pure_train_time, 1e-6), 2)
            rec = {"step": step, "elapsed_sec": el_sec, "steps_per_sec": sps} | snap
            curve_logs.append(rec)
            print(f"  [Val @ {el_sec/60.0:.1f}m] {snap}", flush=True)
            last_val_time = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_train_sec = time.perf_counter() - t_wall_start
    avg_sps = pure_train_steps / max(pure_train_time, 1e-6)
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

    final_snap = quick_val_snapshot(model, dataset, context_len=context_len, horizon=horizon)
    curve_logs.append(
        {"step": step, "elapsed_sec": round(total_train_sec, 1), "steps_per_sec": round(avg_sps, 2)} | final_snap
    )
    print(
        f"[{exp_id}] Training finished: {step} steps in {total_train_sec/60.0:.2f} min "
        f"({avg_sps:.2f} steps/sec, peak VRAM={peak_vram_gib:.2f} GiB). Final Val: {final_snap}",
        flush=True,
    )

    # Save checkpoint & training curve BEFORE referee evaluation
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{exp_id}.pt"
    torch.save(
        {
            "exp_id": exp_id,
            "config": cfg,
            "step": step,
            "trainable_params": n_trainable,
            "steps_per_sec": round(avg_sps, 2),
            "total_train_sec": round(total_train_sec, 2),
            "peak_vram_gib": round(peak_vram_gib, 3),
            "model_state_dict": model.state_dict(),
            "target_encoder_state_dict": model.target_encoder.state_dict() if model.target_encoder else None,
        },
        ckpt_path,
    )

    runs_dir = REPO_ROOT / "logs" / "train_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{exp_id}_curve.json").write_text(
        json.dumps(
            {
                "exp_id": exp_id,
                "trainable_params": n_trainable,
                "params_M": round(params_m, 3),
                "batch_size": batch_size,
                "seq_len": seq_len,
                "total_steps": step,
                "steps_per_sec": round(avg_sps, 2),
                "frames_seen_millions": round((step * batch_size * seq_len) / 1e6, 2),
                "compile_sec": round(compile_sec, 2),
                "total_train_sec": round(total_train_sec, 2),
                "peak_vram_gib": round(peak_vram_gib, 3),
                "curve": curve_logs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Free training dataset (without GT) before loading referee dataset (with GT) so VRAM stays <6 GiB
    del dataset
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[{exp_id}] Running Read-Only Referee Suite (L2/L3={not args.skip_l2_l3}, Test50={args.run_test_seeds})...",
        flush=True,
    )
    report = evaluate_world_model(
        model=model,
        dataset_path=ds_path,
        exp_id=exp_id,
        parent_id=str(cfg.get("parent_id", "none")),
        axis=str(cfg.get("axis", "baseline")),
        steps_per_sec=avg_sps,
        context_len=max(1, context_len),
        run_l2_l3=not args.skip_l2_l3,
        run_test_seeds=args.run_test_seeds,
        strict_integrity=True,
        notes=str(cfg.get("notes", "")),
        append_csv_path=args.csv_path,
    )
    print(f"[{exp_id}] Referee Complete! Summary:")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
