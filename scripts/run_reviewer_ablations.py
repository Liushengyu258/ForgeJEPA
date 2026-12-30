"""Interleaved Reviewer-Requested Controlled Ablation Queue (B1, B2, B3).

Runs locked 1M-step pure from-scratch ablations with automatic 50k atomic checkpoint resume
and rolling summary aggregation:
  - B2 (`ablation_b2_v3_no_core_geom`): Exact v3 with Stage-I Shared Latent Geometry disabled
    (`core_reg_weight=0.0, core_aux_weight=0.0`) — isolates Stage I -> Stage II online contribution.
  - B1 (`ablation_b1_resnet_tr32`): Exact v3 ResNet at TR=32 (`env_steps_per_grad=16`) —
    decouples ResNet inductive bias from Replay Ratio `TR: 32 -> 51.2`.
  - B3 (`ablation_b3_vit_tr51`): ViT at TR=51.2 (`env_steps_per_grad=10`) — completes the 2x2 factorial.

Interleaves seeds (`42 -> 137 -> 2026`) across B2 and B1 so both primary ablations deliver early
Seed-42 results within ~7 hours and full 3-seed results within ~21.5 hours on 1x RTX 4060 Ti.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_forge_jepa_5seed_sota import SEED_BASES, aggregate_5seed

DEFAULT_SEEDS = [42, 137, 2026]


def run_one(config: str, prefix: str, seed: int, log_subdir: str, csv_name: str, all_seeds: list[int]) -> None:
    log_dir = REPO_ROOT / "logs" / log_subdir
    log_dir.mkdir(parents=True, exist_ok=True)
    exp_id = f"{prefix}_s{seed}"
    report_path = log_dir / f"{exp_id}.json"
    if report_path.exists():
        print(f"[Ablation Queue] {exp_id} already finished, skipping.", flush=True)
        aggregate_5seed(log_dir, all_seeds, prefix)
        return

    base = SEED_BASES.get(seed, 20000)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_core_jepa_rl.py"),
        "--config",
        config,
        "--exp-id",
        exp_id,
        "--seed",
        str(seed),
        "--train-seed-base",
        str(base),
        "--log-subdir",
        log_subdir,
        "--csv-name",
        csv_name,
        "--run-test-seeds",
        "--auto-resume",
        "--resume-every-env-steps",
        "50000",
    ]
    print(f"\n{'='*88}\n[Ablation Queue] Launching {exp_id} (config={config}, seed={seed}, base={base})\n{'='*88}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0:
        print(f"[Ablation Queue] ERROR: {exp_id} exited with code {res.returncode}!", flush=True)
        sys.exit(res.returncode)

    summary = aggregate_5seed(log_dir, all_seeds, prefix)
    cum = summary.get("official_cumulative_1m_score", {})
    t50f = summary.get("held_out_test50_final_score", {})
    print(
        f"[Ablation Queue] Updated {prefix} ({len(summary.get('completed_seeds', []))}/{len(all_seeds)} seeds) | "
        f"Official Cum 1M = {cum.get('mean', 0):.2f}% ± {cum.get('std_ddof1', 0):.2f}% | "
        f"Test50(Final) = {t50f.get('mean', 0):.2f}% ± {t50f.get('std_ddof1', 0):.2f}%",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interleaved reviewer-requested B1/B2/B3 ablations.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--include-b3", action="store_true", help="Also run B3 (ViT @ TR=51.2) after B1 & B2.")
    parser.add_argument("--log-subdir", type=str, default="forge_jepa_sota")
    parser.add_argument("--csv-name", type=str, default="forge_jepa_sota_experiments.csv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    # Phase 1: Interleave B2 (v3 w/o Shared Latent Geometry) and B1 (ResNet @ TR=32) per seed
    for s in args.seeds:
        run_one(
            config="configs/forge_jepa_sota/ablation_b2_v3_no_core_geom.yaml",
            prefix="ablation_b2_v3_no_core_geom",
            seed=s,
            log_subdir=args.log_subdir,
            csv_name=args.csv_name,
            all_seeds=args.seeds,
        )
        run_one(
            config="configs/forge_jepa_sota/ablation_b1_resnet_tr32.yaml",
            prefix="ablation_b1_resnet_tr32",
            seed=s,
            log_subdir=args.log_subdir,
            csv_name=args.csv_name,
            all_seeds=args.seeds,
        )

    # Phase 2 (optional): Complete 2x2 factorial with B3 (ViT @ TR=51.2)
    if args.include_b3:
        for s in args.seeds:
            run_one(
                config="configs/forge_jepa_sota/ablation_b3_vit_tr51.yaml",
                prefix="ablation_b3_vit_tr51",
                seed=s,
                log_subdir=args.log_subdir,
                csv_name=args.csv_name,
                all_seeds=args.seeds,
            )

    elapsed_hr = (time.perf_counter() - t0) / 3600.0
    print(f"\n[Ablation Queue] ALL REQUESTED ABLATIONS COMPLETE in {elapsed_hr:.2f} hours!", flush=True)


if __name__ == "__main__":
    main()
