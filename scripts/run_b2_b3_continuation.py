"""Continuation GPU Queue: Complete B2 to 5 Seeds (s777/s999), then B3 (ViT@TR51 s42/137/2026), then B1 to 5 Seeds.

Every run uses `--auto-resume` (50k atomic checkpoints) so B3 s42 automatically resumes
from its saved 150k checkpoint without losing a single step.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_forge_jepa_5seed_sota import SEED_BASES, aggregate_5seed

LOG_SUBDIR = "forge_jepa_sota"
CSV_NAME = "forge_jepa_sota_experiments.csv"
SEEDS_5 = [42, 137, 2026, 777, 999]
SEEDS_3 = [42, 137, 2026]


def run_seed(config: str, prefix: str, seed: int, agg_seeds: list[int]) -> None:
    log_dir = REPO_ROOT / "logs" / LOG_SUBDIR
    log_dir.mkdir(parents=True, exist_ok=True)
    exp_id = f"{prefix}_s{seed}"
    report_path = log_dir / f"{exp_id}.json"
    if report_path.exists():
        print(f"[ContQueue] {exp_id} already finished, skipping.", flush=True)
        aggregate_5seed(log_dir, agg_seeds, prefix)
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
        LOG_SUBDIR,
        "--csv-name",
        CSV_NAME,
        "--run-test-seeds",
        "--auto-resume",
        "--resume-every-env-steps",
        "50000",
    ]
    print(f"\n{'='*88}\n[ContQueue] Launching {exp_id} (seed={seed}, base={base}, auto-resume=True)\n{'='*88}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0:
        print(f"[ContQueue] ERROR: {exp_id} exited with code {res.returncode}!", flush=True)
        sys.exit(res.returncode)

    summary = aggregate_5seed(log_dir, agg_seeds, prefix)
    cum = summary.get("official_cumulative_1m_score", {})
    l100 = summary.get("last_100ep_score", {})
    t50f = summary.get("held_out_test50_final_score", {})
    print(
        f"[ContQueue] Updated {prefix} ({len(summary.get('completed_seeds', []))}/{len(agg_seeds)} seeds) | "
        f"Official Cum 1M = {cum.get('mean', 0):.2f}% ± {cum.get('std_ddof1', 0):.2f}% | "
        f"Last100 = {l100.get('mean', 0):.2f}% | Test50(Final) = {t50f.get('mean', 0):.2f}%",
        flush=True,
    )


def main() -> None:
    t0 = time.perf_counter()

    # 1. Finish B2 (v3 w/o Shared Latent Geometry) to full 5 seeds (42, 137, 2026 already done -> run 777, 999)
    for s in [777, 999]:
        run_seed("configs/forge_jepa_sota/ablation_b2_v3_no_core_geom.yaml", "ablation_b2_v3_no_core_geom", s, SEEDS_5)

    # 2. Resume & finish B3 (ViT @ TR=51.2) across 3 seeds (s42 resumes from 150k ckpt -> then s137, s2026)
    for s in SEEDS_3:
        run_seed("configs/forge_jepa_sota/ablation_b3_vit_tr51.yaml", "ablation_b3_vit_tr51", s, SEEDS_3)

    # 3. Bonus: Complete B1 (ResNet @ TR=32) to full 5 seeds (s777, s999)
    for s in [777, 999]:
        run_seed("configs/forge_jepa_sota/ablation_b1_resnet_tr32.yaml", "ablation_b1_resnet_tr32", s, SEEDS_5)

    elapsed_hr = (time.perf_counter() - t0) / 3600.0
    print(f"\n[ContQueue] ALL CONTINUATION ABLATIONS COMPLETE in {elapsed_hr:.2f} hours!", flush=True)


if __name__ == "__main__":
    main()
