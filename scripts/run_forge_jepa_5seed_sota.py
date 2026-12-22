"""Automated 5-Seed Pure From-Scratch Official 1M-Step Crafter SOTA Runner for ForgeJEPA-RL.

Protocol (100% academically bulletproof, zero shortcuts):
- Strictly 1,000,000 online environment steps per seed (ZERO offline frames, ZERO pretrained weights, ZERO pixel decoder).
- Identical locked hyperparameters across all 5 seeds (`42, 137, 2026, 777, 999`).
- Exact Hafner (2021) official cumulative score computed over EVERY training episode `[0 .. 1,000,000]`
  (with full raw JSONL episode trajectories saved per seed for independent third-party verification).
- Also evaluates BOTH exact 1M final checkpoint (zero checkpoint selection) and best Dev20 checkpoint on Held-out Test 50.
- Automatically resumes from completed seed JSONs and generates a complete 5-seed statistical summary JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [42, 137, 2026, 777, 999]
# Non-overlapping training seed bases inside [20000, 75000] (never touching Dev 10000..10019 or Test 90000..90049)
SEED_BASES = {
    42: 20000,
    137: 30000,
    2026: 40000,
    777: 50000,
    999: 60000,
}


def aggregate_5seed(log_dir: Path, seeds: list[int], prefix: str) -> dict[str, Any]:
    reports = []
    for s in seeds:
        p = log_dir / f"{prefix}_s{s}.json"
        if p.exists():
            reports.append(json.loads(p.read_text(encoding="utf-8")))
    if not reports:
        return {}

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "mean": round(float(arr.mean()), 4),
            "std_ddof0": round(float(arr.std(ddof=0)), 4),
            "std_ddof1": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "values": [round(float(x), 4) for x in arr.tolist()],
        }

    cum_scores = [r["official_cumulative_1m"]["crafter_score"] for r in reports if r.get("official_cumulative_1m")]
    cum_rews = [r["official_cumulative_1m"]["mean_reward"] for r in reports if r.get("official_cumulative_1m")]
    last100_scores = [r["last_100ep"]["crafter_score"] for r in reports if r.get("last_100ep")]
    test50_final = [r["held_out_test50_final"]["crafter_score"] for r in reports if r.get("held_out_test50_final")]
    test50_best = [r["held_out_test50"]["crafter_score"] for r in reports if r.get("held_out_test50")]
    dev_peaks = [r["best_dev_score"] for r in reports]
    wall_mins = [r["total_wall_min"] for r in reports]

    # Per-achievement mean unlock rate across seeds (official cumulative 1M)
    ach_keys = sorted(reports[0]["official_cumulative_1m"]["unlock_rates_pct"].keys()) if cum_scores else []
    ach_mean_cum = {}
    for k in ach_keys:
        vals = [r["official_cumulative_1m"]["unlock_rates_pct"][k] for r in reports]
        ach_mean_cum[k] = round(float(np.mean(vals)), 2)

    summary = {
        "prefix": prefix,
        "completed_seeds": [r["seed"] for r in reports],
        "params_M": reports[0]["params"]["total_M"],
        "official_cumulative_1m_score": _stats(cum_scores) if cum_scores else {},
        "official_cumulative_1m_reward": _stats(cum_rews) if cum_rews else {},
        "last_100ep_score": _stats(last100_scores) if last100_scores else {},
        "held_out_test50_final_score": _stats(test50_final) if test50_final else {},
        "held_out_test50_best_dev_score": _stats(test50_best) if test50_best else {},
        "dev20_peak_score": _stats(dev_peaks),
        "wall_min_per_seed": _stats(wall_mins),
        "official_cumulative_1m_unlock_rates_mean_pct": ach_mean_cum,
    }
    out_path = log_dir / f"{prefix}_5seed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-seed official 1M-step ForgeJEPA-RL SOTA benchmark.")
    parser.add_argument("--config", type=str, default="configs/forge_jepa_sota/forge_jepa_rl_1m_scratch.yaml")
    parser.add_argument("--prefix", type=str, default="forge_jepa_rl_1m_scratch")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--log-subdir", type=str, default="forge_jepa_sota")
    parser.add_argument("--csv-name", type=str, default="forge_jepa_sota_experiments.csv")
    args = parser.parse_args()

    log_dir = REPO_ROOT / "logs" / args.log_subdir
    log_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    for idx, s in enumerate(args.seeds, start=1):
        exp_id = f"{args.prefix}_s{s}"
        report_path = log_dir / f"{exp_id}.json"
        if report_path.exists():
            print(f"[5-Seed Runner] ({idx}/{len(args.seeds)}) {exp_id} already finished, skipping.", flush=True)
            continue

        base = SEED_BASES.get(s, 20000 + (idx * 8000))
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_core_jepa_rl.py"),
            "--config",
            args.config,
            "--exp-id",
            exp_id,
            "--seed",
            str(s),
            "--train-seed-base",
            str(base),
            "--log-subdir",
            args.log_subdir,
            "--csv-name",
            args.csv_name,
            "--run-test-seeds",
            "--auto-resume",
            "--resume-every-env-steps",
            "50000",
        ]
        print(f"\n{'='*88}\n[5-Seed Runner] ({idx}/{len(args.seeds)}) Launching {exp_id} (seed={s}, base={base})\n{'='*88}", flush=True)
        res = subprocess.run(cmd, cwd=str(REPO_ROOT))
        if res.returncode != 0:
            print(f"[5-Seed Runner] ERROR: {exp_id} exited with code {res.returncode}!", flush=True)
            sys.exit(res.returncode)

        # Update rolling aggregate after every seed
        summary = aggregate_5seed(log_dir, args.seeds, args.prefix)
        cum = summary.get("official_cumulative_1m_score", {})
        t50f = summary.get("held_out_test50_final_score", {})
        print(
            f"[5-Seed Runner] Progress {len(summary.get('completed_seeds', []))}/{len(args.seeds)} | "
            f"Official Cum 1M = {cum.get('mean', 0):.2f}% ± {cum.get('std_ddof1', 0):.2f}% | "
            f"Test50(Final) = {t50f.get('mean', 0):.2f}% ± {t50f.get('std_ddof1', 0):.2f}%",
            flush=True,
        )

    final_summary = aggregate_5seed(log_dir, args.seeds, args.prefix)
    elapsed_hr = (time.perf_counter() - t_all) / 3600.0
    print(f"\n[5-Seed Runner] ALL {len(args.seeds)} SEEDS COMPLETE in {elapsed_hr:.2f} hours!", flush=True)
    print(json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
