"""Unified Three-Tier Referee Runner (L1 + L2 + L3) with SHA256 Anti-Tamper Enforcement.

Usage from Python (inside training / experiment harness):
    from eval.run_referee import evaluate_world_model
    report = evaluate_world_model(
        model=my_jepa_model,
        exp_id="exp_001_baseline",
        parent_id="none",
        axis="baseline",
        steps_per_sec=115.4,
        run_test_seeds=False,
    )
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Optional

import torch
import yaml

from eval.integrity import verify_integrity
from eval.l1_representation import run_l1_evaluation
from eval.l2_policy_value import train_l2_adapter
from eval.l3_crafter_rollout import evaluate_crafter_rollouts
from src.data.gpu_dataset import VRAMResidentDataset
from src.interfaces import JEPAWorldModel

REPO_ROOT = Path(__file__).resolve().parents[1]

CSV_COLUMNS = [
    "exp_id",
    "parent_id",
    "axis",
    "params_M",
    "steps_per_sec",
    "eff_rank",
    "hud_vitals_r2",
    "hud_inv_r2",
    "imag_probe_k1",
    "imag_probe_k5",
    "imag_probe_k15",
    "recall1_k5",
    "crafter_dev",
    "crafter_test",
    "verdict",
    "notes",
]


def load_eval_config(config_path: Optional[Path] = None) -> dict[str, Any]:
    cfg_file = config_path or (REPO_ROOT / "configs" / "data_and_eval.yaml")
    return yaml.safe_load(cfg_file.read_text(encoding="utf-8"))


def evaluate_world_model(
    model: JEPAWorldModel,
    dataset: Optional[VRAMResidentDataset] = None,
    dataset_path: Optional[str | Path] = None,
    exp_id: str = "exp_unnamed",
    parent_id: str = "none",
    axis: str = "unknown",
    steps_per_sec: float = 0.0,
    context_len: int = 4,
    run_l2_l3: bool = True,
    run_test_seeds: bool = False,
    strict_integrity: bool = True,
    notes: str = "",
    output_dir: str | Path = "logs/referee_reports",
    append_csv_path: Optional[str | Path] = "logs/experiments.csv",
) -> dict[str, Any]:
    """Run L1 (and optionally L2 + L3) referee evaluation after verifying SHA256 lock."""
    t_total = time.perf_counter()

    # 1. Enforce SHA256 integrity of eval/ & config
    integrity_report = verify_integrity(REPO_ROOT, strict=strict_integrity)

    cfg = load_eval_config()
    device = next(model.parameters()).device

    # 2. Load dataset with Ground-Truth ONLY inside referee if not already passed
    owns_dataset = False
    if dataset is None or dataset.gt is None:
        ds_dir = Path(dataset_path) if dataset_path is not None else (REPO_ROOT / cfg["dataset"]["path"])
        dataset = VRAMResidentDataset(ds_dir, device=device, load_gt_for_eval=True)
        owns_dataset = True

    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

    # 3. Tier 1: Representation Health, Retrieval & Multi-Step Imagination Probes
    t_l1 = time.perf_counter()
    l1_report = run_l1_evaluation(
        model=model,
        dataset=dataset,
        cfg_l1=cfg["referee"]["l1"],
        context_len=context_len,
    )
    l1_sec = round(time.perf_counter() - t_l1, 2)

    # 4. Tier 2 & Tier 3: Fixed-Budget TD-MPC2 Adapter + Real Crafter Rollouts
    l2_report: dict[str, Any] = {}
    l3_dev_report: dict[str, Any] = {}
    l3_test_report: dict[str, Any] = {}

    if run_l2_l3:
        t_l2 = time.perf_counter()
        planner, l2_metrics = train_l2_adapter(
            model=model,
            dataset=dataset,
            cfg_l2=cfg["referee"]["l2"],
        )
        l2_report = l2_metrics | {"wall_clock_sec": round(time.perf_counter() - t_l2, 2)}

        l3_cfg = cfg["referee"]["l3"]
        dev_start = int(l3_cfg["dev_seeds"]["start"])
        dev_count = int(l3_cfg["dev_seeds"]["count"])
        dev_seeds = list(range(dev_start, dev_start + dev_count))

        l3_dev_report = evaluate_crafter_rollouts(
            model=model,
            planner=planner,
            seeds=dev_seeds,
            max_episode_steps=int(l3_cfg["max_episode_steps"]),
            use_mppi=True,
        )

        if run_test_seeds:
            test_start = int(l3_cfg["test_seeds"]["start"])
            test_count = int(l3_cfg["test_seeds"]["count"])
            test_seeds = list(range(test_start, test_start + test_count))
            l3_test_report = evaluate_crafter_rollouts(
                model=model,
                planner=planner,
                seeds=test_seeds,
                max_episode_steps=int(l3_cfg["max_episode_steps"]),
                use_mppi=True,
            )

    if owns_dataset:
        del dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eff_rank = l1_report["health"]["effective_rank"]
    min_rank_warn = float(cfg["referee"]["l1"].get("min_effective_rank_warn", 16.0))
    collapsed = eff_rank < min_rank_warn or l1_report["health"]["dead_dims_fraction"] > 0.5
    verdict = "COLLAPSED" if collapsed else "EVALUATED"

    summary_row = {
        "exp_id": exp_id,
        "parent_id": parent_id,
        "axis": axis,
        "params_M": params_m,
        "steps_per_sec": round(float(steps_per_sec), 2),
        "eff_rank": eff_rank,
        "hud_vitals_r2": l1_report["perception_probe_k0"]["vitals_r2"],
        "hud_inv_r2": l1_report["perception_probe_k0"]["inventory_r2"],
        "imag_probe_k1": l1_report["imagination_probe"]["k1"]["probe_composite"],
        "imag_probe_k5": l1_report["imagination_probe"]["k5"]["probe_composite"],
        "imag_probe_k15": l1_report["imagination_probe"]["k15"]["probe_composite"],
        "recall1_k5": l1_report["retrieval_val_id"]["recall1_k5"],
        "crafter_dev": l3_dev_report.get("crafter_score", ""),
        "crafter_test": l3_test_report.get("crafter_score", ""),
        "verdict": verdict,
        "notes": notes,
    }

    full_report = {
        "exp_id": exp_id,
        "parent_id": parent_id,
        "axis": axis,
        "params_M": params_m,
        "steps_per_sec": round(float(steps_per_sec), 2),
        "integrity": integrity_report,
        "summary": summary_row,
        "l1": l1_report,
        "l1_wall_clock_sec": l1_sec,
        "l2": l2_report,
        "l3_dev": l3_dev_report,
        "l3_test": l3_test_report,
        "total_eval_wall_clock_sec": round(time.perf_counter() - t_total, 2),
    }

    out_dir = REPO_ROOT / Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{exp_id}.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if append_csv_path is not None:
        csv_file = REPO_ROOT / Path(append_csv_path)
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_file.exists()
        with csv_file.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(summary_row)

    return full_report
