"""Evaluate an already-trained checkpoint on the full Read-Only Referee Suite including Held-out 50 Test Seeds.

Strictly invokes SHA256-locked `eval/run_referee.py` without modifying any eval code or data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.integrity import verify_integrity
from eval.run_referee import evaluate_world_model
from src.models.jepa_world_model import build_world_model_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Referee + Held-out 50 Test Seeds on a saved checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument("--csv-path", type=str, default="logs/experiments.csv")
    args = parser.parse_args()

    verify_integrity(REPO_ROOT, strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = REPO_ROOT / args.checkpoint
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload["config"]
    exp_id = args.exp_id or f"{payload['exp_id']}_test50"

    model = build_world_model_from_config(cfg["model"]).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    ds_path = REPO_ROOT / cfg["train"]["dataset_path"]
    context_len = int(cfg["train"].get("context_len", 1))
    sps = float(payload.get("steps_per_sec", 0.0))

    print(f"[{exp_id}] Running Full Read-Only Referee + Held-out Test 50 Seeds on {ckpt_path.name}...", flush=True)
    report = evaluate_world_model(
        model=model,
        dataset_path=ds_path,
        exp_id=exp_id,
        parent_id=str(cfg.get("parent_id", "none")),
        axis=str(cfg.get("axis", "stack")),
        steps_per_sec=sps,
        context_len=max(1, context_len),
        run_l2_l3=True,
        run_test_seeds=True,
        strict_integrity=True,
        notes=str(cfg.get("notes", "")),
        append_csv_path=args.csv_path,
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
