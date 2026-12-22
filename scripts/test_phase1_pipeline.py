"""End-to-End Phase 1 Acceptance Test: VRAM Dataset + Anti-Collapse Guard + SHA256 Lock + L1/L2/L3 Referee."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.integrity import IntegrityViolationError, verify_integrity
from eval.l1_representation import run_l1_evaluation
from eval.run_referee import evaluate_world_model, load_eval_config
from src.data.gpu_dataset import VRAMResidentDataset
from src.interfaces import JEPAWorldModel


class CollapsedDummyModel(JEPAWorldModel):
    """Intentionally collapsed model (raw MSE ~ 1e-10) to prove L1 catches collapse & scale tricks."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self._dim = dim
        self.anchor = nn.Parameter(torch.ones(1, dim) * 0.01)

    @property
    def latent_dim(self) -> int:
        return self._dim

    def encode_observations(
        self, obs_seq: torch.Tensor, prev_actions: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Any]:
        b, t = obs_seq.shape[:2]
        tiny = obs_seq.mean(dim=(2, 3, 4), keepdim=False).unsqueeze(-1) * 1e-6
        z = self.anchor.unsqueeze(0).expand(b, t, self._dim) + tiny
        return z, z[:, -1, :]

    def imagine_step(self, carry_state: Any, action: torch.Tensor) -> tuple[torch.Tensor, Any]:
        return carry_state, carry_state


class SmokeConvJEPA(JEPAWorldModel):
    """Minimal ~1.5M Conv-Stem + Action-Conditioned Predictor implementing `JEPAWorldModel`."""

    def __init__(self, dim: int = 192, num_actions: int = 17) -> None:
        super().__init__()
        self._dim = dim
        self.encoder_net = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(96, dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.act_emb = nn.Embedding(num_actions, dim)
        self.pred_net = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
        )

    @property
    def latent_dim(self) -> int:
        return self._dim

    def _pool(self, feat_map: torch.Tensor) -> torch.Tensor:
        return feat_map.mean(dim=(-2, -1))

    def encode_observations(
        self, obs_seq: torch.Tensor, prev_actions: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Any]:
        b, t, c, h, w = obs_seq.shape
        fmap = self.encoder_net(obs_seq.reshape(b * t, c, h, w))
        _, d, gh, gw = fmap.shape
        fmap_bt = fmap.reshape(b, t, d, gh, gw)
        z_seq = fmap_bt.mean(dim=(-2, -1))
        return z_seq, fmap_bt[:, -1]  # carry spatial 8x8 map [B, D, 8, 8]

    def imagine_step(self, carry_state: Any, action: torch.Tensor) -> tuple[torch.Tensor, Any]:
        a_bias = self.act_emb(action).unsqueeze(-1).unsqueeze(-1)
        next_map = carry_state + self.pred_net(carry_state + a_bias)
        return self._pool(next_map), next_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_eval_config()
    ds_path = REPO_ROOT / (args.dataset_dir or cfg["dataset"]["path"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"[1/4] Verifying SHA256 Referee Lock...")
    lock_info = verify_integrity(REPO_ROOT, strict=True)
    print(f"      Passed: {lock_info}")

    # Test tamper detection in memory / synthetic check
    untracked_probe = REPO_ROOT / "eval" / "_tamper_probe_tmp.py"
    try:
        untracked_probe.write_text("# unauthorized file\n", encoding="utf-8")
        caught = False
        try:
            verify_integrity(REPO_ROOT, strict=True)
        except IntegrityViolationError:
            caught = True
        assert caught, "Tamper guard FAILED to reject untracked file in eval/!"
    finally:
        if untracked_probe.exists():
            untracked_probe.unlink()
    print("      Anti-tamper rejection test: PASSED.")

    print(f"[2/4] Verifying VRAMResidentDataset ({ds_path}) & episode-boundary isolation...")
    ds = VRAMResidentDataset(ds_path, device=device, load_gt_for_eval=True)
    print(f"      Loaded {ds.num_frames:,} frames into {device} ({ds.vram_gib:.2f} GiB VRAM).")

    for split_name in ("train", "val_id", "val_ood"):
        batch = ds.sample_sequences(batch_size=256, seq_len=19, split=split_name)
        starts_np = batch.start_indices.cpu().numpy()
        ep_start = ds.episode_id_cpu[starts_np]
        ep_end = ds.episode_id_cpu[starts_np + 18]
        assert np.all(ep_start == ep_end), f"Cross-episode leak detected in {split_name}!"
        # Intermediate transitions 0..16 must NEVER have done=True
        assert not bool(batch.done[:, :-2].any().item()), f"Mid-sequence done=True leak in {split_name}!"
    print("      Zero cross-episode leakage across train/val_id/val_ood: PASSED.")

    print("[3/4] Verifying Anti-Collapse Guard on intentionally collapsed slow-feature model...")
    collapsed_model = CollapsedDummyModel(dim=128).to(device)
    l1_col = run_l1_evaluation(collapsed_model, ds, cfg["referee"]["l1"], context_len=4)
    erank_col = l1_col["health"]["effective_rank"]
    delta_r2_col = l1_col["dynamics"]["k5"]["delta_latent_r2"]
    recall1_col = l1_col["retrieval_val_id"]["recall1_k5"]
    assert erank_col < 5.0, f"Expected collapsed effective_rank < 5, got {erank_col}"
    assert delta_r2_col <= 0.05, f"Expected slow-feature-proof delta_latent_r2 <= 0.05 on collapse, got {delta_r2_col}"
    assert recall1_col < 0.15, f"Expected low same-episode recall1_k5 on collapse, got {recall1_col}"
    print(
        f"      Collapsed model caught! effective_rank={erank_col}, "
        f"k5_delta_latent_r2={delta_r2_col}, recall1_k5={recall1_col}: PASSED."
    )

    print("[4/4] Running Full L1 + L2 + L3 Referee Smoke Run...")
    smoke_cfg = json.loads(json.dumps(cfg))
    smoke_model = SmokeConvJEPA(dim=192).to(device)

    report = evaluate_world_model(
        model=smoke_model,
        dataset=ds,
        exp_id="phase1_smoke_verify",
        parent_id="none",
        axis="infra_test",
        steps_per_sec=100.0,
        run_l2_l3=True,
        run_test_seeds=False,
        strict_integrity=True,
        notes="Phase 1 infrastructure smoke test (untrained random ConvJEPA)",
        append_csv_path="logs/phase1_smoke_experiments.csv",
    )
    print("      Full Referee Summary:")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"      Total L1+L2+L3 eval wall-clock: {report['total_eval_wall_clock_sec']}s")


if __name__ == "__main__":
    main()
