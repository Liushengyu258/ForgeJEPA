"""10-second GPU forward/backward/rollout unit verification across all queued YAML configs."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.l2_policy_value import _concat_carry_states, _repeat_carry_state, _slice_carry_state
from eval.l3_crafter_rollout import _mask_online_state
from src.models import build_world_model_from_config

BASELINE_M = 10.568


def main() -> None:
    q = yaml.safe_load((REPO_ROOT / "configs/queues/wave1_fastscreen.yaml").read_text(encoding="utf-8"))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for item in q["experiments"]:
        eid = item["exp_id"]
        cfg = yaml.safe_load((REPO_ROOT / item["config"]).read_text(encoding="utf-8"))
        m = build_world_model_from_config(cfg["model"]).to(dev)
        pm = m.trainable_parameter_count() / 1e6
        delta_pct = 100.0 * (pm - BASELINE_M) / BASELINE_M

        ctx = int(cfg["train"]["context_len"])
        hor = int(cfg["train"]["rollout_horizon"])
        bsz = 16
        obs = torch.rand(bsz, ctx + hor, 3, 64, 64, device=dev, dtype=torch.bfloat16)
        act = torch.randint(0, 17, (bsz, ctx + hor), device=dev)

        m.train()
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss, metrics = m.compute_pretrain_loss(obs, act, context_len=ctx)
        loss.backward()
        m.update_ema(0.995)

        # Verify L1 imagine_rollout (H=15) & L2/L3 carry_state compatibility in eval mode
        m.eval()
        with torch.no_grad(), torch.amp.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
        ):
            fut_a = torch.randint(0, 17, (bsz, 15), device=dev)
            prev_a = torch.randint(0, 17, (bsz, max(4, ctx)), device=dev)
            obs_c = torch.rand(bsz, max(4, ctx), 3, 64, 64, device=dev, dtype=torch.bfloat16)
            z_roll = m.imagine_rollout(obs_c, fut_a, prev_a)
            assert z_roll.shape == (bsz, 15, m.latent_dim), f"Bad rollout shape: {z_roll.shape}"

            # Test L3 online step + L2 MPPI carry repeat/slice/concat + L3 episode mask
            ostate = m.init_online_state(bsz, dev)
            z1, carry = m.observe_online_step(obs[:, 0], None, ostate)
            rep = _repeat_carry_state(carry, 4)
            s1 = _slice_carry_state(rep, 0, 32)
            s2 = _slice_carry_state(rep, 32, 64)
            cat = _concat_carry_states([s1, s2])
            z_im, cat2 = m.imagine_step(cat, torch.randint(0, 17, (bsz * 4,), device=dev))
            assert z_im.shape == (bsz * 4, m.latent_dim)
            keep = torch.ones(bsz, dtype=torch.bool, device=dev)
            keep[0] = False
            masked = _mask_online_state(carry, keep)
            z2, _ = m.observe_online_step(obs[1:, 1], act[1:, 0], masked)
            assert z2.shape == (bsz - 1, m.latent_dim)

        print(f"[PASS] {eid:26s} | Params={pm:6.3f}M ({delta_pct:+5.1f}%) | loss={float(loss.item()):.4f}")


if __name__ == "__main__":
    main()
