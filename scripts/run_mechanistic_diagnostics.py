"""Mechanistic Diagnostics & Deletion Tuning Circuit Audit for Phase 5 Mathematical Fusion.

Implements the 5 quantitative audits required by `crafter_jepa.md` Item 14 & `papers/DEEP_FORMULAS_AND_MODULES.md` Step 5.1:
1. Singular Value Spectrum, Gaussian Shell Geometry (`LeShell`), & Persistent-vs-Dynamic Variance Share (`TC-LeWM`).
2. Inter-Layer & Inter-Module Linear CKA Redundancy Matrix (Encoder blocks -> Memory -> Pooler -> Predictor blocks).
3. Multi-Objective Loss Gradient Cosine Conflict Matrix on shared Encoder parameters (`cos(grad L_i, grad L_j)`).
4. Multi-Horizon Rollout Drift Curve (`k = 1..20`: MSE, Cosine, Temporal Delta R2 on `val_id` & `val_ood`).
5. Exact `Deletion Tuning` Circuit Audit (`2612.20225`, Iron Rule 10): Wanda-initialized FP32 gate logits on Predictor
   MLP up-projections with annealed soft sigmoid (`alpha: 100 -> 300`) and linearly decayed negative Frobenius prior.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.integrity import verify_integrity
from src.data.gpu_dataset import VRAMResidentDataset
from src.models.jepa_world_model import ConfigurableJEPAWorldModel, build_world_model_from_config


def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[ConfigurableJEPAWorldModel, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload["config"]
    model = build_world_model_from_config(cfg["model"]).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, payload


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Feature-space Linear CKA (`O(N * D^2)`), invariant to isotropic scaling and orthogonal transforms."""
    xf = x.reshape(x.shape[0], -1).to(torch.float32)
    yf = y.reshape(y.shape[0], -1).to(torch.float32)
    xf = xf - xf.mean(dim=0, keepdim=True)
    yf = yf - yf.mean(dim=0, keepdim=True)
    xty = (xf.T @ yf).square().sum()
    xtx = (xf.T @ xf).square().sum().sqrt()
    yty = (yf.T @ yf).square().sum().sqrt()
    denom = (xtx * yty).clamp(min=1e-12)
    return float((xty / denom).item())


@torch.no_grad()
def audit_spectrum_and_shell(
    model: ConfigurableJEPAWorldModel,
    dataset: VRAMResidentDataset,
    context_len: int = 1,
    window_w: int = 4,
    num_clips: int = 512,
) -> dict[str, Any]:
    seq_len = max(context_len, window_w)
    starts = dataset.get_valid_start_indices("val_id", seq_len=seq_len)
    stride = max(1, starts.shape[0] // num_clips)
    sel = starts[::stride][:num_clips]
    batch = dataset.fetch_sequences_by_starts(sel, seq_len=seq_len, dtype=torch.float32)
    zeros = torch.zeros((sel.shape[0], 1), dtype=batch.action.dtype, device=dataset.device)
    prev_act = torch.cat([zeros, batch.action[:, :-1]], dim=1)

    z_seq, _ = model.encode_observations(batch.obs, prev_actions=prev_act)  # [B, T, D]
    zf = z_seq.to(torch.float32)
    z0 = zf[:, context_len - 1, :]
    n, d = z0.shape

    norms = z0.norm(dim=-1)
    shell_radius_ratio = float((norms.mean() / math.sqrt(d)).item())
    shell_radial_std = float(norms.std(unbiased=False).item())

    zc = z0 - z0.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, n - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-12).flip(0)  # descending
    p = eigvals / eigvals.sum()
    eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())

    idx_90 = min(d - 1, int(0.90 * d))
    kappa_90 = float((eigvals[0] / eigvals[idx_90]).item())
    top10_var_share = float(p[:10].sum().item())

    z_win = zf[:, : min(window_w, zf.shape[1]), :]
    z_bar = z_win.mean(dim=1, keepdim=True)
    res = z_win - z_bar
    var_pers = z_bar.squeeze(1).var(dim=0, unbiased=False).mean().item()
    var_res = res.reshape(-1, d).var(dim=0, unbiased=False).mean().item()
    pers_share = var_pers / max(1e-12, var_pers + var_res)

    return {
        "latent_dim": d,
        "effective_rank": round(eff_rank, 3),
        "top10_eigen_share": round(top10_var_share, 4),
        "condition_number_kappa90": round(kappa_90, 2),
        "shell_radius_ratio": round(shell_radius_ratio, 4),
        "shell_radial_std": round(shell_radial_std, 4),
        "persistent_variance_share_w4": round(pers_share, 4),
        "dynamic_variance_share_w4": round(1.0 - pers_share, 4),
        "top16_eigenvalues": [round(float(v), 5) for v in eigvals[:16].tolist()],
    }


@torch.no_grad()
def audit_layer_cka(
    model: ConfigurableJEPAWorldModel,
    dataset: VRAMResidentDataset,
    num_samples: int = 256,
) -> dict[str, Any]:
    starts = dataset.get_valid_start_indices("val_id", seq_len=3)
    sel = starts[:: max(1, starts.shape[0] // num_samples)][:num_samples]
    batch = dataset.fetch_sequences_by_starts(sel, seq_len=3, dtype=torch.float32)

    captured: dict[str, torch.Tensor] = {}
    handles = []

    if hasattr(model.encoder, "blocks"):
        for idx, blk in enumerate(model.encoder.blocks):
            handles.append(
                blk.register_forward_hook(
                    lambda _m, _inp, out, name=f"enc_blk_{idx}": captured.__setitem__(name, out.mean(dim=1).detach())
                )
            )
    if hasattr(model.predictor, "blocks"):
        for idx, blk in enumerate(model.predictor.blocks):
            handles.append(
                blk.register_forward_hook(
                    lambda _m, _inp, out, name=f"pred_blk_{idx}": captured.__setitem__(
                        name, out.reshape(sel.shape[0], -1, out.shape[-2], out.shape[-1])[:, 0].mean(dim=1).detach()
                    )
                )
            )
    elif hasattr(model.predictor, "spatial_blocks"):
        for idx, blk in enumerate(model.predictor.spatial_blocks):
            handles.append(
                blk.register_forward_hook(
                    lambda _m, _inp, out, name=f"pred_sp_blk_{idx}": captured.__setitem__(
                        name, out.reshape(sel.shape[0], -1, out.shape[-2], out.shape[-1])[:, 0].mean(dim=1).detach()
                    )
                )
            )

    z_seq, carry = model.encode_observations(batch.obs[:, :1])
    captured["summary_z0"] = z_seq[:, 0].detach()
    z1_pred, _ = model.imagine_step(carry, batch.action[:, 0])
    captured["pred_z1"] = z1_pred.detach()

    for h in handles:
        h.remove()

    names = list(captured.keys())
    matrix: dict[str, dict[str, float]] = {}
    for n1 in names:
        matrix[n1] = {}
        for n2 in names:
            matrix[n1][n2] = round(linear_cka(captured[n1], captured[n2]), 4)
    return {"layers": names, "cka_matrix": matrix}


def audit_gradient_conflicts(
    model: ConfigurableJEPAWorldModel,
    dataset: VRAMResidentDataset,
    context_len: int = 1,
    horizon: int = 5,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compute pairwise gradient cosine similarity on shared online Encoder parameters across loss terms."""
    model.train()
    gen = torch.Generator(device=dataset.device)
    gen.manual_seed(12345)
    seq_len = context_len + horizon
    batch = dataset.sample_sequences(
        batch_size=batch_size, seq_len=seq_len, split="train", dtype=torch.float32, generator=gen
    )

    b, total_t, c, h_img, w_img = batch.obs.shape
    zeros = torch.zeros((b, 1), dtype=batch.action.dtype, device=batch.action.device)
    prev_actions_all = torch.cat([zeros, batch.action[:, :-1]], dim=1)

    tok_flat = model.encoder.encode_tokens(batch.obs.reshape(b * total_t, c, h_img, w_img))
    tok_bt = tok_flat.reshape(b, total_t, tok_flat.shape[1], tok_flat.shape[2])

    mem_run = model.memory_mod.init_state(b, batch.obs.device)
    z_list, tok_list = [], []
    ctx_mem = None
    for s_idx in range(total_t):
        t_s, mem_run = model.memory_mod.step(tok_bt[:, s_idx], prev_actions_all[:, s_idx], mem_run)
        tok_list.append(t_s)
        z_list.append(model.encoder.pool_tokens(t_s))
        if s_idx == context_len - 1:
            ctx_mem = mem_run
    tok_all = torch.stack(tok_list, dim=1)
    z_all = torch.stack(z_list, dim=1)
    curr_tok = tok_all[:, context_len - 1]
    z_curr = z_all[:, context_len - 1]

    if model.use_ema and model.target_encoder is not None:
        with torch.no_grad():
            tt = model.target_encoder.encode_tokens(batch.obs[:, context_len:].reshape(b * horizon, c, h_img, w_img))
            tz = model.target_encoder.pool_tokens(tt)
        targ_tokens = tt.reshape(b, horizon, tt.shape[1], tt.shape[2])
        targ_z = tz.reshape(b, horizon, -1)
    else:
        targ_tokens = tok_all[:, context_len:].detach()
        targ_z = z_all[:, context_len:].detach()

    fut_actions = batch.action[:, context_len - 1 : context_len - 1 + horizon]
    fut_rewards = batch.reward[:, context_len - 1 : context_len - 1 + horizon]
    fut_dones = batch.done[:, context_len - 1 : context_len - 1 + horizon]

    pred_z_list = []
    tok_l = batch.obs.new_zeros((), dtype=torch.float32)
    sum_l = batch.obs.new_zeros((), dtype=torch.float32)
    stoch_l = batch.obs.new_zeros((), dtype=torch.float32)
    mem_s = ctx_mem

    if getattr(model.predictor, "supports_parallel_rollout", False):
        par = model.predictor.predict_multi_horizon(curr_tok, fut_actions)
        for h_i in range(horizon):
            p_tok, kl_i, _ = model.stochastic_mod.forward_train(par[:, h_i], targ_tokens[:, h_i])
            p_tok, mem_s = model.memory_mod.step(p_tok, fut_actions[:, h_i], mem_s)
            pz = model.encoder.pool_tokens(p_tok)
            pred_z_list.append(pz)
            tok_l = tok_l + F.smooth_l1_loss(p_tok.float(), targ_tokens[:, h_i].float(), beta=0.1) / horizon
            sum_l = sum_l + F.smooth_l1_loss(pz.float(), targ_z[:, h_i].float(), beta=0.1) / horizon
            stoch_l = stoch_l + kl_i.float() / horizon
    else:
        p_tok = curr_tok
        prev_r = tok_all[:, context_len - 2] if context_len >= 2 else None
        for h_i in range(horizon):
            np_tok = model.predictor(p_tok, fut_actions[:, h_i], prev_tokens=prev_r)
            np_tok, kl_i, _ = model.stochastic_mod.forward_train(np_tok, targ_tokens[:, h_i])
            np_tok, mem_s = model.memory_mod.step(np_tok, fut_actions[:, h_i], mem_s)
            prev_r, p_tok = p_tok, np_tok
            pz = model.encoder.pool_tokens(p_tok)
            pred_z_list.append(pz)
            tok_l = tok_l + F.smooth_l1_loss(p_tok.float(), targ_tokens[:, h_i].float(), beta=0.1) / horizon
            sum_l = sum_l + F.smooth_l1_loss(pz.float(), targ_z[:, h_i].float(), beta=0.1) / horizon
            stoch_l = stoch_l + kl_i.float() / horizon

    pred_z_seq = torch.stack(pred_z_list, dim=1)
    reg_in = z_all if getattr(model.regularizer, "needs_sequence", False) else z_curr
    reg_l, _ = model.regularizer(reg_in, spatial_tokens=curr_tok)

    terms: dict[str, torch.Tensor] = {
        "jepa_token": model.token_loss_weight * tok_l,
        "jepa_summary": model.summary_loss_weight * sum_l,
        "regularizer": reg_l.float(),
    }
    if stoch_l.requires_grad:
        terms["stochastic_kl"] = stoch_l

    if hasattr(model.auxiliary_mod, "mods"):
        for sub_m in model.auxiliary_mod.mods:
            sub_l, _ = sub_m(
                z_all,
                tok_all,
                batch.action,
                z_target_fut=targ_z,
                pred_z_seq=pred_z_seq,
                fut_actions=fut_actions,
                fut_rewards=fut_rewards,
                fut_dones=fut_dones,
                context_len=context_len,
            )
            if sub_l.requires_grad:
                terms[f"aux_{sub_m.__class__.__name__}"] = sub_l.float()
    else:
        aux_l, _ = model.auxiliary_mod(
            z_all,
            tok_all,
            batch.action,
            z_target_fut=targ_z,
            pred_z_seq=pred_z_seq,
            fut_actions=fut_actions,
            fut_rewards=fut_rewards,
            fut_dones=fut_dones,
            context_len=context_len,
        )
        if aux_l.requires_grad:
            terms[f"aux_{model.auxiliary_mod.__class__.__name__}"] = aux_l.float()

    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    grad_vecs: dict[str, torch.Tensor] = {}
    grad_norms: dict[str, float] = {}
    for name, loss_val in terms.items():
        grads = torch.autograd.grad(loss_val, enc_params, retain_graph=True, allow_unused=True)
        flat = torch.cat([g.reshape(-1).float() if g is not None else torch.zeros(p.numel(), device=p.device) for g, p in zip(grads, enc_params)])
        gn = float(flat.norm().item())
        if gn > 1e-10:
            grad_vecs[name] = flat / gn
            grad_norms[name] = round(gn, 5)

    model.eval()
    cos_mat: dict[str, dict[str, float]] = {}
    for n1, v1 in grad_vecs.items():
        cos_mat[n1] = {}
        for n2, v2 in grad_vecs.items():
            cos_mat[n1][n2] = round(float(torch.dot(v1, v2).item()), 4)
    return {"encoder_grad_norms": grad_norms, "gradient_cosine_matrix": cos_mat}


@torch.no_grad()
def audit_rollout_drift_curve(
    model: ConfigurableJEPAWorldModel,
    dataset: VRAMResidentDataset,
    context_len: int = 1,
    max_k: int = 20,
    num_clips: int = 512,
) -> dict[str, Any]:
    seq_len = context_len + max_k
    out: dict[str, Any] = {}
    for split in ("val_id", "val_ood"):
        starts = dataset.get_valid_start_indices(split, seq_len=seq_len)
        sel = starts[:: max(1, starts.shape[0] // num_clips)][:num_clips]
        batch = dataset.fetch_sequences_by_starts(sel, seq_len=seq_len, dtype=torch.float32)
        zeros = torch.zeros((sel.shape[0], 1), dtype=batch.action.dtype, device=dataset.device)
        prev_act = torch.cat([zeros, batch.action[:, :-1]], dim=1)

        z_true_all, _ = model.encode_observations(batch.obs, prev_actions=prev_act)
        z_pred_all = model.imagine_rollout(
            obs_context=batch.obs[:, :context_len],
            future_actions=batch.action[:, context_len - 1 : context_len - 1 + max_k],
            context_prev_actions=prev_act[:, :context_len],
        )

        z0 = z_true_all[:, context_len - 1].float()
        curve: dict[str, dict[str, float]] = {}
        for k in (1, 3, 5, 10, 15, 20):
            if k > max_k:
                continue
            zt = z_true_all[:, context_len + k - 1].float()
            zp = z_pred_all[:, k - 1].float()
            mse = float((zp - zt).square().mean().item())
            cos = float(F.cosine_similarity(zp, zt, dim=-1).mean().item())
            num = (zp - zt).square().sum(dim=-1).mean().item()
            den = (zt - z0).square().sum(dim=-1).mean().item()
            dr2 = 1.0 - num / max(1e-12, den)
            curve[f"k{k}"] = {"mse": round(mse, 5), "cosine": round(cos, 4), "delta_r2": round(dr2, 4)}
        out[split] = curve
    return out


class _GatedLinearUpProj(nn.Module):
    """Iron Rule 10 (`Deletion Tuning 2612.20225`): FP32 soft gate logits on frozen MLP up-projection."""

    def __init__(self, base_linear: nn.Linear, gate_logits: torch.Tensor) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.register_buffer("weight_frozen", base_linear.weight.detach().clone())
        if base_linear.bias is not None:
            self.register_buffer("bias_frozen", base_linear.bias.detach().clone())
        else:
            self.bias_frozen = None
        self.gate_logits = nn.Parameter(gate_logits.to(torch.float32))
        self.alpha: float = 100.0

    def current_mask(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha * self.gate_logits)

    def retained_frobenius_sq(self) -> torch.Tensor:
        m = self.current_mask()
        return (self.weight_frozen.to(torch.float32) * m).square().sum()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_w = (self.weight_frozen.to(torch.float32) * self.current_mask()).to(x.dtype)
        b = self.bias_frozen.to(x.dtype) if self.bias_frozen is not None else None
        return F.linear(x, eff_w, b)


def audit_deletion_tuning(
    model: ConfigurableJEPAWorldModel,
    dataset: VRAMResidentDataset,
    context_len: int = 1,
    horizon: int = 10,
    steps: int = 350,
    batch_size: int = 96,
    init_prune_quantile: float = 0.12,
    lambda_reg: float = 1e-5,
    lr: float = 0.03,
) -> dict[str, Any]:
    """Run exact `Deletion Tuning` (`2612.20225`) on Predictor MLP up-projections to expose redundant circuits."""
    import copy

    work_model = copy.deepcopy(model)
    for p in work_model.parameters():
        p.requires_grad_(False)
    work_model.eval()

    # Locate Predictor MLP up-projections (first Linear inside `.mlp` of predictor blocks)
    up_targets: list[tuple[str, nn.Module, str | int, nn.Linear]] = []
    for mod_name, mod in work_model.predictor.named_modules():
        if isinstance(mod, nn.Sequential) and len(mod) >= 2 and isinstance(mod[0], nn.Linear):
            if mod[0].out_features > mod[0].in_features:
                up_targets.append((mod_name, mod, 0, mod[0]))

    if not up_targets:
        return {"skipped": "No MLP up-projections found in predictor."}

    # 1. Wanda calibration pass: S_ij = |W_ij| * ||X_j||_2
    act_l2: dict[str, torch.Tensor] = {}
    hooks = []
    for name, _parent, _idx, lin in up_targets:
        def _mk_hook(key: str):
            def _fn(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                x_flat = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                act_l2[key] = x_flat.square().sum(dim=0).sqrt()
            return _fn
        hooks.append(lin.register_forward_hook(_mk_hook(name)))

    seq_len = context_len + horizon
    starts = dataset.get_valid_start_indices("train", seq_len=seq_len)[:batch_size]
    cal_batch = dataset.fetch_sequences_by_starts(starts, seq_len=seq_len, dtype=torch.float32)
    with torch.no_grad():
        work_model.imagine_rollout(
            cal_batch.obs[:, :context_len],
            cal_batch.action[:, context_len - 1 : context_len - 1 + horizon],
        )
    for h in hooks:
        h.remove()

    before_drift = audit_rollout_drift_curve(work_model, dataset, context_len=context_len, max_k=15, num_clips=256)

    gated_layers: list[tuple[str, _GatedLinearUpProj]] = []
    gate_params: list[nn.Parameter] = []
    for name, parent, idx, lin in up_targets:
        col_norm = act_l2.get(name, torch.ones(lin.in_features, device=lin.weight.device))
        saliency = lin.weight.detach().to(torch.float32).abs() * col_norm.unsqueeze(0)
        thresh = torch.quantile(saliency.reshape(-1), init_prune_quantile)
        scale = saliency.std().clamp(min=1e-6) * 4.0
        # Map saliency above threshold to positive logits (~+0.03 -> sigmoid(100*0.03)=0.95), below to negative
        init_logits = ((saliency - thresh) / scale).clamp(-0.06, 0.08)
        gated = _GatedLinearUpProj(lin, init_logits).to(lin.weight.device)
        parent[idx] = gated
        gated_layers.append((name, gated))
        gate_params.append(gated.gate_logits)

    opt = torch.optim.Adam(gate_params, lr=lr)
    gen = torch.Generator(device=dataset.device)
    gen.manual_seed(2026)

    for step_n in range(steps):
        frac = step_n / max(1, steps - 1)
        alpha_now = 100.0 + 200.0 * frac  # Anneal alpha: 100 -> 300
        for _, gl in gated_layers:
            gl.alpha = alpha_now

        b_tr = dataset.sample_sequences(batch_size=batch_size, seq_len=seq_len, split="train", generator=gen)
        zeros = torch.zeros((batch_size, 1), dtype=b_tr.action.dtype, device=dataset.device)
        prev_a = torch.cat([zeros, b_tr.action[:, :-1]], dim=1)

        with torch.no_grad(), torch.amp.autocast(
            device_type=dataset.device.type, dtype=torch.bfloat16, enabled=(dataset.device.type == "cuda")
        ):
            z_true, _ = work_model.encode_observations(b_tr.obs, prev_actions=prev_a)
            z_targ = z_true[:, context_len : context_len + horizon].detach().to(torch.float32)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dataset.device.type, dtype=torch.bfloat16, enabled=(dataset.device.type == "cuda")):
            z_pred = work_model.imagine_rollout(
                b_tr.obs[:, :context_len],
                b_tr.action[:, context_len - 1 : context_len - 1 + horizon],
                context_prev_actions=prev_a[:, :context_len],
            )
            roll_loss = F.smooth_l1_loss(z_pred.to(torch.float32), z_targ, beta=0.1)

        frob_ret = sum(gl.retained_frobenius_sq() for _, gl in gated_layers)
        reg_term = -lambda_reg * (1.0 - frac) * frob_ret
        loss = roll_loss + reg_term
        loss.backward()
        opt.step()

    # Harden masks M >= 0.5 for clean inference check
    per_layer_prune: dict[str, float] = {}
    total_w = 0
    pruned_w = 0
    for name, gl in gated_layers:
        with torch.no_grad():
            hard_m = (gl.current_mask() >= 0.5).to(gl.weight_frozen.dtype)
            pruned_cnt = int((hard_m == 0).sum().item())
            tot_cnt = hard_m.numel()
            per_layer_prune[name] = round(pruned_cnt / max(1, tot_cnt), 4)
            pruned_w += pruned_cnt
            total_w += tot_cnt
            gl.weight_frozen.mul_(hard_m)
            gl.gate_logits.fill_(1.0)
            gl.alpha = 300.0

    after_drift = audit_rollout_drift_curve(work_model, dataset, context_len=context_len, max_k=15, num_clips=256)
    vals = list(per_layer_prune.values())
    late_vs_early_ratio = round(vals[-1] / max(1e-6, vals[0]), 3) if len(vals) >= 2 else 1.0

    return {
        "overall_mlp_up_pruned_fraction": round(pruned_w / max(1, total_w), 4),
        "per_block_pruned_fraction": per_layer_prune,
        "late_vs_early_prune_ratio": late_vs_early_ratio,
        "val_id_k15_delta_r2_before": before_drift["val_id"]["k15"]["delta_r2"],
        "val_id_k15_delta_r2_after_deletion": after_drift["val_id"]["k15"]["delta_r2"],
        "val_ood_k15_delta_r2_before": before_drift["val_ood"]["k15"]["delta_r2"],
        "val_ood_k15_delta_r2_after_deletion": after_drift["val_ood"]["k15"]["delta_r2"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase-5 Mechanistic Diagnostics & Deletion Tuning Audit.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt).")
    parser.add_argument("--dataset", type=str, default="data/crafter_350k")
    parser.add_argument("--deletion-steps", type=int, default=350)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    verify_integrity(REPO_ROOT, strict=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = REPO_ROOT / args.checkpoint
    model, payload = load_checkpoint_model(ckpt_path, device=device)
    exp_id = str(payload.get("exp_id", ckpt_path.stem))
    context_len = int(payload["config"]["train"].get("context_len", 1))

    print(f"[Diagnostics] Loaded {exp_id} ({payload.get('trainable_params', 0)/1e6:.3f}M params) on {device}", flush=True)
    dataset = VRAMResidentDataset(REPO_ROOT / args.dataset, device=device, load_gt_for_eval=False)

    print("[Diagnostics] 1/5 Auditing Singular Spectrum, Gaussian Shell & Persistent Variance Share...", flush=True)
    spec_res = audit_spectrum_and_shell(model, dataset, context_len=context_len)

    print("[Diagnostics] 2/5 Auditing Inter-Layer & Inter-Module Linear CKA...", flush=True)
    cka_res = audit_layer_cka(model, dataset)

    print("[Diagnostics] 3/5 Auditing Multi-Objective Encoder Gradient Cosine Conflicts...", flush=True)
    grad_res = audit_gradient_conflicts(model, dataset, context_len=context_len)

    print("[Diagnostics] 4/5 Auditing Multi-Step Rollout Drift Curve (k=1..20)...", flush=True)
    drift_res = audit_rollout_drift_curve(model, dataset, context_len=context_len, max_k=20)

    print(f"[Diagnostics] 5/5 Running Deletion Tuning Circuit Audit ({args.deletion_steps} steps)...", flush=True)
    del_res = audit_deletion_tuning(model, dataset, context_len=context_len, steps=args.deletion_steps)

    report = {
        "exp_id": exp_id,
        "trainable_params": payload.get("trainable_params"),
        "spectrum_and_shell": spec_res,
        "layer_cka": cka_res,
        "gradient_conflicts": grad_res,
        "rollout_drift_curve": drift_res,
        "deletion_tuning_audit": del_res,
    }

    out_path = (
        REPO_ROOT / args.output
        if args.output
        else REPO_ROOT / "logs" / "diagnostics" / f"{exp_id}_mechanistic_audit.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Diagnostics] Saved complete mechanistic report to {out_path}", flush=True)
    print(json.dumps({"spectrum_and_shell": spec_res, "gradient_conflicts": grad_res, "deletion_tuning_audit": del_res}, indent=2))


if __name__ == "__main__":
    main()
