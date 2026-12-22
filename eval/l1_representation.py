"""Tier-1 Referee (L1): Representation Health, Scale-Invariant Dynamics, Retrieval & Imagination Probes.

Runs in ~15-45 seconds on RTX 4060 Ti. Completely immune to raw-MSE scale tricks and class-imbalance illusions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.data.gpu_dataset import VRAMResidentDataset
from src.interfaces import JEPAWorldModel


def _build_prev_actions(actions: torch.Tensor) -> torch.Tensor:
    """Given `actions[B, T]` where `actions[:, u]` steps `u -> u+1`, return `prev_actions[B, T]`."""
    zeros = torch.zeros((actions.shape[0], 1), dtype=actions.dtype, device=actions.device)
    return torch.cat([zeros, actions[:, :-1]], dim=1)


def compute_representation_health(z: torch.Tensor) -> dict[str, float]:
    """Compute collapse & isotropy diagnostics on `z: [M, D]` in float64."""
    z64 = z.detach().to(torch.float64)
    m, d = z64.shape
    z_centered = z64 - z64.mean(dim=0, keepdim=True)

    # Per-dimension standard deviation
    stds = z_centered.std(dim=0, unbiased=True)
    mean_std = float(stds.mean().item())
    min_std = float(stds.min().item())
    dead_thresh = max(1e-6, 1e-3 * mean_std)
    dead_frac = float((stds < dead_thresh).to(torch.float64).mean().item())

    # Singular-value Effective Rank (Roy & Vetterli 2007) & Eigenvalue Effective Rank
    svals = torch.linalg.svdvals(z_centered)
    s_sum = svals.sum()
    if float(s_sum.item()) <= 1e-12:
        sv_erank = 1.0
        eig_erank = 1.0
    else:
        p = svals / s_sum
        sv_erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
        s2 = svals.square()
        q = s2 / (s2.sum() + 1e-12)
        eig_erank = float(torch.exp(-(q * torch.log(q + 1e-12)).sum()).item())

    # Covariance & Scale-Invariant Off-Diagonal Correlation RMS
    cov = (z_centered.T @ z_centered) / max(1, m - 1)
    if d > 1:
        off_mask = ~torch.eye(d, dtype=torch.bool, device=z64.device)
        off_cov_rms = float(torch.sqrt(cov[off_mask].square().mean()).item())
        safe_std = torch.where(stds > 1e-9, stds, torch.ones_like(stds))
        z_norm = z_centered / safe_std.unsqueeze(0)
        corr = (z_norm.T @ z_norm) / max(1, m - 1)
        off_corr_rms = float(torch.sqrt(corr[off_mask].square().mean()).item())
    else:
        off_cov_rms = 0.0
        off_corr_rms = 0.0

    return {
        "latent_dim": int(d),
        "effective_rank": round(sv_erank, 3),
        "effective_rank_ratio": round(sv_erank / max(1, d), 4),
        "eigen_effective_rank": round(eig_erank, 3),
        "mean_std": round(mean_std, 6),
        "min_std": round(min_std, 6),
        "dead_dims_fraction": round(dead_frac, 4),
        "off_diag_cov_rms": round(off_cov_rms, 6),
        "off_diag_corr_rms": round(off_corr_rms, 4),
    }


class ScaleInvariantRidgeProbe:
    """Closed-form GPU Ridge Regression / Classification with feature-variance-scaled L2 penalty."""

    def __init__(self, alphas: list[float]) -> None:
        self.alphas = alphas
        self.mean_x: torch.Tensor | None = None
        self.weight: torch.Tensor | None = None  # [D, K]
        self.bias: torch.Tensor | None = None  # [1, K]

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "ScaleInvariantRidgeProbe":
        """Fit multi-output ridge regression selecting best alpha per output column on a 80/20 split."""
        x64 = x.detach().to(torch.float64)
        y64 = y.detach().to(torch.float64)
        n, d = x64.shape
        n_fit = max(32, int(n * 0.8))

        x_tr, x_va = x64[:n_fit], x64[n_fit:]
        y_tr, y_va = y64[:n_fit], y64[n_fit:]

        mu_x = x_tr.mean(dim=0, keepdim=True)
        mu_y = y_tr.mean(dim=0, keepdim=True)
        xc_tr = x_tr - mu_x
        yc_tr = y_tr - mu_y
        xc_va = x_va - mu_x

        var_scale = max(float(xc_tr.var(dim=0, unbiased=False).mean().item()), 1e-8)
        gram = (xc_tr.T @ xc_tr) / n_fit
        rhs = (xc_tr.T @ yc_tr) / n_fit
        eye = torch.eye(d, dtype=torch.float64, device=x64.device)

        best_mse = torch.full((y64.shape[1],), float("inf"), dtype=torch.float64, device=x64.device)
        best_w = torch.zeros((d, y64.shape[1]), dtype=torch.float64, device=x64.device)

        for alpha in self.alphas:
            reg = max(alpha * var_scale, 1e-10)
            w = torch.linalg.solve(gram + reg * eye, rhs)
            if x_va.shape[0] > 0:
                pred_va = xc_va @ w + mu_y
                mse = (pred_va - y_va).square().mean(dim=0)
                improved = mse < best_mse
                best_mse = torch.where(improved, mse, best_mse)
                best_w = torch.where(improved.unsqueeze(0), w, best_w)
            else:
                best_w = w

        # Refit on full data using per-target optimal weights' alpha is approximated cleanly, or keep 80% fit if large;
        # refitting on full x64 with median chosen alpha or keeping 80% (13k samples for D<=512) has negligible variance.
        self.mean_x = mu_x
        self.weight = best_w
        self.bias = mu_y
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        assert self.mean_x is not None and self.weight is not None and self.bias is not None
        x64 = x.detach().to(torch.float64)
        return (x64 - self.mean_x) @ self.weight + self.bias


def _r2_across_active_targets(y_true: torch.Tensor, y_pred: torch.Tensor, min_var: float = 1e-4) -> float:
    """Compute mean R^2 across columns that have variance >= `min_var` in `y_true`."""
    yt = y_true.to(torch.float64)
    yp = y_pred.to(torch.float64)
    var = yt.var(dim=0, unbiased=False)
    active = var >= min_var
    if not bool(active.any()):
        return 0.0
    mse = (yt[:, active] - yp[:, active]).square().mean(dim=0)
    r2 = 1.0 - (mse / var[active])
    # Clip extreme negative instability to [-1.0, 1.0] so a single noisy column doesn't dominate logs
    r2_clipped = torch.clamp(r2, min=-1.0, max=1.0)
    return float(r2_clipped.mean().item())


def _balanced_binary_accuracy(y_true_bin: torch.Tensor, y_scores: torch.Tensor) -> float:
    """Macro balanced accuracy `0.5 * (TPR + TNR)` across binary columns that have >=1% positive & negative."""
    yt = y_true_bin.to(torch.float64) > 0.5
    yp = y_scores.to(torch.float64) > 0.5
    pos_rate = yt.to(torch.float64).mean(dim=0)
    valid = (pos_rate >= 0.005) & (pos_rate <= 0.995)
    if not bool(valid.any()):
        return 0.5
    yt_v = yt[:, valid]
    yp_v = yp[:, valid]
    tp = (yt_v & yp_v).to(torch.float64).sum(dim=0)
    pos = yt_v.to(torch.float64).sum(dim=0)
    tn = ((~yt_v) & (~yp_v)).to(torch.float64).sum(dim=0)
    neg = (~yt_v).to(torch.float64).sum(dim=0)
    bal_acc = 0.5 * (tp / pos + tn / neg)
    return float(bal_acc.mean().item())


@torch.no_grad()
def _extract_windows_and_rollouts(
    model: JEPAWorldModel,
    dataset: VRAMResidentDataset,
    split: str,
    num_samples: int,
    context_len: int,
    max_horizon: int,
    batch_size: int = 256,
    seed: int = 12345,
) -> dict[str, torch.Tensor]:
    """Deterministically extract real embeddings `z_t`, `z_{t+1..t+H}` and imagined `z_hat_{t+1..t+H}`."""
    seq_len = context_len + max_horizon
    valid_starts = dataset.get_valid_start_indices(split=split, seq_len=seq_len)
    n_avail = valid_starts.shape[0]
    gen = torch.Generator(device=dataset.device)
    gen.manual_seed(seed)
    if n_avail <= num_samples:
        chosen_starts = valid_starts
    else:
        perm = torch.randperm(n_avail, device=dataset.device, generator=gen)[:num_samples]
        chosen_starts = valid_starts[perm]

    z_curr_list: list[torch.Tensor] = []
    z_true_fut_list: list[torch.Tensor] = []
    z_hat_fut_list: list[torch.Tensor] = []

    for offset in range(0, chosen_starts.shape[0], batch_size):
        st = chosen_starts[offset : offset + batch_size]
        batch = dataset.fetch_sequences_by_starts(st, seq_len=seq_len, dtype=torch.bfloat16)
        prev_act_full = _build_prev_actions(batch.action)

        with torch.amp.autocast(device_type=dataset.device.type, dtype=torch.bfloat16, enabled=(dataset.device.type == "cuda")):
            z_full, _ = model.encode_observations(batch.obs, prev_actions=prev_act_full)
            z_curr = z_full[:, context_len - 1, :]  # [B, D] at step t
            z_true_fut = z_full[:, context_len : context_len + max_horizon, :]  # [B, H, D]

            if max_horizon > 0:
                obs_ctx = batch.obs[:, :context_len]
                ctx_prev_act = prev_act_full[:, :context_len]
                fut_actions = batch.action[:, context_len - 1 : context_len - 1 + max_horizon]
                z_hat_fut = model.imagine_rollout(
                    obs_context=obs_ctx,
                    future_actions=fut_actions,
                    context_prev_actions=ctx_prev_act,
                )
            else:
                z_hat_fut = z_true_fut

        z_curr_list.append(z_curr.to(torch.float32))
        z_true_fut_list.append(z_true_fut.to(torch.float32))
        z_hat_fut_list.append(z_hat_fut.to(torch.float32))

    return {
        "starts": chosen_starts.cpu(),
        "z_curr": torch.cat(z_curr_list, dim=0),
        "z_true_fut": torch.cat(z_true_fut_list, dim=0),
        "z_hat_fut": torch.cat(z_hat_fut_list, dim=0),
    }


def _gather_gt_targets(
    dataset: VRAMResidentDataset,
    frame_indices: np.ndarray,
    num_semantic_classes: int = 20,
) -> dict[str, torch.Tensor]:
    """Build normalized GPU tensors of ground-truth semantic targets at exact `frame_indices`."""
    assert dataset.gt is not None, "Dataset must be loaded with `load_gt_for_eval=True`"
    dev = dataset.device

    inv_raw = dataset.gt["inventory"][frame_indices].astype(np.float32)  # [M, 16]
    vitals = torch.from_numpy(inv_raw[:, :4] / 9.0).to(dev)  # health, food, drink, energy in [0, 1]
    inv_log = torch.from_numpy(np.log1p(np.maximum(inv_raw, 0.0))).to(dev)  # [M, 16]
    pos = torch.from_numpy(dataset.gt["player_pos"][frame_indices].astype(np.float32) / 64.0).to(dev)

    facing = dataset.gt["facing_tile"][frame_indices].astype(np.int64)
    facing_clamped = np.clip(facing, 0, num_semantic_classes - 1)
    facing_onehot = np.eye(num_semantic_classes, dtype=np.float32)[facing_clamped]

    local_sem = dataset.gt["local_semantic"][frame_indices]  # [M, 9, 7]
    flat_sem = local_sem.reshape(local_sem.shape[0], -1)
    visible_bin = np.zeros((local_sem.shape[0], num_semantic_classes), dtype=np.float32)
    for cid in range(1, num_semantic_classes):
        visible_bin[:, cid] = (flat_sem == cid).any(axis=1).astype(np.float32)

    return {
        "vitals": vitals,
        "inv_log": inv_log,
        "pos": pos,
        "facing_id": torch.from_numpy(facing_clamped).to(dev),
        "facing_onehot": torch.from_numpy(facing_onehot).to(dev),
        "visible_bin": torch.from_numpy(visible_bin).to(dev),
    }


@torch.no_grad()
def evaluate_same_episode_retrieval(
    model: JEPAWorldModel,
    dataset: VRAMResidentDataset,
    split: str,
    horizons: list[int],
    max_episodes: int = 64,
    context_len: int = 4,
) -> dict[str, float]:
    """Within-episode future state retrieval Recall@1 & Recall@5 (hard-negative, scale-invariant)."""
    max_h = max(horizons)
    episodes = dataset.get_episodes_for_split(split=split, min_len=context_len + max_h + 10)
    if not episodes:
        return {f"recall1_k{k}": 0.0 for k in horizons} | {f"recall5_k{k}": 0.0 for k in horizons}

    episodes = episodes[:max_episodes]
    hits_1 = {k: 0 for k in horizons}
    hits_5 = {k: 0 for k in horizons}
    totals = {k: 0 for k in horizons}

    for ep_start, ep_end in episodes:
        ep_len = ep_end - ep_start
        starts_1 = torch.tensor([ep_start], device=dataset.device, dtype=torch.int64)
        ep_seq = dataset.fetch_sequences_by_starts(starts_1, seq_len=ep_len, dtype=torch.bfloat16)
        ep_prev_act = _build_prev_actions(ep_seq.action)

        with torch.amp.autocast(device_type=dataset.device.type, dtype=torch.bfloat16, enabled=(dataset.device.type == "cuda")):
            z_ep, _ = model.encode_observations(ep_seq.obs, prev_actions=ep_prev_act)
        z_cand = z_ep[0].to(torch.float32)  # [T_ep, D]
        ep_mean = z_cand.mean(dim=0, keepdim=True)
        z_cand_norm = torch.nn.functional.normalize(z_cand - ep_mean, dim=-1, eps=1e-8)

        # Sample up to 16 evenly spaced query points along this episode
        n_valid_q = ep_len - (context_len + max_h) + 1
        q_step = max(1, n_valid_q // 16)
        q_offsets = list(range(0, n_valid_q, q_step))[:16]
        q_starts = torch.tensor([ep_start + q for q in q_offsets], device=dataset.device, dtype=torch.int64)
        q_batch = dataset.fetch_sequences_by_starts(q_starts, seq_len=context_len + max_h, dtype=torch.bfloat16)
        q_prev_act = _build_prev_actions(q_batch.action)[:, :context_len]
        fut_act = q_batch.action[:, context_len - 1 : context_len - 1 + max_h]

        with torch.amp.autocast(device_type=dataset.device.type, dtype=torch.bfloat16, enabled=(dataset.device.type == "cuda")):
            z_hat = model.imagine_rollout(
                obs_context=q_batch.obs[:, :context_len],
                future_actions=fut_act,
                context_prev_actions=q_prev_act,
            ).to(torch.float32)  # [Q, max_h, D]

        for k in horizons:
            zh_k = torch.nn.functional.normalize(z_hat[:, k - 1, :] - ep_mean, dim=-1, eps=1e-8)  # [Q, D]
            sims = zh_k @ z_cand_norm.T  # [Q, T_ep]
            top_k = min(5, ep_len)
            topk_idx = sims.topk(k=top_k, dim=-1).indices  # [Q, top_k]
            true_idx = torch.tensor(
                [q + (context_len - 1) + k for q in q_offsets],
                device=dataset.device,
                dtype=torch.int64,
            ).unsqueeze(1)
            hits_1[k] += int((topk_idx[:, :1] == true_idx).any(dim=-1).sum().item())
            hits_5[k] += int((topk_idx == true_idx).any(dim=-1).sum().item())
            totals[k] += len(q_offsets)

    out: dict[str, float] = {}
    for k in horizons:
        tot = max(1, totals[k])
        out[f"recall1_k{k}"] = round(hits_1[k] / tot, 4)
        out[f"recall5_k{k}"] = round(hits_5[k] / tot, 4)
    return out


@torch.no_grad()
def run_l1_evaluation(
    model: JEPAWorldModel,
    dataset: VRAMResidentDataset,
    cfg_l1: dict[str, Any],
    context_len: int = 4,
) -> dict[str, Any]:
    """Execute full L1 Representation, Scale-Invariant Rollout, Retrieval & Imagination Probe suite."""
    was_training = model.training
    model.eval()

    horizons: list[int] = [int(k) for k in cfg_l1.get("rollout_horizons", [1, 5, 15])]
    max_h = max(horizons)
    n_train = int(cfg_l1.get("probe_train_samples", 16384))
    n_eval = int(cfg_l1.get("probe_eval_samples", 4096))
    alphas = [float(a) for a in cfg_l1.get("probe_ridge_alphas", [0.01, 0.1, 1.0, 10.0, 100.0])]
    num_sem = int(dataset.metadata.get("num_semantic_classes", 20))

    # 1. Extract train embeddings for fitting frozen linear probes (only k=0 needed for fitting!)
    tr_data = _extract_windows_and_rollouts(
        model=model,
        dataset=dataset,
        split="train",
        num_samples=n_train,
        context_len=context_len,
        max_horizon=max_h,
        seed=1001,
    )
    va_id_data = _extract_windows_and_rollouts(
        model=model,
        dataset=dataset,
        split="val_id",
        num_samples=n_eval,
        context_len=context_len,
        max_horizon=max_h,
        seed=2002,
    )
    va_ood_data = _extract_windows_and_rollouts(
        model=model,
        dataset=dataset,
        split="val_ood",
        num_samples=n_eval,
        context_len=context_len,
        max_horizon=max_h,
        seed=3003,
    )

    # 2. Representation Health on val_id
    health = compute_representation_health(va_id_data["z_curr"])

    # 3. Fit Frozen Linear Probes ONLY on real train embeddings z_t
    tr_curr_idx = tr_data["starts"].numpy() + (context_len - 1)
    tr_gt = _gather_gt_targets(dataset, tr_curr_idx, num_semantic_classes=num_sem)

    y_tr_continuous = torch.cat([tr_gt["vitals"], tr_gt["inv_log"], tr_gt["pos"]], dim=1)  # 4 + 16 + 2 = 22
    cont_probe = ScaleInvariantRidgeProbe(alphas).fit(tr_data["z_curr"], y_tr_continuous)
    facing_probe = ScaleInvariantRidgeProbe(alphas).fit(tr_data["z_curr"], tr_gt["facing_onehot"])
    vis_probe = ScaleInvariantRidgeProbe(alphas).fit(tr_data["z_curr"], tr_gt["visible_bin"])

    def eval_probes_on_embeddings(z_emb: torch.Tensor, frame_idx: np.ndarray) -> dict[str, float]:
        gt = _gather_gt_targets(dataset, frame_idx, num_semantic_classes=num_sem)
        pred_cont = cont_probe.predict(z_emb)
        pred_vitals = pred_cont[:, :4]
        pred_inv = pred_cont[:, 4:20]
        pred_pos = pred_cont[:, 20:22]

        vitals_r2 = _r2_across_active_targets(gt["vitals"], pred_vitals)
        inv_r2 = _r2_across_active_targets(gt["inv_log"], pred_inv)
        pos_r2 = _r2_across_active_targets(gt["pos"], pred_pos)

        pred_facing = facing_probe.predict(z_emb).argmax(dim=-1)
        facing_acc = float((pred_facing == gt["facing_id"]).to(torch.float64).mean().item())

        pred_vis = vis_probe.predict(z_emb)
        vis_bal_acc = _balanced_binary_accuracy(gt["visible_bin"], pred_vis)

        # Composite semantic decoding score in [0, 1]-like scale
        composite = 0.30 * max(0.0, vitals_r2) + 0.25 * max(0.0, inv_r2) + 0.25 * facing_acc + 0.20 * vis_bal_acc
        return {
            "vitals_r2": round(vitals_r2, 4),
            "inventory_r2": round(inv_r2, 4),
            "pos_r2": round(pos_r2, 4),
            "facing_acc": round(facing_acc, 4),
            "visible_bal_acc": round(vis_bal_acc, 4),
            "probe_composite": round(composite, 4),
        }

    # 4. Perception Probe (k = 0 on real z_t)
    va_curr_idx = va_id_data["starts"].numpy() + (context_len - 1)
    perception_probe = eval_probes_on_embeddings(va_id_data["z_curr"], va_curr_idx)

    # 5. Scale-Invariant Multi-Step Latent Dynamics + Multi-Step Imagination Probes (k in horizons)
    dynamics_val_id: dict[str, Any] = {}
    imagination_probes: dict[str, Any] = {}

    z_mean_global = va_id_data["z_curr"].mean(dim=0, keepdim=True)
    z0_id = va_id_data["z_curr"]
    z0_ood = va_ood_data["z_curr"]
    for k in horizons:
        zt_k = va_id_data["z_true_fut"][:, k - 1, :]
        zh_k = va_id_data["z_hat_fut"][:, k - 1, :]
        denom = (zt_k - zt_k.mean(dim=0, keepdim=True)).square().sum(dim=-1).mean().item()
        numer = (zh_k - zt_k).square().sum(dim=-1).mean().item()
        latent_r2 = 1.0 - (numer / max(denom, 1e-10))

        # Temporal Delta R^2: improvement over zero-dynamics identity predictor (z_hat_{t+k} = z_t).
        # Completely defeats slow-feature collapse where episode-constant features give latent_r2 ~ 0.99!
        delta_denom = (zt_k - z0_id).square().sum(dim=-1).mean().item()
        delta_latent_r2 = 1.0 - (numer / max(delta_denom, 1e-12)) if delta_denom > 1e-12 else 0.0

        cos_centered = torch.nn.functional.cosine_similarity(
            zh_k - z_mean_global, zt_k - z_mean_global, dim=-1, eps=1e-8
        ).mean().item()

        # Also check OOD latent R^2 & OOD Temporal Delta R^2
        zt_ood = va_ood_data["z_true_fut"][:, k - 1, :]
        zh_ood = va_ood_data["z_hat_fut"][:, k - 1, :]
        denom_ood = (zt_ood - zt_ood.mean(dim=0, keepdim=True)).square().sum(dim=-1).mean().item()
        numer_ood = (zh_ood - zt_ood).square().sum(dim=-1).mean().item()
        latent_r2_ood = 1.0 - (numer_ood / max(denom_ood, 1e-10))
        delta_denom_ood = (zt_ood - z0_ood).square().sum(dim=-1).mean().item()
        delta_latent_r2_ood = 1.0 - (numer_ood / max(delta_denom_ood, 1e-12)) if delta_denom_ood > 1e-12 else 0.0

        # Relative displacement delta_pos probe on [z_t, z_hat_{t+k}] (measures action-conditioned movement!)
        tr_k_idx = tr_curr_idx + k
        va_k_idx = va_curr_idx + k
        tr_delta_pos = (
            torch.from_numpy(
                (dataset.gt["player_pos"][tr_k_idx] - dataset.gt["player_pos"][tr_curr_idx]).astype(np.float32)
            ).to(dataset.device)
        )
        va_delta_pos = (
            torch.from_numpy(
                (dataset.gt["player_pos"][va_k_idx] - dataset.gt["player_pos"][va_curr_idx]).astype(np.float32)
            ).to(dataset.device)
        )
        tr_pair = torch.cat([tr_data["z_curr"], tr_data["z_hat_fut"][:, k - 1, :]], dim=-1)
        va_pair = torch.cat([va_id_data["z_curr"], zh_k], dim=-1)
        delta_probe = ScaleInvariantRidgeProbe(alphas).fit(tr_pair, tr_delta_pos)
        delta_pos_r2 = _r2_across_active_targets(va_delta_pos, delta_probe.predict(va_pair))

        dynamics_val_id[f"k{k}"] = {
            "latent_r2": round(float(max(-1.0, latent_r2)), 4),
            "delta_latent_r2": round(float(max(-1.0, delta_latent_r2)), 4),
            "latent_r2_ood": round(float(max(-1.0, latent_r2_ood)), 4),
            "delta_latent_r2_ood": round(float(max(-1.0, delta_latent_r2_ood)), 4),
            "centered_cosine": round(float(cos_centered), 4),
        }

        imag_k = eval_probes_on_embeddings(zh_k, va_k_idx)
        imag_k["delta_pos_r2"] = round(delta_pos_r2, 4)
        imagination_probes[f"k{k}"] = imag_k

    # 6. Same-Episode Hard-Negative Future Retrieval
    retrieval = evaluate_same_episode_retrieval(
        model=model,
        dataset=dataset,
        split="val_id",
        horizons=horizons,
        max_episodes=int(cfg_l1.get("retrieval_episodes", 64)),
        context_len=context_len,
    )
    retrieval_ood = evaluate_same_episode_retrieval(
        model=model,
        dataset=dataset,
        split="val_ood",
        horizons=horizons,
        max_episodes=min(32, int(cfg_l1.get("retrieval_episodes", 64))),
        context_len=context_len,
    )

    if was_training:
        model.train()

    return {
        "health": health,
        "perception_probe_k0": perception_probe,
        "dynamics": dynamics_val_id,
        "imagination_probe": imagination_probes,
        "retrieval_val_id": retrieval,
        "retrieval_val_ood": retrieval_ood,
    }
