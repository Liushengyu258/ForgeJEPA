"""Visual Demo & World-Model Telemetry Renderer for Core-JEPA-RL (Crafter).

Generates:
1. High-resolution animated gameplay GIFs with live World-Model Telemetry HUD
   (Actor Top-4 probs, Symlog Value V(s), Predicted Reward, Survival Prob,
    Epistemic Uncertainty sparkline, and 22-Achievement live unlock grid).
2. Milestone Keyframe Filmstrip PNG (spawn -> wood -> table -> tools -> stone/coal -> furnace -> stone tools / iron).
3. Stage-6 Learning Curves & 22-Achievement Comparison Dashboard PNG.
4. 15-Step Open-Loop Latent Imagination Alignment & Value/Reward Trace PNG.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import crafter
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rl.core_jepa_rl import CoreJEPARLAgent
from src.rl.distributions import unimix_probs

ACHIEVEMENTS_ORDER = [
    "collect_wood",
    "collect_sapling",
    "place_plant",
    "place_table",
    "make_wood_pickaxe",
    "make_wood_sword",
    "collect_stone",
    "place_stone",
    "collect_coal",
    "collect_drink",
    "wake_up",
    "eat_cow",
    "defeat_zombie",
    "defeat_skeleton",
    "place_furnace",
    "make_stone_pickaxe",
    "make_stone_sword",
    "collect_iron",
    "make_iron_pickaxe",
    "make_iron_sword",
    "eat_plant",
    "collect_diamond",
]

SHORT_ACH = {
    "collect_wood": "Wood",
    "collect_sapling": "Sapling",
    "place_plant": "Plant",
    "place_table": "Table",
    "make_wood_pickaxe": "W-Pick",
    "make_wood_sword": "W-Sword",
    "collect_stone": "Stone",
    "place_stone": "Pl-Stn",
    "collect_coal": "Coal",
    "collect_drink": "Drink",
    "wake_up": "Sleep",
    "eat_cow": "Cow",
    "defeat_zombie": "Zombie",
    "defeat_skeleton": "Skele",
    "place_furnace": "Furnace",
    "make_stone_pickaxe": "S-Pick",
    "make_stone_sword": "S-Sword",
    "collect_iron": "Iron",
    "make_iron_pickaxe": "I-Pick",
    "make_iron_sword": "I-Sword",
    "eat_plant": "EatPlnt",
    "collect_diamond": "Diamond",
}


def get_font(size: int = 14, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


FONT_TITLE = get_font(17, bold=True)
FONT_SUB = get_font(13, bold=True)
FONT_BODY = get_font(12, bold=False)
FONT_SMALL = get_font(11, bold=False)
FONT_TINY = get_font(10, bold=True)


def load_rl_agent(cfg_path: Path, ckpt_path: Path, device: torch.device) -> CoreJEPARLAgent:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mcfg = cfg["model"]
    agent = CoreJEPARLAgent(
        num_actions=int(mcfg.get("num_actions", 17)),
        latent_dim=int(mcfg.get("latent_dim", 384)),
        deter_dim=int(mcfg.get("deter_dim", 512)),
        stoch_groups=int(mcfg.get("stoch_groups", 32)),
        stoch_classes=int(mcfg.get("stoch_classes", 32)),
        hidden_dim=int(mcfg.get("hidden_dim", 512)),
        unimix=float(mcfg.get("unimix", 0.01)),
        free_bits=float(mcfg.get("free_bits", 1.0)),
        kl_dyn_weight=float(mcfg.get("kl_dyn_weight", 0.8)),
        kl_rep_weight=float(mcfg.get("kl_rep_weight", 0.2)),
        latent_pred_weight=float(mcfg.get("latent_pred_weight", 20.0)),
        reward_weight=float(mcfg.get("reward_weight", 1.0)),
        cont_weight=float(mcfg.get("cont_weight", 1.0)),
        core_reg_weight=float(mcfg.get("core_reg_weight", 0.2)),
        core_aux_weight=float(mcfg.get("core_aux_weight", 0.25)),
        ensemble_heads=int(mcfg.get("ensemble_heads", 4)),
    ).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    agent.load_state_dict(payload["agent_state_dict"], strict=True)
    agent.eval()
    return agent


@torch.no_grad()
def run_episode_with_telemetry(
    agent: CoreJEPARLAgent,
    seed: int,
    device: torch.device,
    rng_seed: int = 0,
    render_size: int = 384,
    record_frames: bool = True,
) -> dict[str, Any]:
    torch.manual_seed(rng_seed)
    np.random.seed(rng_seed)
    env = crafter.Env(reward=True, length=10000, seed=int(seed))
    obs = env.reset()
    action_names = list(env.action_names)

    carry = agent.init_carry(1, device)
    prev_action: torch.Tensor | None = None
    is_first = torch.ones((1,), dtype=torch.bool, device=device)

    frames_hd: list[np.ndarray] = []
    obs_seq: list[np.ndarray] = []
    actions_seq: list[int] = []
    rewards_seq: list[float] = []
    dones_seq: list[bool] = []
    telemetry: list[dict[str, Any]] = []
    milestones: list[dict[str, Any]] = []
    unlocked_set: set[str] = set()

    total_reward = 0.0
    step_idx = 0
    done = False
    last_info: dict[str, Any] = {}

    while not done:
        obs_seq.append(obs.copy())
        if record_frames:
            frames_hd.append(env.render(size=(render_size, render_size)))

        obs_t = (
            torch.from_numpy(obs[None])
            .to(device)
            .permute(0, 3, 1, 2)
            .to(torch.float32)
            .mul_(1.0 / 255.0)
        )
        h_prev, s_prev = carry
        keep = (~is_first).to(h_prev.dtype).unsqueeze(-1)
        h_prev = h_prev * keep
        s_prev = s_prev * keep
        pa = torch.zeros((1,), dtype=torch.int64, device=device) if prev_action is None else prev_action

        h_t = agent._rssm_step_deter(h_prev, s_prev, pa)
        z_t, _ = agent.encoder(obs_t)
        post_logits = agent.post_net(torch.cat([h_t, z_t.to(h_t.dtype)], dim=-1))
        s_t, _ = agent._sample_stoch(post_logits, sample=True)
        feat = torch.cat([h_t, s_t], dim=-1)

        act_logits = agent.actor(feat)
        act_probs = unimix_probs(act_logits, unimix=agent.unimix)[0]
        action_t = agent._gumbel_sample_idx(act_probs.unsqueeze(0))
        act_id = int(action_t.item())

        # Critic value & post-action world model predictions
        v_pred = float(agent.critic.predict_mean(feat).item())
        h_after = agent._rssm_step_deter(h_t, s_t, action_t)
        a_vec = agent.act_emb(action_t)
        post_act_feat = torch.cat([h_after, s_t, a_vec], dim=-1)
        r_pred = float(agent.reward_head.predict_mean(post_act_feat).item())
        cont_pred = float(torch.sigmoid(agent.cont_head(post_act_feat)).item())
        ens_preds = torch.stack([F.normalize(head(h_after), dim=-1) for head in agent.epistemic_ensemble], dim=0)
        epistemic = float(ens_preds.std(dim=0).mean().item())

        obs_next, rew, done, info = env.step(act_id)
        last_info = info
        total_reward += float(rew)
        actions_seq.append(act_id)
        rewards_seq.append(float(rew))
        dones_seq.append(bool(done))

        ach_dict = dict(info.get("achievements", {}))
        newly_unlocked = [k for k, v in ach_dict.items() if v >= 1 and k not in unlocked_set]
        for k in newly_unlocked:
            unlocked_set.add(k)
            milestones.append(
                {
                    "step": step_idx,
                    "achievement": k,
                    "frame_idx": len(frames_hd) - 1,
                    "total_unlocked": len(unlocked_set),
                }
            )

        probs_np = act_probs.cpu().numpy()
        top4_idx = np.argsort(probs_np)[::-1][:4]
        telemetry.append(
            {
                "step": step_idx,
                "action_id": act_id,
                "action_name": action_names[act_id],
                "top4": [(action_names[i], float(probs_np[i])) for i in top4_idx],
                "v_pred": v_pred,
                "r_pred": r_pred,
                "r_true": float(rew),
                "cont_pred": cont_pred,
                "epistemic": epistemic,
                "total_reward": total_reward,
                "unlocked": set(unlocked_set),
                "newly_unlocked": list(newly_unlocked),
                "inventory": dict(info.get("inventory", {})),
            }
        )

        carry = (h_t, s_t)
        prev_action = action_t
        is_first = torch.zeros((1,), dtype=torch.bool, device=device)
        obs = obs_next
        step_idx += 1

    # Capture final death frame if recording
    if record_frames:
        frames_hd.append(env.render(size=(render_size, render_size)))

    return {
        "seed": seed,
        "steps": step_idx,
        "total_reward": round(total_reward, 3),
        "unlocked_count": len(unlocked_set),
        "unlocked_list": sorted(unlocked_set),
        "achievements": dict(last_info.get("achievements", {})),
        "frames_hd": frames_hd,
        "obs_seq": obs_seq,
        "actions_seq": actions_seq,
        "rewards_seq": rewards_seq,
        "dones_seq": dones_seq,
        "telemetry": telemetry,
        "milestones": milestones,
    }


def pick_best_highlight_seed(
    agent: CoreJEPARLAgent,
    device: torch.device,
    candidate_seeds: list[int],
    priority_achievements: list[str],
    rng_seed: int = 123,
) -> tuple[int, dict[str, Any]]:
    best_score = -1.0
    best_seed = candidate_seeds[0]
    best_summary: dict[str, Any] = {}
    for s in candidate_seeds:
        res = run_episode_with_telemetry(agent, seed=s, device=device, rng_seed=rng_seed, record_frames=False)
        unlocked = set(res["unlocked_list"])
        prio_hits = sum(2.5 for a in priority_achievements if a in unlocked)
        # Prefer rich tech tree + reasonable visual length (160..320 steps)
        len_bonus = 1.0 if 140 <= res["steps"] <= 340 else 0.0
        score = res["unlocked_count"] + prio_hits + len_bonus + 0.05 * res["total_reward"]
        if score > best_score:
            best_score = score
            best_seed = s
            best_summary = {
                "seed": s,
                "steps": res["steps"],
                "unlocked_count": res["unlocked_count"],
                "total_reward": res["total_reward"],
                "unlocked_list": res["unlocked_list"],
            }
    return best_seed, best_summary


def draw_sparkline(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    values: list[float],
    color: tuple[int, int, int],
    vmin: float,
    vmax: float,
    label: str,
    cur_val: float,
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(24, 28, 38), outline=(55, 65, 85), width=1)
    draw.text((x0 + 6, y0 + 3), f"{label}: {cur_val:.2f}", fill=(220, 230, 245), font=FONT_SMALL)
    if len(values) < 2:
        return
    span = max(vmax - vmin, 1e-4)
    pts = []
    n = len(values)
    for i, v in enumerate(values):
        px = x0 + 4 + (x1 - x0 - 8) * (i / max(n - 1, 1))
        norm = max(0.0, min(1.0, (v - vmin) / span))
        py = (y1 - 4) - (y1 - y0 - 22) * norm
        pts.append((px, py))
    draw.line(pts, fill=color, width=2)


def render_hud_gif(
    ep: dict[str, Any],
    out_gif: Path,
    title: str,
    subtitle: str,
    fps: int = 8,
) -> None:
    frames_hd = ep["frames_hd"]
    telemetry = ep["telemetry"]
    game_w, game_h = frames_hd[0].shape[1], frames_hd[0].shape[0]
    panel_w = 356
    canvas_w = game_w + panel_w
    canvas_h = game_h + 40

    all_v = [t["v_pred"] for t in telemetry]
    all_e = [t["epistemic"] for t in telemetry]
    v_min, v_max = min(all_v) - 0.2, max(all_v) + 0.2
    e_min, e_max = min(all_e) * 0.9, max(all_e) * 1.1 + 1e-4

    gif_frames: list[np.ndarray] = []
    banner_text = ""
    banner_ttl = 0

    for idx, tel in enumerate(telemetry):
        canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 24))
        draw = ImageDraw.Draw(canvas)

        # Header bar
        draw.rectangle((0, 0, canvas_w, 40), fill=(20, 26, 38))
        draw.text((12, 6), title, fill=(245, 248, 255), font=FONT_TITLE)
        draw.text((12, 24), f"{subtitle}  |  Held-out Seed {ep['seed']}", fill=(140, 185, 255), font=FONT_SMALL)

        # Game viewport
        game_img = Image.fromarray(frames_hd[idx])
        canvas.paste(game_img, (0, 40))

        # Achievement unlock flash banner over bottom of viewport
        if tel["newly_unlocked"]:
            banner_text = "UNLOCKED: " + ", ".join(tel["newly_unlocked"])
            banner_ttl = 12
        if banner_ttl > 0:
            draw.rectangle((8, 40 + game_h - 32, game_w - 8, 40 + game_h - 6), fill=(18, 95, 58), outline=(90, 245, 160), width=2)
            draw.text((16, 40 + game_h - 27), banner_text, fill=(240, 255, 245), font=FONT_SUB)
            banner_ttl -= 1

        # Right telemetry panel
        px0 = game_w + 10
        py = 48
        draw.text(
            (px0, py),
            f"Step {tel['step']:03d}/{ep['steps']}   Rew {tel['total_reward']:.1f}   Ach {len(tel['unlocked'])}/22",
            fill=(255, 224, 130),
            font=FONT_SUB,
        )
        py += 22

        # Top-4 Actor probabilities
        draw.text((px0, py), f"Action: {tel['action_name']}   (r_hat={tel['r_pred']:+.2f}, c_hat={tel['cont_pred']:.2f})", fill=(185, 210, 245), font=FONT_SMALL)
        py += 18
        bar_w = panel_w - 132
        for rank, (aname, aprob) in enumerate(tel["top4"]):
            col = (80, 215, 145) if aname == tel["action_name"] else (90, 140, 220)
            draw.text((px0, py), f"{aname[:14]:<14}", fill=(215, 225, 240), font=FONT_SMALL)
            bx0 = px0 + 108
            draw.rectangle((bx0, py + 2, bx0 + bar_w, py + 12), fill=(30, 36, 48))
            draw.rectangle((bx0, py + 2, bx0 + int(bar_w * min(1.0, aprob)), py + 12), fill=col)
            draw.text((bx0 + bar_w + 5, py), f"{aprob*100:4.0f}%", fill=(185, 195, 210), font=FONT_TINY)
            py += 16

        py += 6
        # Sparklines (last 70 steps)
        win_start = max(0, idx - 69)
        v_hist = [t["v_pred"] for t in telemetry[win_start : idx + 1]]
        e_hist = [t["epistemic"] for t in telemetry[win_start : idx + 1]]
        half_w = (panel_w - 26) // 2
        draw_sparkline(draw, (px0, py, px0 + half_w, py + 62), v_hist, (95, 225, 165), v_min, v_max, "Critic V(s)", tel["v_pred"])
        draw_sparkline(draw, (px0 + half_w + 6, py, px0 + 2 * half_w + 6, py + 62), e_hist, (255, 168, 82), e_min, e_max, "Epistemic", tel["epistemic"])
        py += 72

        # 22-Achievement badge grid (3 cols x 8 rows)
        draw.text((px0, py), "22 Crafter Achievements (Zero Pixel Decoder)", fill=(160, 190, 235), font=FONT_SMALL)
        py += 16
        cols = 3
        cell_w = (panel_w - 24) // cols
        cell_h = 20
        for a_i, a_name in enumerate(ACHIEVEMENTS_ORDER):
            r = a_i // cols
            c = a_i % cols
            cx0 = px0 + c * (cell_w + 2)
            cy0 = py + r * (cell_h + 2)
            is_on = a_name in tel["unlocked"]
            is_new = a_name in tel["newly_unlocked"]
            bg = (34, 148, 88) if is_new else ((26, 86, 56) if is_on else (28, 32, 42))
            border = (130, 255, 185) if is_new else ((64, 175, 115) if is_on else (50, 58, 74))
            fg = (245, 255, 248) if is_on else (120, 130, 148)
            draw.rectangle((cx0, cy0, cx0 + cell_w - 2, cy0 + cell_h - 2), fill=bg, outline=border, width=1)
            draw.text((cx0 + 5, cy0 + 4), SHORT_ACH[a_name], fill=fg, font=FONT_TINY)

        gif_frames.append(np.asarray(canvas))

    # Hold final frame briefly
    for _ in range(fps):
        gif_frames.append(gif_frames[-1])

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_gif, gif_frames, duration=1.0 / fps, loop=0)


def render_storyboard_png(ep_s42: dict[str, Any], ep_s2026: dict[str, Any], out_png: Path) -> None:
    """2-row x 5-col high-res milestone filmstrip for both top seeds."""
    rows = [
        ("Seed 42 Best (Test50=21.76%, 18/22 types) — Stone Sword + Stone Pickaxe + Furnace", ep_s42),
        ("Seed 2026 Best (Test50=21.03%, 17/22 types) — Stone Pickaxe (48% Test50) + Iron + Furnace", ep_s2026),
    ]
    thumb = 240
    pad = 14
    header_h = 34
    row_h = header_h + thumb + 42
    w = pad + 5 * (thumb + pad)
    h = 46 + len(rows) * row_h + pad

    canvas = Image.new("RGB", (w, h), (14, 17, 24))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, w, 44), fill=(22, 28, 42))
    draw.text((16, 12), "Core-JEPA-RL (16.56M, Zero Pixel Decoder) — Held-out Test Seed Live Gameplay Milestones", fill=(245, 248, 255), font=FONT_TITLE)

    for r_idx, (row_title, ep) in enumerate(rows):
        ry = 48 + r_idx * row_h
        draw.text((pad, ry + 6), f"{row_title}  [Seed {ep['seed']}, {ep['steps']} steps, {ep['unlocked_count']}/22 unlocked]", fill=(135, 210, 255), font=FONT_SUB)
        # Pick 5 evenly spaced / milestone frames (prefer highest-tier milestones!)
        ms = ep["milestones"]
        selected: list[tuple[int, str]] = [(0, "Spawn (t=0)")]
        high_tier = [m for m in ms if m["achievement"] in ("place_table", "make_wood_pickaxe", "collect_stone", "defeat_zombie", "place_furnace", "make_stone_pickaxe", "make_stone_sword", "collect_iron", "defeat_skeleton")]
        pool = high_tier if len(high_tier) >= 4 else ms
        if len(pool) >= 4:
            idxs = np.linspace(0, len(pool) - 1, 4, dtype=int)
            for ii in idxs:
                m = pool[int(ii)]
                selected.append((m["frame_idx"], f"t={m['step']}: {m['achievement']}"))
        else:
            for t in np.linspace(1, len(ep["telemetry"]) - 1, 4, dtype=int):
                selected.append((int(t), f"t={int(t)} ({len(ep['telemetry'][int(t)]['unlocked'])} ach)"))

        for c_idx, (f_idx, caption) in enumerate(selected[:5]):
            cx = pad + c_idx * (thumb + pad)
            cy = ry + header_h
            img = Image.fromarray(ep["frames_hd"][min(f_idx, len(ep["frames_hd"]) - 1)]).resize((thumb, thumb), Image.Resampling.NEAREST)
            canvas.paste(img, (cx, cy))
            draw.rectangle((cx, cy, cx + thumb, cy + thumb), outline=(70, 95, 130), width=2)
            tel = ep["telemetry"][min(f_idx, len(ep["telemetry"]) - 1)]
            draw.text((cx + 2, cy + thumb + 4), caption[:29], fill=(240, 245, 255), font=FONT_SMALL)
            draw.text((cx + 2, cy + thumb + 20), f"Ach={len(tel['unlocked'])}/22 | V={tel['v_pred']:.2f} | Act={tel['action_name'][:11]}", fill=(150, 215, 175), font=FONT_TINY)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


@torch.no_grad()
def render_latent_imagination_png(agent: CoreJEPARLAgent, ep: dict[str, Any], device: torch.device, out_png: Path) -> None:
    """Measure & visualize 15-step open-loop latent imagination cosine alignment (NO pixel decoder)."""
    obs_np = np.stack(ep["obs_seq"], axis=0)  # [T, 64, 64, 3]
    acts_np = np.array(ep["actions_seq"], dtype=np.int64)
    rews_np = np.array(ep["rewards_seq"], dtype=np.float32)
    T = len(obs_np)
    H = 15

    obs_t = torch.from_numpy(obs_np).to(device).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
    z_online, _ = agent.encoder(obs_t)
    z_target, _ = agent.target_encoder(obs_t)

    # Filter posterior states along the whole episode
    h, s = agent.init_carry(1, device)
    hs, ss = [], []
    for t in range(T):
        if t > 0:
            pa = torch.tensor([acts_np[t - 1]], dtype=torch.int64, device=device)
            h = agent._rssm_step_deter(h, s, pa)
        post_logits = agent.post_net(torch.cat([h, z_online[t : t + 1].to(h.dtype)], dim=-1))
        s, _ = agent._sample_stoch(post_logits, sample=False)
        hs.append(h)
        ss.append(s)

    # Evaluate open-loop H=15 imagination starting every 4 steps
    starts = list(range(0, max(1, T - H - 1), 4))
    cos_by_k = [[] for _ in range(H)]
    rand_cos_by_k = [[] for _ in range(H)]
    for t0 in starts:
        h_im = hs[t0].clone()
        s_im = ss[t0].clone()
        for k in range(1, H + 1):
            a_k = torch.tensor([acts_np[t0 + k - 1]], dtype=torch.int64, device=device)
            h_im = agent._rssm_step_deter(h_im, s_im, a_k)
            prior_logits = agent.prior_net(h_im)
            s_im, _ = agent._sample_stoch(prior_logits, sample=False)
            z_hat = agent.latent_pred(torch.cat([h_im, s_im], dim=-1))
            z_gt = z_target[t0 + k : t0 + k + 1]
            cos_val = float(F.cosine_similarity(z_hat, z_gt, dim=-1).item())
            cos_by_k[k - 1].append(cos_val)
            # Random mismatched frame baseline from same episode
            j_rand = (t0 + k + T // 2) % T
            rand_cos_by_k[k - 1].append(float(F.cosine_similarity(z_hat, z_target[j_rand : j_rand + 1], dim=-1).item()))

    mean_cos = [float(np.mean(c)) for c in cos_by_k]
    mean_rand = [float(np.mean(c)) for c in rand_cos_by_k]

    # Build a crisp 2-panel visualization PNG
    W, H_img = 1120, 440
    canvas = Image.new("RGB", (W, H_img), (14, 17, 24))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 44), fill=(22, 28, 42))
    draw.text((16, 12), f"Open-Loop 15-Step Latent Imagination Diagnostics (Seed {ep['seed']}, Zero Pixel Decoder)", fill=(245, 248, 255), font=FONT_TITLE)

    # Left panel: Open-loop cosine similarity k=1..15 vs mismatched baseline
    lx0, ly0, lx1, ly1 = 56, 76, 535, 386
    draw.rectangle((lx0, ly0, lx1, ly1), fill=(20, 24, 34), outline=(65, 78, 102), width=1)
    draw.text((lx0 + 10, ly0 - 20), "15-Step Open-Loop Latent Prediction Cosine Similarity (vs Target EMA)", fill=(150, 215, 255), font=FONT_SUB)
    for yv in [0.2, 0.4, 0.6, 0.8, 1.0]:
        py = int(ly1 - (ly1 - ly0) * ((yv - 0.1) / 0.95))
        draw.line([(lx0, py), (lx1, py)], fill=(38, 44, 58), width=1)
        draw.text((lx0 - 38, py - 6), f"{yv:.1f}", fill=(155, 168, 190), font=FONT_SMALL)

    def _plot_curve(vals: list[float], col: tuple[int, int, int], label: str, ly_leg: int) -> None:
        pts = []
        for i, v in enumerate(vals):
            px = lx0 + 18 + (lx1 - lx0 - 36) * (i / max(len(vals) - 1, 1))
            py = ly1 - (ly1 - ly0) * ((v - 0.1) / 0.95)
            pts.append((px, py))
        draw.line(pts, fill=col, width=3)
        for px, py in pts:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=col)
        draw.line([(lx0 + 22, ly_leg + 6), (lx0 + 48, ly_leg + 6)], fill=col, width=3)
        draw.text((lx0 + 56, ly_leg), label, fill=(225, 235, 250), font=FONT_SMALL)

    _plot_curve(mean_cos, (85, 230, 155), f"Open-Loop Imagined z_hat vs GT z_t+k (k=1: {mean_cos[0]:.3f}, k=15: {mean_cos[-1]:.3f})", ly0 + 245)
    _plot_curve(mean_rand, (235, 105, 105), f"Same-Episode Mismatched Frame Baseline (mean: {np.mean(mean_rand):.3f})", ly0 + 268)
    for k in [1, 3, 5, 8, 10, 12, 15]:
        px = int(lx0 + 18 + (lx1 - lx0 - 36) * ((k - 1) / (H - 1)))
        draw.text((px - 8, ly1 + 6), f"k={k}", fill=(175, 185, 205), font=FONT_SMALL)

    # Right panel: Episode Value V(s), Predicted Reward r_hat, and True Achievement Spikes
    rx0, ry0, rx1, ry1 = 595, 76, 1090, 386
    draw.rectangle((rx0, ry0, rx1, ry1), fill=(20, 24, 34), outline=(65, 78, 102), width=1)
    draw.text((rx0 + 10, ry0 - 20), "Full-Episode Critic Value V(s), Predicted Reward r_hat & True Unlocks", fill=(150, 215, 255), font=FONT_SUB)

    v_vals = [t["v_pred"] for t in ep["telemetry"]]
    r_preds = [t["r_pred"] for t in ep["telemetry"]]
    v_lo, v_hi = min(v_vals) - 0.3, max(v_vals) + 0.5
    v_span = max(v_hi - v_lo, 1e-4)

    # Vertical green ticks where achievements actually unlocked
    for m in ep["milestones"]:
        px = int(rx0 + 10 + (rx1 - rx0 - 20) * (m["step"] / max(T - 1, 1)))
        draw.line([(px, ry0 + 4), (px, ry1 - 4)], fill=(35, 92, 62), width=1)

    v_pts = []
    r_pts = []
    for i in range(len(v_vals)):
        px = rx0 + 10 + (rx1 - rx0 - 20) * (i / max(len(v_vals) - 1, 1))
        py_v = ry1 - 12 - (ry1 - ry0 - 28) * ((v_vals[i] - v_lo) / v_span)
        v_pts.append((px, py_v))
        py_r = ry1 - 12 - (ry1 - ry0 - 28) * max(0.0, min(1.0, (r_preds[i] + 0.2) / 1.5))
        r_pts.append((px, py_r))
    draw.line(v_pts, fill=(95, 225, 165), width=2)
    draw.line(r_pts, fill=(255, 190, 85), width=2)

    draw.text((rx0 + 14, ry0 + 10), f"Green line: Symlog Critic V(s) [{min(v_vals):.2f} .. {max(v_vals):.2f}]", fill=(95, 225, 165), font=FONT_SMALL)
    draw.text((rx0 + 14, ry0 + 28), "Amber line: World-Model Predicted Reward r_hat(h_after, s, a)", fill=(255, 190, 85), font=FONT_SMALL)
    draw.text((rx0 + 14, ry0 + 46), f"Vertical bars: {len(ep['milestones'])} True Achievement Unlocks", fill=(110, 200, 145), font=FONT_SMALL)
    draw.text((rx0 + 10, ry1 + 6), f"Step 0", fill=(175, 185, 205), font=FONT_SMALL)
    draw.text((rx1 - 70, ry1 + 6), f"Step {T}", fill=(175, 185, 205), font=FONT_SMALL)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def render_dashboard_png(out_png: Path) -> None:
    """Learning curves + 22-achievement unlock comparison across Stage-6 & literature benchmarks."""
    logs_dir = REPO_ROOT / "logs" / "stage6_rl"
    j_s62a = json.loads((logs_dir / "s62a_online_250k_s42.json").read_text(encoding="utf-8"))
    j_s42 = json.loads((logs_dir / "s62b_online_1m_warmstart_s42.json").read_text(encoding="utf-8"))
    j_scr = json.loads((logs_dir / "s62b_online_1m_scratch_s42.json").read_text(encoding="utf-8"))
    j_s137 = json.loads((logs_dir / "s63_core_jepa_rl_1m_s137.json").read_text(encoding="utf-8"))
    j_s2026 = json.loads((logs_dir / "s63_core_jepa_rl_1m_s2026.json").read_text(encoding="utf-8"))

    # Combine s62a (0..250k) + s62b (325k..1M) for Seed 42 continuous curve
    s42_pts = [(h["env_steps"] / 1000.0, h["crafter_dev"]) for h in j_s62a["eval_history"]] + [
        (h["env_steps"] / 1000.0, h["crafter_dev"]) for h in j_s42["eval_history"]
    ]
    s2026_pts = [(h["env_steps"] / 1000.0, h["crafter_dev"]) for h in j_s2026["eval_history"]]
    s137_pts = [(h["env_steps"] / 1000.0, h["crafter_dev"]) for h in j_s137["eval_history"]]
    scr_pts = [(h["env_steps"] / 1000.0, h["crafter_dev"]) for h in j_scr["eval_history"]]

    W, H_img = 1240, 740
    canvas = Image.new("RGB", (W, H_img), (14, 17, 24))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 46), fill=(22, 28, 42))
    draw.text((16, 12), "Stage-6 Core-JEPA-RL: 1M-Step Learning Curves & Held-out Test 50 Achievement Breakdown", fill=(245, 248, 255), font=FONT_TITLE)

    # Top panel: Learning curves
    x0, y0, x1, y1 = 64, 78, 1200, 350
    draw.rectangle((x0, y0, x1, y1), fill=(20, 24, 34), outline=(65, 78, 102), width=1)
    draw.text((x0 + 10, y0 - 20), "Crafter Dev20 Score Trajectory (0 -> 1,000k Online Env Steps, Zero Pixel Decoder)", fill=(150, 215, 255), font=FONT_SUB)
    y_max = 26.0
    for yv in [0, 5, 10, 15, 20, 25]:
        py = int(y1 - (y1 - y0) * (yv / y_max))
        draw.line([(x0, py), (x1, py)], fill=(36, 42, 56), width=1)
        draw.text((x0 - 42, py - 6), f"{yv:2d}%", fill=(165, 175, 195), font=FONT_SMALL)
    for xv in [0, 200, 400, 600, 800, 1000]:
        px = int(x0 + (x1 - x0) * (xv / 1000.0))
        draw.line([(px, y0), (px, y1)], fill=(30, 36, 48), width=1)
        draw.text((px - 16, y1 + 5), f"{xv}k", fill=(165, 175, 195), font=FONT_SMALL)

    # Literature reference dashed lines
    for ref_val, ref_col, ref_txt in [
        (14.5, (180, 180, 195), "DreamerV3 1M (Pixel Recon, 14.5%)"),
        (16.2, (235, 165, 255), "Dreamer-CDP 1M (Recon-Free, 16.2%)"),
    ]:
        py = int(y1 - (y1 - y0) * (ref_val / y_max))
        for dx in range(x0, x1 - 10, 14):
            draw.line([(dx, py), (dx + 7, py)], fill=ref_col, width=1)
        draw.text((x0 + 12, py - 14), ref_txt, fill=ref_col, font=FONT_TINY)

    curves = [
        (s42_pts, (85, 235, 155), "Warm-Start Seed 42 (2-Stage Balanced)  -> Test50 = 21.76%"),
        (s2026_pts, (90, 190, 255), "Warm-Start Seed 2026 (Balanced)        -> Test50 = 21.03%"),
        (s137_pts, (255, 195, 85), "Warm-Start Seed 137 (High Early Expl)  -> Test50 = 15.14%"),
        (scr_pts, (245, 115, 125), "Pure From-Scratch Seed 42 (0 Offline)  -> Test50 = 14.52%"),
    ]
    for pts_raw, col, leg in curves:
        pts = [(x0 + (x1 - x0) * (kx / 1000.0), y1 - (y1 - y0) * (vy / y_max)) for kx, vy in pts_raw]
        draw.line(pts, fill=col, width=3)
        for px, py in pts:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=col)

    # Legend box top-left
    lx, ly = x0 + 14, y0 + 10
    draw.rectangle((lx - 6, ly - 4, lx + 430, ly + 74), fill=(16, 20, 30), outline=(55, 68, 92), width=1)
    for i, (_, col, leg) in enumerate(curves):
        draw.line([(lx, ly + 8 + i * 17), (lx + 24, ly + 8 + i * 17)], fill=col, width=3)
        draw.text((lx + 32, ly + 2 + i * 17), leg, fill=(230, 238, 250), font=FONT_SMALL)

    # Bottom panel: 22-achievement unlock rates (Test50) comparing Scratch vs Warm-Start s42 & s2026
    bx0, by0, bx1, by1 = 64, 412, 1200, 668
    draw.rectangle((bx0, by0, bx1, by1), fill=(20, 24, 34), outline=(65, 78, 102), width=1)
    draw.text((bx0 + 10, by0 - 20), "Held-out Test 50 Unlock Rates Across All 22 Achievements (Scratch vs Warm-Start Seed 42 & Seed 2026)", fill=(150, 215, 255), font=FONT_SUB)
    for yv in [0, 25, 50, 75, 100]:
        py = int(by1 - (by1 - by0) * (yv / 100.0))
        draw.line([(bx0, py), (bx1, py)], fill=(34, 40, 52), width=1)
        draw.text((bx0 - 42, py - 6), f"{yv:3d}%", fill=(165, 175, 195), font=FONT_SMALL)

    u_scr = j_scr["held_out_test50"]["unlock_rates_pct"]
    u_s42 = j_s42["held_out_test50"]["unlock_rates_pct"]
    u_s2026 = j_s2026["held_out_test50"]["unlock_rates_pct"]

    n_ach = len(ACHIEVEMENTS_ORDER)
    group_w = (bx1 - bx0 - 16) / n_ach
    bar_w = max(5, int((group_w - 8) / 3))
    for i, a_name in enumerate(ACHIEVEMENTS_ORDER):
        gx = int(bx0 + 8 + i * group_w)
        for j, (ud, col) in enumerate([(u_scr, (245, 115, 125)), (u_s42, (85, 235, 155)), (u_s2026, (90, 190, 255))]):
            val = float(ud.get(a_name, 0.0))
            bh = int((by1 - by0 - 2) * (val / 100.0))
            if bh > 0:
                draw.rectangle((gx + j * (bar_w + 1), by1 - bh, gx + j * (bar_w + 1) + bar_w, by1 - 1), fill=col)
        # Label staggered vertically to prevent overlap
        lbl_y = by1 + (6 if i % 2 == 0 else 22)
        draw.text((gx - 2, lbl_y), SHORT_ACH[a_name], fill=(195, 205, 225), font=FONT_TINY)

    # Bottom bar legend
    draw.rectangle((bx1 - 380, by0 + 8, bx1 - 10, by0 + 34), fill=(16, 20, 30), outline=(55, 68, 92), width=1)
    for k_i, (col, txt) in enumerate([((245, 115, 125), "Scratch 1M"), ((85, 235, 155), "Warm s42"), ((90, 190, 255), "Warm s2026")]):
        xx = bx1 - 370 + k_i * 122
        draw.rectangle((xx, by0 + 15, xx + 12, by0 + 27), fill=col)
        draw.text((xx + 18, by0 + 15), txt, fill=(230, 238, 250), font=FONT_SMALL)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    demos_dir = REPO_ROOT / "demos"
    demos_dir.mkdir(parents=True, exist_ok=True)

    candidate_seeds = list(range(90000, 90050))
    print(f"[Demo] Running on {device}; scanning Held-out Test seeds 90000..90049 for highlight runs...")

    # 1. Seed 42 best (Test50 = 21.76%)
    agent_s42 = load_rl_agent(
        REPO_ROOT / "configs/stage6_rl/s62b_online_1m_warmstart.yaml",
        REPO_ROOT / "checkpoints/stage6_rl/s62b_online_1m_warmstart_s42_best.pt",
        device,
    )
    seed_s42, sum_s42 = pick_best_highlight_seed(
        agent_s42,
        device,
        candidate_seeds,
        priority_achievements=["collect_iron", "make_stone_pickaxe", "make_stone_sword", "place_furnace", "defeat_skeleton"],
        rng_seed=42,
    )
    print(f"[Demo] Seed-42 highlight: {sum_s42}")
    ep_s42 = run_episode_with_telemetry(agent_s42, seed=seed_s42, device=device, rng_seed=42, render_size=384, record_frames=True)
    render_hud_gif(
        ep_s42,
        demos_dir / "core_jepa_rl_s42_demo.gif",
        title="Core-JEPA-RL (Seed 42 Best | 16.56M | Zero Pixel Decoder)",
        subtitle="Held-out Test50 = 21.76% | 18/22 Types Unlocked",
        fps=8,
    )

    # 2. Seed 2026 best (Test50 = 21.03%)
    agent_s2026 = load_rl_agent(
        REPO_ROOT / "configs/stage6_rl/s63_core_jepa_rl_1m_s2026.yaml",
        REPO_ROOT / "checkpoints/stage6_rl/s63_core_jepa_rl_1m_s2026_best.pt",
        device,
    )
    seed_s2026, sum_s2026 = pick_best_highlight_seed(
        agent_s2026,
        device,
        candidate_seeds,
        priority_achievements=["collect_iron", "make_stone_pickaxe", "place_furnace", "defeat_skeleton", "eat_cow"],
        rng_seed=2026,
    )
    print(f"[Demo] Seed-2026 highlight: {sum_s2026}")
    ep_s2026 = run_episode_with_telemetry(agent_s2026, seed=seed_s2026, device=device, rng_seed=2026, render_size=384, record_frames=True)
    render_hud_gif(
        ep_s2026,
        demos_dir / "core_jepa_rl_s2026_demo.gif",
        title="Core-JEPA-RL (Seed 2026 Best | 16.56M | Zero Pixel Decoder)",
        subtitle="Held-out Test50 = 21.03% | Stone Pickaxe 48% + Iron 4%",
        fps=8,
    )

    # 3. High-Res Storyboard, Learning-Curve Dashboard & Open-Loop Latent Imagination Diagnostics
    render_storyboard_png(ep_s42, ep_s2026, demos_dir / "gameplay_storyboard.png")
    render_dashboard_png(demos_dir / "stage6_dashboard.png")
    render_latent_imagination_png(agent_s2026, ep_s2026, device, demos_dir / "latent_imagination_probe.png")

    summary = {
        "s42_highlight": sum_s42,
        "s2026_highlight": sum_s2026,
        "outputs": [
            str(demos_dir / "core_jepa_rl_s42_demo.gif"),
            str(demos_dir / "core_jepa_rl_s2026_demo.gif"),
            str(demos_dir / "gameplay_storyboard.png"),
            str(demos_dir / "stage6_dashboard.png"),
            str(demos_dir / "latent_imagination_probe.png"),
        ],
    }
    (demos_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Demo] All visual artifacts generated successfully!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
