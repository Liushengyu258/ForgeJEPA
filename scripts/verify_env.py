"""Step 1 Verification: Crafter + CUDA + BF16 + SDPA + torch.compile + VRAM Resident Buffer."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import crafter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DummyConvViTJEPA(nn.Module):
    """~10M param Action-Conditioned Conv-Stem + Transformer + Predictor benchmark model."""

    def __init__(self, embed_dim: int = 384, depth: int = 6, pred_depth: int = 3, num_actions: int = 17):
        super().__init__()
        # 64x64 -> 32x32 -> 16x16 -> 8x8 (64 tokens) via lightweight Conv stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 64, embed_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=6,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.act_embed = nn.Embedding(num_actions, embed_dim)
        pred_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=6,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(pred_layer, num_layers=pred_depth)

    def forward(self, obs_t: torch.Tensor, obs_next: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z_t = self.stem(obs_t).flatten(2).transpose(1, 2) + self.pos_embed
        z_t = self.encoder(z_t)
        with torch.no_grad():
            z_target = self.stem(obs_next).flatten(2).transpose(1, 2) + self.pos_embed
            z_target = self.encoder(z_target)
        a_tok = self.act_embed(action).unsqueeze(1)
        pred_in = torch.cat([a_tok, z_t], dim=1)
        z_pred = self.predictor(pred_in)[:, 1:, :]
        return F.smooth_l1_loss(z_pred, z_target)


def verify_crafter() -> dict:
    env = crafter.Env(area=(64, 64), view=(9, 9), size=(64, 64), reward=True, length=1000, seed=42)
    obs = env.reset()
    assert obs.shape == (64, 64, 3) and obs.dtype == np.uint8, f"Unexpected obs: {obs.shape}, {obs.dtype}"
    num_actions = env.action_space.n
    assert num_actions == 17, f"Expected 17 actions, got {num_actions}"

    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    n_steps = 1000
    last_info = {}
    for _ in range(n_steps):
        act = int(rng.integers(0, num_actions))
        obs, reward, done, info = env.step(act)
        last_info = info
        if done:
            obs = env.reset()
    dt = time.perf_counter() - t0
    fps = n_steps / dt

    required_info_keys = {"inventory", "achievements", "semantic", "player_pos"}
    missing = required_info_keys - set(last_info.keys())
    assert not missing, f"Missing Crafter info keys: {missing}"

    return {
        "obs_shape": list(obs.shape),
        "num_actions": num_actions,
        "action_names": list(env.action_names),
        "num_achievements": len(last_info["achievements"]),
        "inventory_keys": list(last_info["inventory"].keys()),
        "semantic_shape": list(last_info["semantic"].shape),
        "single_core_fps": round(fps, 1),
    }


def verify_gpu_and_compile() -> dict:
    assert torch.cuda.is_available(), "CUDA is NOT available!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    bf16_ok = torch.cuda.is_bf16_supported()
    assert bf16_ok, "BF16 is NOT supported on this GPU!"

    torch.set_float32_matmul_precision("high")

    # 1. Verify SDPA Flash / Memory-Efficient Attention in BF16
    q = torch.randn(32, 6, 64, 64, device=device, dtype=torch.bfloat16)
    out_sdpa = F.scaled_dot_product_attention(q, q, q)
    assert out_sdpa.shape == q.shape and not torch.isnan(out_sdpa).any()

    # 2. Verify VRAM-resident uint8 350k dataset allocation & GPU-side slicing throughput
    n_frames = 350_000
    vram_buf = torch.empty((n_frames, 64, 64, 3), dtype=torch.uint8, device=device)
    vram_buf.random_(0, 256)
    buf_gib = vram_buf.numel() / (1024**3)

    batch_size, seq_len = 128, 16
    offsets = torch.arange(seq_len, device=device).unsqueeze(0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_slice_iters = 200
    for _ in range(n_slice_iters):
        starts = torch.randint(0, n_frames - seq_len, (batch_size, 1), device=device)
        idx = starts + offsets  # [B, T]
        clip = vram_buf[idx].permute(0, 1, 4, 2, 3).to(torch.bfloat16).mul_(1.0 / 255.0)
    torch.cuda.synchronize()
    slice_dt = time.perf_counter() - t0
    slice_ms_per_batch = (slice_dt / n_slice_iters) * 1000.0
    slice_m_frames_per_sec = (n_slice_iters * batch_size * seq_len) / slice_dt / 1e6
    del clip, vram_buf
    torch.cuda.empty_cache()

    # 3. Benchmark ~10M Dummy JEPA: Eager BF16 vs torch.compile BF16
    model = _DummyConvViTJEPA().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    b_bench = 256
    obs_t = torch.rand(b_bench, 3, 64, 64, device=device, dtype=torch.bfloat16)
    obs_next = torch.rand(b_bench, 3, 64, 64, device=device, dtype=torch.bfloat16)
    actions = torch.randint(0, 17, (b_bench,), device=device)

    def run_steps(fn, steps: int = 40) -> float:
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(obs_t, obs_next, actions)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(obs_t, obs_next, actions)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        return steps / (time.perf_counter() - t_start)

    torch.cuda.reset_peak_memory_stats(device)
    eager_sps = run_steps(model, steps=40)

    compile_status = "ok"
    compiled_sps = 0.0
    try:
        compiled_model = torch.compile(model)
        compiled_sps = run_steps(compiled_model, steps=40)
    except Exception as exc:  # pragma: no cover
        compile_status = f"failed: {exc}"

    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": props.name,
        "total_vram_gib": round(props.total_memory / (1024**3), 2),
        "bf16_supported": bf16_ok,
        "vram_350k_buffer_gib": round(buf_gib, 2),
        "gpu_slice_ms_per_2048_frames": round(slice_ms_per_batch, 3),
        "gpu_slice_million_frames_per_sec": round(slice_m_frames_per_sec, 2),
        "benchmark_model_params_M": round(n_params / 1e6, 2),
        "batch_size": b_bench,
        "eager_bf16_steps_per_sec": round(eager_sps, 2),
        "compile_status": compile_status,
        "compiled_bf16_steps_per_sec": round(compiled_sps, 2),
        "compile_speedup_x": round(compiled_sps / eager_sps, 2) if compiled_sps > 0 else 0.0,
        "est_steps_in_25min_compiled": int((compiled_sps if compiled_sps > 0 else eager_sps) * 25 * 60),
        "peak_model_vram_gib": round(peak_vram_gib, 2),
    }


def main() -> None:
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "crafter": verify_crafter(),
        "gpu_and_compile": verify_gpu_and_compile(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "env_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
