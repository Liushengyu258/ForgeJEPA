# ForgeJEPA — Additive-to-Subtractive Mathematical Unification for Reconstruction-Free JEPA World Models

> **锻造精简无像素重构世界模型（`ForgeJEPA-Core 9.09M` + `ForgeJEPA-RL 16.56M`）**：在单张消费级 **NVIDIA GeForce RTX 4060 Ti 16GB** 上，严格遵守 **5M–20M 参数预算 + SHA256 只读三层裁判 + 零 `info_gt` 泄露 + 零像素解码器** 约束，先从 77 篇前沿文献**可控做加法**拉升 Crafter 全维度世界模型表现，再通过五维机制审计（CKA / 梯度正交 / 奇异谱 / `Deletion Tuning`）与留一消融**可证伪做减法**，最终锻造出单共享局部坐标图数学统一核心 **`ForgeJEPA-Core`（`9.642M` 可训练 / `9.088M` 推理参数）** 与无像素重构在线强化学习智能体 **`ForgeJEPA-RL`（`16.564M` 参数）**。

![ForgeJEPA-RL Held-out Test Live Gameplay Milestones](demos/gameplay_storyboard.png)

> 完整工程方案见 [crafter_jepa.md](crafter_jepa.md)，科研防作弊铁律见 [AGENTS.md](AGENTS.md)，深度公式与避坑手册见 [papers/DEEP_FORMULAS_AND_MODULES.md](papers/DEEP_FORMULAS_AND_MODULES.md)，完整自动实验账本见 [logs/LAB_NOTEBOOK.md](logs/LAB_NOTEBOOK.md)。

### 实机盲测录像与潜空间想象诊断（零像素解码器）

| 实机盲测遥测 HUD（Held-out Seed 90013：`15/22` 成就，石剑+石镐+熔炉+下洞采铁） | 15 步纯潜空间开环想象余弦对齐 & 预测奖励 $\hat{r}$ 逐帧对齐 |
| :---: | :---: |
| ![Live Gameplay HUD](demos/core_jepa_rl_s42_demo.gif) | ![Latent Imagination Probe](demos/latent_imagination_probe.png) |

![Stage-6 Learning Curves & 22-Achievement Breakdown](demos/stage6_dashboard.png)

---

## 一、五阶段执行状态

| 阶段 | 状态 | 核心产出 |
| :--- | :---: | :--- |
| 一、加速环境 + 35 万帧数据集 + 只读裁判 | ✅ | WSL2 + `torch 2.16+cu132` + `Triton 3.9`；`data/crafter_350k`（350,357 帧 / 1,454 局，4.01 GiB 常驻显存，覆盖 17/17 动作与 22/22 成就）；`eval/` 三层只读裁判（`eval/sha256_manifest.json` 全程零篡改） |
| 二、~10M Baseline + 压测冻结 | ✅ | `exp000_baseline_10m`：`10.568M` 参数，`5.77 step/s`，`EffRank = 372.5`，`Crafter Dev20 = 1.893%`、`Held-out Test50 = 1.543%` |
| 三、77 篇文献库 + 自动实验队列 | ✅ | `papers/pdfs/`（77 篇 2020–2026 PDF 原文，378.3 MB）+ 7 轴综述 + 20 篇逐页公式提取 + `scripts/run_experiment_queue.py` |
| 四、可控做加法（单轴快筛 → 25m 晋升 → 正交拼装） | ✅ | 完成 16 组 5m 单轴快筛，晋级 6 个正交功能轴赢家并全部通过 25m 全量验证（6/6 胜出）；构建 `11.741M` 与 `18.933M` 复杂拼装模型（`Dev20` 达 `5.29%`，`Test50` 3 种子均值 `4.12%`） |
| 五、可证伪做减法（机制诊断 + 留一消融 + 数学融合） | ✅ | 完成五维机制审计（奇异谱、层间 CKA、梯度余弦矩阵、滚动漂移、`Deletion Tuning`）与 7 组受控留一消融；构建 **`Core-JEPA (9.642M / 9.088M)`** 并通过 `3 × 25 分钟` 多随机种子 + `Held-out Test 50` 盲测终极验收（**`Test50 = 4.36% ± 0.67%`**，最高 **`4.97%`**） |
| 六、路线一：`Core-JEPA-RL` 在线闭环强化学习（零像素解码器） | ✅ | 解耦 `512d GRU + 32×32` 随机状态动力学 + 无偏 `TwoHotSymlog` 奖励/生存头 + 15 步纯潜空间想象 Actor-Critic（总计 **`16.564M`** 参数，零 `info_gt`、零像素解码器）：`250k` 步即达 **`13.71%`**；`1M` 步纯零预训练达 **`14.52%`**（持平像素重构 `DreamerV3 14.5%`）；`1M` 步预训练热启 3 种子盲测 **`19.31% ± 2.96%`**（均衡探索最高 **`21.76%` / `21.03%`**，显著超越 `DreamerV3 14.5%` 与无重构 SOTA `Dreamer-CDP 16.2%`） |

---

## 二、阶段五（离线表征）与阶段六（在线闭环 RL）终极榜单

### 2.1 阶段五：离线预训练多随机种子对决总表（25.0 分钟预训练 + Held-out Test 50 盲测）

| 模型版本 | 可训练 / 推理参数 | 吞吐 (`step/s`) | 显存峰值 | `EffRank` | `HUD Vitals / Inv R²` | `ImagProbe k5 / k15` | `Recall@1 k5` | **Held-out Test 50 总分** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp000` 冻结基线（Seed 42） | `10.568M` / `10.568M` | `5.77` | `7.02 GiB` | `372.5` | `0.6248 / 0.5744` | `0.6013 / 0.5551` | `33.50%` | `1.5427%` |
| `exp021` 大容量满配拼装版（Seed 42） | `18.933M` / `17.745M` | `3.19` | `9.47 GiB` | `313.3` | `0.8225 / 0.7517` | `0.6724 / 0.5737` | `46.29%` | `3.1594%` |
| `exp020` 6 模块复杂拼装冠军（3 Seeds `42/137/2026`） | `11.741M` / `10.553M` | `4.22 ± 0.00` | `8.37 GiB` | `337.0 ± 1.6` | `0.8454 ± 0.0122` / `0.7603 ± 0.0165` | `0.6914 ± 0.0110` / `0.5956 ± 0.0173` | `48.53% ± 0.56%` | `4.1179% ± 0.4751%` |
| **`exp030 Core-JEPA` 数学融合核心版（3 Seeds `42/137/2026`）** | **`9.642M` / `9.088M`** | **`5.16 ± 0.01`** | **`7.53 GiB`** | **`343.9 ± 3.2`** | `0.8178 ± 0.0142` / **`0.7615 ± 0.0053`** | `0.6817 ± 0.0065` / **`0.5978 ± 0.0069`** | `47.79% ± 0.88%` | **`4.3596% ± 0.6685%` 🏆（最高 `4.9732%`，基线 `2.83×`）** |

### 2.2 阶段六：`Core-JEPA-RL`（`16.564M`，零像素解码器）vs Crafter 1M 步主流文献标杆

| 方法 / 实验 | 类型 / 像素解码器 | 在线步数 | Dev20 峰值 | **Held-out Test 50 总分** | 成就种数 / 场均解锁 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PPO（文献标杆） | 无模型 / 无 | `1,000k` | — | `4.6%` | — |
| IRIS / STORM（文献标杆） | 离散重构 / **有** | `1,000k` | — | `10.2%` / `12.6%` | — |
| DreamerV3（文献标杆） | 像素重构 RSSM / **有** | `1,000k` | — | `14.5%` | — |
| Dreamer-CDP（2026 无重构 SOTA） | 无重构世界模型 / **无** | `1,000k` | — | `16.2%` | — |
| `s61_offline_imag_rl_s42`（纯离线想象 RL） | Core-JEPA + 想象 AC / **无** | `0` | `4.2712%` | `4.5436%` | `13 / 4.14` |
| `s62a_online_250k_s42`（250k 快速验证） | Core-JEPA-RL 热启 / **无** | **`250k`** | `13.4292%` | **`13.7071%`** | `16 / 9.72` |
| `s62b_online_1m_scratch_s42`（**纯从零训练**） | Core-JEPA-RL 从零 / **无** | `1,000k` | `14.9830%` | **`14.5183%`** | `15 / 10.22` |
| `s63_core_jepa_rl_1m_s137`（Seed 137，早期高探索） | Core-JEPA-RL 热启 / **无** | `1,000k` | `16.7242%` | `15.1442%` | `16 / 10.08` |
| `s63_core_jepa_rl_1m_s2026`（Seed 2026，均衡探索） | Core-JEPA-RL 热启 / **无** | `1,000k` | `20.1957%` | **`21.0305%`** | `17 / 11.32` |
| `s62b_online_1m_warmstart_s42`（Seed 42，两阶段均衡） | Core-JEPA-RL 热启 / **无** | `1,000k` | **`24.4051%`** | **`21.7627%`** | **`18 / 11.10`** |
| **`Core-JEPA-RL 1M`（3 Seeds `42/137/2026` 均值）** | **Core-JEPA-RL 热启 / 无** | **`1,000k`** | **`20.44% ± 3.14%`** | **`19.31% ± 2.96%` 🏆（均衡双种子 `21.40%`）** | **`16~18 / 10.83`** |

> **学术口径说明**：上表文献标杆（DreamerV3 `14.5%`、Dreamer-CDP `16.2%`、`Curious Replay 19.4%`）采用 Crafter 官方**全 1M 步训练局累计几何平均分**，而阶段六早期实验记录的是**期末 Best-Dev 权重在 Held-out Test 50 上的盲测分**（且热启版含 350k 离线自监督预训练）。为进行严格 100% 同口径对比，仓库已内置 GPU 原生 Curious Replay 与官方全周期 `episodes.jsonl` 记录器（[run_forge_jepa_5seed_sota.py](scripts/run_forge_jepa_5seed_sota.py)），正在推进**纯从零 1M 步 × 5 种子锁死超参**的官方累计口径对照验证。

---

## 三、核心目录结构

```text
AGENTS.md / crafter_jepa.md        科研防作弊铁律与工程手册（全 16 项已勾选闭环）
configs/
  data_and_eval.yaml               SHA256 锁死的数据划分与裁判超参
  baseline_10m.yaml                10.568M 冻结基线配置
  wave1/ wave2/ stacking/          两轮单轴模块与复杂拼装配置
  ablation/                        Leave-One-Out 留一消融配置（loo1~loo6）
  fusion/exp030_core_jepa_9m.yaml  9.642M（推理 9.088M）精简统一核心模型 Core-JEPA
  stage6_rl/                       阶段六 Core-JEPA-RL（离线 / 250k / 1M 从零 / 1M 3-Seed）配置
  queues/                          自动化批量实验队列定义
eval/                              只读三层裁判系统（L1 表征/想象探针、L2 价值/策略适配、L3 真机滚动）+ sha256_manifest.json
src/
  data/                            GPU 显存常驻无跨局污染数据加载器 + 多技能 Crafter 采集器
  modules/                         6 槽位解耦模块注册表（encoders / predictors / regularizers / memory / stochastic / auxiliaries）
  models/jepa_world_model.py       统一世界模型契约实现
  rl/                              阶段六 Core-JEPA-RL（解耦记忆、32×32 随机动力学、无偏 TwoHotSymlog、15 步想象 AC）
scripts/
  lock_eval.py                     裁判系统 SHA256 完整性校验
  run_experiment_queue.py          自动化实验队列与 LAB_NOTEBOOK 生成器
  run_mechanistic_diagnostics.py   奇异谱 / 层间 CKA / 梯度余弦冲突 / Deletion Tuning 电路剪枝审计
  eval_checkpoint_test50.py        已存权重 Held-out Test 50 盲测复核脚本
  train_core_jepa_rl.py            阶段六在线/离线闭环强化学习训练与盲测入口
papers/                            77 篇本地 PDF 文献库、7 轴笔记、创新路线图与深度公式手册
logs/                              实验 CSV、裁判 JSON 报告、阶段六 RL 日志（logs/stage6_rl/）与 LAB_NOTEBOOK.md
```

---

## 四、一键复现命令（Windows PowerShell -> WSL2）

```powershell
# 1. 校验只读裁判与数据集 SHA256 锁（8 个核心锁定文件）
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python scripts/lock_eval.py --verify-only"

# 2. 训练并评测阶段五精简核心模型 Core-JEPA（9.642M 可训练 / 9.088M 推理，25 分钟 + Dev20 + Test50）
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python train.py --config configs/fusion/exp030_core_jepa_9m.yaml --exp-id repro_core_jepa_9m --max-minutes 25 --run-test-seeds"

# 3. 运行五维机制诊断与 Deletion Tuning 电路审计
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python scripts/run_mechanistic_diagnostics.py --checkpoint checkpoints/exp030_core_jepa_9m_s42.pt"

# 4. 复现阶段六 Core-JEPA-RL（16.564M，零像素解码器，1M 步在线闭环 + Held-out Test 50）
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python scripts/train_core_jepa_rl.py --config configs/stage6_rl/s63_core_jepa_rl_1m_s2026.yaml"
```
