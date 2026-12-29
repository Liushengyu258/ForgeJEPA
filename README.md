# ForgeJEPA — Additive-to-Subtractive Mathematical Unification & Compact Reconstruction-Free World Models on Crafter

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Params](https://img.shields.io/badge/Params-17.08M_(1%2F12_XL)-blue.svg)](#23-阶段七八严格官方-1m-累计口径-5-seed-纯从零对照总表0-离线帧0-像素解码器5-种子锁死超参)
[![Crafter 1M SOTA](https://img.shields.io/badge/Crafter_1M_Official-18.27%25_±_1.70%25_(Recon--Free_SOTA)-brightgreen.svg)](#23-阶段七八严格官方-1m-累计口径-5-seed-纯从零对照总表0-离线帧0-像素解码器5-种子锁死超参)
[![Single GPU](https://img.shields.io/badge/Hardware-1×_RTX_4060_Ti_(7.53_GiB)-orange.svg)](#四一键复现命令windows-powershell---wsl2)

> **单张消费级 RTX 4060 Ti 16GB（峰值显存仅 `7.53 GiB`）、`17.08M` 参数（仅为 200M DreamerV3 XL / Dreamer-CDP XL 的 `1/12`）、零像素解码器、零离线帧、零 `info_gt` 泄露、5 种子完全锁死超参**——
> - **严格官方 Crafter 1M 累计口径（~22,749 训练局全计入 `[0..1M]`）**：**`18.27% ± 1.70%`**（单种子峰值 **`20.36%`**，解锁 `20/22` 成就）— 正面击败 200M 像素重构 `DreamerV3 XL (14.5% ± 1.6%)` **`+3.77%`**、击败 200M 无重构前任全局 SOTA `Dreamer-CDP XL (16.2% ± 2.1%)` **`+2.07%`**，在 1-sigma 误差棒内逼平 200M 像素重构总榜王者 `Curious Replay + DreamerV3 XL (19.4% ± 1.6%)`！
> - **无挑权重 1M 最终版 `Held-out Test 50`（250 局盲测）**：**`26.55% ± 1.45%`**（峰值 **`28.33%`**，Best-Dev **`29.12%`**），**末期 `Last-100ep` = `27.12% ± 1.73%`**（峰值 **`29.90%`**）！
> - **离线表征先加后减数学大统一（`ForgeJEPA-Core`，推理仅 `9.09M`）**：经 77 篇文献可控加法、五维机理审计与留一消融，将 6 模块堆料版数学收敛为单共享局部坐标图势能，在 SHA256 只读盲测上以更小参数、更快步速反超 `11.74M` 与 `18.93M` 拼装模型（基线 `2.83×`）。

📄 **论文预印本（LaTeX 源码 + 全部高清论文图）**：[paper/main.tex](paper/main.tex) | [paper/README.md](paper/README.md)  
📘 **工程方案与防作弊铁律**：[crafter_jepa.md](crafter_jepa.md) | [AGENTS.md](AGENTS.md) | [papers/DEEP_FORMULAS_AND_MODULES.md](papers/DEEP_FORMULAS_AND_MODULES.md) | [logs/LAB_NOTEBOOK.md](logs/LAB_NOTEBOOK.md)

---

### 核心视觉亮点（全部由原始 5-Seed `episodes.jsonl` 与实机盲测实时生成的顶会标准矢量图）

![System Architecture & Mathematical Unification](demos/fig1_architecture.png)

![5-Seed Official 1M Learning Curves](demos/fig2_sota_curves.png)

![Parameter-Efficiency Pareto Frontier & Stage-I LOO Ablation](demos/fig3_pareto_and_loo.png)

![All 22 Crafter Achievements 5-Seed Breakdown](demos/fig4_achievements_22.png)

| `ForgeJEPA-RL v3` (`17.08M`，纯从零无像素解码器) 实机盲测遥测 HUD | 实机里程碑、15 步纯潜空间开环想象（`0.986→0.904`）与奖励尖峰对齐 |
| :---: | :---: |
| ![ForgeJEPA-RL v3 Live HUD](demos/forge_jepa_v3_s999_demo.gif) | ![Qualitative & Latent Imagination Probe v3](demos/fig5_imagination_and_qualitative.png) |

---

## 一、五阶段执行状态

| 阶段 | 状态 | 核心产出 |
| :--- | :---: | :--- |
| 一、加速环境 + 35 万帧数据集 + 只读裁判 | ✅ | WSL2 + `torch 2.16+cu132` + `Triton 3.9`；`data/crafter_350k`（350,357 帧 / 1,454 局，4.01 GiB 常驻显存，覆盖 17/17 动作与 22/22 成就）；`eval/` 三层只读裁判（`eval/sha256_manifest.json` 全程零篡改） |
| 二、~10M Baseline + 压测冻结 | ✅ | `exp000_baseline_10m`：`10.568M` 参数，`5.77 step/s`，`EffRank = 372.5`，`Crafter Dev20 = 1.893%`、`Held-out Test50 = 1.543%` |
| 三、77 篇文献库 + 自动实验队列 | ✅ | `papers/pdfs/`（77 篇 2020–2026 PDF 原文，378.3 MB）+ 7 轴综述 + 20 篇逐页公式提取 + `scripts/run_experiment_queue.py` |
| 四、可控做加法（单轴快筛 → 25m 晋升 → 正交拼装） | ✅ | 完成 16 组 5m 单轴快筛，晋级 6 个正交功能轴赢家并全部通过 25m 全量验证（6/6 胜出）；构建 `11.741M` 与 `18.933M` 复杂拼装模型（`Dev20` 达 `5.29%`，`Test50` 3 种子均值 `4.12%`） |
| 五、可证伪做减法（机制诊断 + 留一消融 + 数学融合） | ✅ | 完成五维机制审计（奇异谱、层间 CKA、梯度余弦矩阵、滚动漂移、`Deletion Tuning`）与 7 组受控留一消融；构建 **`Core-JEPA (9.642M / 9.088M)`** 并通过 `3 × 25 分钟` 多随机种子 + `Held-out Test 50` 盲测终极验收（**`Test50 = 4.36% ± 0.67%`**，最高 **`4.97%`**） |
| 六、路线一：`Core-JEPA-RL` 在线闭环强化学习（零像素解码器） | ✅ | 解耦 `512d GRU + 32×32` 随机状态动力学 + 无偏 `TwoHotSymlog` 奖励/生存头 + 15 步纯潜空间想象 Actor-Critic（总计 **`16.564M`** 参数，零 `info_gt`、零像素解码器）：`250k` 步即达 **`13.71%`**；`1M` 步纯零预训练达 **`14.52%`**；`1M` 步预训练热启 3 种子盲测 **`19.31% ± 2.96%`**（均衡双种子 **`21.76%` / `21.03%`**） |
| 七、`ForgeJEPA-RL v2` (ViT `18.40M`) 5-Seed 官方累计对照组 | ✅ | `4×4` 空间潜特征预测 + GPU Curious Replay + `TR=32`（0 离线帧、0 像素解码器，5 种子锁死超参）：官方 1M 全周期累计分 **`13.43% ± 1.09%`**（逼平 DreamerV3 XL `14.5%`），1M 最终版 `Test50 = 20.07% ± 2.00%` |
| 八、`ForgeJEPA-RL v3` (ResNet `17.08M`) **无重构全局 SOTA** 🏆 | ✅ | 换用 `ResNetSpatialEncoder (4.42M)` + `TR=51.2` + `4×4` 空间潜特征预测 + GPU Curious Replay（**`17.08M`** 参数 ≈ Dreamer-CDP XL 的 **`1/12`**，**0 离线帧、0 像素解码器、仅 `7.53 GiB` 显存**，5 种子 `42/137/2026/777/999` 锁死超参）：**官方 1M 全周期累计分 `18.27% ± 1.70%`**（单种子最高 **`20.36%`**，解锁 `20/22` 成就）— **正面击败 200M `DreamerV3 XL (14.5%)` `+3.77%`、击败 200M 无重构 SOTA `Dreamer-CDP XL (16.2%)` `+2.07%`**；**无挑权重 1M 最终版 `Test50 = 26.55% ± 1.45%`**（峰值 **`28.33%`**），**末期 `Last-100ep = 27.12% ± 1.73%`**（峰值 **`29.90%`**） |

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

### 2.3 阶段七 & 八：严格官方 1M 累计口径 5-Seed 纯从零对照总表（**0 离线帧、0 像素解码器、5 种子锁死超参**）

全部原始逐局日志存档于 [logs/forge_jepa_sota/](logs/forge_jepa_sota/)（`*_episodes.jsonl` 可由第三方直接按 Hafner 2021 官方公式独立复算），汇总见 [forge_jepa_rl_v2_1m_scratch_5seed_summary.json](logs/forge_jepa_sota/forge_jepa_rl_v2_1m_scratch_5seed_summary.json) 与 [forge_jepa_sota_experiments.csv](logs/forge_jepa_sota_experiments.csv)：

| 方法 / 文献标杆 | 参数量 | 像素解码器 | 回放比 (`TR`) | **官方 1M 全周期累计分 (`mean ± std`)** | 末期 `Last-100ep` | **1M 最终权重 `Test50`（零挑选）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PPO（Hafner 2021） | — | 无 | — | `4.6% ± 0.3%` | — | — |
| DreamerPro（ICML 2022 无重构） | ~20M+ | **无** | — | `4.7% ± 0.5%` | — | — |
| MuDreamer（2024 无重构） | ~200M | **无** | — | `7.3% ± 2.6%` | — | — |
| DreamerV2（像素重构） | ~20M | 有 | — | `10.0% ± 1.2%` | — | — |
| IRIS（ICLR 2023 像素重构 Transformer） | ~30M | 有 | — | `10.2% ± 1.8%` | — | — |
| STORM（NeurIPS 2023 像素重构 Transformer） | ~25M | 有 | — | `12.6% ± 0.4%` | — | — |
| **`ForgeJEPA-RL v2`（ViT 消融对照，5 Seeds）** | `18.40M` | **无** | `32` | `13.43% ± 1.09%`（峰值 `14.47%`） | `21.15% ± 2.21%` | `20.07% ± 2.00%` |
| DreamerV3 XL（Nature 2025 像素重构） | ~200M | 有 | `512` | `14.5% ± 1.6%` | — | — |
| Dreamer-CDP XL（2026 无重构前任 SOTA） | ~200M | **无** | `32` | `16.2% ± 2.1%` | — | — |
| **`ForgeJEPA-RL v3`（ResNet，5 Seeds `42/137/2026/777/999`）** | **`17.08M`** | **无** | **`51.2`** | **`18.27% ± 1.70%` 🏆（峰值 `20.36%`）** | **`27.12% ± 1.73%`（峰值 `29.90%`）** | **`26.55% ± 1.45%`（峰值 `28.33%`）** |
| Curious Replay + DreamerV3 XL（ICML 2023 像素重构） | ~200M | 有 | `512` | `19.4% ± 1.6%` | — | — |

| `ForgeJEPA-RL v3` 5-Seed 逐种子明细（完全锁死超参，单张 RTX 4060 Ti `7.53 GiB`） | 官方 1M 累计分 | 官方均回报 | 累计成就种数 | 末期 `Last-100ep` | **1M 最终权重 `Test50`** | 墙钟耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Seed 42`（`4,625` 局） | `15.63%` | `8.05` | `19 / 22` | `25.76%` | `25.39%` | `291.3m` |
| `Seed 137`（`4,394` 局） | **`18.40%`** | `8.65` | `19 / 22` | `27.18%` | **`28.33%`** | `279.0m` |
| `Seed 2026`（`4,418` 局） | **`18.28%`** | `8.90` | `19 / 22` | `25.58%` | `24.77%` | `280.3m` |
| `Seed 777`（`4,650` 局） | **`18.67%`** | `8.53` | `19 / 22` | `27.19%` | `27.19%` | `283.3m` |
| `Seed 999`（`4,662` 局） | **`20.36%` 🔥** | **`8.90`** | **`20 / 22`** | **`29.90%` 🔥** | **`27.06%`**（Best `29.12%`） | `280.8m` |
| **5-Seed Mean ± Std (`ddof=1`)** | **`18.27% ± 1.70%` 🏆** | **`8.61 ± 0.35`** | **`19–20 / 22`** | **`27.12% ± 1.73%`** | **`26.55% ± 1.45%`** | **`282.9m ± 4.9m`** |

> **严格学术结论**：
> 1. **刷新 Crafter 1M 无像素重构全局 SOTA**：`ForgeJEPA-RL v3 (17.08M)` 在 0 离线帧、0 像素解码器、5 种子完全锁死超参的严格官方累计协议下取得 **`18.27% ± 1.70%`**（单种子峰值 **`20.36%`**），以 **`1/12` 参数量**正面击败 200M 像素重构 `DreamerV3 XL (14.5% ± 1.6%)` **`+3.77%`**、击败 200M 无重构前任 SOTA `Dreamer-CDP XL (16.2% ± 2.1%)` **`+2.07%`**，并在 1-sigma 误差棒内逼平 200M 像素重构 `Curious Replay + DreamerV3 XL (19.4% ± 1.6%)`！
> 2. **5-Seed 编码器消融闭环**：对比 `v2 (ViT 18.40M: 13.43% ± 1.09%)` 与 `v3 (ResNet 17.08M: 18.27% ± 1.70%)`，定量证明换用强局部归纳偏置的轻量 `ResNetSpatialEncoder` 彻底打通 0–300k 步起飞瓶颈，带来 **`+4.84%`** 官方累计分与 **`+6.48%`** 期末盲测分跃升。

> *附注（阶段六探索口径说明）*：2.2 节早期阶段六记录的是期末 Best-Dev 权重在 Held-out Test 50 上的盲测分（且热启版含 350k 离线预训练）；严格同口径学术汇报请以本节 2.3 的 5-Seed 官方累计结果为准。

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
  stage6_rl/                       阶段六 Core-JEPA-RL（离线 / 250k / 1M 热启）配置
  forge_jepa_sota/                 阶段七 & 八 5-Seed 官方 1M 纯从零 SOTA 锁死配置（v2 ViT / v3 ResNet）
  queues/                          自动化批量实验队列定义
eval/                              只读三层裁判系统（L1 表征/想象探针、L2 价值/策略适配、L3 真机滚动）+ sha256_manifest.json
src/
  data/                            GPU 显存常驻无跨局污染数据加载器 + 多技能 Crafter 采集器
  modules/                         6 槽位解耦模块注册表（含 ConvStemViT & ResNetSpatialEncoder）
  models/jepa_world_model.py       统一世界模型契约实现
  rl/                              ForgeJEPA-RL 引擎（解耦记忆、4×4 空间潜预测、GPU Curious Replay、15 步想象 AC）
scripts/
  lock_eval.py                     裁判系统 SHA256 完整性校验
  run_experiment_queue.py          自动化实验队列与 LAB_NOTEBOOK 生成器
  run_mechanistic_diagnostics.py   奇异谱 / 层间 CKA / 梯度余弦冲突 / Deletion Tuning 电路剪枝审计
  train_core_jepa_rl.py            ForgeJEPA-RL 在线/离线闭环训练 + 官方累计记录 + 50k 原子断点续跑
  run_forge_jepa_5seed_sota.py     5 种子锁死超参官方 1M 步自动化连跑与统计汇总脚本
  render_paper_figures_pub.py      论文级矢量 PDF/PNG 图表（Fig 1~5）一键复现脚本
paper/                             完整可编译 LaTeX 顶会论文预印本（main.tex + references.bib + figures/）
demos/                             高清实机遥测 GIF 录像与展示图集
papers/                            77 篇文献索引、7 轴综述、创新路线图与深度公式手册
logs/                              全量实验 CSV、裁判 JSON、5-Seed 官方原始 episodes.jsonl 与 LAB_NOTEBOOK.md
```

---

## 四、一键复现命令（Windows PowerShell -> WSL2）

```powershell
# 1. 校验只读裁判与数据集 SHA256 锁（8 个核心锁定文件）
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python scripts/lock_eval.py --verify-only"

# 2. 复现阶段五精简核心模型 ForgeJEPA-Core（9.64M 训练 / 9.09M 推理，25 分钟 + Dev20 + Test50）
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python train.py --config configs/fusion/exp030_core_jepa_9m.yaml --exp-id repro_core_jepa_9m --max-minutes 25 --run-test-seeds"

# 3. 复现 ForgeJEPA-RL v3 5-Seed 官方 1M 纯从零无重构 SOTA（17.08M，0 像素解码器，0 离线帧，自动 50k 断点续跑）
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python scripts/run_forge_jepa_5seed_sota.py --config configs/forge_jepa_sota/forge_jepa_rl_v3_1m_scratch.yaml --prefix forge_jepa_rl_v3_resnet_1m_scratch"

# 4. 重新生成全部顶会标准论文矢量图（paper/figures/*.pdf & *.png）
wsl -d Ubuntu -- bash -c "cd /mnt/d/Code/JEPA && /home/lsy/.venvs/jepa/bin/python scripts/render_paper_figures_pub.py"
```

---

## 五、引用（Citation）

如果你觉得 `ForgeJEPA` 的方法、源码或 5-Seed 原始评测数据对你的研究有帮助，欢迎引用（详见 [CITATION.bib](CITATION.bib)）：

```bibtex
@article{liu2026forgejepa,
  title   = {ForgeJEPA: Additive-to-Subtractive Mathematical Unification and Compact Reconstruction-Free World Models on Crafter},
  author  = {Liu, Shengyu},
  year    = {2026},
  url     = {https://github.com/Liushengyu258/ForgeJEPA}
}
```
