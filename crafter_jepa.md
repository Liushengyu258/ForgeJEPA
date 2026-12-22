# Crafter × JEPA 自动化探索与数学融合工程手册（v2.0）

## 0. 项目设定与硬性约束

* **核心思路**：让 Codex 阅读前沿文献并高频迭代——先**可控做加法**（按功能轴单点突破，再正交组合拉升表现），再**诊断做减法**（基于消融与表征/梯度诊断，执行可证伪的数学与架构融合，收敛出精简的核心模型）。
* **硬件与系统约束**：
  * **GPU**：RTX 4060 Ti 16G（显存充裕、显存带宽 288 GB/s 是主要瓶颈）。
  * **系统环境**：**强烈建议在 WSL2 (Ubuntu) 下运行训练**（原生 Windows 下 `torch.compile()` / Triton 与多进程 `DataLoader` 易踩坑或回退）。
  * **显存红利策略**：利用 16GB 显存优势，将 30 万～50 万帧 `64×64×3 uint8` 离线数据（仅占 **3.4 ～ 5.7 GiB**）**直接全量常驻 GPU 显存**，在 GPU 内切片并转 `BF16` 归一化，实现零 DataLoader 瓶颈。
* **算力与参数预算**：
  * **模型总参数量**：锁定在 **5M ～ 20M**（Baseline 固定在 **~10M**；单模块对比需控制参数量在 ±10% 范围内并记录吞吐量）。
  * **两级筛选漏斗（单次最长不超过 1 小时）**：
    1. **快筛（5 ～ 8 分钟）**：排错、查吞吐、抓软坍塌与基础探针，淘汰明显无效方案；
    2. **全量实验（25 ～ 30 分钟）**：完整预训练 + L1/L2/L3 评测；
    3. **多随机种子复验（3 × 30 分钟）**：仅对准备合入主线的优胜组合与最终融合模型运行。
* **实验环境**：**Crafter**（`64×64×3` 视觉输入，17 种离散动作，22 项成就解锁率与官方 Crafter Score，且原生提供 `info` 内部状态真值用于探针）。

---

## 一、环境与离线数据基建（显存常驻 + 全状态标注）

- [x] **1. 配置 WSL2 + 4060 Ti 加速环境**（已验证：`Ubuntu WSL2` + `Python 3.12.16` + `torch 2.16.0+cu132` + `Triton 3.9` + `crafter 1.8.3`；`BF16 + SDPA + torch.compile` 提速 `1.37×`，35 万帧显存切片吞吐 `172 万帧/秒`）
  - 安装 Crafter 及其依赖环境。
  - 验证 PyTorch `BF16` 混合精度、`SDPA (FlashAttention)` 与 `torch.compile()` 均正常提速（若被迫使用原生 Windows，需明确记录是否降级为 `eager + BF16 + SDPA`）。
- [x] **2. 采集并固化多水平离线视频-动作数据集（30 万 ～ 50 万帧）**（已完成：`data/crafter_350k`，共 `350,357` 帧 / `1,454` 局，显存占用 `4.01 GiB`，按局隔离切分 `train/val_id/val_ood`，覆盖 **17/17 动作** 与 **22/22 成就**）
  - **策略覆盖（避免中后期样本缺失）**：混合**早/中/后期 RL 策略轨迹**（如用现成 PPO / DreamerV3 checkpoint 采样）+ **10% ～ 20% 随机探索动作**（提供反事实因果样本），确保覆盖砍树、造工作台/熔炉、采石挖铁、夜晚战斗、饥饿/死亡等全部 17 种动作与中后期科技树。
  - **数据结构 Schema**（存为 `.npz` / `.npy` / `HDF5`，训练时将核心张量直接载入 GPU）：
    - `obs`: `uint8 [N, 64, 64, 3]`（~3.4 ～ 5.7 GiB，常驻 VRAM）
    - `action`: `int64 [N]`（0～16）
    - `reward`: `float32 [N]`
    - `done`: `bool [N]`（**必填**，切片采样时严禁跨越 episode 边界）
    - `episode_id`: `int32 [N]`
    - `info_gt`（仅用于评测探针，**严禁泄露给训练输入**）：从 Crafter `info` 提取的 `inventory`（血量/食物/水/精力/道具数）、`achievements`、`player_pos`、`player_facing`、`semantic`（周围语义格子）。
  - **严格数据划分**：按 **Episode / Seed** 划分为 `train` / `val_id` / `val_ood`，**禁止按随机帧切分**（防相邻帧泄露）。
- [x] **3. 搭建只读三层裁判系统（`eval/` 目录哈希锁死）**（已完成并由 `eval/sha256_manifest.json` 锁定；含防慢特征坍塌的 $\Delta R^2(k)$，单次完整 L1+L2+L3 评测总耗时 `~52 秒`）
  - **L1：隐空间健康度与尺度无关动力学（~1 ～ 2 分钟）**
    - **防坍塌指标**：特征有效秩（Effective Rank，$\exp(-\sum p_i \log p_i)$）、维度平均标准差、协方差非对角项范数。
    - **尺度无关预测指标**（禁止直接用原始 MSE 跨模型对比）：
      - 方差归一化多步预测误差（$R^2$ / 归一化 MSE，$k = 1, 5, 15$）；
      - **同局负样本未来检索率（Future Retrieval Recall@1 / Recall@5）**：预测的 $\hat{z}_{t+k}$ 在同一局其他帧中精准匹配真实 $z_{t+k}$ 的准确率。
    - **双探针评测**：
      - **当前帧线性探针（Perception Probe）**：解码 $z_t$ 中的血量/背包（重点检验底部 1px HUD 是否清晰保留）与周围实体；
      - **多步想象探针（Imagination Probe，核心黄金指标）**：只给 $z_t$ 与动作序列 $a_{t:t+k-1}$，**不看未来像素**，由 Predictor 闭眼推演 $\hat{z}_{t+k}$，再用冻结探针解码未来 $k = 1, 5, 15$ 步的血量、背包、位置与周围怪物。
  - **L2：隐空间策略与价值适配（~3 ～ 5 分钟）**
    - 避免纯短视界 CEM/MPPI 在长程科技树上失效及 OOD 幻觉：冻结（或轻量微调）JEPA 骨干，统一采用固定预算的 **TD-MPC2 风格适配器**（轻量 Policy Prior $\pi(a|z)$ + Q-Value $Q(z,a)$ + 短视界 MPPI）或短步长隐空间 Actor-Critic。
  - **L3：真机 Crafter 实战得分（~5 ～ 10 分钟）**
    - 在严格隔离的两组随机种子上统计 **Crafter Score** 与 **22 项成就解锁率**：
      - **开发集（Dev Seeds，20 局）**：日常实验筛选；
      - **留出测试集（Held-out Test Seeds，50 局）**：仅用于阶段晋级与最终融合验收，防止过拟合固定地图。

---

## 二、10M Baseline 与 30 分钟压测

- [x] **4. 实现极简 ~10M Action-Conditioned JEPA Baseline**（已完成：`src/models/jepa_world_model.py` + `configs/baseline_10m.yaml`，可训练参数 `10.568M` = `ConvStem-ViT Encoder 7.029M + AdaLN Predictor 3.540M`，HUD Vitals $R^2=0.625$、Inventory $R^2=0.574$）
  - **Encoder（~6M ～ 7M）**：优先采用 **轻量 Conv Stem（2～3 层卷积）+ Transformer**（或对比 `Patch Size = 4` vs `8`），避免纯 ViT-Tiny 直接切 `8×8` patch 导致 Crafter 底部 HUD 数字与格子边界错位；必须通过 L1 HUD 线性探针校验。
  - **Predictor（~2.5M ～ 3.5M）**：动作条件隐空间预测器，支持单步与自回归多步推演（$k = 1 \dots 15$）。
  - **防坍塌基线**：Target Encoder 采用 `EMA` 动量更新（并预留 `SIGReg` / `VICReg` 开关作为对照）。
- [x] **5. 执行显存常驻与 30 分钟吞吐压测**（已完成：`batch_size=192, seq_len=6`，`torch.compile` 零图断裂稳定 `5.77 steps/s`，25.02 分钟完成 `8,365` 步 / 遍历 `964 万帧`，显存峰值 `7.02 GiB`，日常含 Dev 评测总耗时 `~28.6 分钟`）
  - 验证全量 `uint8` 数据驻留 4060 Ti 显存 + GPU 内采样归一化流程；调优 Batch Size 与序列长度 $T$。
  - 确认 25 ～ 30 分钟内可完成完整收敛趋势，并记录 `params_M`、`steps/sec`、`VRAM_peak_GB`、`wall_clock_min`。
- [x] **6. 冻结 Baseline 基准与裁判校验和**（已冻结：`logs/baseline_frozen_reference.json` & `logs/experiments.csv`；`EffRank=372.48`、`ImagProbe(k1/k5/k15)=0.618/0.601/0.555`、`Recall@1(k5)=33.5%`、`Crafter Dev=1.893%`、`Held-out Test50=1.543%`）
  - 跑通 L1 / L2 / L3 全套评测，存档基准成绩单，并锁定 `eval/` 与数据集划分文件的 `SHA256` 校验和。

---

## 三、Codex 自动化科研流水线

- [x] **7. 建立核心论文知识库（`papers/`）**（已完成：`papers/INDEX.md` + `papers/notes/01~07` + `papers/papers.bib` + `77/77` 篇本地 arXiv PDF 原文，共 `378.3 MB`，覆盖 2020–2026.12 全谱系）
  - 提炼核心公式、结构图、超参要点与适用边界，供 Codex 检索：
    - **JEPA 与防坍塌**：`I-JEPA`、`V-JEPA`、`V-JEPA 2 / V-JEPA 2-AC`、`VICReg`、`LeJEPA (SIGReg)`、`EBM（能量模型）`
    - **动作条件世界模型与隐空间规划**：`TD-MPC2`、`PLDM`、`DINO-WM`、`DreamerV3`、`STORM / IRIS`
    - **记忆、分层与随机性**：`H-JEPA`、`SSM / Mamba / GRU`、`Object-Centric / Slot JEPA`、离散/连续随机隐变量（Stochastic Latent）
- [x] **8. 设计解耦的模块化插槽架构（`src/modules/`）**（已完成：`encoder / predictor / regularizer / memory / stochastic / auxiliary(+combo+core_unified_potential)` 6 槽位热插拔注册表 + 只读裁判 `eval/l2_policy_value.py` & `eval/l3_crafter_rollout.py`）
  - 通过注册表（Registry）与 YAML 配置热插拔 7 个标准接口，禁止改动主干训练与评测代码：
    1. `encoder`（视觉/空间编码器）
    2. `predictor`（动作条件动力学预测器）
    3. `regularizer`（防坍塌正则项 / 能量损失）
    4. `memory`（短期/长程状态记忆模块）
    5. `stochastic`（随机事件隐变量建模）
    6. `value_policy`（Reward / Done / Q-Value / Policy Prior 头）
    7. `planner`（MPPI / CEM / 混合规划器）
  - 统一张量契约（如上下文状态 $z_t \in \mathbb{R}^{B \times T \times N \times D}$ 或 $[B, T, D]$，显式暴露多步 rollout 接口 `predict(z_0, actions) -> z_hat`）。
- [x] **9. 跑通 Codex 自动实验闭环脚本**（已完成：`scripts/run_experiment_queue.py` + `logs/LAB_NOTEBOOK.md` + `logs/experiments.csv` + `logs/fastscreen_experiments.csv`，累计完成 16 组快筛 + 9 组全量 + 7 组留一消融 + 6 组多随机种子 Test50 大考）
  - 自动化闭环：`阅读文献并提出可证伪假设 → 独立分支注入模块 → 校验 eval/ SHA256 → 5 分钟快筛 → 30 分钟全量训练 → L1/L2/L3 自动评测 → 写入 experiments.csv 与实验记录 Markdown`。
  - 统一实验日志字段：
    `exp_id | parent_id | axis | params_M | steps_per_sec | eff_rank | hud_probe | imag_probe_k5 | imag_probe_k15 | recall1_k5 | crafter_dev | crafter_test | verdict | notes`

---

## 四、做加法：按轴解耦的多维度模块探索

> **核心纪律：先单轴验证，再正交叠加。** 每个新模块必须先独立挂载到 Baseline（或当前 Pareto 前沿）上验证单轴净收益，通过晋级门槛后才能进入组合池，严禁一次盲目堆入多个未验证模块。

- [x] **10. 轴 1 & 2：感知表征与防坍塌模块**（已完成：`HUD-MultiScale-ViT` 25m `HUD Inv R² +0.050`；发现有状态 `BatchNorm1d` 污染多步 rollout 统计，设计无状态 `TC-VICReg + SACReg` 25m 零参数全指标胜出 `ImagProbe k5/k15 +0.018/+0.015`）
  - 对比 `VICReg`、`LeJEPA / SIGReg`（尝试去 EMA 化）、谱正则、多尺度空间编码、物体中心表征（Object-centric / Slot Attention）等对 HUD 解码率与特征有效秩的提升。
- [x] **11. 轴 3 & 4：随机动力学、记忆与时间分层模块**（已完成：`AVL` 零差减法 IDM 25m 令 Crafter Dev 翻倍 `1.89% -> 3.77%`、`Recall@1 k5 +14.4pp`；`Fast-LeWM + Drift-JEPA` 提速至 `7.11 step/s`；`Mid-JEPA + H-JEPA` 25m 创单轴最高 `ImagProbe k5/k15 = 0.659/0.597`；对比淘汰了 `SSM / LeMémoire / DeltaNet` 单帧偏移与 `Categorical-CDP` 噪声模糊）
  - 引入随机隐变量（离散 Categorical / RSSM 式先验-后验 / 残差隐变量）吸收刷怪、掉落与视野外随机变化，避免多步预测平均化模糊。
  - 引入记忆机制（`GRU` / `SSM (Mamba)` / `Memory Slot` / `Recurrent Transformer`）解决局部可观测性（如记住身后工作台与矿洞位置）。
  - 探索多时间尺度分层预测（`H-JEPA`：高频动作动力学 + 低频战略子目标）。
- [x] **12. 轴 5：规划、价值先验与内在探索模块**（已完成：非对称区间准度量 `Quasimetric-IQE` 25m 将 `HUD Vitals/Inv R²` 推至 `0.773 / 0.738`、`Crafter Dev 2.38%`；实证 98% 稀疏标量奖励直接回传预测器 `fs014` 会压缩动态流形 `-0.106`）
  - 引入 Reward / Continuation (`done`) / Q-Value 与 Policy Prior 头（`TD-MPC2` 路线），并对比内在好奇心奖励（预测误差 / 集成方差）与 `MPPI / CEM` 规划策略。
- [x] **13. 正交组合与协同矩阵（构建最强拼装版）**（已完成：对比 `11.741M` 同骨干 6 模块组合 `exp020`、`18.933M` 大容量 `exp021` 与 `17.843M` 前缀版 `exp022`；`exp020` 实现超加性爆发：`Crafter Dev 5.29%`、3 种子 `Test50 = 4.12% ± 0.48%`、`HUD R² 0.843/0.740`、`Recall@1 k5 = 47.8%`）
  - 将各轴 Top 胜出模块按正交原则逐步叠加（总参数仍锁死在 ≤20M，训练时间 ≤30 分钟），记录两两之间的**正协同 vs 负干扰**，冻结当前综合得分最高的“复杂拼装版（Frankenstein Model）”。

---

## 五、做减法：机制诊断、消融与可证伪的数学融合

- [x] **14. 严格消融与机制诊断（先拿证据，再推公式）**（已完成：`scripts/run_mechanistic_diagnostics.py` + 7 组受控 Leave-One-Out 消融 `loo0~loo6`；发现 `CKA(blk1,blk2)=0.9869`、`Deletion Tuning` 剪掉预测器 MLP `14.6%` 反而提升 `k15 Delta R² +0.014`、砍掉负协同 `HUD-MultiScale-ViT` 与 `Drift-JEPA` 第二趟预测分别提分 `+2.11%` 与提速 `+5.5%`，并确认 `AVL-IDM / Quasimetric-IQE / TC-VICReg / Mid-HJEPA` 四大承重支柱）
  - 对最高分拼装模型做 **Leave-One-Out 逐一消融**，直接砍掉对 Imagination Probe 与 Crafter Score 无显著边际贡献的堆料模块。
  - 输出机制诊断报告，为数学融合提供实证线索：
    - 各模块隐表征的奇异值谱与 CKA 相似度（识别冗余表征）；
    - 多项损失函数的梯度余弦相似度矩阵（识别相互打架或功能重复的正则项）；
    - 多步 rollout 隐空间漂移曲线（识别误差放大环节）。
- [x] **15. 数学形式化与三类具体融合算子**（已完成：`exp030_core_jepa_9m`，可训练参数压至 **`9.642M`**、推理参数压至 **`9.088M`**，编码器 5→4 层，预测器 MLP `3.0→2.5×` 单趟化，并用单一共享局部坐标图 `core_unified_potential` 统一代数零差切向逆动力学 + 同坐标非对称准度量锥 + 弦曲率测地线中点）
  - 禁止写空泛的“大一统概念论文”；引导 Codex 基于第 14 步诊断证据，提出**代码可执行、实验可证伪**的融合方案：
    1. **目标函数融合**：将多个启发式 Loss / 正则项 / EMA 机制，统一化简为单一充分的能量函数（EBM）或各向同性信息瓶颈目标；
    2. **骨干网络融合**：将分离的 `Encoder + Memory + Predictor` 合并为共享权重的统一因果状态空间 / 循环 Transformer 骨干；
    3. **接口与流形融合**：消除冗余投影层（Projector MLP），使预测输出严格停留在编码器流形上，抑制长步数 rollout 漂移。
- [x] **16. 最终对决（留出 50 种子 × 多随机种子复验）**（已完成：`Seed 42 / 137 / 2026` 3×25 分钟 + Held-out Test 50 局盲测正面验收：`Core-JEPA (9.642M/9.088M, 5.16 step/s)` 以 **`Test50 = 4.36% ± 0.67%`（最高 `4.97%`）、`EffRank = 343.9`、`ImagProbe k15 = 0.5978`、`HUD Inv R² = 0.7615`** 全面追平并反超 `11.741M` 复杂拼装版 `Test50 = 4.12% ± 0.48%` 与 `18.933M` 大容量拼装版 `3.16%`，为冻结基线 `1.54%` 的 **`2.83×`**！）
  - 在**相同或更小的参数预算（5M ～ 20M）**与**相同或更短的 30 分钟训练时间**内，跑满 3 组随机种子并在 Held-out 50 种子上正面对比“精简核心模型”与“复杂拼装版”。
  - **融合成功判据**：精简核心模型在 Effective Rank、Imagination Probe（$k=5, 15$）及 Held-out Crafter Score 上**追平或超越**复杂拼装版，且训练速度更快、超参数更少。

---

## 六、给 Codex 的核心防坑铁律（可直接拆为 `AGENTS.md`）

> 1. **严禁仅凭预训练 Loss 下降判定成功**：JEPA 极易软坍塌，且原始预测 MSE 存在尺度作弊漏洞。唯一有效胜负裁判为复合指标：**Effective Rank 不掉队 + 多步 Imagination Probe / Future Retrieval Recall@1 显著提升 + Crafter Dev/Test Score 提升**。
> 2. **严禁修改裁判系统与数据划分**：`eval/` 脚本与数据集切分文件通过 `SHA256` 锁死；任何改动了裁判代码或偷用 `info_gt` 作为模型训练输入的实验一律判定无效。
> 3. **严禁未经快筛直接堆料**：每次探索先跑 5 分钟快筛验证单轴净增益，并必须记录参数量与 `steps/sec`，避免用“变相加大模型”冒充模块创新。
> 4. **严禁伪数学融合**：数学推导必须落到具体减少的层数、损失项或超参数数量上，并通过留出测试集与多随机种子复验；若融合版效果低于拼装版，必须回退并记录失败归因。
