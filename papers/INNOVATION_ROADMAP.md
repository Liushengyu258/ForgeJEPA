# Crafter × JEPA 创新点深度挖掘与“加法→数学融合”路线图

> **基于**：本仓库 `papers/` 77 篇核验文献（含 2025–2026.12 最新前沿）+ 冻结 Baseline `exp000_baseline_10m` 实测诊断数据。

---

## 一、冻结 Baseline 的五大实证瓶颈诊断（从数据反推创新方向）

对照 [baseline_frozen_reference.json](../logs/baseline_frozen_reference.json) 的真实成绩，我们的 ~10.57M Baseline 已经彻底无坍塌（`EffRank=372.48/384`），但清晰暴露出 **5 个结构性短板**——每一个短板都正好对应 2025–2026 前沿文献中的核心突破口：

| # | Baseline 实测短板 | 实测指标证据 | 文献揭示的根本原因 | 关键对应文献 |
| :-: | :--- | :--- | :--- | :--- |
| **B1** | **静态背景窃取方差 & 1px HUD 保真不足** | `HUD Vitals R² = 0.625`、`Inv R² = 0.574`、`Visible Bal Acc = 60.7%` | 全局 `VICReg/SIGReg` 把大部分方差分配给跨局静态地形/昼夜底色，压制了时变残差（血量、背包数字、小怪物）；且 `VICReg` 残留二阶各向异性间隙 | `TC-SIGReg (2607.26924)`、`V-JEPA 2.1 (2603.14482)`、`λ-JEPA (2609.35288)`、`SIGReg-VFE (2607.13612)` |
| **B2** | **“顺势续写”而非“动作因果后果”** | `delta_pos_r2(k5) = 0.169`、`val_policy_prior_top1 = 26.8%` | 纯前向预测 $(z_t, a_t) \to z_{t+1}$ 容易靠“画面大概率不变”拿低 Loss，发生**因果动力学信息坍塌**（高秩但对 17 种动作后果不敏感） | `A²-JEPA (2612.28528)`、`AVL-JEPA (2610.03587)`、`CALI (2612.07779)`、`LeWAM (2610.12407)` |
| **B3** | **局部可观测失忆（建台忘位置）** | `pos_r2 = 0.013`；`place_table = 5–14%` 但 `make_wood_pickaxe = 0%` | 无状态 1 帧马尔可夫模型离开工作台 5 格即彻底遗忘坐标，无法回到工作台/熔炉/水源/矿洞 | `LeMémoire (2611.38780)`、`SReWAM (2611.36798)`、`Drama (2410.08893)`、`R2I (2403.04253)`、`EDELINE (2502.00466)` |
| **B4** | **长程自回归漂移 + 惯性算力浪费 + 随机模糊** | `Recall@1`: `48.0% (k1) → 33.5% (k5) → 12.1% (k15)`；`Delta R²`: `0.874 → 0.670 → 0.458` | (1) 训时喂干净特征、推演喂漂移预测；(2) 重复预测静止背景；(3) 确定性 L1 对视野边缘新格子与随机刷怪/移怪取平均变糊；(4) 单尺度逐步滚动误差累积 | `Drift-JEPA (2612.22331)`、`Inertial-JEPA (2612.26477)`、`Fast-LeWM (2606.26217)`、`Flow-JEPA (2608.29029)`、`H-JEPA (2610.06805)` |
| **B5** | **对称欧氏球壳几何 vs. 不可逆科技树方向性** | `Crafter Dev = 1.89%`、`Test50 = 1.54%` | 高维各向同性高斯嵌入集中在半径 $\sqrt{d}$ 的薄球壳上，对称 $\ell_2$ 距离快速饱和，且无法表达 Crafter 不可逆科技树（木→台→镐→石→炉→铁→钻，活→死）的方向性 | `Intrinsic-Energy Quasimetric (2602.12245)`、`LeShell (2612.27309)`、`Mid-JEPA (2612.03235)`、`QRL (2304.01203)` |

---

## 二、阶段四“疯狂做加法”：6 大正交轴 × 14 个高杠杆创新模块队列

> **执行铁律**：每个模块先以**单轴隔离实验**挂载到 Baseline（控制参数量在 `±10%` 或严格记录吞吐），先过 **5 分钟快筛**（看 `EffRank`、`HUD R²`、`ImagProbe k5/k15`、`Recall@1 k5`），胜出者跑 **25 分钟全量 + Dev20**，再把各轴优胜模块做**正交叠加**冲击 20M 上限拼装版！

### 轴 1：感知与空间/物体表征（`encoder` 槽位，主攻 B1）
1. **`exp001` — Deep-HUD Multi-Scale Encoder (`V-JEPA 2.1` + `EMERALD`)**
   * **机制**：在 Conv Stem 中加入 `16×16 → 8×8` 多尺度跳连融合（强化底部 1px HUD 数字与 7×7 小实体），并在编码器中间层（如第 3 层）加**深度自监督预测损失（Deep Self-Supervision）**。
   * **参数/开销**：`+0.3M`（训练期辅助头推理零开销）。
   * **验收信号**：`HUD Vitals R² > 0.72`、`Inventory R² > 0.65`、`Facing Acc > 72%`。
2. **`exp002` — Hybrid Entity-Slot + Causal Object Masking (`Slot-JEPA` + `Causal-JEPA`)**
   * **机制**：保留底部 HUD 通道同时，将地图 `48` 空间块经轻量 Slot Attention 绑定为 $K = 16$ 个实体槽位，训练时随机遮蔽部分实体槽位历史（**物体级因果干预**），强迫模型通过交互关系推断状态。
   * **验收信号**：`Visible Bal Acc` 与 `ImagProbe k15` 显著跃升，尤其提升稀有实体（僵尸、牛、矿石、工作台）平衡准确率。

### 轴 2：防坍塌与表征几何（`regularizer` 槽位，**零推理开销**，主攻 B1 & B5）
3. **`exp003` — Temporally Centered SIGReg (`TC-SIGReg`, `LeJEPA` + `2607.26924`)**
   * **机制**：将每个训练轨迹窗 $Z \in \mathbb{R}^{B \times T \times D}$ 拆为**静态持久分量** $\bar{Z} = \frac{1}{T}\sum_t Z_t$ 与**时变中心化残差** $\Delta Z_t = Z_t - \bar{Z}$，分别施加 Epps-Pulley 1D 投影 `SIGReg`（并对照测试**去 EMA 化**的 `LeWorldModel` 范式！）。
   * **验收信号**：在不牺牲 `EffRank` 的前提下，`HUD R²`、`delta_pos_r2` 与 `Crafter Dev` 同步提升（直击静态背景窃取方差问题）。
4. **`exp004` — Backbone Spectral Balance + Sparse Rectified Geometry (`λ-JEPA` + `Rectified LpJEPA`)**
   * **机制**：(a) 在 Pooler **之前**的编码器骨干上施加 `SACReg` 谱防坍塌；(b) 测试面向稀疏离散语义（Crafter 背包/物体有无）的非负稀疏 **Rectified Generalized Gaussian (`RDMReg`)** 目标分布。
   * **验收信号**：`Inventory R²`（稀疏计数特征）与线性可分性显著高于密集高斯。

### 轴 3：因果动作动力学与抗漂移预测（`predictor` 槽位，主攻 B2 & B4）
5. **`exp005` — 4-Mode Bidirectional Action-Grounded JEPA (`LeWAM` + `A²-JEPA` + `CALI`)**
   * **机制**：增加**仅训练期有效、推理零开销**的三路辅助动力学锚点：
     - **隐变化逆动力学（IDM）**：$\text{CE}(g_{\text{IDM}}(z_t, z_{t+1} - z_t), a_t)$；
     - **反向动力学**：$(s_{t+1}, a_t) \to s_t$；
     - **多步动作块先验（`JEPA Policy`）**：预测未来 $k=4$ 动作块，防止因果动力学坍塌。
   * **验收信号**：`delta_pos_r2(k5)` 暴涨（目标 `0.17 → 0.50+`），`L2 val_policy_prior_top1` 与 `Crafter Dev` 跃升！
6. **`exp006` — Structured Linear-Nonlinear + Inertial Residual Predictor (`LiND-JEPA` + `Inertial-JEPA` + `Δ-IRIS`)**
   * **机制**：将隐空间划分为**动作条件仿射线性子空间** $z^{\text{lin}}_{t+1} = A(a_t) z^{\text{lin}}_t + b(a_t)$（精准刻画 2D 网格平移与资源加减计数）+ **惯性残差非线性交互 Transformer**（从 $s_t + \alpha(s_t - s_{t-1})$ 仅预测交互偏差）。
   * **验收信号**：$k=5, 15$ `Delta Latent R²` 与 `Recall@1` 大幅提升且参数不增。
7. **`exp007` — Drift-Aware Recovery + Parallel Action-Prefix Jump (`Drift-JEPA` + `Fast-LeWM`)**
   * **机制**：(a) 训练时以概率 $p=0.3$ 将 Predictor 自己滚动产生的噪声状态 $\hat{s}_{t+k}$（detached）重新喂入，训练抗漂移恢复（**零推理开销**）；(b) 增加并行动作前缀跳步预测，直接对齐 $k=1, 3, 5, 10$ 步，抑制自回归误差累积。
   * **验收信号**：`ImagProbe k15` 与 `Recall@1 k15` 相比 Baseline (`0.555` / `12.1%`) 显著拉开差距。

### 轴 4：长程记忆与部分可观测导航（`memory` 槽位，主攻 B3 —— **Crafter 提分第一大引擎！**）
8. **`exp008` — Pure-PyTorch Selective Diagonal SSM / Mamba-2 SSD Memory (`Drama` + `R2I` + `EDELINE`)**
   * **机制**：在 `memory` 槽位注入动作门控对角状态空间递推 $h_t = \exp(-\Delta_t A) \odot h_{t-1} + B_t [s_t, e_{a_{t-1}}]$，训练期 `context_len = 8`（完全兼容 `torch.compile` BF16），L3 真机时以 $O(1)$ 状态贯通 10,000 步。
   * **验收信号**：`pos_r2`（定位记忆）从 `0.013` 跃升，L3 真机出现 `place_table → make_wood_pickaxe → collect_stone` 跨步科技树解锁！
9. **`exp009` — JEPA-Written Delta-Rule Fast-Weight TTT Memory (`SReWAM` + `LeMémoire`)**
   * **机制**：无需改权重，在推理时通过 **Delta-Rule 快权重矩阵** $M_t = \gamma_t M_{t-1} + \beta_t (v_t - M_{t-1} k_t) k_t^\top$ 在线写入过去 `(地标/状态键, 转移/位置值)` 并在每步读取世界上下文码调制 Predictor。
   * **验收信号**：在 `val_ood`（未见地图与新行为策略）上相比静态记忆展现更强泛化与更低长程漂移。

### 轴 5：时间分层、随机动力学与认知不确定性（`stochastic` + 分层预测槽位，主攻 B4）
10. **`exp010` — Dual-Timescale Hierarchical + Midpoint JEPA (`H-JEPA` + `Mid-JEPA`)**
    * **机制**：同时预测高频 1 步转移、低频 $\Delta t = 5, 15$ 宏跳步，并加入**递归时间中点预测** $(z_t, z_{t+k}) \to \hat{z}_{t+k/2}$，强迫隐空间形成全局连贯的多尺度规划几何。
11. **`exp011` — Discrete Categorical Stochastic Latent vs. 2-Step Shortcut Flow (`STORM` + `Flow-JEPA` + `Dreamer 4`)**
    * **机制**：两条路线正面 PK：
      - `11a`: `16×16` 离散直通 Categorical 隐变量（KL Balancing + Free Bits，吸收视野新边与刷怪随机性）；
      - `11b`: 2 步 Shortcut Conditional Flow Matching 预测器（从高斯噪声经 2 步流匹配输运至干净未来隐轨迹，彻底消除确定性预测模糊）。
12. **`exp012` — Lightweight 4-Head Epistemic Ensemble + State-Epistemic Coverage (`2611.34830` + `Plan2Explore` + `2607.13612`)**
    * **机制**：Predictor 末端挂 4 个轻量 Delta 头计算认知不确定性方差 $\sigma_{\text{EU}}$，在训练期补齐 `SIGReg-VFE` 指出的缺失项（未来状态覆盖信号），强化对小物体异常与罕见科技树转移的表征敏感度。

### 轴 6：准度量与控制对齐表征塑形（`value_policy` 辅助塑形槽位，主攻 B5）
13. **`exp013` — Asymmetric Quasimetric Temporal Distance Shaping (`Intrinsic-Energy JEPA` + `QRL`)**
    * **机制**：训练仅用于塑形的 **Interval Quasimetric Embedding (IQE)** 头，强制非对称可达距离 $d_\theta(z_t, z_{t+k}) \approx k$ 且满足三角不等式 $d(a,c) \le d(a,b) + d(b,c)$，打破各向同性高斯球壳的对称饱和，在 `z_t` 中刻出**不可逆科技树方向梯度**！
14. **`exp014` — Control-Aligned Reward/Continuation/Change-Salience Shaping (`Dreamer-CDP` + `Skill-JEPA` + `CBET`)**
    * **机制**：严格遵守 `AGENTS.md` 第 2 条（允许 `reward` 与 `done` 监督 Reward/Continuation 头，绝不碰 `info_gt`），在预训练中联合加入 Symlog Reward 头、Continuation 头、稀疏事件变化显著性加权（`CBET`）与 4 步动作块技能编码，直接将 `z_t` 几何对齐到 Crafter 生存与成就目标。

---

## 三、阶段五“数学融合”的三大可证伪统一蓝图（埋在加法里的减法伏笔！）

> **为什么这套创新路线不是“盲目堆 14 个互不相关的插件”？**
> 因为我们从这 77 篇论文里已经看到了它们背后的 **3 个严格数学等价关系**——等阶段四筛选出真正涨分的正交优胜模块、拼出 `18M–20M` 的最强拼装版（Frankenstein Model）并做完消融和机制诊断（奇异值谱 / CKA / 梯度余弦 / 漂移曲线）后，阶段五将沿着以下 **3 条严格数学算子** 把复杂拼装版压缩回一个 **≤10M 参数、训练更快、超参极简的核心模型**：

### 融合算子 1：目标函数大统一 —— **准度量变分自由能（Quasimetric Variational Free Energy）**
* **融合前**：`Token L1 + Summary L1 + EMA Target + VICReg Var/Cov + Spatial Var + IDM + Midpoint + Quasimetric + Stochastic KL`（~8–10 个损失项与超参）。
* **数学依据**：
  * `SIGReg-VFE (2607.13612)` 已用 Lean 4 机检证明：`预测误差 + SIGReg` **严格等价于主动推理变分自由能与精确信息瓶颈**，可彻底去除 EMA 与多超参方差/协方差启发式；
  * `TC-SIGReg (2607.26924)` 指出只需将自由能拆为静态/时变中心化两项即可避免背景方差窃取；
  * `Intrinsic-Energy JEPA (2602.12245)` 证明最小作用量 JEPA 能量天然诱导**非对称准度量空间**，一条能量项同时满足前向预测、时间中点三角不等式与方向性可达距离！
* **可证伪压缩目标**：将 8 个损失项化简为 **2 项精确主目标**（`非对称轨迹能量 + 时变中心化 SIGReg`），超参从 8+ 个减至 **1～2 个**。

### 融合算子 2：骨干网络大统一 —— **共享权重块因果 SSD-Transformer（Structured State-Space Duality）**
* **融合前**：分离的 `ConvStem-ViT Encoder` + `Mamba/SSM Memory` + `Delta-Rule TTT Fast-Weight` + `LiND 线性分支` + `AdaLN Transformer Predictor`（5 套独立网络 + 冗余投影层）。
* **数学依据**：
  * `Mamba-2 (2405.21060)` 的 **结构化状态空间对偶定理（SSD）** 证明：线性注意力、对角 SSM 与线性快权重 TTT（`DeltaNet / SReWAM`）在数学上是**同一个半可分线性递推算子的不同矩阵分解**！
  * `LeVJEPA (2608.27395)` 证明：在 `SIGReg` 下无需双分支不对称，**单一块因果（Block-Causal）骨干**即可同时承担空间编码、$O(1)$ 跨步情景记忆、线性平移演化与动作条件预测！
* **可证伪压缩目标**：用单一共享权重的 **Block-Causal SSD-JEPA 骨干** 替代分离的 Encoder / Memory / Predictor 三段式，消除冗余 MLP 投影层，参数量从 ~18–20M 压回 **~9–10M**，吞吐提升 ≥30%。

### 融合算子 3：动力学与流形大统一 —— **惯性残差捷径流 + 减法电路剪枝（Inertial Shortcut Flow + Deletion Tuning）**
* **融合前**：`1 步自回归预测器` + `Drift Recovery 缓冲池` + `随机隐变量 VAE` + `Fast-LeWM 前缀跳步头`。
* **数学依据**：
  * `Qantara (2607.04978)` + `Flow-JEPA (2608.29029)` + `Inertial-JEPA (2612.26477)` + `Topology Steerability (2612.18975)` 共同指向一个统一流形动力学方程：
    $$s_{t+k} = \text{ManifoldProj}\Big(s_t + \Delta_{\text{inert}} + v_\theta(s_\tau, \tau, \Delta t = k, a_{t:t+k-1})\Big)$$
    这**单个速度场算子**同时等价于：(1) 惯性残差建模；(2) 抗漂移恢复（流匹配天然在噪声中间态 $s_\tau$ 上训练去噪回流！）；(3) 多模态随机动力学；(4) 任意步长 $k \in \{1, 5, 15\}$ 捷径直跳！
  * 最后结合 `Deletion Tuning (2612.20225)` 的减法二值掩码剪枝，剔除拼装网络中相互干扰的预测器 MLP 电路，进一步降低 15 步 rollout 漂移并精简最终模型。

---

## 四、推荐的立即执行顺序（性价比最高的“第一波 6 连发”快筛）

建议在跑通阶段三 Codex 自动化闭环脚本后，按以下最高预期收益顺序启动第一波单轴探索（每轮先 5 分钟快筛，胜出即跑 25 分钟全量）：

1. **`exp003` (`TC-SIGReg`)** — 改动极小、零推理开销，最先验证能否打破静态背景方差窃取、拉高 `HUD R²` 并测试去 EMA 化；
2. **`exp005` (`4-Mode Action-Grounding IDM`)** — 零推理开销，直接根治动作因果坍塌、拉爆 `delta_pos_r2` 与 `Crafter Dev`；
3. **`exp008` (`Selective SSM / Mamba-2 Memory`, `context_len=8`)** — 直击 Crafter 局部可观测失忆，冲击 `pos_r2` 与“建台→造木镐→挖石”突破；
4. **`exp007` (`Drift-JEPA + Action-Prefix`)** — 专打 $k=5 \to 15$ 长程衰减，拉升 `ImagProbe k15` 与 `Recall@1 k15`；
5. **`exp013` (`Quasimetric IQE Distance`)** — 打破高斯球壳对称饱和，刻出不可逆科技树方向梯度；
6. **`exp001` (`Deep-HUD Multi-Scale`) / `exp011` (`Categorical vs 2-Step Flow`)** — 精细感知 + 随机动力学收口。
