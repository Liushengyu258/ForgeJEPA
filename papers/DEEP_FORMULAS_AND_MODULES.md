# Crafter × JEPA 深度公式拆解与代码级实现规范（基于 20 篇核心 PDF 原文）

> 本文档直接从 `papers/pdfs/` 中 20 篇核心 2024–2026 PDF 原文逐页提取精确公式、网络维度、超参配方、消融铁证与避坑铁律，作为 **阶段四（高密度模块化加法）** 与 **阶段五（可证伪数学大统一）** 的唯一代码级蓝图。

---

## 第一部分：从 20 篇 PDF 原文抠出的 10 条“防踩雷”硬核铁律

这些关键工程/数学细节仅靠看摘要绝对看不到，违背任何一条都会导致模块白加甚至反向掉分：

1. **铁律 1 — `SIGReg` 绝不能直接压在 `LayerNorm` 上（`LeWorldModel 2603.19312`）**：
   - ViT / Pooler 末端的 `LayerNorm` 会把每个样本的范数锁死在 $\sqrt{d_z}$ 上，导致 `SIGReg` 无法优化径向高斯分布。
   - **正确做法**：Encoder 与 Predictor 输出端接入 **1 层 MLP + `BatchNorm1d` 投影头**（去掉末端 `LayerNorm`）再算 `SIGReg`；若需保留 `LayerNorm` 给空间 token，则仅在投影后的 summary `z_t`（经 `MLP + BN`）上算 `SIGReg`。
2. **铁律 2 — 程序化随机地图（Crafter）上，纯 `SIGReg` 会发生“高秩慢特征背景坍塌”（`H-JEPA 2610.06805` + `TC-LeWM 2607.26924`）**：
   - `H-JEPA` 在高局间方差数据集（DROID，75% 方差来自不同场景——与 Crafter 每次随机生成 64×64 地图完全一致！）实证：纯 `SIGReg` 虽然保持 `EffRank ≈ 384/384`，但规划保真度跌到 **`0%`**（编码器用全部维度记住静态背景，把移动角色与道具扔掉了）。
   - `TC-LeWM` 证明原版 `LeWM` 把 **75%～95%** 的方差全分配给静态持久分量 $\bar{z}$，压死了时变残差 $r_t$。
   - **正确双锁解法**：① 用 **时变中心化 `TC-SIGReg`**（只对局部窗残差 $r_t = z_t - \bar{z}_{W_t}, W=4$ 施加 `SIGReg`）；② 叠加 **零差减法逆动力学 `IDM`**（见铁律 3）。
3. **铁律 3 — IDM 必须吃“双编码器真实状态”且做“零变化基准减法”（`A²-JEPA 2612.28528` + `AVL-JEPA 2610.03587`）**：
   - IDM 绝不能吃预测器输出的 $\hat{z}_{t+1}$（否则预测器直接透传 $a_t$ 作弊），必须吃**同一编码器**输出的 $(z_t, z_{t+1})$。
   - 且必须按 `AVL-JEPA` 做零差减法：
     $$r_\psi(z_t, \Delta z) = \phi_\psi([z_t, z_{t+1} - z_t]) - \phi_\psi([z_t, \mathbf{0}]), \qquad \hat{a}_t = W_o\, r_\psi(z_t, \Delta z) \text{（无 bias）}$$
     严格保证 $\Delta z = 0 \implies r_\psi \equiv 0$，彻底根除“只看当前静态画面 $z_t$ 猜动作”的捷径泄露！
   - `A²-JEPA` 命题 3.2 证明：IDM 必须配合离线数据中的**动作激发（Action Excitation，即反事实随机动作）**才能打破前向预测的平局——我们的 `data/crafter_350k` 已原生内置 12%–30% 反事实随机动作 + 15% 纯随机局，天然满足该前提！
4. **铁律 4 — 线性动力学子空间严禁使用 `SIGReg`（`LiND-JEPA 2611.40543`）**：
   - 将隐空间拆分为 $z = [z^{\text{lin}}, z^{\text{nlin}}]$ 时，如果对 $z^{\text{lin}}$ 也压 `SIGReg`，Cube 成功率直接暴跌 **-10.0 pp**（各向同性球壳会破坏线性平移/计数尺度的可加性）。
   - **正确做法**：$z^{\text{lin}}$ 必须使用 **`LinReg`**（平方 Hinge 方差 $\lambda_{\text{var}}=0.10$ + 非对角相关 $\lambda_{\text{corr}}=0.01$），仅对 $z^{\text{nlin}}$ 使用 `SIGReg`（$\lambda=0.09$），且动作线性算子 $K(a_t) = K_0 + \sum_i a_{t,i} K_i$ 必须严格初始化为 **$K_0 = I, K_i = 0$**。
5. **铁律 5 — Crafter 必须保留 2D 空间隐网格 + 序列时间记忆（`EMERALD 2507.04075` 实证）**：
   - 在 Crafter 上，把 `4×4` 空间隐状态压缩成 1D 向量会让得分暴跌 **-26.3 pp**（`58.1% → 31.8%`），因为钻石、骷髅箭、1px HUD 数字在 1D 压缩中丢失；而把 GRU 换成 Transformer 时间记忆再涨 **+17.7 pp**（`40.4% → 58.1%`）。我们的 Baseline 已保留 `8×8` 空间 token，后续所有新模块严禁退回纯 1D 瓶颈！
6. **铁律 6 — 多步密集损失直接加在自回归 1 步预测器上可能反伤，而“并行动作前缀预测”大幅提分且提速 4.8×（`Fast-LeWM 2606.26217`）**：
   - `Fast-LeWM` 消融（Table 4）发现：直接对 LeWM 自回归展开加密集多步 MSE 会让均值从 `85.8% → 79.0%`（-6.8 pp），而改用**动作前缀编码器 + 并行 AdaLN-Zero ResMLP** 一次预测 $k=1\dots H$，均值升至 **`90.5%`**（加自洽项 **`92.0%`**），50 步误差斜率慢 **7.3×～31×**！
7. **铁律 7 — 惯性残差必须“拼接（Concat）”而非“替换（Replace）”，且混合器需随机丢弃（`Inertial-JEPA 2612.26477`）**：
   - 保留完整原始历史 $z_{0:H-1}$，仅把跨实体注意力混合后的惯性残差随机采样 $k \sim U\{0\dots K\}$ 个**拼接**到序列末尾（全拼 $k=N$ 反而制造训练捷径掉分；推理期 $k=0$ 零额外算力！）。仅 **49k 参数**即可让反事实推理涨 `+16 pp`、17 步滚动误差降 `-20%`。
8. **铁律 8 — 记忆模块的“零初始化门控”与“不污染未来预测 token”（`LeMémoire 2611.38780` + `SReWAM 2611.36798`）**：
   - `LeMémoire` 的循环跨注意力读取器输出层必须**零初始化**（`AdaLN(a_emb + e_hat)`），且非平稳环境下保留**最近 50 条转移的滑动窗口**显著优于无限增长记忆（`66.3%` vs `56.8%`）。
   - `SReWAM` 证明仅在 **1/4 稀疏层**（如第 4/8/12/16 层）插入快权重 TTT 模块即可省 **75% 参数**且性能持平/更优；快权重更新仅对状态/动作 token 注入 $\tanh(a_\ell)$ 零初始化残差，**绝不加到未来预测目标 token 上**。
9. **铁律 9 — 无重建 Crafter 必须“连续确定性预测 + 随机离散对齐”双管齐下（`Dreamer-CDP 2603.07083`）**：
   - 仅靠离散 KL 平衡在 Crafter 上坍塌至 `3.2%`，仅靠连续预测（无 KL）仅 `6.3%`，仅靠动作预测（MuDreamer）仅 `7.3%`；二者联合（`β_CDP=500` 余弦连续预测 + KL Free Bits + 慢编码器/快预测器双时间尺度学习率 `6e-6 vs 4e-4`）直接达到 **`16.2%`**，追平并反超像素重建版 DreamerV3（`14.5%`）！
10. **铁律 10 — 减法剪枝 `Deletion Tuning` 不用 STE 也不用 L1 稀疏（`2612.20225`）**：
    - 仅对 Predictor 的 **MLP up-projection** 挂 FP32 门控 logit，用 **Wanda 显著性初始化** + **退火软 Sigmoid（$\alpha: 100 \to 300$）** + **线性衰减的负 Frobenius 能量保留项**（$-\lambda_{\text{reg}}(1-n/N)\sum \|W_0 \odot M\|_F^2$），不改任何原权重，可直接降低 15 步 rollout 误差 **-14.0%**，且剪枝自动聚焦于预测器后 1/3 块（`1.55×～1.90×`）精准暴露干扰电路！

---

## 第二部分：阶段四核心候选模块的精确公式与 PyTorch 实现规格

所有模块严格接入现有 `src/modules/` 7 槽位与 `JEPAWorldModel` 契约，参数总量严控在 `5M～20M`，单次训练适配 4060 Ti 16G 的 `25 分钟` 预算。

### 模块 M1（`exp003`）：精确 Epps–Pulley `TC-SIGReg`（`LeJEPA` + `TC-LeWM` + `LeWM`）
* **关键架构改动**：
  - 在 `ConvStemViTEncoder.pooler` 中新增选项 `norm_type: "batchnorm"`（`Linear(1024, 384) + BatchNorm1d(384)`，替换掉会卡死 SIGReg 的末端 `LayerNorm`），Predictor 预测后的 summary 投影同样过 `BatchNorm1d`。
* **精确公式（`torch.compile` 零图断裂版）**：
  1. 给定连续轨迹窗隐状态 $Z \in \mathbb{R}^{B \times W \times D}$（建议 $W = 4$，来自 `seq_len >= 4` 的在线编码器前 $W$ 帧或滑动子窗）：
     $$\bar{Z} = \frac{1}{W}\sum_{s=0}^{W-1} Z_{:, s, :}, \qquad R_{:, s, :} = Z_{:, s, :} - \bar{Z}$$
  2. 对时变残差 $R$（在每个时间步 $s$ 上跨 batch $B$ 独立评估，再对 $s$ 取均值）计算精确 **Epps–Pulley 梯形积分 SIGReg**：
     - 每步重采样 $M = 1024$ 个单位方向 $A \in \mathbb{R}^{D \times M}, \|A_{:,m}\|_2 = 1$；
     - 固定 17 个积分节点 $t = \text{linspace}(-5, 5, 17)$，窗函数与目标特征函数均为 $e(t) = \exp(-0.5 t^2)$；
     - 计算实部与虚部经验特征函数：
       $$c(t, m) = \frac{1}{B}\sum_{b=1}^B \cos(t \cdot (r_b^\top A_{:,m})), \qquad s(t, m) = \frac{1}{B}\sum_{b=1}^B \sin(t \cdot (r_b^\top A_{:,m}))$$
       $$\mathrm{EP}(m) = B \cdot \operatorname{trapz}_{t \in [-5, 5]}\Big[\big((c(t,m) - e(t))^2 + s(t,m)^2\big)\cdot e(t)\Big]$$
       $$\mathcal{L}_{\text{TC-SIGReg}} = \frac{1}{W M}\sum_{w=0}^{W-1}\sum_{m=1}^{M} \mathrm{EP}_w(m)$$
  3. **总损失**（先测 EMA 版，再测完全**去 EMA、无 stop-grad** 的 `LeWM` 版）：
     $$\mathcal{L} = \mathcal{L}_{\text{pred}}(Z) + \lambda_{\text{SIG}} \mathcal{L}_{\text{TC-SIGReg}}(R), \qquad \lambda_{\text{SIG}} \in \{0.05, 0.09\}$$
* **防背景坍塌监控**：额外记录静态方差占比 $\frac{\text{Var}(\bar{Z})}{\text{Var}(\bar{Z}) + \text{Var}(R)}$（目标从 `~80%` 降至 `45%–65%`）与球壳半径比 $\frac{\mathbb{E}\|z\|_2}{\sqrt{d_z}} \to 1.0$。

---

### 模块 M2（`exp005`）：零差减法动作因果锚定 `AVL + A²-IDM`（`2610.03587` + `2612.28528`）
* **关键设计**：**完全仅用于训练期，推理/评测期丢弃，零推理开销！**
* **精确公式**：
  - 编码连续两帧真实观测 $z_t = f_\theta(o_t), \; z_{t+1} = f_\theta(o_{t+1})$（同一在线编码器，**严禁**输入 $\hat{z}_{t+1}$）；
  - 构造 3 层 MLP 干路 $\phi_\psi: \mathbb{R}^{2D} \to \mathbb{R}^{256}$（`Linear -> LN -> GELU` ×3）与**无偏置**分类头 $W_o \in \mathbb{R}^{17 \times 256}$：
    $$\Delta z_t = z_{t+1} - z_t, \qquad r_\psi(z_t, \Delta z_t) = \phi_\psi([z_t, \Delta z_t]) - \phi_\psi([z_t, \mathbf{0}])$$
    $$\text{logits}_t = W_o \, r_\psi(z_t, \Delta z_t) \in \mathbb{R}^{17}$$
  - **离散动作损失**（Crafter 为 17 类离散动作，将原论文连续 SmoothL1 对应替换为交叉熵）：
    $$\mathcal{L}_{\text{IDM}} = \operatorname{CrossEntropy}(\text{logits}_t, a_t)$$
  - 可选加多步动作块 IDM（从 $z_t, z_{t+5}$ 预测 5 步动作序列）与 **Stage-2 视觉噪声不变性微调**（冻结 $(\phi_\psi, W_o)$，对 $o_t$ 以 $1/3$ 概率施加 $\sigma \in \{0, 0.01, 0.03\}$ 高斯噪声，预测干净目标 $z_{t+1}$，持续最后 15% 步数）。
* **推荐权重**：$\lambda_{\text{IDM}} \in \{0.5, 1.0, 2.0\}$（因离散 CE 量级 $\sim 1.5\text{–}2.8$ 远大于连续 MSE $\sim 0.05$，按梯度范数与 $\mathcal{L}_{\text{pred}}$ 对齐缩放，而非照搬连续控制的 $\lambda=30$）。

---

### 模块 M3（`exp006`）：线性-非线性双子空间 + 49k 惯性残差混合器（`LiND-JEPA` + `Inertial-JEPA`）
* **精确公式**：
  1. **双子空间划分（`LiND-JEPA 2611.40543`）**：
     将 `summary_dim = 384` 切分为 $z_t = [z_t^{\text{lin}} \in \mathbb{R}^{64}; \; z_t^{\text{nlin}} \in \mathbb{R}^{320}]$：
     - **离散动作条件线性算子**（17 个离散动作各自对应独立线性矩阵，严格初始化 $K_a = I_{64} + \Delta K_a, \; \Delta K_a = \mathbf{0}$ + 偏置 $b_a = \mathbf{0}$，表达 2D 平移与背包计数增减！）：
       $$\hat{z}_{t+1}^{\text{lin}} = (I + \Delta K_{a_t}) z_t^{\text{lin}} + b_{a_t}$$
       总参数仅 $17 \times (64^2 + 64) = 0.071\text{M}$！
     - **非线性残差分支**：空间 Token Predictor 仅作用于/输出非线性残差更新 $\hat{z}_{t+1}^{\text{nlin}} = z_t^{\text{nlin}} + r_{\text{nl}}(s_t, a_t)$。
     - **分治正则（严禁混用）**：
       $$\mathcal{L}_{\text{LinReg}}(z^{\text{lin}}) = \frac{0.10}{d_{\text{lin}}}\big\|[1 - \sqrt{\sigma^2(z^{\text{lin}}) + 10^{-4}}]_+\big\|_2^2 + \frac{0.01}{d_{\text{lin}}(d_{\text{lin}}-1)}\sum_{i \neq j} C_{ij}^2$$
       $$\mathcal{L}_{\text{reg}} = \mathcal{L}_{\text{LinReg}}(z^{\text{lin}}) + 0.09\,\mathcal{L}_{\text{TC-SIGReg}}(z^{\text{nlin}})$$
  2. **49k 跨 Token 惯性残差混合器（`Inertial-JEPA 2612.26477`）**：
     - 当 `context_len >= 3`（如 `context_len = 4`，取前 3 帧 OLS 外推第 4 帧：$\tilde{s}_3 = -\frac{1}{3}s_0 + \frac{1}{3}s_1 + 1.0 s_2$，或者 $H=4$ 权重 $[-0.5, 0.0, 0.5, 1.0]$ 线性回归闭合解）：
       $$r_n = s_{H-1, n} - \tilde{s}_{H-1, n}, \qquad \hat{r}_n = \frac{r_n - \mu_{\text{batch}}}{\text{RMS}(r_n) + 10^{-6}}, \qquad u_n = \frac{\hat{r}_n}{\max(\|\hat{r}_n\|_2, 10^{-6})}$$
     - 无偏置跨 Token 注意力混合器 $a_n = \text{softmax}(W_Q u_n (W_K u)^\top / \sqrt{C}) W_V u + p_{\text{inert}}$；
     - 训练时随机采样 $k \sim U\{0, \dots, 16\}$ 个空间位置，将其 $a_n$ **拼接**在 Predictor 输入序列末尾，预测完直接丢弃对应输出位（推理 $k=0$ 零开销！）。

---

### 模块 M4（`exp007`）：并行动作前缀跳步 + 抗漂移恢复（`Fast-LeWM` + `Drift-JEPA`）
* **精确公式**：
  1. **并行动作前缀编码（`Fast-LeWM 2606.26217`）**：
     - `s_0 = MLP_state(z_t)`（2 层 MLP），将 `[s_0, Emb(a_0), ..., Emb(a_{H-1})]` 送入 3 层因果 Transformer（指数频率正弦位置编码）输出前缀向量 $p_{1:H}$；
     - 并行 `AdaLN-Zero` 预测器一次性输出 $\hat{s}_{t+1 \dots t+H} = G_\phi(s_t, p_{1:H})$，同时支持单步 `imagine_step`（取 $H=1$）与多步快速推演（直接跳步避免 15 次误差累积！）。
  2. **轻量自条件抗漂移恢复（`Drift-JEPA 2612.22331` 精简 4060 Ti 版）**：
     - 在训练批次中对 25% 样本以 `torch.no_grad()` 先做 $k \in \{3, 5\}$ 步自回归滚动得到真实漂移状态 $\hat{s}^{\text{AR}}_{t+k}$，计算与 Teacher-Forcing $\hat{s}^{\text{TF}}_{t+k}$ 的逐 Token 漂移差 $d_i = [\text{RMS}(\hat{s}^{\text{AR}}_i - s_i) - \text{RMS}(\hat{s}^{\text{TF}}_i - s_i)]_+$；
     - 取 Top-$25\%$ 高漂移风险 Token 施加 `{真实漂移重放 / 高斯扰动 / Mask Token}`，再送入**共享 Predictor** 监督其一步恢复至干净目标 $s_{t+k+1}$！推理期零开销。

---

### 模块 M5（`exp008` & `exp009`）：双路长程记忆引擎（`EMERALD-TSSM` / `Mamba-2 SSD` / `LeMémoire` / `SReWAM TTT`）
针对 Crafter 局部视野（9×7 / 64×64）导致的“放台忘位置”核心痛点，提供 3 种可横向对比、全兼容 `JEPAWorldModel.observe_online_step`（万步 $O(1)$ 状态携带）的记忆插件：
1. **`exp008a` — 纯 PyTorch 动作门控对角 SSM (`Drama + R2I + Mamba-2 SSD`)**：
   - 将每帧 `8×8` 空间状态池化压缩为 $x_t \in \mathbb{R}^{384}$ 并拼接动作嵌入 $e_{a_{t-1}}$，执行对角选择性状态更新：
     $$\Delta_t = \text{softplus}(W_\Delta x_t + b_\Delta), \quad \bar{A}_t = \exp(-\Delta_t \odot \exp(A_{\log})), \quad h_t = \bar{A}_t \odot h_{t-1} + (\Delta_t \odot B_t) \odot x_t$$
   - 经**零初始化门控** $\tanh(\alpha) \cdot W_{\text{out}} h_t$ 广播加回 `8×8` 空间 Token 与 summary $z_t$，训练 `context_len = 8`，L3 推理 $O(1)$ 携带跨全 10,000 步！
2. **`exp008b` — 惊讶增强滑动转移记忆读取器（`LeMémoire 2611.38780`）**：
   - 维护最近 $N_{\text{mem}} = 48$ 步滑动窗口转移行 $m_i = [z_i, e_{a_i}, z_{i+1}, s_i]$，其中**惊讶残差** $s_i = z_{i+1} - \hat{z}_{i+1}^{\text{pred}}$ 自动高亮高信息量地标事件（放工作台、见僵尸、挖到铁、喝到水！）；
   - 经循环跨注意力读取器（宽 256、4 头、循环 $K=2\text{–}4$ 次、16-d 瓶颈、**零初始化输出**）输出环境上下文码 $\hat{e}$ 注入 `AdaLN(a_emb + e_hat)`！
3. **`exp009` — 稀疏快权重 TTT 记忆（`SReWAM 2611.36798`）**：
   - 仅在 Encoder/Predictor 末端 2 层插入轻量 2 层 GELU 快权重 MLP $F_i = W + \Delta_i$（$d_m=128 \to 256 \to 128$，单层仅 65k 参数！），按步内自监督回归写入 $\Delta_i = \Delta_{i-1} - \text{softplus}(\alpha) g_i \nabla \mathcal{L}_{\text{mem}}(K_i, V_i)$（$\alpha_0 = 0.01$，RoPE 时间步计数），通过 $\tanh(a_\ell)$ 零初始化门控读出历史情景记忆。

---

### 模块 M6（`exp010` & `exp011`）：双尺度分层 `H-JEPA` + 随机隐动力学（`EMERALD-MaskGIT` / `Dreamer-CDP` / `Flow-JEPA`）
1. **双尺度分层（`H-JEPA 2610.06805`）**：
   - L1：`stride=1`，`8×8` 空间 Token + `TC-SIGReg + IDM`；
   - L2：`stride=4`（每 4 步抽象一次，2 层 MLP 点态编码器 $E^{(2)}: 384 \to 384$ + 1 层 Transformer 宏动作池化 $A^{(2)}: 4\text{ actions} \to \mathbb{R}^{32}$ + 上层预测器 $F^{(2)}$），上层预测误差反向传播回 L1 编码器（L2 学习率设为 L1 的 `1/5`），叠加 L2 `SIGReg` ($\lambda_2=0.16$) 与宏动作 `SIGReg` ($0.005$)！
2. **两条随机动力学路线对比**：
   - **`exp011a`（`EMERALD` + `Dreamer-CDP` 离散+连续双路）**：保留连续确定性 JEPA 目标 $u_{t+1}$ 预测，同时在 `4×4×16×16` 空间网格上引入 Straight-Through 离散 Categorical 随机隐变量 + KL Balancing ($\beta_{\text{dyn}}=0.5, \beta_{\text{reg}}=0.1$, Free Bits $= 1.0$) 与 3 步空间 MaskGIT 精修。
   - **`exp011b`（`Flow-JEPA 2608.29029` 条件流匹配）**：
     - 采样 $Z_0 \sim \mathcal{N}(z_t, 0.5^2 I)$（状态中心化噪声源）与 $\tau \sim U[0, 1]$，线性插值 $Z_\tau = (1-\tau)Z_0 + \tau Z_{t+1:t+H}$；
     - 训练速度场 $\mathcal{L}_{\text{FM}} = \|v_\theta(Z_\tau, \tau, z_t, E_a) - (Z - Z_0)\|_2^2$（$\tau$ 经 AdaLN 注入，`[z_t, E_a]` 经严格因果 Cross-Attention 注入）；
     - 推理使用 **4～8 步显式 Euler ODE**（原文消融证明 8 步最优，16/32 步不涨反慢；4 步速度翻倍且干净任务持平）。

---

### 模块 M7（`exp013` & `exp014`）：准度量不可逆距离 + 高斯球壳进展头（`2602.12245` + `QRL` + `LeShell` + `2607.13612`）
* **为什么必须加（`LeShell` + `2602.12245` 双重理论铁证）**：
  - 在 `SIGReg` 的 $\sqrt{d_z}$ 球壳上，远距离状态近似正交，$\ell_2$ 全部饱和在 $\sqrt{2 d_z}$（对 $d_z=384$ 即 $\sqrt{768}\approx 27.71$），且对称 $\ell_2$ 无法表达 Crafter 单向科技树（砍树→造镐→挖铁→死于岩浆不可逆！）。
* **精确实现（仅训练期塑形 `z_t`，不碰 `eval/`）**：
  1. **IQE 非对称准度量头（`QRL` + `2602.12245`）**：
     将 `z_t` 投影到 $K=16$ 组 $M=16$ 维区间向量 $u = f_{\text{iqe}}(z) \in \mathbb{R}^{K \times M}$，定义严格满足自反性与三角不等式但**非对称**的准度量距离 $d_{\text{IQE}}(z_a, z_b) \ge 0$：
     - 局部转移约束：$d_{\text{IQE}}(z_t, z_{t+1}) \le 1$（最小化 $\text{ReLU}(d_{\text{IQE}}(z_t, z_{t+1}) - 1)^2$）；
     - 轨迹多步单调对齐：$d_{\text{IQE}}(z_t, z_{t+k}) \approx \log(1 + k)$（$k \in \{1, 5, 15\}$）；
     - 反向不可达/随机对推远：对同局逆向对 $(z_{t+k}, z_t)$（特别是资源/成就发生单调增长时）与随机负样本施加凹函数推远 $-\phi(d_{\text{IQE}})$！
  2. **缺失的“状态-认知未来覆盖项”（`SIGReg-VFE 2607.13612` Eq. 8）**：
     在想象滚动 $\hat{z}_{1:H}$ 上引入 4 头轻量 Predictor 集成方差（参数信息增益）+ 批内 k-NN 粒子熵估计 $\hat{h}(Z_\tau \mid \pi)$，补齐目前所有 JEPA 世界模型共同缺失的最后一块主动推理拼图！

---

## 第三部分：阶段五“数学大统一与减法融合”严格执行规范

当阶段四通过“单轴快筛 → 25 分钟全量 → 正交堆叠”拿到高分拼装版（约 `16M～20M`）后，按以下 **4 步可证伪数学融合协议** 压缩回 **≤10M 精简核心模型**：

### Step 5.1：机制诊断（融合前必跑的 4 项量化审计）
1. **Leave-One-Out 消融表**：逐一剔除拼装版模块，记录 L1 (`EffRank, HUD R², ImagProbe k5/k15, Recall@1 k5`) 与 L3 (`Crafter Dev`) 真实边际贡献，直接砍掉边际增益 `< 0.5%` 或负协同的模块。
2. **高斯球壳与各向异性审计（`LeShell` + `SIGReg-VFE`）**：测量 $\mathbb{E}\|z\|_2 / \sqrt{d_z}$、$\operatorname{Std}(\|z\|_2)$（理论 $<1/\sqrt{2}$）、协方差条件数 $\kappa(\Sigma)$、静态方差占比 $\text{Var}(\bar{z})/\text{Var}(z)$。
3. **梯度余弦冲突矩阵 & 隐表征 CKA**：计算各项 Loss 在共享编码器上的梯度余弦矩阵（识别互相打架或完全共线的损失项），以及 Encoder / Memory / Predictor 层间 CKA 冗余。
4. **`Deletion Tuning` 电路审计（`2612.20225`）**：在冻结拼装模型上用 Wanda 初始化 + 软门控退火（$\alpha: 100\to 300$）+ 负 Frobenius 保留先验（$\lambda_{\text{reg}}=10^{-5}$）跑 2,000 步长程 rollout 剪枝，统计每个块/每条支路的剪枝密度与 3 种子 Jaccard 重合度——**剪枝最密集的后部块与旁路即优先结构合并/删除对象**！

### Step 5.2：三大数学融合算子（将 8+ 模块坍缩为 1 个 ≤10M 核心模型）
1. **目标函数融合（8+ 损失项 → 2 项精确变分自由能）**：
   依据 `SIGReg-VFE (2607.13612)`（Lean 4 证明）+ `TC-SIGReg (2607.26924)` + `Intrinsic-Energy Quasimetric (2602.12245)`：
   $$\mathcal{L}_{\text{Core}} = \underbrace{\mathcal{E}_{\text{quasi}}\!\big(s_t, a_{t:t+k-1}, s_{t+k}\big)}_{\text{统一前向预测 + 动作前缀 + 非对称准度量可达能}} + \lambda\,\underbrace{\mathcal{L}_{\text{TC-SIGReg}}\!\big(Z - \bar{Z}_W\big)}_{\text{唯一精确无 EMA/无各向异性间隙的变分自由能正则}}$$
   *(注：训练期保留零推理开销的 `AVL` 零差 IDM 作为因果防坍塌锚点，并消融验证是否可由准度量动作能完全吸收！)*
2. **骨干结构融合（Encoder + Memory + LiND + Predictor → 单一共享块因果 SSD-JEPA）**：
   依据 `Mamba-2 SSD (2405.21060)` 对偶定理（线性注意力 $\equiv$ 对角 SSM $\equiv$ 线性快权重 TTT）与 `LeVJEPA (2608.27395)` 去 EMA 块因果设计，将分离的编码器、记忆模块、线性动力学支路与预测器统一为单一 **Block-Causal Spatial-SSD 骨干**（消除冗余 MLP 投影，总参数压回 **≤10M**，吞吐提升 ≥30%）。
3. **动力学与剪枝融合（Autoregressive + Drift + Stochastic → 2 步惯性捷径流 + Deletion 剪枝折叠）**：
   将漂移恢复、惯性残差与多模态随机性融合进单个 2 步捷径条件速度场，并在预训练收尾接 `Deletion Tuning` 折叠掉干扰 MLP 通道（零推理开销，进一步压低 15 步 rollout 漂移）。

### Step 5.3：最终融合验收铁判据
在 **Held-out Test 50 局 × 3 组随机种子（3×30 分钟）** 下，精简核心模型必须同时满足：
- 可训练参数 $\le$ 复杂拼装版（目标 **$\le 10\text{M}$**）；
- 30 分钟训练步速 $\ge$ 复杂拼装版；
- `Effective Rank`、`Imagination Probe (k=5, 15)`、`Recall@1 (k=5)` 与 **Held-out Test 50 Crafter Score** 全部**追平或超越**复杂拼装版！
