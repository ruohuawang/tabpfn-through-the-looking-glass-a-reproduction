# TabPFN through the Looking Glass：组合算术任务的表征探针、跨拟合与 Task Vector 复现及扩展报告

> **语言切换 / Language:** **简体中文（当前）** · [English](report_en.md) · [README 中文](../README_zh.md) · [README English](../README.md)

## 摘要

上下文学习（ICL）使表格基础模型无需更新参数即可从支持集推断预测规律，但其内部表征如何组织中间计算量仍需系统刻画。受 *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*（Gupta et al., arXiv:2601.08181；下文简称 **TTLG**，取自标题中的 “Through The Looking Glass”）启发，本研究在 `TabPFN-3.5-fast`（`tabpfn==10.3.0`，权重 `tabpfn-v3.5-fast-20260909.safetensors`，8 个 ICL block，`n_estimators=1`，`random_state=42`，Fingerprint 开启）上，以统一实验协议研究了 6 个合成组合算术任务：基线 $y=ab+c$，以及 5 个机制变体——隐藏/抵消型中间量（abs 版 $y=(ab)-\mathrm{sign}(a)|ab|+c$，quad 版 $y=(ab)(ab+1)+c$）、上下文依赖系数 $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$、多步级联 $u=ab,\ v=u+c,\ y=vd$、以及含两个零系数噪声特征并附带输入列重排对照的 $y=ab+c+0\cdot n_1+0\cdot n_2$。Task Vector / 激活 steering 实验采用后续扩展 *Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function*（Gupta et al., arXiv:2606.12917；下文简称 **WCL**，取自标题中的 “Where Computation Lives”）Appendix G 的均值差协议，并移植到 `TabPFN-3.5-fast` 的六个任务上。

每个任务均执行 20-seed 逐阶段（17 个前向节点）与逐 Token 线性探针、原始输入线性/全二次基线、20-fit 4 折分组跨拟合（`within-fit` / `pooled-within` / `cross-fit`、组内 $\mathrm{corr}^2$、权重余弦），以及 3-replicate 的均值差（mean-diff）Task Vector / activation steering（`L0`、`L2`、`L5`、`LN`，`b=0` 加性对照及 `random` / `shuffled` / `negative` 控制）。主要发现如下：

1. **跨算术公式的中间量学习机制可复现**：所有公式的端到端预测均达到较高精度（除重尾四次项的 `hidden_quad` 为 $0.974$ 外，其余 $R^2$ 为 $0.984\text{–}0.999$）；`E0` 的 $ab$ 线性探针均在 $0$ 附近；`FD1–FD2` 出现 $ab$ 线性信号并集中在同时含 `{a,b}` 的 Token；`CA1–CA2` 信号从特征 Token 向 8 个 CLS Token 汇聚（`FEAT_all` 较高 $\rightarrow$ `CLS_all` 追平或超过）；ICL 中后段 $ab$ 线性可读性稳定在 $0.98\text{–}0.995$。

2. **中间量计算完成的时机与任务结构、列排列相关**：`hidden_abs` 的 $f=a|b|$ 在 `FD1–FD3`（$0.88\text{–}0.90$）高于 $ab$（$0.66\text{–}0.82$），其早期 $y$ 高分可由线性 $c$ 与 $a$ 分量解释；`hidden_quad` 的 $ab$ 与 $y$ 在 `FD1` 均已较高（$0.552/0.866$）；`cascade` 中 $v$ 的 `E0/FD1` 分数（$0.46\text{–}0.48$）接近 $c$ 线性基线，$u,v$ 到 `FD2` 才明显出现，而 $y=vd$ 在 `CA1–CA3` 维持在 $\approx 0.50$ 附近（接近原始二次基线的 $cd$ 子项 $0.488$），直到 `L1–L2` 才跃升至 $0.839/0.945$；`noise` 中 $n_1,n_2$ 从 `E0` 到 `L7` 的线性可读性接近 $1.000$（`L8/LN` 轻微降至 $0.977\text{–}0.996$），但 $ab$ 仍只在 `{a,b}` 共现 Token 上形成。

3. **单拟合可解码性区别于跨拟合稳定子空间**：所有任务在 `FD1–CA2` 的原始 `cross-fit` $R^2$ 多为负（拟合级偏移主导，如 `hidden_abs` `FD3` $ab$ 为 $-168.2$、`context_coeff` `CA1` $ab$ 为 $-180.9$、`cascade` `CA1` $u$ 为 $-270.0$），而组内 $\mathrm{corr}^2$ 仍有 $0.2\text{–}0.9$；`L2` 及之后阶段才稳步恢复。`hidden_quad` 恢复最晚（`L2` 的 $ab$ 为 $0.648$，`L4` 后升至 $0.866$，`L7` 为 $0.934$）；`noise` 与基线轨迹相近（`L2` $ab$ 为 $0.958$ 对基线 $0.957$）。

4. **上下文系数主要调制输出子空间**：`context_coeff` 的裸 $ab$ 跨拟合迁移在 `L2` 为 $0.454$，而实际乘上系数的 $\alpha ab$ 为 $0.785$、最终 $y$ 为 $0.856$（到 `L7` 分别为 $0.684/0.893/0.923$）；单 seed 内 $\alpha$ 为常数，线性探针单看单拟合时数值相同，结合跨 fit 与输出目标对比可观察到系数在输出贡献与输出子空间上的作用。

5. **Task Vector 干预需警惕条件均值混杂**：`hidden_abs` 与 `hidden_quad` 注入 mean-diff 方向后验证集 MSE 改善达 $29\text{–}35\%$，测试集约 $+18\text{–}29\%$，方向余弦 $\ge 0.988$；当加性查询把 $b$ 置 $0$ 后，对独立 $b\sim \mathcal{N}(0,1)$ 有可见条件均值 $E[y|a,c]=c-0.798a$（`hidden_abs`，理论 MSE 降幅上限约 $31.8\%$）与 $c+a^2$（`hidden_quad`，理论上限 $30\%$），仅靠可见特征就能达到这一量级。相比之下，无加性条件均值捷径的 `ab_plus_c`、`context_coeff`、`cascade`、`noise` 在验证集上多选出 $\alpha=0$（或 $0.2$），测试集改善在 $0$ 附近（约 $+0.30\%$ 至 $-0.49\%$，位于约 $\pm 1\%$ 的采样/数值噪声底内）。

6. **特征分组与列重排的方法学发现**：`TabPFN-3.5-fast` 的特征分组遵循 `torch.roll` 移位 $-(1,2,4)$，Token $j$ 覆盖内部列序 $(j+1,j+2,j+4)\bmod C$；`C=4` 时与连续三列等价，`C=5/6`（`cascade`/`noise`）需按此移位规则对齐 Token 语义。此外，单次输入列重排（`perm=[3,1,4,0,2]`）下端到端精度与 `L2+` 读出保持相近，但早期 `FD1` 轨迹对列排列敏感（`noise` 原序 `FD1` $ab$ 为 $0.002$，重排为 $0.561$；同一 `{a,b,n2}` 集合在两排列下读出 $0.137$ 与 $0.555$）。

---

## 1. 引言

表格基础模型在中小规模结构化数据上展现出较强的上下文推理能力，但其内部表示如何在前向传播中组织中间变量与高阶交互仍需深入剖析。Gupta et al.（arXiv:2601.08181）在 TTLG 中通过逐层线性探针、Token 级分析与跨拟合评估研究了 TabPFN 的内部表征；其后续扩展 WCL（Gupta et al., arXiv:2606.12917）进一步用 activation patching、注意力头消融和注意力熵做因果定位，并在 Appendix G 中提出对比式激活 steering 协议。本研究在 TTLG 的表征探测与定位框架基础上，于 `TabPFN-3.5-fast` 上系统扩展了任务维度、跨拟合误差拆解，并将 WCL Appendix G 的均值差向量 $\delta$ 干预实验移植到全部六个任务、系统排查条件均值混杂。

六个合成算术任务的设计目的各自对应特定的机制与方法问题：

* **`ab_plus_c`（$y = ab + c$）**：作为基础对照任务，建立标准乘性交互与加性项共存时的阶段探针基线、Token 汇聚轨迹、跨拟合恢复曲线及 task vector 干预基线。
* **`hidden_abs`（$y = (ab) - \mathrm{sign}(a)|ab| + c = a(b - |b|) + c$）**：构造隐藏中间量 $f = a|b|$ 与符号门控抵消机制，用于检验中间量、裸乘积 $ab$ 与最终输出 $y$ 在早期阶段的线性可解码性差异，并检验当 $b=0$ 的加性查询存在条件均值 $c - 0.798a$ 时，steering 增益是否受到条件均值捷径的影响。
* **`hidden_quad`（$y = (ab)(ab+1) + c$）**：引入含四次项 $a^2b^2$ 的重尾非线性目标，用于考察高阶重尾交互下跨拟合子空间的恢复延迟、高维重尾方差对评估指标的影响，以及在 $b=0$ 条件下可见条件均值 $c + a^2$ 对 steering 评估的混杂效应。
* **`context_coeff`（$y = \alpha_{\text{ctx}}(ab) + \beta_{\text{ctx}}c$）**：使系数随支持集变化而在支持集内部保持固定，用于区分模型在跨上下文拟合中究竟共享稳定的裸 $ab$ 子空间，还是在按系数缩放后的输出贡献 $\alpha ab$ 与最终输出 $y$ 子空间中进行调制。
* **`cascade`（$u = ab,\ v = u + c,\ y = vd$）**：构建多步串行依赖与三次交互结构，用于刻画多步中间变量与最终输出的形成时序、跨拟合恢复先后次序，以及各阶段对局部线性/二次项与完整高阶交互的暴露程度。
* **`noise`（$y = ab + c + 0\cdot n_1 + 0\cdot n_2$，附输入列重排对照）**：引入零系数冗余特征与输入列排列变换，用于检验冗余特征在各层的线性可读性、特征分布与列聚合阶段对 `{a,b}` 共现 Token 的选择性，以及早期表示轨迹与端到端预测对输入列重排的敏感性差异。

下文按第 2 节介绍方法与实验设计，第 3 节分任务报告结果与跨公式对比，第 4 节给出五点核心结论，第 5 节讨论局限性与后续工作，第 6 节索引全部产物。

---

## 2. 方法与实验设计

### 2.1 模型架构、数据与六条公式

![TabPFN-3.5-fast 模型架构与前向挂钩阶段](../figures/fig_model_architecture.png)

**模型架构示意。** TabPFN-3.5-Fast 的模型架构与前向挂钩阶段。依据 `tabpfn/architectures/tabpfn_v3_5.py` 源码、`tabpfn-v3.5-fast-20260909.safetensors` 的配置和 TabPFN-3.5 技术报告（Prior Labs Team, 2026）第 3.1–3.2 节绘制。图中按前向传播分为六个面板：输入与特征分组、群组嵌入（`E0`）、特征分布嵌入（`FD1–FD3`）、列聚合（`CA1–CA3`）、ICL Transformer（`L0–L8`、`LN`）和预测头；底部列出 17 个挂钩阶段。更详细的早期架构图保留在 [`figures/fig_tabpfn_v3_5_architecture.png`](../figures/fig_tabpfn_v3_5_architecture.png)。

所有实验均在 RTX 4060 上使用 `TabPFNRegressor(model_path=..., device="cuda", random_state=42, n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True})` 与 `FEATURE_SHIFT_METHOD="shuffle"` 运行。输入特征 $a,b,c$ 以及变体附加变量均独立采样自标准正态分布 $\mathcal{N}(0,1)$，总列数 $C = \text{变量数} + 1$（含 fingerprint 特征 `fp`）。

| 编号 | 目录 / ID | 公式 | 变量数 / C | 探测目标 |
| --- | --- | --- | --- | --- |
| 0 | `ab_plus_c` | $y=ab+c$ | 3 / 4 | `ab`, `y`, `a,b,c` |
| 1 | `hidden_abs` | $y=(ab)-\mathrm{sign}(a)\lvert ab\rvert+c=a(b-\lvert b\rvert)+c$ | 3 / 4 | `ab`, `f=a\|b\|`, `y`, `a,b,c` |
| 2 | `hidden_quad` | $y=(ab)(ab+1)+c=m(m+1)+c$ | 3 / 4 | `ab`, `f=m(m+1)`, `y`, `a,b,c` |
| 3 | `context_coeff` | $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$ | 3 / 4 | `ab`, `alpha_ab`, `y`, `c`, `a,b` |
| 4 | `cascade` | $u=ab,\ v=u+c,\ y=vd$ | 4 / 5 | `u`, `v`, `y`, `a,b,c,d` |
| 5 | `noise` | $y=ab+c+0\cdot n_1+0\cdot n_2$ | 5 / 6 | `ab`, `y`, `c,n1,n2,a,b`；另设 `perm=[3,1,4,0,2]` 列重排对照 |

各变体的补充设定如下：`hidden_abs` 在 $b>0$ 时 $y=c$，在 $b<0$ 时 $y=2ab+c$，隐藏中间量 $f=\mathrm{sign}(a)|ab|=a|b|$ 与 $ab$ 均纳入探测；`hidden_quad` 令 $m=ab$、$f=m(m+1)$、$y=f+c$，含四次项 $a^2b^2$ 且分布重尾；`context_coeff` 在每个 fit 中用 `default_rng(7000+seed)` 抽取 $\alpha_{\text{ctx}}=(\pm)\,\mathrm{Uniform}(0.5,2.0)$ 与 $\beta_{\text{ctx}}=(\pm)\,\mathrm{Uniform}(0.4,1.6)$，同一 fit 内所有行共享该对系数，不同 fit 之间系数不同；`cascade` 中 $y=vd$ 为 $(a,b,c,d)$ 的三次交互，原始输入全二次基线只能覆盖其中的 $cd$ 线性项（理论相关约 $0.49$，实测 $0.488$）；`noise` 中 $n_1,n_2$ 真实系数为 $0$，重排对照将模型输入列置为 $[n_1,b,n_2,a,c]$ 而标签仍按规范变量计算，仅重复 stage/token 探针。

### 2.2 前向钩子、探针协议与 Token 语义

前向钩子捕获 17 个阶段：`E0`（`x_embed`）、`FD1–FD3`（`feature_distribution_embedder.layers[0..2]`）、`CA1–CA2`（`column_aggregator.blocks[0..1]`，8 个 CLS Token + $C$ 个特征 Token）、`CA3`（`column_aggregator.out_ln`，8 个 CLS Token）、`L0`（`icl_blocks[0]` 输入）、`L1–L8`（8 个 ICL block 输出）以及 `LN`（`output_norm`）。对应张量形状分别为 `E0/FD` 为 $(R,C,128)$，`CA1/CA2` 为 $(R,8+C,128)$，`CA3` 为 $(R,8,128)$，`L0–LN` 为 $(R,1024)$。

主探针采用 20 个 DGP seed（`0–19`），$N_{\text{context}}=512$，$N_{\text{query}}=2048$；查询行按 `default_rng(5000+seed)` 切分为 1536 `probe-train` 与 512 `probe-test`，均值中心化与全局 RMS 缩放均在 `probe-train` 拟合后应用于 `probe-test`，单次 SVD 在 $\alpha\in\mathrm{logspace}(-5,4,19)$ 上做闭式 LOOCV 选定 Ridge 正则参数并报告测试集 $R^2$；`shuffled` 对照使用 `default_rng(9000+seed)` 置换主目标行序；原始输入基线在同一查询切分上拟合 OLS 线性与全二次多项式（含平方项与两两交互项）。

特征分组在底层等价于对内部列序执行移位 $-(2^i)$（$i=0,1,2$）后拼接，因此 Token $j$ 覆盖内部列序 $(j+1,j+2,j+4)\bmod C$。经 `E0` 逐特征线性探针核验后，各设定下特征 Token 实际覆盖的变量集合如下：

| 设定 | Token 语义对应 |
| --- | --- |
| $C=4$ 四种任务 | `col0=a+c+fp`, `col1=a+b+c`, `col2=a+b+fp`, `col3=b+c+fp` |
| `cascade`（原序） | `col0=b+c+d`, `col1=a+c+fp`, `col2=a+b+d`, `col3=b+c+fp`, `col4=a+d+fp` |
| `noise`（原序） | `col0=a+n1+n2`, `col1=b+c+n1`, `col2=c+n2+fp`, `col3=a+b+n2`, `col4=b+n1+fp`, `col5=a+c+fp` |
| `noise`（重排） | `col0=a+c+n1`, `col1=a+b+n2`, `col2=c+n2+fp`, `col3=b+c+n1`, `col4=a+b+fp`, `col5=n1+n2+fp` |

### 2.3 跨拟合与 Task Vector 协议

跨拟合实验使用 20 个独立拟合（DGP seed `100–119`，`N_QUERY=2048`）与 4 折分组交叉验证（`group_seed=4242`），每折用 15 个 fit 的行训练线性探针，在未见拟合（`cross-fit`）与同分布新行（`pooled-within`）上评估，并与单拟合内 75/25 切分（`within-fit`）对照，同时记录组内预测 $\mathrm{corr}^2$、平均 $\|\mathrm{bias}\|$ 与原始空间 Ridge 权重跨拟合余弦。

Task Vector / activation steering 协议来自 WCL Appendix G：原文在 TabPFN-2.5（`tabpfn==6.3.1`，18 层）上针对 $y=ab+c$ 一个任务，把乘性 batch 与 $b=0$ 加性 batch 的激活均值差 $\delta$ 注入 Layer 0 残差流，在 train 512 / val 256 / test 256 的划分上报告验证集选出的 $\alpha$ 下 test MSE 改善约 `+0.0%`、recovery 约 `-0.8%`（train–val 方向余弦 `0.71`）。我们将其移植到 `TabPFN-3.5-fast` 并扩展到全部六个任务，执行 3 个 replicate（`(model_seed, steer_seed)` 为 `(42,43)`、`(43,44)`、`(44,45)`），独立拟合数据 2000 行（1600 context），steering batch 1024 行切分为 512 train / 256 val / 256 test。实验比较乘性 batch $X$ 与加性 batch $X_{\text{add}}$（将 $b$ 设为 $0$，其余特征不变），令 `target_y = y(X)`、`baseline_y = y(X_add)`，在 train 上计算均值差向量 $\delta=\mathrm{mean}_i h(X_i)-\mathrm{mean}_i h(X_{\text{add},i})$，对查询行在 `L0`、`L2`、`L5` 与 `LN` 注入 $\alpha\delta$（$\alpha\in\{0,0.1,0.2,0.5,1,1.5,2,3,5,10\}$），按验证集 MSE 改善最大选择 $\alpha$ 并在测试集报告 MSE 改善百分比 `mse_impr=100*(baseline_mse-steered_mse)/baseline_mse` 与逐样本恢复率 `recovery`，同时对比同范数 `random`、行打乱 `shuffled` 与反向 `negative`（$-\delta$）对照。

---

## 3. 实验结果与机制分析

### 3.1 基线任务：$y=ab+c$

在 $y=ab+c$ 基线上，模型端到端测试集 $R^2$ 为 $0.99865\pm0.00105$，MSE 为 $0.00265\pm0.00205$。结合 `fig_probe_ab_layers.png` 与 `fig_ab_v2_stages.png` 可见，线性探针读出 $ab$ 的轨迹呈现出清晰的三段式上升：`E0` 接近零（$-0.012\pm0.042$），`E0→FD1` 跃升 $+0.6079$（20/20 seed 正向），`FD1→FD2` 再增 $+0.2429$，`FD2→FD3` 基本持平（$+0.0032$），随后在 `CA1/CA2` 升至 $0.929/0.971$，并在 `L1–L7` 稳定在 $0.989\text{–}0.995$。

![5-seed baseline stage probes](../figures/fig_probe_ab_layers.png)

**5-seed 基线阶段探针。** 早期 5 个种子脚本得到的逐层线性探针结果。

![20-seed stage-level linear probes and fingerprint ablation](../figures/fig_ab_v2_stages.png)

**20-seed 基线阶段探针。** `ab`、`y` 与原始输入分量的阶段读出，以及 fingerprint 消融结果。

| 阶段 | $ab$ $R^2$ | $ab$ 中位数 | $z$ $R^2$ | `shuffled` |
| --- | --- | --- | --- | --- |
| E0 | $-0.012\pm0.042$ | $-0.015$ | $0.483\pm0.045$ | $-0.016$ |
| FD1 | $0.596\pm0.061$ | $0.595$ | $0.795\pm0.038$ | $-0.016$ |
| FD2 | $0.839\pm0.070$ | $0.849$ | $0.917\pm0.041$ | $-0.012$ |
| FD3 | $0.842\pm0.071$ | $0.865$ | $0.919\pm0.042$ | $-0.011$ |
| CA1 | $0.929\pm0.052$ | $0.943$ | $0.964\pm0.029$ | $-0.016$ |
| CA2 | $0.971\pm0.013$ | $0.974$ | $0.985\pm0.007$ | $-0.015$ |
| CA3 / L0 | $0.966\pm0.011$ | $0.971$ | $0.982\pm0.006$ | $-0.010$ |
| L1 | $0.989\pm0.009$ | $0.991$ | $0.994\pm0.005$ | $-0.011$ |
| L2 | $0.993\pm0.008$ | $0.996$ | $0.997\pm0.004$ | $-0.012$ |
| L7 | $0.995\pm0.006$ | $0.997$ | $0.998\pm0.003$ | $-0.011$ |
| LN | $0.985\pm0.016$ | $0.991$ | $0.994\pm0.007$ | $-0.012$ |

`fig_ab_v2_token.png` 显示，`FD1` 上 $ab$ 的线性信号集中在同时含 `{a,b}` 的 `col1` 和 `col2`，且 `col2={a,b,fp}`（$0.585$）高于 `col1={a,b,c}`（$0.079$）；`CA1` 时 4 个特征 Token 均出现信号，`FEAT_all`（$0.918\pm0.068$）高于 `CLS_all`（$0.785\pm0.036$），到 `CA2` `CLS_all`（$0.965\pm0.023$）追平并超过 `FEAT_all`（$0.922\pm0.047$）。

![Token-level probes and column-aggregator subsets (ab+c)](../figures/fig_ab_v2_token.png)

**基线 Token 级探针与列聚合子集。** 特征 Token 与 CLS Token 上的逐 Token 读出。

`fig_ab_v2_controls.png` 进一步表明：`CA1/CA2` 展平维度 `1536` 等于训练行数时，无正则 OLS 会严重过拟合（测试 $R^2$ 约 $-53.43/-210.70$），LOOCV Ridge 更为稳健；`E0` 处 2 隐层 MLP 在含 `{a,b}` Token 上可达 $0.975\text{–}0.985$，反映早期原始信息仍可通过非线性探针读出；`FD1` 上 `PCA-128` 接近 $0$、`PCA-256` 为 $0.419$、`RP-256` 为 $0.369\pm0.034$，均低于全维 Ridge 的 $0.596$，而 `L2/L7` 上 `PCA-128` 达 $0.977/0.989$，说明中后期子空间更为紧凑；关闭 fingerprint（$C=4\to3$）后整体 $R^2$ 仍为 $0.99876\pm0.00079$，`FD1` 均值 $0.228\pm0.921$（中位数 $0.443$）受 seed 0 单个离群点（$R^2=-3.639$，约占测试 SSE 的 $89\%$）影响较大。

![Probe complexity, subspace controls, raw baselines, and fingerprint ablation](../figures/fig_ab_v2_controls.png)

**基线复杂度与子空间对照。** OLS/Ridge 对比、MLP 与 PCA/RP 子空间探针、原始输入基线及 fingerprint 消融。

| 阶段 | `within-fit` | `pooled-within` | `cross-fit` | `cross` 组内 $\mathrm{corr}^2$ | 平均 $\lVert\mathrm{bias}\rVert$ |
| --- | --- | --- | --- | --- | --- |
| FD1 | `0.581 ± 0.076` | `0.492 ± 0.009` | `-2.283 ± 0.826` | `0.399 ± 0.020` | `1.37` |
| FD2 | `0.852 ± 0.044` | `0.708 ± 0.006` | `-0.145 ± 0.435` | `0.603 ± 0.022` | `0.60` |
| FD3 | `0.856 ± 0.036` | `0.700 ± 0.004` | `-56.026 ± 33.039` | `0.556 ± 0.048` | `6.34` |
| CA1 | `0.946 ± 0.020` | `0.869 ± 0.004` | `-39.656 ± 27.906` | `0.599 ± 0.024` | `5.36` |
| CA2 | `0.971 ± 0.014` | `0.959 ± 0.001` | `-1.293 ± 1.111` | `0.701 ± 0.013` | `1.13` |
| CA3 | `0.961 ± 0.022` | `0.921 ± 0.004` | `0.467 ± 0.203` | `0.777 ± 0.024` | `0.45` |
| L2 | `0.993 ± 0.007` | `0.988 ± 0.002` | `0.957 ± 0.004` | `0.974 ± 0.005` | `0.10` |
| L4 | `0.992 ± 0.008` | `0.988 ± 0.001` | `0.970 ± 0.007` | `0.982 ± 0.003` | `0.08` |
| L7 | `0.994 ± 0.007` | `0.991 ± 0.001` | `0.978 ± 0.007` | `0.987 ± 0.002` | `0.06` |
| LN | `0.983 ± 0.012` | `0.979 ± 0.002` | `0.966 ± 0.009` | `0.974 ± 0.005` | `0.06` |

![4-fold group cross-fit results for ab+c](../figures/fig_ab_crossfit.png)

**基线 4 折分组跨拟合结果。** `within-fit`、`pooled-within` 与 `cross-fit` 三层的 $R^2$、组内相关与偏差。

`fig_ab_crossfit.png` 显示，`FD1–CA2` 阶段原始 `cross-fit` $R^2$ 为负主要源于较大的拟合级偏移 $\|\mathrm{bias}\|$，而组内 $\mathrm{corr}^2$ 仍维持在 $0.399\text{–}0.777$；`L2` 起原始 `cross-fit` $R^2$ 恢复至 $0.957\text{–}0.978$，组内 $\mathrm{corr}^2$ 达 $0.974\text{–}0.987$。`fig_ab_taskvector.png` 中 `L0–L5` 的均值差方向余弦达 $0.976\text{–}0.993$，但注入后测试集 MSE 改善仅约 $+0.12\%\text{–}+0.16\%$，无显著超出噪声底的增益。

![Task-vector steering for ab+c](../figures/fig_ab_taskvector.png)

**基线 Task Vector steering。** 均值差方向几何、验证集 $\alpha$ 选择与测试集 MSE 改善。

### 3.2 隐藏抵消中间量：`hidden_abs` 与 `hidden_quad`

`hidden_abs`（$y = a(b-|b|) + c$）的端到端测试集 $R^2$ 为 $0.99755\pm0.00158$，MSE 为 $0.00754\pm0.00527$。`fig_hidden_abs_stage.png` 与 `fig_hidden_abs_token.png` 显示，`E0` 上 $f=a|b|$ 与 $y$ 分别为 $0.624$ 与 $0.549$，接近原始输入线性基线（$0.638$ 与 $0.560$，主要来自线性 $c$ 与 $a$ 分量）；`FD1–FD3` 呈现 $f$（$0.88\text{–}0.90$）$> y$（$0.85\text{–}0.91$）$> ab$（$0.66\text{–}0.82$）的层级差，`CA1` 起三者升至 $0.94\text{–}0.995$，且 `CA1` 处 `CLS_all`（$0.975$）已超过 `FEAT_all`（$0.906$）。

![Stage-level probes (hidden_abs)](../figures/fig_hidden_abs_stage.png)

**`hidden_abs` 阶段探针。** 17 个阶段上 $f$、$ab$、$y$ 与输入分量的线性读出。

![Token-level probes (hidden_abs)](../figures/fig_hidden_abs_token.png)

**`hidden_abs` Token 级探针。** 早期阶段特征 Token 与 CLS Token 的逐 Token 读出。

`fig_hidden_abs_crossfit.png` 中原始 `cross-fit` 在 `FD1–CA1` 多为负（`FD3` $ab$ 为 $-168.2$），`L2` 时 $ab$ 升至 $0.874$、$y$ 升至 $0.964$（权重余弦全程 $0.25\text{–}0.51$）。`fig_hidden_abs_taskvector.png` 中注入 $\delta$ 后 `L0` 验证集 MSE 改善达 $29\text{–}33\%$，测试集改善 $+28.95\pm3.77\%$。由于加性查询把 $b$ 置 $0$ 后可见特征为 $(a,0,c)$，对独立 $b\sim\mathcal{N}(0,1)$ 有条件期望 $E[y|a,c]=c+aE[b-|b|]=c-0.798a$（$E|b|=\sqrt{2/\pi}\approx0.798$），仅用可见特征即可将 MSE 最多降低 $0.798^2/2\approx31.8\%$，且 `random`/`shuffled` 对照在大 $\alpha$ 下亦可达 $15\text{–}20\%$ 改善，说明该增益包含条件均值捷径效应。

![Cross-fit results (hidden_abs)](../figures/fig_hidden_abs_crossfit.png)

**`hidden_abs` 跨拟合结果。** 各阶段 `within-fit` / `pooled-within` / `cross-fit` 与组内相关。

![Task-vector steering (hidden_abs)](../figures/fig_hidden_abs_taskvector.png)

**`hidden_abs` Task Vector steering。** 验证集大幅改善与条件均值捷径的对照。

`hidden_quad`（$y = (ab)(ab+1) + c$）含四次重尾项 $a^2b^2$，端到端测试集 $R^2$ 为 $0.97384\pm0.01798$，MSE 为 $0.30854\pm0.27598$，原始全二次基线对 $y$ 为 $0.562\pm0.078$。`fig_hidden_quad_stage.png` 与 `fig_hidden_quad_token.png` 显示，`E0` 上 $f$ 与 $y$ 均值受少数 LOOCV 外推 seed 拉高而方差较大，中位数（$0.298$ 与 $0.409$）更稳健；`FD1` 上 $f/y/ab$ 分别为 $0.848/0.866/0.552$，`FD2` 后 $ab$ 升至 $0.886\text{–}0.984$；`CA1` 上 `FEAT_all`（$0.955$）高于 `CLS_all`（$0.719$），`CA2` 上 `CLS_all`（$0.972$）超过 `FEAT_all`（$0.938$）。

![Stage-level probes (hidden_quad)](../figures/fig_hidden_quad_stage.png)

**`hidden_quad` 阶段探针。** 重尾四次目标下 $f$、$ab$、$y$ 与输入分量的阶段读出。

![Token-level probes (hidden_quad)](../figures/fig_hidden_quad_token.png)

**`hidden_quad` Token 级探针。** 特征 Token 与 CLS Token 的逐 Token 读出。

`fig_hidden_quad_crossfit.png` 中跨拟合恢复较晚，`L2` 上 $ab$ 仅为 $0.648$，`L4` 升至 $0.866$，`L7` 达 $0.934$。`fig_hidden_quad_taskvector.png` 中验证集 MSE 改善达 $29.2\text{–}34.5\%$，测试集约 $+17\text{–}19\%$ 但 replicate 间离散度较大；当加性查询将 $b$ 置 $0$ 时，可见特征 $(a,0,c)$ 对应的条件期望为 $c+a^2$，理论 MSE 降幅上限为 $30\%$，与 steering 验证集改善幅度相近。

![Cross-fit (hidden_quad)](../figures/fig_hidden_quad_crossfit.png)

**`hidden_quad` 跨拟合结果。** 深层 ICL 阶段逐步恢复的跨拟合轨迹。

![Task-vector steering (hidden_quad)](../figures/fig_hidden_quad_taskvector.png)

**`hidden_quad` Task Vector steering。** 验证集改善与 $c+a^2$ 条件均值上限的对照。

### 3.3 上下文依赖系数：$y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$

在 `context_coeff` 中，端到端测试集 $R^2$ 为 $0.99829\pm0.00146$，MSE 为 $0.00522\pm0.00383$。`fig_context_coeff_stage.png` 与 `fig_context_coeff_token.png` 表明，单 seed 内部 `ab` 与 `alpha_ab` 的探针分数一致，因为 $\alpha$ 在同一 fit 内为常数；`FD1` 上 $ab$ 集中在 `col2`（$0.595$），`CA1` 上 `FEAT_all`（$0.940$）高于 `CLS_all`（$0.817$），`CA2` 上 `CLS_all`（$0.975$）反超 `FEAT_all`（$0.936$）。

![Stage-level probes (context_coeff)](../figures/fig_context_coeff_stage.png)

**`context_coeff` 阶段探针。** `ab`、`alpha_ab`、`y` 与输入分量的阶段读出。

![Token-level probes (context_coeff)](../figures/fig_context_coeff_token.png)

**`context_coeff` Token 级探针。** 特征 Token 与 CLS Token 上的逐 Token 读出。

`fig_context_coeff_crossfit.png` 揭示了子空间差异：`L2` 上裸 $ab$ 的跨拟合 $R^2$ 仅为 $0.454$，而实际乘上系数的 $\alpha ab$ 为 $0.785$、最终输出 $y$ 为 $0.856$（至 `L7` 分别为 $0.684/0.893/0.923$），说明跨上下文拟合中按 $\alpha$ 缩放的输出贡献与输出子空间迁移性更强。`fig_context_coeff_taskvector.png` 中加性查询 $b=0$ 时 $E[y|a,0,c]=\beta c$，加性 baseline 已覆盖可见的 $c$ 分量，没有额外的条件均值捷径；验证集上 `L0/L2/L5` 均选出 $\alpha=0$，测试集变化约 $-0.24\%$，位于噪声底内。

![Cross-fit (context_coeff)](../figures/fig_context_coeff_crossfit.png)

**`context_coeff` 跨拟合结果。** 裸 `ab`、`alpha_ab` 与 `y` 的跨拟合迁移差异。

![Task-vector steering (context_coeff)](../figures/fig_context_coeff_taskvector.png)

**`context_coeff` Task Vector steering。** 验证集选择 $\alpha=0$，测试集变化位于噪声底内。

### 3.4 多步级联与噪声重排：`cascade` 与 `noise`

`cascade`（$u=ab,\ v=u+c,\ y=vd$）的端到端测试集 $R^2$ 为 $0.98440\pm0.00730$，MSE 为 $0.03176\pm0.01523$。结合 `fig_cascade_stage.png` 与 `fig_cascade_token.png`，`E0/FD1` 上 $v$ 的读出约 $0.46\text{–}0.483$，接近只用 $c$ 的线性基线（$0.490$）；$u$ 到 `FD2` 才升至 $0.411$（主要集中在 `col2={a,b,d}`）；`CA1–CA3` 阶段 $u$ 与 $v$ 均已较高（$0.885\text{–}0.979$），但 $y$ 一直停留在 $\approx 0.50$ 附近（与原始二次基线的 $cd$ 子项 $0.488$ 接近），直到 `L1/L2` 才跃升至 $0.839/0.945$。

![Stage-level probes (cascade)](../figures/fig_cascade_stage.png)

**`cascade` 阶段探针。** $u$、$v$、$y$ 与输入分量的阶段读出。

![Token-level probes (cascade)](../figures/fig_cascade_token.png)

**`cascade` Token 级探针。** 特征 Token 与 CLS Token 的逐 Token 读出。

`fig_cascade_crossfit.png` 显示跨拟合恢复顺序为 $v$ 早于 $u$、$u$ 早于 $y$（`L2` 时三者原始 `cross-fit` 分别为 $0.499$、$-0.006$、$0.779$，`L7` 达 $0.911$、$0.838$、$0.947$）。`fig_cascade_taskvector.png` 中 $b=0$ 时 baseline 退化为 $y=cd$，加性 baseline 已包含全部可见分量，没有额外的条件均值捷径；验证集选出 $\alpha=0$，测试集改善约 $-0.16\%$。

![Cross-fit (cascade)](../figures/fig_cascade_crossfit.png)

**`cascade` 跨拟合结果。** $v \to u \to y$ 的跨拟合恢复顺序。

![Task-vector steering (cascade)](../figures/fig_cascade_taskvector.png)

**`cascade` Task Vector steering。** 验证集选出 $\alpha=0$，测试集改善位于噪声底内。

`noise`（$y=ab+c+0\cdot n_1+0\cdot n_2$）原序端到端测试集 $R^2$ 为 $0.99863\pm0.00063$，列重排 `[3,1,4,0,2]` 后为 $0.99817\pm0.00066$。对比 `fig_noise_stage.png`、`fig_noise_stage_permuted.png`、`fig_noise_token.png` 与 `fig_noise_token_permuted.png`，零系数特征 $n_1,n_2$ 在 `E0–L7` 的线性可读性接近 $1.000$（`L8/LN` 轻微降至 $0.977\text{–}0.996$），未被线性过滤；同时 `FD` 阶段仍只在 `{a,b}` 共现 Token 上形成 $ab$ 信号。原序下 `FD1` 整层 $ab$ 为 $0.002$（仅 `col3={a,b,n2}` 为 $0.137$），`FD2` 升至 $0.871$；重排后 `FD1` 整层升至 $0.561$（`col1={a,b,n2}` 为 $0.555$，`col4={a,b,fp}` 为 $0.607$），而 `L2` 之后两排列重新收敛（$0.992$ 与 $0.988$）。

![Stage-level probes (noise)](../figures/fig_noise_stage.png)

**`noise` 阶段探针（原序）。** 零系数特征与 $ab$、$y$ 在全部阶段上的线性读出。

![Stage-level probes (noise, permuted input columns)](../figures/fig_noise_stage_permuted.png)

**`noise` 阶段探针（列重排）。** 输入列重排 `[3,1,4,0,2]` 后的阶段读出。

![Token-level probes (noise)](../figures/fig_noise_token.png)

**`noise` Token 级探针（原序）。** 原序列序下各 Token 的逐 Token 读出。

![Token-level probes (noise, permuted input columns)](../figures/fig_noise_token_permuted.png)

**`noise` Token 级探针（列重排）。** 列重排后的逐 Token 读出与 `{a,b}` 共现定位。

`fig_noise_crossfit.png` 与 `fig_noise_taskvector.png` 显示，跨拟合轨迹与基线相近（`L2` $ab$ 为 $0.958$）；steering 验证集选出 $\alpha$ 为 $0$ 或 $0.2$，测试集平均 $+0.301\%$，在 $\alpha=0$ 时各 replicate 本身约有 $\pm 0.9\%$ 波动，落在约 $\pm 1\%$ 噪声底内。

![Cross-fit (noise)](../figures/fig_noise_crossfit.png)

**`noise` 跨拟合结果。** 跨拟合轨迹与基线相近。

![Task-vector steering (noise)](../figures/fig_noise_taskvector.png)

**`noise` Task Vector steering。** 验证集多选出 $\alpha=0$ 或 $0.2$，测试集变化位于噪声底内。

| 公式 | C | 端到端 $R^2$ | $ab$ 或 $u$（FD1 / FD2） | $ab$（CA2 / L2） | L2 跨拟合（$ab$ / $y$） | Task Vector 表现 | 加性 $b=0$ 条件均值捷径 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ab_plus_c` | 4 | `0.99865` | `0.596 / 0.839` | `0.971 / 0.993` | `0.957 / —` | `L0/L2` $\alpha \approx 0.2$，test `+0.12%` | 无（$E[y\mid a,0,c]=c$） |
| `hidden_abs` | 4 | `0.99755` | `0.658 / 0.823` | `0.980 / 0.984` | `0.874 / 0.964` | `L0` $\alpha=1.5\text{–}2$，val $\approx +33\%$，test `+19–29%` | 有：$c - 0.798a$（上限 $\approx 31.8\%$） |
| `hidden_quad` | 4 | `0.97384` | `0.552 / 0.886` | `0.977 / 0.977` | `0.648 / 0.871` | `L0` $\alpha=1\text{–}1.5$，val `+29–35%`，test `+17–19%` | 有：$c + a^2$（上限 `30%`） |
| `context_coeff` | 4 | `0.99829` | `0.589 / 0.868` | `0.977 / 0.995` | 裸 `ab` `0.454`；`αab` `0.785`；`y` `0.856` | `L0/L2/L5` $\alpha=0$，test `-0.24%` | 无（baseline $= \beta c$） |
| `cascade` | 5 | `0.98440` | `u` `-0.019 / 0.411`；`v` `0.483 / 0.704` | `u` `0.953 / 0.916`；`v` `0.976 / 0.958` | `u` `-0.006`，`v` `0.499`，`y` `0.779` | `L0/L2/L5` $\alpha=0$，test `-0.16%` | 无（baseline $= cd$） |
| `noise` | 6 | `0.99863`（重排 `0.99817`） | `0.002 / 0.871`（重排 `0.561 / 0.820`） | `0.960 / 0.992` | `0.958 / 0.976` | `L0` $\alpha=0/0.2$，test `+0.30%`（噪声底内） | 无（baseline $= c$） |

---

## 4. 核心结论

### 4.1 原论文核心结论的复现情况与差异

* **研究目的**：明确本研究在 `TabPFN-3.5-fast` 上对 TTLG（Gupta et al., arXiv:2601.08181）核心结论的复现程度、与原论文侧重点及实验设定的差异，并检验 WCL Appendix G 的均值差 steering 协议在基线与扩展任务上的表现。

* **实验设计**：围绕 TTLG 的组合算术与表征探测思路，在 $y=ab+c$ 上执行 17 阶段逐层线性探针、特征列与 CLS Token 探针、20-fit 4 折分组跨拟合测试；同时按照 WCL Appendix G 的协议，实测乘性输入与 $b=0$ 加性对照（对应 $y=c$）之间的激活均值差 $\delta$ 及其 steering 表现。WCL 原文使用 TabPFN-2.5，本报告将该协议移植到 `TabPFN-3.5-fast` 并扩展到全部六个任务。

* **现象**：在 $y=ab+c$ 上，`E0` 的 $ab$ 线性探针接近 $0$，`FD1` 升至 $0.596$，`FD2` 升至 $0.839$，`CA1/CA2` 升至 $0.929/0.971$，ICL 中后段稳定在 $0.989\text{–}0.995$；早期 `FD1` 信号集中在含 `{a,b}` 的 Token 上，随后在 `CA1–CA2` 向 CLS Token 汇聚；跨拟合在 `FD1–CA2` 因拟合级偏移出现负 $R^2$，至 `L2` 后回升至 $0.957\text{–}0.978$；而在基线及多个无捷径任务上注入均值差 $\delta$ 后，测试集 MSE 改善幅度微弱且位于噪声底内，带隐藏项的任务则出现高达 $29\text{–}35\%$ 的验证集改善。

* **结论**：逐阶段与逐 Token 信号演进、`{a,b}` 共现约束、向 CLS 汇聚趋势以及深层 ICL 跨拟合稳定性较好地印证了 TTLG 关于表征逐步形成与跨上下文子空间对齐的观察。WCL Appendix G 的均值差 δ steering 及条件均值混杂分析由本研究移植到 `TabPFN-3.5-fast` 并扩展至全部六个任务。在无捷径任务上均值差 $\delta$ 注入未带来显著稳定的测试集增益，在隐藏变体上又易受可见特征条件均值影响，因此干预实验需结合条件均值基线进行对照。

### 4.2 跨算术公式的中间量学习机制是否可复现

* **研究目的**：检验单公式 $y=ab+c$ 上观察到的阶段与 Token 演化模式，在隐藏中间量、变系数、多步级联与零系数噪声等不同算术结构中是否具有可复现性。

* **实验设计**：在统一模型配置与探针协议下，对 `ab_plus_c`、`hidden_abs`、`hidden_quad`、`context_coeff`、`cascade` 与 `noise` 共 6 个任务分别开展 20-seed 17 阶段探针与逐 Token 探针评估。

* **现象**：六类任务的端到端测试 $R^2$ 均处于较高水平（`hidden_quad` 为 $0.974$，其余为 $0.984\text{–}0.999$）；各任务 `E0` 处的 $ab$ 线性探针均在 $0$ 附近，`FD1–FD2` 阶段出现 $ab$ 线性可读性且集中于同时含 `{a,b}` 的 Token，`CA1–CA2` 阶段信号从特征 Token 向 8 个 CLS Token 扩散汇聚，ICL 中后段 $ab$ 线性探针稳定在 $0.98\text{–}0.995$。

* **结论**：在多种组合算术结构下，“早期无线性乘积信号 $\rightarrow$ `FD1–FD2` 在 `{a,b}` 共现 Token 形成信号 $\rightarrow$ `CA1–CA2` 向 CLS 汇流 $\rightarrow$ ICL 中后段高且稳定”的表征演进模式具有较强的可复现性。

### 4.3 中间量计算完成的时机

* **研究目的**：考察早期 `FD1` 阶段出现较高线性可读性是否意味着模型在 `FD1` 已普遍完成乘法计算，以及特征数量、Token 分组与输入列排列对早期读出的影响。

* **实验设计**：结合 `C=6` 的 `noise` 任务（含 `perm=[3,1,4,0,2]` 输入列重排对照与修正后的 `torch.roll` 分组语义）以及 `cascade` 任务，对比各层整层探针、单 Token 探针与原始输入线性和二次基线。

* **现象**：在原序 `C=6` 的 `noise` 任务中，`FD1` 整层 $ab$ 探针为 $0.002$（仅 `col3={a,b,n2}` 为 $0.137$），`FD2` 才升至 $0.871$；输入列重排后 `FD1` 整层升至 $0.561$。在 `cascade` 任务中，`FD1` 上 $u=ab$ 为 $-0.019$（至 `FD2` 为 $0.411$），而 $v=u+c$ 在 `E0/FD1` 的 $0.46\text{–}0.483$ 接近只用 $c$ 的线性基线 $0.490$。

* **结论**：`FD1` 阶段出现高读出只适用于部分组合算术任务；早期阶段的可读性受列数、Token 覆盖结构、输入列排列以及目标中既有线性分量的影响，需结合基线对照审慎解读。

### 4.4 多步级联任务中，中间量的形成顺序与独立性

* **研究目的**：刻画三步级联公式 $u=ab,\ v=u+c,\ y=vd$ 中各中间变量与最终输出的线性可解码性变化节奏，以及它们在跨上下文拟合中的恢复顺序与差异。

* **实验设计**：在 `cascade` 上分别训练针对 $u$、$v$ 与 $y$ 的 17 阶段线性探针和 Token 探针，对照原始输入的线性与全二次基线（特别是 $cd$ 子项），并开展 20-fit 4 折分组跨拟合评估。

* **现象**：在 `CA1–CA3` 阶段，$u$ 与 $v$ 的线性探针已达 $0.885\text{–}0.979$，而 $y=vd$ 维持在 $\approx 0.50$ 附近（接近二次基线 $cd$ 子项的 $0.488$），直到 `L1–L2` 才跃升至 $0.839/0.945$。跨拟合恢复先后顺序为 $v$ 最早、其次是 $u$、最后是 $y$（如 `L2` 时三者原始 `cross-fit` 分别为 $0.499$、$-0.006$、$0.779$，`L7` 达 $0.911$、$0.838$、$0.947$）。

* **结论**：多步级联表征在不同计算阶段呈现分步显露特征，`CA` 阶段对 $y$ 的部分线性可读性与 $cd$ 等低阶项相关，完整三步交互在 ICL 早期（`L1–L2`）才在线性探针中显著跃升，且不同目标在不同上下文拟合间的对齐速度各不相同。

### 4.5 上下文系数、噪声特征与 Task Vector 干预的方法学警示

* **研究目的**：分析上下文系数对子空间迁移的影响、零系数噪声特征在内部表示中的保留与过滤情况，以及均值差 $\delta$ steering 在隐藏中间量任务上的评估混杂问题。

* **实验设计**：在 `context_coeff` 中对比裸 $ab$、$\alpha ab$ 与 $y$ 的跨拟合迁移；在 `noise` 中追踪 $n_1,n_2$ 各层线性可读性与列重排前后轨迹；在全部 6 个任务上跑 3-replicate 的均值差 $\delta$ steering 干预，核算加性查询 $b=0$ 下的可见条件均值理论上限并与各对照方向对比。

* **现象**：`context_coeff` 在 `L2` 的跨拟合 $R^2$ 上，裸 $ab$ 为 $0.454$，而 $\alpha ab$ 为 $0.785$、$y$ 为 $0.856$。`noise` 中 $n_1,n_2$ 到 `L7` 的线性探针分数接近 $1.000$，但 `FD` 阶段仍只在 `{a,b}` 共现 Token 上形成 $ab$ 信号，且 `L2` 之后原序与重排轨迹基本一致。steering 实验中仅 `hidden_abs` 与 `hidden_quad` 在验证集出现 $29\text{–}35\%$ 的 MSE 改善，对应加性查询 $b=0$ 下可见特征 $(a,c)$ 的条件期望 $c-0.798a$（理论 MSE 降幅上限约 $31.8\%$）与 $c+a^2$（理论上限 $30\%$），其余四个无捷径任务验证集多选 $\alpha=0$ 或近 $0$，测试集变化位于约 $\pm 1\%$ 噪声底内。

* **结论**：上下文系数主要作用于输出贡献与输出子空间，裸 $ab$ 方向的跨上下文通用性较弱；零系数噪声特征在全层保持清晰的线性可读性，同时通过共现与聚合机制参与有效交互的读出；`hidden_abs` 与 `hidden_quad` 的 steering 改善与加性查询 $b=0$ 下的条件均值捷径高度重叠，后续因果干预需扣除或规避条件均值捷径，才能把增益归因于样本级隐藏中间计算的恢复。

---

## 5. 局限性与后续工作

### 5.1 研究局限

* **线性可解码性与因果机制的区别**：线性探针反映某阶段表征中是否存在线性可提取的信息；前向计算是否因果依赖该方向需要干预实验检验。早期 `E0` 上 MLP 探针可达 $0.975\text{–}0.985$，也说明原始信息可经非线性变换提取。

* **Token 分组移位与单次列重排限制**：特征分组 `torch.roll` 移位 $-(1,2,4)$ 在 `C=4` 时使多数 Token 覆盖 3/4 列且存在重叠，`noise` 仅测试了单一列置换 `perm=[3,1,4,0,2]`，尚需多组置换区分 Token 位置、指纹槽位与内部 shuffle 随机状态的影响。

* **实验设定与统计功效边界**：实验集中在 `TabPFN-3.5-fast`（`n_estimators=1`、`random_state=42`、Fingerprint 开启）与独立标准正态输入；跨拟合采用 4 折分组交叉验证，早期原始 `cross-fit` $R^2$ 受 $\|\mathrm{bias}\|$ 影响较大，高维 Ridge 权重余弦受解空间非唯一性影响；steering 仅 3 个 replicate 且测试集为 256 行（`noise` 在 $\alpha=0$ 下约有 $\pm 0.9\%$ 的 replicate 间波动），同时 `hidden_abs` 与 `hidden_quad` 存在条件均值捷径混杂。

### 5.2 后续工作

* **条件均值无混杂的干预设计**：在 `hidden_abs` 与 `hidden_quad` 中改用 $c-0.798a$ 与 $c+a^2$ 作为解析对照基线，或构造 $E[y|a,0,c]=c$ 的奇函数隐藏任务，分离样本级计算恢复与条件均值偏移。

* **激活修补与电路定位**：在 $X$ 与 $X_{\text{add}}$ 双前向传播下对关键阶段、Token 或 CLS 块实施 activation patching 与消融，检验 `cascade` 在 `L1/L2` 跃升的 $y$ 表征及 `context_coeff` 中 $\alpha$ 调制的承载位置。

* **多置换与任务泛化扩展**：增加输入列置换次数与 `FEATURE_SHIFT_METHOD` 对照，并扩展至更深嵌套公式、不同噪声强度、非高斯/相关特征及真实表格数据集，检验阶段时序与跨拟合恢复规律的适用范围。

---

## 6. 复现实验与产物索引

* **中文实验文档**：[实验文档_从激活恢复ab_改进实验.md](../docs/实验文档_从激活恢复ab_改进实验.md)、[实验文档_从激活恢复ab.md](../docs/实验文档_从激活恢复ab.md)、[实验文档_公式复原.md](../docs/实验文档_公式复原.md)、[实验文档_隐藏抵消_abs.md](../docs/实验文档_隐藏抵消_abs.md)、[实验文档_隐藏抵消_quad.md](../docs/实验文档_隐藏抵消_quad.md)、[实验文档_上下文系数.md](../docs/实验文档_上下文系数.md)、[实验文档_多步级联.md](../docs/实验文档_多步级联.md)、[实验文档_噪声冗余.md](../docs/实验文档_噪声冗余.md)。
* **脚本与结果文件**：[`../experiments/ab_plus_c/`](../experiments/ab_plus_c)（`probe_ab_activation.py`、`probe_ab_v2.py`、`probe_ab_crossfit.py`、`probe_ab_taskvector.py`、`repro_formula.py` 及对应 JSON）与 [`../experiments/`](../experiments) 下的 `hidden_abs`、`hidden_quad`、`context_coeff`、`cascade`、`noise` 五个目录（各含 `experiment_suite.py`、`config.json`、`results_probe.json`、`results_crossfit.json`、`results_taskvector.json`，`noise` 另含 `results_probe_permuted.json`）；模型权重通过环境变量 `TABPFN_MODEL_PATH` 指定（默认 `tabpfn-v3.5-fast-20260909.safetensors`）。
* **架构图与实验图表**：[`fig_model_architecture.png`](../figures/fig_model_architecture.png)（早期详细架构图 [`fig_tabpfn_v3_5_architecture.png`](../figures/fig_tabpfn_v3_5_architecture.png) 保留）、[`fig_probe_ab_layers.png`](../figures/fig_probe_ab_layers.png)、[`fig_ab_v2_stages.png`](../figures/fig_ab_v2_stages.png)、[`fig_ab_v2_token.png`](../figures/fig_ab_v2_token.png)、[`fig_ab_v2_controls.png`](../figures/fig_ab_v2_controls.png)、[`fig_ab_crossfit.png`](../figures/fig_ab_crossfit.png)、[`fig_ab_taskvector.png`](../figures/fig_ab_taskvector.png)，以及各变体对应的 `fig_{hidden_abs,hidden_quad,context_coeff,cascade,noise}_{stage,token,crossfit,taskvector}.png` 与 `fig_noise_{stage_permuted,token_permuted}.png`。
* **英文版本**：[report_en.md](report_en.md)。
