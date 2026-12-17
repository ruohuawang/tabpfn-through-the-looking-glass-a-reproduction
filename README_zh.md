# TabPFN through the Looking Glass: a Reproduction

**语言 / Language:** [English](README.md) · **简体中文（当前）**

本仓库在 **TabPFN-3.5-fast**（`tabpfn==10.3.0`）上复现并扩展 Gupta 等（*TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*, arXiv:2601.08181）的机制探针流程，包含基线任务 $y=ab+c$ 及五个机制变体：

| 目录 | 公式 | 研究重点 |
|---|---|---|
| `experiments/ab_plus_c` | $y = ab + c$ | 基线逐阶段/逐 token 探针、复杂度对照、跨拟合、task vector |
| `experiments/hidden_abs` | $y = (ab) - \mathrm{sign}(a)\lvert ab\rvert + c$ | 隐藏/抵消型中间量（$f=a\lvert b\rvert$） |
| `experiments/hidden_quad` | $y = (ab)(ab+1) + c$ | 隐藏非线性中间量（$f=m(m+1)$，四次目标） |
| `experiments/context_coeff` | $y = \alpha_{\text{ctx}}(ab) + \beta_{\text{ctx}}c$ | 支持集相关系数；共享子空间 vs 输出子空间 |
| `experiments/cascade` | $u=ab,\ v=u+c,\ y=vd$ | 多步级联 |
| `experiments/noise` | $y = ab + c + 0\cdot n_1 + 0\cdot n_2$ | 零权重噪声特征 + 输入列重排对照 |

## 报告与文档

- **中英文综合报告**：[中文](reports/report_zh.md) · [English](reports/report_en.md)
- 详细实验文档（中文）位于 [`docs/`](docs/)：
  - [基线改进版](docs/实验文档_从激活恢复ab_改进实验.md) · [基线初始版](docs/实验文档_从激活恢复ab.md) · [公式复原](docs/实验文档_公式复原.md)
  - [hidden_abs](docs/实验文档_隐藏抵消_abs.md) · [hidden_quad](docs/实验文档_隐藏抵消_quad.md) · [context_coeff](docs/实验文档_上下文系数.md) · [cascade](docs/实验文档_多步级联.md) · [noise](docs/实验文档_噪声冗余.md)
- **英文 README**：[README.md](README.md)
- **全部英文图片**位于 [`figures/`](figures/)。

## 项目结构

```text
github_upload/
├── README.md                    # 英文说明（GitHub 默认首页）
├── README_zh.md                 # 中文说明（本文件）
├── requirements.txt             # Python 依赖
├── .gitignore
├── reports/
│   ├── report_en.md             # 英文综合报告
│   └── report_zh.md             # 中文综合报告（含全部 28 张图与汇总表）
├── docs/                        # 详细中文实验文档（8 篇）
│   ├── 实验文档_公式复原.md
│   ├── 实验文档_从激活恢复ab.md
│   ├── 实验文档_从激活恢复ab_改进实验.md
│   ├── 实验文档_隐藏抵消_abs.md
│   ├── 实验文档_隐藏抵消_quad.md
│   ├── 实验文档_上下文系数.md
│   ├── 实验文档_多步级联.md
│   └── 实验文档_噪声冗余.md
├── figures/                     # 28 张英文 PNG 图片，被报告与文档引用
│   ├── fig_probe_ab_layers.png  # 5-seed 基线阶段探针
│   ├── fig_ab_v2_{stages,token,controls}.png
│   ├── fig_ab_{crossfit,taskvector}.png
│   ├── fig_hidden_abs_{stage,token,crossfit,taskvector}.png
│   ├── fig_hidden_quad_{stage,token,crossfit,taskvector}.png
│   ├── fig_context_coeff_{stage,token,crossfit,taskvector}.png
│   ├── fig_cascade_{stage,token,crossfit,taskvector}.png
│   └── fig_noise_{stage,token,stage_permuted,token_permuted,crossfit,taskvector}.png
└── experiments/
    ├── ab_plus_c/               # 基线 y = ab + c
    │   ├── repro_formula.py     # 公式/数据生成核对
    │   ├── probe_ab_activation.py   # 早期 5-seed 阶段探针（初始基线）
    │   ├── probe_ab_v2.py       # 20-seed 阶段/token 探针与复杂度对照
    │   ├── probe_ab_crossfit.py # 20-fit 4 折分组跨拟合
    │   ├── probe_ab_taskvector.py   # 3 组随机种子下的均值差 steering
    │   └── *.json               # 结果文件
    ├── hidden_abs/              # y = (ab) - sign(a)|ab| + c
    ├── hidden_quad/             # y = (ab)(ab+1) + c
    ├── context_coeff/           # y = alpha_ctx*(ab) + beta_ctx*c
    ├── cascade/                 # u = ab, v = u + c, y = v*d
    └── noise/                   # y = ab + c + 0*n1 + 0*n2（含列重排对照）
        ├── experiment_suite.py  # --probe / --crossfit / --taskvector / --all
        ├── config.json          # 公式、目标量、token 语义与绘图配置
        ├── results_probe.json
        ├── results_probe_permuted.json   # 仅 noise
        ├── results_crossfit.json
        └── results_taskvector.json
```

五个变体目录（`hidden_abs`、`hidden_quad`、`context_coeff`、`cascade`、`noise`）结构一致：一个自包含的 `experiment_suite.py`、一个 `config.json`，以及记录的 `results_probe.json`、`results_crossfit.json`、`results_taskvector.json`（`noise` 另有 `results_probe_permuted.json`）。`docs/` 中所有文档均使用指向 `../figures/` 与 `../experiments/` 的相对链接。

## 环境准备

建议 Python 3.10+ 与 NVIDIA GPU（实测 RTX 4060，CUDA）。

```bash
pip install -r requirements.txt
```

模型权重**未随仓库打包**。请另行下载权重文件（如 `tabpfn` 发布的 `tabpfn-v3.5-fast-20260909.safetensors`），并通过环境变量 `TABPFN_MODEL_PATH` 指定（默认读取当前目录下的 `tabpfn-v3.5-fast-20260909.safetensors`）：

```bash
# Linux/macOS
export TABPFN_MODEL_PATH=/path/to/tabpfn-v3.5-fast-20260909.safetensors
# Windows PowerShell
$env:TABPFN_MODEL_PATH="C:\path\to\tabpfn-v3.5-fast-20260909.safetensors"
```

关键实验设置：`TabPFNRegressor(model_path=..., device="cuda", random_state=42, n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True})`、`FEATURE_SHIFT_METHOD="shuffle"`、原始特征独立服从 $\mathcal N(0,1)$、Fingerprint 开启。

## 快速开始

每个公式目录的套件支持单独或全部运行：探针使用 20 个数据生成种子，跨拟合使用 20 次独立模型拟合，task vector 使用 3 组 (model_seed, steering_seed) 随机种子对 (42,43)、(43,44)、(44,45) 各运行一遍：

```bash
cd experiments/hidden_abs
python experiment_suite.py --all          # 或 --probe / --crossfit / --taskvector
```

`noise` 的 `--probe` 会额外运行输入列重排探针并写出 `results_probe_permuted.json`。

基线脚本（在 `experiments/ab_plus_c/` 下）：

```bash
python probe_ab_v2.py --seeds 20 --mlp-seeds 10
python probe_ab_crossfit.py
python probe_ab_taskvector.py
# 可选早期脚本：
python repro_formula.py
python probe_ab_activation.py
```

各脚本在自身目录下写出 JSON 与本地工作图片（如 `fig_stage_probe.png`）；仓库 [`figures/`](figures/) 中统一命名的英文图片即这些输出的重命名副本。现有 `results_*.json` 为本地运行记录；其 config 元数据可能保留运行时使用的本机模型绝对路径。

## 主要结论（摘要）

1. **跨公式的阶段/token 模式可复现**：`E0` 几乎线性不可读出 $ab$；信号在 `FD1–FD2` 出现且集中在同时含 `{a,b}` 的 token；`CA1–CA2` 期间从特征 token 扩散到 8 个 CLS token；中后段 ICL 稳定在 0.98–0.995。
2. **“FD1 完成乘法”并非普遍结论**：原始列序 `C=6` 噪声任务阶段级 `FD1` $ab\approx0$（仅 `{a,b,n2}` token 为 0.137），输入列重排后 `FD1` 升至 0.561；级联的 $u$ 到 `FD2` 才出现，`FD1` 的 $v$ 读出仅等于线性 $c$ 基线（约 0.48）。
3. **级联与独立性**：级联 $y$ 在 `CA1–CA3` 全程维持约 0.50（等于原始二次 $cd$ 子项），直到 `L1–L2` 才跃升至 0.84/0.945；跨拟合恢复顺序为 $v\to u\to y$。
4. **上下文系数调制输出子空间**：`context_coeff` 在 `L2` 的裸 $ab$ 跨拟合迁移仅 0.454，而实际贡献 $\alpha ab$ 为 0.785、$y$ 为 0.856（`L7` 为 0.684/0.893/0.923）。
5. **噪声未被线性过滤**：$n_1,n_2$ 到 `L7` 线性可解码度仍约 1.0，但 FD 仍只在 `{a,b}` 共现 token 上形成 $ab$；端到端精度与 `L2+` 表示基本满足重排不变性，但早期 `FD1` 轨迹对排列敏感（仅单个排列）。
6. **Task vector 警示**：均值差 steering 仅在 hidden_abs/hidden_quad 上出现大幅验证集增益（29–35%），对应加性查询 $b=0$ 的可见条件均值捷径（$c-0.798a$ / $c+a^2$，理论上限 31.8%/30%）；其余四个无捷径任务验证集选择 $\alpha=0$ 或接近 0，测试集无超过约 ±1% 噪声底的增益。隐藏变体的增益不能解读为样本级因果恢复。

## 注意事项

- 线性探针可解码性是相关性的，不是因果的；`E0` 的 MLP 探针已能读出非线性原始信息。
- TabPFN-3.5-fast 特征分组为 `torch.roll` 移位 $-(1,2,4)$；token $j$ 覆盖内部列 $(j+1,j+2,j+4)\bmod C$，已用逐特征 `E0` 探针验证。$C=4$ 的四个任务与简单三列视角一致；`C=5/6`（cascade/noise）采用修正映射。
- 高维相关表示下 Ridge 权重余弦不可靠，应优先看跨拟合 $R^2$、逐 fit $\mathrm{corr}^2$ 与 $\lVert\mathrm{bias}\rVert$。
- Task vector 结果来自 3 组不同 (model_seed, steering_seed) 随机种子对（(42,43)、(43,44)、(44,45)）各运行一遍，每组 256 条测试行；测试指标固有约 ±1% 噪声底；噪声任务的输入重排只测了一个排列。
- 结果对应单一 checkpoint（`tabpfn-v3.5-fast-20260909.safetensors`）、`n_estimators=1`、独立标准正态特征，数值不可与原文 TabPFN-2.5/v2 结果直接比较。

## 引用

若使用本仓库代码或结果，请引用原文：

> Gupta, A., et al. *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*. arXiv:2601.08181.
