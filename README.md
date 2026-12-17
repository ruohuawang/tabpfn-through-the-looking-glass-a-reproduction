# TabPFN through the Looking Glass: a Reproduction

**Language / 语言:** **English (current)** · [简体中文](README_zh.md)

This repository reproduces and extends the mechanistic interpretability protocol of Gupta et al. (*TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*, arXiv:2601.08181) on **TabPFN-3.5-fast** (`tabpfn==10.3.0`). It contains the baseline task $y=ab+c$ and five mechanism variants:

| Folder | Formula | Focus |
|---|---|---|
| `experiments/ab_plus_c` | $y = ab + c$ | Baseline stages/tokens, complexity controls, cross-fit, task vector |
| `experiments/hidden_abs` | $y = (ab) - \mathrm{sign}(a)\lvert ab\rvert + c$ | Hidden/cancelled intermediate ($f=a\lvert b\rvert$) |
| `experiments/hidden_quad` | $y = (ab)(ab+1) + c$ | Hidden nonlinear intermediate ($f=m(m+1)$, quartic target) |
| `experiments/context_coeff` | $y = \alpha_{\text{ctx}}(ab) + \beta_{\text{ctx}}c$ | Support-set-dependent coefficients; shared vs output subspace |
| `experiments/cascade` | $u=ab,\ v=u+c,\ y=vd$ | Multi-step cascade |
| `experiments/noise` | $y = ab + c + 0\cdot n_1 + 0\cdot n_2$ | Zero-weight noise features + input-column permutation control |

## Reports and Documents

- **Full bilingual reports**: [English](reports/report_en.md) · [中文](reports/report_zh.md)
- **Detailed experiment documents (Chinese)** in [`docs/`](docs/):
  - [Baseline improved](docs/实验文档_从激活恢复ab_改进实验.md) · [Baseline initial](docs/实验文档_从激活恢复ab.md) · [Formula reproduction](docs/实验文档_公式复原.md)
  - [hidden_abs](docs/实验文档_隐藏抵消_abs.md) · [hidden_quad](docs/实验文档_隐藏抵消_quad.md) · [context_coeff](docs/实验文档_上下文系数.md) · [cascade](docs/实验文档_多步级联.md) · [noise](docs/实验文档_噪声冗余.md)
- **Chinese README**: [README_zh.md](README_zh.md)
- **All-English figures** are in [`figures/`](figures/).

## Project Structure

```text
github_upload/
├── README.md                    # English overview (this file; default GitHub landing page)
├── README_zh.md                 # 中文说明
├── requirements.txt             # Python dependencies
├── .gitignore
├── reports/
│   ├── report_en.md             # Full bilingual report (English)
│   └── report_zh.md             # 完整中文综合报告（含全部 28 张图与汇总表）
├── docs/                        # Detailed Chinese experiment notes (8 files)
│   ├── 实验文档_公式复原.md
│   ├── 实验文档_从激活恢复ab.md
│   ├── 实验文档_从激活恢复ab_改进实验.md
│   ├── 实验文档_隐藏抵消_abs.md
│   ├── 实验文档_隐藏抵消_quad.md
│   ├── 实验文档_上下文系数.md
│   ├── 实验文档_多步级联.md
│   └── 实验文档_噪声冗余.md
├── figures/                     # 28 English PNG figures referenced by reports/docs
│   ├── fig_probe_ab_layers.png  # 5-seed baseline stage probes
│   ├── fig_ab_v2_{stages,token,controls}.png
│   ├── fig_ab_{crossfit,taskvector}.png
│   ├── fig_hidden_abs_{stage,token,crossfit,taskvector}.png
│   ├── fig_hidden_quad_{stage,token,crossfit,taskvector}.png
│   ├── fig_context_coeff_{stage,token,crossfit,taskvector}.png
│   ├── fig_cascade_{stage,token,crossfit,taskvector}.png
│   └── fig_noise_{stage,token,stage_permuted,token_permuted,crossfit,taskvector}.png
└── experiments/
    ├── ab_plus_c/               # Baseline y = ab + c
    │   ├── repro_formula.py     # Formula/data-generation parity check
    │   ├── probe_ab_activation.py   # Early 5-seed stage probe (initial baseline)
    │   ├── probe_ab_v2.py       # 20-seed stage/token probes + complexity controls
    │   ├── probe_ab_crossfit.py # 20-fit 4-fold group cross-fit
    │   ├── probe_ab_taskvector.py   # Mean-diff steering, repeated with 3 seed pairs
    │   └── *.json               # Recorded results
    ├── hidden_abs/              # y = (ab) - sign(a)|ab| + c
    ├── hidden_quad/             # y = (ab)(ab+1) + c
    ├── context_coeff/           # y = alpha_ctx*(ab) + beta_ctx*c
    ├── cascade/                 # u = ab, v = u + c, y = v*d
    └── noise/                   # y = ab + c + 0*n1 + 0*n2 (+ permutation control)
        ├── experiment_suite.py  # --probe / --crossfit / --taskvector / --all
        ├── config.json          # Formula, targets, token semantics, plotting config
        ├── results_probe.json
        ├── results_probe_permuted.json   # noise only
        ├── results_crossfit.json
        └── results_taskvector.json
```

Each of the five variant folders (`hidden_abs`, `hidden_quad`, `context_coeff`, `cascade`, `noise`) has the same layout: one self-contained `experiment_suite.py`, one `config.json`, and the recorded `results_probe.json`, `results_crossfit.json`, `results_taskvector.json` (plus `results_probe_permuted.json` for `noise`). All detailed experiment notes in `docs/` use relative links to `../figures/` and `../experiments/`.

## Setup

Python 3.10+ and an NVIDIA GPU (tested on RTX 4060, CUDA) are recommended.

```bash
pip install -r requirements.txt
```

The model checkpoint is **not bundled**. Download it separately (e.g. from the `tabpfn` package's released weights) and point the scripts to it with the environment variable `TABPFN_MODEL_PATH` (default: `tabpfn-v3.5-fast-20260909.safetensors` in the working directory):

```bash
# Linux/macOS
export TABPFN_MODEL_PATH=/path/to/tabpfn-v3.5-fast-20260909.safetensors
# Windows PowerShell
$env:TABPFN_MODEL_PATH="C:\path\to\tabpfn-v3.5-fast-20260909.safetensors"
```

Key experimental setting: `TabPFNRegressor(model_path=..., device="cuda", random_state=42, n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True})`, `FEATURE_SHIFT_METHOD="shuffle"`, raw features i.i.d. $\mathcal N(0,1)$, Fingerprint ON.

## Quick Start

Each formula suite supports selective or complete runs: probes use 20 data seeds, cross-fit uses 20 independent model fits, and the task-vector experiment is repeated with 3 pairs of (model_seed, steering_seed) = (42,43), (43,44), (44,45):

```bash
cd experiments/hidden_abs
python experiment_suite.py --all          # or --probe / --crossfit / --taskvector
```

For `noise`, `--probe` additionally runs the input-column permutation probe and writes `results_probe_permuted.json`.

Baseline scripts (from `experiments/ab_plus_c/`):

```bash
python probe_ab_v2.py --seeds 20 --mlp-seeds 10
python probe_ab_crossfit.py
python probe_ab_taskvector.py
# optional early scripts:
python repro_formula.py
python probe_ab_activation.py
```

Each script writes JSON and local working figures (for example `fig_stage_probe.png`) relative to its own directory; the curated, consistently named English figures in [`figures/`](figures/) are renamed copies of those outputs. Existing `results_*.json` files are the recorded outputs from the local runs; their config metadata may retain the local absolute model path used at run time.

## Key Findings (Summary)

1. **Stage/token patterns recur across formulas**: `E0` linearly carries almost no $ab$; signals emerge at `FD1–FD2` on tokens containing both `{a,b}`, spread from feature tokens to the 8 CLS tokens during `CA1–CA2`, and stabilize at `0.98–0.995` in mid/late ICL layers.
2. **"FD1 completes multiplication" is not general**: in the original-order `C=6` noise task stage-level `FD1` $ab$ is $\approx0$ (only the `{a,b,n2}` token reads 0.137); permuting input columns raises `FD1` to 0.561. Cascade $u$ emerges only at `FD2`, and its `FD1` $v$ readout equals the linear-$c$ baseline ($\approx0.48$).
3. **Cascade and independence**: cascade $y$ stays $\approx0.50$ throughout `CA1–CA3` (matching the raw quadratic $cd$ sub-term) until jumping to 0.84/0.945 at `L1–L2`; cross-fit recovery order is $v\to u\to y$.
4. **Context coefficients modulate an output subspace**: `context_coeff` bare-$ab$ cross-fit transfer at `L2` is only 0.454, versus 0.785 for $\alpha ab$ and 0.856 for $y$ (0.684/0.893/0.923 at `L7`).
5. **Noise is not linearly filtered**: $n_1,n_2$ stay decodable at $R^2\approx1.0$ through `L7`, yet FD still forms $ab$ only on `{a,b}` co-occurrence tokens; end-to-end accuracy and `L2+` representations are permutation-invariant, while early `FD1` trajectories are arrangement-sensitive (single permutation).
6. **Task-vector warning**: mean-diff steering gives large validation gains (29–35%) only for hidden_abs/hidden_quad, where the additive query $b=0$ exposes a conditional-mean shortcut ($c-0.798a$ / $c+a^2$, theoretical ceilings 31.8%/30%). The four shortcut-free tasks select validation $\alpha=0$ or near 0 and show no test gain beyond the $\approx\pm1\%$ numerical/sampling noise floor. Hidden-variant gains cannot be read as sample-specific causal recovery.

## Caveats

- Linear probe decodability is correlational, not causal; an MLP probe at `E0` already reads nonlinear raw information.
- Token grouping in TabPFN-3.5-fast uses cyclic shifts `torch.roll` by $-(1,2,4)$; token $j$ covers internal columns $(j+1,j+2,j+4)\bmod C$, verified by per-feature `E0` probes. For $C=4$ all tasks this coincides with the simple three-column view; for `C=5/6` (cascade/noise) the corrected mapping is used.
- Ridge weight cosine is unreliable in correlated high-dimensional representations; prefer cross-fit $R^2$ with per-fit $\mathrm{corr}^2$ and $\lVert\mathrm{bias}\rVert$.
- Task-vector results come from 3 runs with different (model_seed, steering_seed) pairs—(42,43), (43,44), (44,45)—and 256 test rows per run; the test metric has an inherent $\approx\pm1\%$ noise floor; only one input permutation was tested for noise.
- Results are for one checkpoint (`tabpfn-v3.5-fast-20260909.safetensors`), `n_estimators=1`, independent standard-normal features; they are not directly numerically comparable to the TabPFN-2.5/v2 results in the original papers.

## Citation

If you use this code or these results, please cite the original study:

> Gupta, A., et al. *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations*. arXiv:2601.08181.
