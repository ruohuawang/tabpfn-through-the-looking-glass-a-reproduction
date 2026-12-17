# TabPFN in the Looking Glass: Probing, Cross-Fit, and Task-Vector Reproduction Report on Compositional Arithmetic Tasks

> **Language / 语言:** **English (current)** · [简体中文](report_zh.md) · [README English](../README.md) · [README 中文](../README_zh.md)

## Abstract

In-context learning (ICL) enables tabular foundation models to infer predictive rules from a support set without parameter updates, yet how their internal representations organize intermediate computations remains poorly characterized. Inspired by *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations* (Gupta et al., arXiv:2601.08181), we study six synthetic compositional arithmetic tasks with a unified protocol on `TabPFN-3.5-fast` (`tabpfn==10.3.0`, checkpoint `tabpfn-v3.5-fast-20260909.safetensors`, 8 ICL blocks, `n_estimators=1`, `random_state=42`, Fingerprint ON): the baseline $y=ab+c$, and five mechanism variants—hidden/cancelled intermediates (abs version $y=(ab)-\mathrm{sign}(a)|ab|+c$, quad version $y=(ab)(ab+1)+c$), context-dependent coefficients $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$, multi-step cascade $u=ab,\ v=u+c,\ y=vd$, and $y=ab+c+0\cdot n_1+0\cdot n_2$ with two zero-weight noise features plus an input-column permutation control.

For every task we run 20-seed stage-level linear probes (17 forward nodes) and token-level probes, raw-input linear/full-quadratic baselines, 20-fit 4-fold grouped cross-fitting (within-fit / pooled-within / cross-fit, per-fit $\mathrm{corr}^2$, weight cosine), and mean-diff task-vector / activation steering repeated with 3 pairs of random seeds—`(model_seed, steering_seed) = (42,43), (43,44), (44,45)` (L0/L2/L5/LN, `b=0` additive contrast and random/shuffled/negative controls). Main findings:

1. **Stage and token patterns recur across tasks**: end-to-end prediction is highly accurate (R² $0.984\text{–}0.999$, except heavy-tailed hidden_quad at $0.974$); `E0` linear probes for $ab$ are near zero everywhere; $ab$ signals emerge in `FD1–FD2` and concentrate in tokens containing both `{a,b}`; during `CA1–CA2` the signal spreads from feature tokens to the 8 CLS tokens (`FEAT_all` high, then `CLS_all` catches up/exceeds); in mid/late ICL layers $ab$ stays at $0.98\text{–}0.995$.
2. **Whether an intermediate is "computed first" shows layer-wise differences**: hidden_abs has $f=a|b|$ at `FD1–FD3` ($0.88\text{–}0.90$) above $ab$ ($0.66\text{–}0.82$), and its early $y$ score is explained by linear $c$ and $a$ components; hidden_quad already has high $ab$ and $y$ at `FD1` ($0.552/0.866$); in cascade, the high `E0/FD1` $v$ score is only linear $c$ ($0.46\text{–}0.48$, equals the $c$ linear baseline), $u,v$ appear only at `FD2`, and $y=vd$ stays at $\approx0.50$ through `CA1–CA3` (equal to the raw quadratic $cd$ baseline $0.488$) before jumping at `L1–L2` to $0.839/0.945$; in noise, $n_1,n_2$ stay linearly decodable at 1.000 throughout, so they are not "filtered out", yet $ab$ still forms only on `{a,b}` co-occurrence tokens.
3. **Single-fit decodability ≠ cross-fit stable subspace**: for every task, raw cross-fit R² is mostly negative in `FD1–CA2` (fit-level bias dominates, e.g. hidden_abs FD3 $ab -168.2$, context_coeff CA1 $ab -180.9$, cascade CA1 $u -270.0$) while per-fit $\mathrm{corr}^2$ remains $0.2\text{–}0.9$; recovery is stable only at `L2+`. hidden_quad recovers latest (`L2` $ab$ only $0.648$, `L4` $0.866$, `L7` $0.934$); noise mirrors the baseline (`L2` $ab$ $0.958$ vs $0.957$).
4. **Context coefficients modulate the output subspace rather than a shared bare-$ab$ subspace**: for context_coeff, bare $ab$ cross-fit transfer at `L2` is only $0.454$, whereas the actual contribution $\alpha ab$ reaches $0.785$ and $y$ reaches $0.856$ (at `L7`: $0.684/0.893/0.923$). Within one fit $\alpha$ is constant, so a linear probe cannot distinguish $ab$ from $\alpha ab$; cross-fit and token/crossfit analyses are needed to see that the coefficient is applied on the output direction.
5. **Key task-vector warning—large validation gains on hidden variants are conditional-mean confounds**: injecting the mean-diff direction into hidden_abs/hidden_quad yields val MSE gains of $29\text{–}35\%$ and test gains around $+18\text{–}29\%$, with cosine stability $\ge0.988$. However, after the additive query sets $b=0$, for independent $b\sim N(0,1)$ we have $E[y|a,c]=c-0.798a$ (hidden_abs, theoretical ceiling $\approx31.8\%$) and $c+a^2$ (hidden_quad, ceiling $30\%$): the visible $a$ alone suffices to reach that magnitude. Conversely, tasks without an additive conditional-mean shortcut—baseline `ab+c`, context_coeff, cascade, noise—select $\alpha=0$ (or $0.2$) on validation, with test gains around zero or negative ($+0.1\%$ to $-0.5\%$, within the $\approx\pm1\%$ numerical/sampling noise floor observed at $\alpha=0$). Hidden-variant steering gains therefore cannot be read as sample-specific causal recovery.
6. **Methodological corrections**: TabPFN-3.5-fast groups feature tokens via `torch.roll` shifts $-(1,2,4)$; token $j$ actually covers internal columns $(j+1,j+2,j+4)\bmod C$, not three consecutive columns. For `C=4` the two views coincide, but `C=5/6` (cascade/noise) early-token semantics require the corrected grouping (verified by per-feature `E0` probes). The input-column permutation control shows end-to-end accuracy and `L2+` readouts are essentially unchanged, whereas early `FD1` trajectories are arrangement-sensitive (noise original FD1 $ab$ $0.002$ vs permuted $0.561$; the same raw set `{a,b,n2}` reads $0.137$ vs $0.555$).

---

## 1. Introduction

Tabular foundation models match or exceed gradient-boosted trees on small/medium structured data through in-context inference, but their internal computation on compositional arithmetic tasks remains opaque. The framework of Gupta et al. suggests that early layers expose an intermediate product $a\cdot b$ to linear probes, token probes reveal an `{a,b}` co-occurrence constraint, and cross-fitting separates fit-specific coordinate alignment from cross-support invariant task subspaces. This work completes the task-vector study for the baseline $y=ab+c$ and builds one directory per requested mechanism variant, running the same protocol to answer:

- When an intermediate is hidden, cancelled, quadratic, or part of a cascade, at which stage and on which tokens do intermediate/final quantities appear, and can they be decoupled from the final output?
- When coefficients vary with context (support set), does the model share one $ab$ linear subspace or mainly modulate the output contribution $\alpha ab+\beta c$?
- With zero-weight noise features, does FD filter noise or get diluted? Are the conclusions invariant to input-column rearrangement?
- Does mean-diff activation steering provide genuine causal evidence, or is it contaminated by an additive-query conditional-mean shortcut?

Section 2 gives the unified protocol and formulas; Section 3 reports per-formula results and a cross-formula synthesis; Section 4 discusses boundaries, limitations, and future work; Section 5 indexes artifacts.

---

## 2. Methodology and Experimental Design

### 2.1 Data, Model, and Six Formulas

All experiments use `TabPFNRegressor(model_path=..., device="cuda", random_state=42, n_estimators=1, inference_config={"FINGERPRINT_FEATURE": True})` and `FEATURE_SHIFT_METHOD="shuffle"` on an RTX 4060. Raw variables $a,b,c$ (plus task-specific extras) are $\stackrel{\text{i.i.d.}}{\sim}\mathcal N(0,1)$:

| ID | Folder / ID | Formula | Variables / C | Probe targets |
|---|---|---|---|---|
| 0 | `ab_plus_c` | $y=ab+c$ | 3 / 4 | `ab`, `y`, `a,b,c` |
| 1 | `hidden_abs` | $y=(ab)-\mathrm{sign}(a)\lvert ab\rvert+c=a(b-\lvert b\rvert)+c$ | 3 / 4 | `ab`, `f=a\|b\|`, `y`, `a,b,c` |
| 2 | `hidden_quad` | $y=(ab)(ab+1)+c=m(m+1)+c$ | 3 / 4 | `ab`, `f=m(m+1)`, `y`, `a,b,c` |
| 3 | `context_coeff` | $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$ | 3 / 4 | `ab`, `alpha_ab`, `y`, `c`, `a,b` |
| 4 | `cascade` | $u=ab,\ v=u+c,\ y=vd$ | 4 / 5 | `u`, `v`, `y`, `a,b,c,d` |
| 5 | `noise` | $y=ab+c+0\cdot n_1+0\cdot n_2$ | 5 / 6 | `ab`, `y`, `c,n1,n2,a,b`; plus input-column permutation control |

Here `C = number of variables + 1` (including the fingerprint fp). Details:

- **hidden_abs**: $y=c$ for $b>0$, $y=2ab+c$ for $b<0$, $y=c$ for $b=0$; hidden intermediate $f=\mathrm{sign}(a)|ab|=a|b|$ and $ab$ are both probed.
- **hidden_quad**: with $m=ab$, $f=m(m+1)=m^2+m$, $y=f+c$; the target contains the quartic $a^2b^2$, is heavy-tailed, and has large variance.
- **context_coeff**: each seed/fit draws via `default_rng(7000+seed)` $\alpha_{\text{ctx}}=(\pm)\,\mathrm{Uniform}(0.5,2.0)$ and $\beta_{\text{ctx}}=(\pm)\,\mathrm{Uniform}(0.4,1.6)$; all context/query rows of a fit share this pair, and different fits have different coefficients (so context dependence is across support sets, not across samples).
- **cascade**: $v=u+c$, $y=vd$; $y$ is a cubic interaction in $(a,b,c,d)$. The raw full-quadratic baseline can only cover the $cd$ sub-term (theoretical correlation $\approx0.49$, measured $0.488$).
- **noise**: $n_1,n_2$ have true coefficient 0; an input-column permutation control `perm=[3,1,4,0,2]` changes the model input columns to $[n_1,b,n_2,a,c]$ while targets remain defined on canonical variables. Only stage/token probes are repeated under permutation (no crossfit/taskvector).

### 2.2 Forward Stages, Probing Protocol, and Token Semantics

Forward hooks capture 17 stages: `E0` (`x_embed`), `FD1–FD3` (`feature_distribution_embedder.layers[0..2]`), `CA1–CA2` (`column_aggregator.blocks[0..1]`, 8 CLS + $C$ feature tokens), `CA3` (`column_aggregator.out_ln`, 8 CLS), `L0` (`icl_blocks[0]` input), `L1–L8` (8 ICL block outputs), and `LN` (`output_norm`). Shapes are $(R,C,128)$ for E0/FD, $(R,8+C,128)$ for CA1/CA2, $(R,8,128)$ for CA3, and $(R,1024)$ for L0–LN.

Main probe protocol (same for all formula suites; baseline also retains earlier 5-seed scripts): 20 DGP seeds (0–19), $N_{\text{context}}=512$, $N_{\text{query}}=2048$; queries are split 75/25 by `default_rng(5000+seed)` into 1536 probe-train / 512 probe-test; train features are centered and scaled by global RMS before applying to test; a single SVD computes closed-form LOOCV over $\alpha\in\text{logspace}(-5,4,19)$ to choose Ridge $\alpha$, then test R² is reported. The shuffled control permutes the primary target rows using `default_rng(9000+seed)`. Raw baselines fit OLS on raw columns (linear and full quadratic with squares and pairwise products) on the same query split.

**Token-semantics correction (important)**: TabPFN-3.5-fast feature grouping is equivalent to shifts $-(2^i)$ ($i=0,1,2$) on the internal column order, so token $j$ covers internal columns $(j+1,j+2,j+4)\bmod C$, not three consecutive columns. For $C=4$ (baseline, hidden_abs/quad, context_coeff) both interpretations give the same sets; verified labels are:

| Formula | Original-order token semantics |
|---|---|
| $C=4$ four tasks | `col0=a+c+fp`, `col1=a+b+c`, `col2=a+b+fp`, `col3=b+c+fp` |
| cascade (original) | `col0=b+c+d`, `col1=a+c+fp`, `col2=a+b+d`, `col3=b+c+fp`, `col4=a+d+fp` |
| noise (original) | `col0=a+n1+n2`, `col1=b+c+n1`, `col2=c+n2+fp`, `col3=a+b+n2`, `col4=b+n1+fp`, `col5=a+c+fp` |
| noise (permuted) | `col0=a+c+n1`, `col1=a+b+n2`, `col2=c+n2+fp`, `col3=b+c+n1`, `col4=a+b+fp`, `col5=n1+n2+fp` |

These labels were verified with per-feature `E0` linear probes (for example, the linear signal of $y$ or $v$ appears only on tokens truly containing $c$) and are used in all token tables and figures.

### 2.3 Cross-Fit and Task-Vector Protocols

**Cross-fit**: 20 independent fits (DGP seeds 100–119, `N_QUERY=2048`), 4-fold grouped CV (`group_seed=4242`). Each fold trains a linear probe on rows from 15 fits and evaluates on unseen fits (`cross-fit`) and on in-distribution new rows (`pooled-within`), compared with single-fit 75/25 `within-fit` test; we also report per-fit prediction $\mathrm{corr}^2$, fit-level bias $\|\mathrm{bias}\|$, and raw-space Ridge weight cosine across fits. For context_coeff, each of the 20 fits has its own $(\alpha,\beta)$.

**Task vector / activation steering (Gupta 2026 Appendix G style)**: we run the experiment three times with different random seeds: `(model_seed, steering_seed) = (42,43)`, `(43,44)`, and `(44,45)`; independent fit data have 2000 rows (1600 context), and the steering batch has 1024 rows split 512 train / 256 val / 256 test. We contrast the multiplicative batch $X$ with the additive batch $X_{\text{add}}$ ($b=0$, other features unchanged): `target_y = y(X)`, `baseline_y = y(X_add)`. On train, $\delta=\mathrm{mean}_i h(X_i)-\mathrm{mean}_i h(X_{\text{add},i})$. For query rows only, $\alpha\delta$ is injected at a site for $\alpha\in\{0,0.1,0.2,0.5,1,1.5,2,3,5,10\}$; $\alpha$ is selected on val by maximal MSE improvement, and test reports MSE improvement percentage `mse_impr=100*(baseline_mse-steered_mse)/baseline_mse` and per-sample recovery `recovery=mean((steered_y-baseline_y)/(target_y-baseline_y))` over $|\mathrm{gap}|>10^{-6}$ (also for `gap>0.2`). Sites are `L0` (input residual to `icl_blocks[0]`, 1024-d), `L2`, `L5` (block outputs), and `LN` (`output_norm` output). Controls use a same-norm random direction, row-shuffled $\delta$, and the negative $-\delta$. Geometry metrics are train–val cosine of $\delta$, $\|\delta\|$, median per-sample difference norm `psm_med`, and collapse ratio `psm_med/||δ||`.

---

## 3. Results and Analysis

### 3.1 Baseline: $y=ab+c$ (Stages, Tokens, Controls, Cross-Fit, Task Vector)

End-to-end test R² is $0.99865\pm0.00105$, MSE $0.00265\pm0.00205$.

![5-seed baseline stage probes](../figures/fig_probe_ab_layers.png)

![20-seed stage-level linear probes and fingerprint ablation](../figures/fig_ab_v2_stages.png)

| Stage | $ab$ R² | $ab$ median | $z$ R² | `shuffled` |
|---|---|---|---|---|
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

The trajectory has three phases: linear $ab$ is zero at `E0`; `E0→FD1` is the largest jump ($+0.6079$, 95% CI $[+0.5755,+0.6402]$, $t=39.31$, $p=1.15\times10^{-19}$, 20/20 positive), `FD1→FD2` adds $+0.2429$ ($t=17.19$), and `FD2→FD3` is non-significant ($+0.0032$, $p=0.461$); `CA1/CA2` reach $0.929/0.971$, and `L1–L7` saturate at $0.989\text{–}0.995$.

![Token-level probes and column-aggregator subsets (ab+c)](../figures/fig_ab_v2_token.png)

Token probes (`col0={a,c,fp}`, `col1={a,b,c}`, `col2={a,b,fp}`, `col3={b,c,fp}`): `E0` is zero on all columns; at `FD1` only `{a,b}` co-occurrence tokens `col1/col2` are significant, and `col2` (with fp, no $c$) at $0.585$ far exceeds `col1` at $0.079$; at `FD2/FD3` both reach $0.73\text{–}0.77$; at `CA1` all four feature tokens carry signal, with `FEAT_all` $0.918\pm0.068$ > `CLS_all` $0.785\pm0.036$, and by `CA2` `CLS_all` rises to $0.965\pm0.023$, matching `FEAT_all` $0.922\pm0.047$ and all-token $0.971\pm0.013$—a distributed feature-to-CLS convergence.

![Probe complexity, subspace controls, raw baselines, and fingerprint ablation](../figures/fig_ab_v2_controls.png)

Control experiments (Fig. 4) yield three methodological points: (i) at `CA1/CA2` the flattened dimension 1536 equals the training row count, and unregularized OLS severely overfits ($R^2\approx-53.43/-210.70$), whereas LOOCV Ridge and weakly regularized Ridge ($10^{-2}$) are stable; (ii) a 2-hidden MLP probe at `E0` already reaches $0.975\text{–}0.985$ on `{a,b}` tokens, showing early availability of nonlinear raw information rather than computed products; (iii) at `FD1`, `PCA-128` drops to $\approx0$, `PCA-256` is $0.419$, and `RP-256` is $0.369\pm0.034$, all below full-dim Ridge $0.596$, showing early directions spread over non-leading subspaces, while `L2/L7` keep `PCA-128` at $0.977/0.989$. With fingerprint OFF ($C=4\to3$), end-to-end R² stays $0.99876\pm0.00079$, but token coverage structure also changes, so this is descriptive only; the `FD1` fingerprint-OFF mean is distorted by a single extreme point at seed 0 ($R^2=-3.639$, about 89% of test SSE), giving mean $0.228\pm0.921$ and median $0.443$.

![4-fold group cross-fit results for ab+c](../figures/fig_ab_crossfit.png)

| Stage | within-fit | pooled-within | cross-fit | cross per-fit $\mathrm{corr}^2$ | mean $\|\mathrm{bias}\|$ |
|---|---|---|---|---|---|
| FD1 | $0.581\pm0.076$ | $0.492\pm0.009$ | $-2.283\pm0.826$ | $0.399\pm0.020$ | 1.37 |
| FD2 | $0.852\pm0.044$ | $0.708\pm0.006$ | $-0.145\pm0.435$ | $0.603\pm0.022$ | 0.60 |
| FD3 | $0.856\pm0.036$ | $0.700\pm0.004$ | $-56.026\pm33.039$ | $0.556\pm0.048$ | 6.34 |
| CA1 | $0.946\pm0.020$ | $0.869\pm0.004$ | $-39.656\pm27.906$ | $0.599\pm0.024$ | 5.36 |
| CA2 | $0.971\pm0.014$ | $0.959\pm0.001$ | $-1.293\pm1.111$ | $0.701\pm0.013$ | 1.13 |
| CA3 | $0.961\pm0.022$ | $0.921\pm0.004$ | $0.467\pm0.203$ | $0.777\pm0.024$ | 0.45 |
| L2 | $0.993\pm0.007$ | $0.988\pm0.002$ | $0.957\pm0.004$ | $0.974\pm0.005$ | 0.10 |
| L4 | $0.992\pm0.008$ | $0.988\pm0.001$ | $0.970\pm0.007$ | $0.982\pm0.003$ | 0.08 |
| L7 | $0.994\pm0.007$ | $0.991\pm0.001$ | $0.978\pm0.007$ | $0.987\pm0.002$ | 0.06 |
| LN | $0.983\pm0.012$ | $0.979\pm0.002$ | $0.966\pm0.009$ | $0.974\pm0.005$ | 0.06 |

Early negative cross-fit R² is driven by fit-level bias/scale, while per-fit $\mathrm{corr}^2$ remains $0.399\text{–}0.777$; from `L2` raw R² reaches $0.957\text{–}0.978$ with per-fit $\mathrm{corr}^2$ $0.974\text{–}0.987$ and bias $0.06\text{–}0.10$.

**Baseline task vector** (expanded from the earlier 5-seed pilot to the same protocol with 3 random-seed pairs): full test R² $0.99963\pm0.00012$; additive prediction MSE to control target $c$ is $0.00017\pm0.00009$; geometry L0 cosine $0.993$, $\|\delta\|=14.88$, collapse $2.20$; L2 $0.989/16.95/2.10$; L5 $0.976/19.10/2.58$; LN $0.870/0.74/6.47$. Validation-selected $\alpha$: L0 $[0.2,0,0]$, L2 $[0.2,0,0]$, L5 $[1,0,0]$, LN $[0.5,0,0]$; test MSE improvement L0 $+0.116\pm0.178\%$, L2 $+0.124\pm0.176\%$, L5 $+0.161\pm0.181\%$, LN $+0.126\pm0.176\%$, with slightly negative recoveries ($-0.083$ to $-0.138$); L0 controls random $+0.690\pm0.563\%$, shuffled $+0.184\pm0.739\%$, negative $-1.168\pm2.270\%$. Mean-diff injection thus yields no generalizable gain on $ab+c$, and the tiny prediction-baseline discrepancy at $\alpha=0$ already explains this scale.

![Task-vector steering for ab+c](../figures/fig_ab_taskvector.png)

### 3.2 Hidden/Cancelled Intermediate (abs): $y=(ab)-\mathrm{sign}(a)|ab|+c$

Equivalently $f=\mathrm{sign}(a)|ab|=a|b|$, $y=ab-f+c=a(b-|b|)+c$; $y=c$ for $b>0$ and $y=2ab+c$ for $b<0$. End-to-end test R² $0.99755\pm0.00158$, MSE $0.00754\pm0.00527$.

![Stage-level probes (hidden_abs)](../figures/fig_hidden_abs_stage.png)

| Stage | $ab$ | $f=a\|b\|$ | $y$ |
|---|---|---|---|
| E0 | $-0.031\pm0.052$ | $0.624\pm0.038$ | $0.549\pm0.048$ |
| FD1 | $0.658\pm0.084$ | $0.898\pm0.022$ | $0.853\pm0.031$ |
| FD2 | $0.823\pm0.080$ | $0.899\pm0.032$ | $0.908\pm0.039$ |
| FD3 | $0.788\pm0.084$ | $0.882\pm0.041$ | $0.896\pm0.028$ |
| CA1 | $0.973\pm0.011$ | $0.949\pm0.018$ | $0.978\pm0.008$ |
| CA2 | $0.980\pm0.011$ | $0.988\pm0.005$ | $0.991\pm0.004$ |
| L2 | $0.984\pm0.010$ | $0.984\pm0.006$ | $0.994\pm0.004$ |
| L7 | $0.980\pm0.008$ | $0.982\pm0.005$ | $0.995\pm0.004$ |
| LN | $0.936\pm0.016$ | $0.944\pm0.013$ | $0.985\pm0.013$ |

Auxiliary targets $a,b,c$ are linearly decodable at about $1.000$ throughout (only L8/LN slightly lower at $0.993\text{–}0.996$). Raw baselines: `ab` linear $-0.010$ / quadratic $1.000$; $f$ linear $0.638\pm0.026$ / quadratic $0.628\pm0.028$; $y$ linear $0.560\pm0.033$ / quadratic $0.875\pm0.017$. At `E0`, $f/y$ are already $0.62/0.55$, close to raw linear baselines and explained by linear $c$ and $a$ components; at `FD1–FD3` we see $f$ ($0.88\text{–}0.90$) > $y$ ($0.85\text{–}0.91$) > $ab$ ($0.66\text{–}0.82$); from `CA1` all three converge to $0.95\text{–}0.99$. Early linear decodability of $ab$ and $y$ is thus clearly decoupled, but a high early $y$ does not mean the model computed $y$ first, and `FD1` $ab$ does not mean "FD1 completes multiplication".

![Token-level probes (hidden_abs)](../figures/fig_hidden_abs_token.png)

Token level: at `FD1`, $ab$ is positive only on `col2={a,b,fp}` ($0.616\pm0.060$) and `col1={a,b,c}` ($0.317\pm0.124$), while `col0/col3` $\approx0$; at `FD2/FD3` they are $0.734/0.657$ and $0.528/0.517$. $y$ is higher on the $c$-bearing `col1` (`FD1–FD3` $0.667\to0.805\to0.820$), `col2` is only $0.45\text{–}0.49$, and `E0` $y$ is already $0.53\text{–}0.54$ on $c$-bearing `col0/col1`; at `CA1`, `col1` $ab/y=0.865/0.931$, CLS single tokens $0.699\text{–}0.809$ (`CA2` CLS range $0.699\text{–}0.890$). The aggregator gives `CA1` `CLS_all` $0.975$ > `FEAT_all` $0.906$; `CA2` $0.981$ vs $0.923$; `CA3` $0.962$.

![Cross-fit results (hidden_abs)](../figures/fig_hidden_abs_crossfit.png)

Cross-fit ($ab$ / $y$): `FD1` raw $-1.103$ / $0.141$ (per-fit $\mathrm{corr}^2$ $0.462$ / $0.731$); `FD2` $-1.061$ / $-0.080$; `FD3` $-168.2$ / $-156.8$ (per-fit $0.312$ / $0.619$); `CA1` $-1.682$ / $-1.340$ (per-fit $0.871$ / $0.872$); `CA2` turns positive $0.476$ / $0.635$ (per-fit $0.847$ / $0.938$); `CA3` $0.623$ / $0.843$; `L2` $0.874$ / $0.964$ (per-fit $0.935$ / $0.983$); `L4` $0.931$ / $0.977$; `L7` $0.934$ / $0.984$; `LN` $0.885$ / $0.976$. Early per-fit $\mathrm{corr}^2$ of $y$ always exceeds $ab$; weight cosines stay at $0.25\text{–}0.51$.

Task vector: full test R² $0.999$; additive prediction MSE to $c$ is $0.001$; MSE to full target $1.672\pm0.093$ (gap $1.712\pm0.101$). Geometry is in the table below; mean-diff direction cosine is $\ge0.988$ at L0–L5. Injection yields large val/test gains: L0 val $\alpha=[1.5,2,2]$, test MSE $+28.95\pm3.77\%$, recovery $2.553\pm1.538$ (gap>0.2: $0.722\pm0.086$); L2 $[2,3,3]$, $+22.25\pm4.29\%$; L5 $[3,3,3]$, $+18.71\pm3.92\%$; LN $[1.5,0,0]$, only $+2.44\pm0.34\%$. L0 controls: random selects large $\alpha$ $[10,5,5]$ and gains $+15.51\pm8.55\%$; shuffled $[10,5,10]$ gains $+20.03\pm6.70\%$; negative $[0,0,0]$ gains $+2.33\pm0.32\%$ (the $\alpha=0$ baseline discrepancy).

| Site | train–val cosine | $\|\delta\|$ | median per-sample diff | collapse |
|---|---|---|---|---|
| L0 | $0.995\pm0.005$ | $15.00\pm1.32$ | $25.16\pm3.33$ | $1.67\pm0.07$ |
| L2 | $0.993\pm0.005$ | $16.71\pm1.74$ | $32.10\pm3.56$ | $1.92\pm0.05$ |
| L5 | $0.988\pm0.005$ | $18.30\pm1.71$ | $36.89\pm4.38$ | $2.01\pm0.05$ |
| LN | $0.986\pm0.002$ | $1.64\pm0.10$ | $3.21\pm0.12$ | $1.96\pm0.13$ |

![Task-vector steering (hidden_abs)](../figures/fig_hidden_abs_taskvector.png)

**Confound interpretation**: the additive query sets $b=0$, so visible features are only $(a,0,c)$, whereas `target_y` uses the original $b$. For independent $b\sim N(0,1)$, the optimal conditional mean is $E[y|a,c]=c+aE[b-|b|]=c-0.798a$ (since $E|b|=\sqrt{2/\pi}\approx0.798$); using only the visible $a$ can reduce MSE by at most $0.798^2/E[(b-|b|)^2]=0.637/2\approx31.8\%$. Steering val gains at L0–L5 ($29\text{–}33\%$) sit near this ceiling, and random/shuffled controls with large $\alpha$ also gain $15\text{–}20\%$, showing they likewise shift predictions toward $c-0.798a$. These large gains therefore **cannot** be interpreted as recovery of the sample-specific hidden intermediate $a(b-|b|)$.

### 3.3 Hidden/Cancelled Intermediate (quad): $y=(ab)(ab+1)+c$

With $m=ab$, $f=m(m+1)=m^2+m$, $y=f+c$; the target contains the quartic $a^2b^2$ and is heavy-tailed. End-to-end test R² $0.97384\pm0.01798$, MSE $0.30854\pm0.27598$.

![Stage-level probes (hidden_quad)](../figures/fig_hidden_quad_stage.png)

| Stage | $ab$ | $f=m(m+1)$ | $y$ |
|---|---|---|---|
| E0 | $-0.031\pm0.052$ | $0.213\pm0.466$ (median $0.298$) | $0.313\pm0.381$ (median $0.409$) |
| FD1 | $0.552\pm0.138$ | $0.848\pm0.073$ | $0.866\pm0.066$ |
| FD2 | $0.886\pm0.050$ | $0.862\pm0.074$ | $0.877\pm0.069$ |
| FD3 | $0.895\pm0.054$ | $0.874\pm0.073$ | $0.888\pm0.068$ |
| CA1 | $0.957\pm0.017$ | $0.929\pm0.063$ | $0.937\pm0.056$ |
| CA2 | $0.977\pm0.010$ | $0.960\pm0.035$ | $0.964\pm0.032$ |
| L2 | $0.977\pm0.013$ | $0.963\pm0.033$ | $0.967\pm0.030$ |
| L7 | $0.984\pm0.010$ | $0.967\pm0.037$ | $0.970\pm0.035$ |
| LN | $0.964\pm0.022$ | $0.934\pm0.072$ | $0.941\pm0.068$ |

`E0` $f/y$ means are high but variances are huge (some seeds extrapolate negatively because LOOCV picks small $\alpha$; minima $-1.71/-1.25$; medians are more robust). Raw linear baselines are only $-0.015$ for $f$ and $0.105\pm0.042$ for $y$, so `E0` $f/y$ signals mainly come from local raw information read out nonlinearly, not stable linear representations. `FD1` already shows strong $f/y$ ($0.848/0.866$; $ab$ $0.552$), and `FD2–FD3` $ab$ slightly exceeds $f/y$; in `CA`/ICL, $ab$ is $0.96\text{–}0.98$ and $y$ $0.95\text{–}0.97$. Raw full-quadratic baselines: `ab` $1.000$, $f$ $0.502\pm0.098$, $y$ $0.562\pm0.078$—the quartic $a^2b^2$ is outside the input quadratic family, yet the model still fits with R² $0.974$.

![Token-level probes (hidden_quad)](../figures/fig_hidden_quad_token.png)

Token level: `FD1` $ab$ is still `col2` ($0.582$) $\gg$ `col1` ($0.147$), with `col0/col3` $\approx0$; at `FD2/FD3` both are high (`col1` $0.821/0.859$, `col2` $0.779/0.725$). $y$ already appears on `col1/col2` at `FD1` ($0.678/0.707$) because $y=f+c$ contains $c$; `E0` $y$ is only $0.24\text{–}0.39$ with no stable linear signal. At `CA1`, `col0/col1` $ab$ are high ($0.856/0.888$; `col0={a,c,fp}` lacks $b$ yet reads $ab$ via cross-column mixing), with `FEAT_all` $0.955\pm0.017$ far above `CLS_all` $0.719\pm0.047$; at `CA2` `CLS_all` reaches $0.972\pm0.012$ and `FEAT_all` $0.938\pm0.028$; `CA3` $0.958\pm0.015$. This continues the feature-to-CLS convergence, but `CA1` is no longer constrained by `{a,b}` co-occurrence.

![Cross-fit (hidden_quad)](../figures/fig_hidden_quad_crossfit.png)

Cross-fit ($ab$ / $y$): `FD1` raw $-1.682$ / $0.562$ (per-fit $0.404$ / $0.849$; weight cosine $0.493$ / $0.402$); `FD2` $-0.989$ / $0.148$ (per-fit $0.619$ / $0.755$); `FD3` $-32.74$ / $-110.8$ (per-fit $0.574$ / $0.728$); `CA1` $-43.38$ / $-6.81$ (per-fit $0.604$ / $0.761$); `CA2` $-1.361$ / $0.011$ (per-fit $0.759$ / $0.852$); `CA3` $0.563$ / $0.627$; `L2` $0.648$ / $0.871$ (per-fit $0.904$ / $0.945$); `L4` $0.866$ / $0.925$; `L7` $0.934$ / $0.958$; `LN` $0.904$ / $0.950$. Recovery is later than baseline/abs—`L2` $ab$ only $0.648$; $y$ transfers better than $ab$ at every stage (linear $c$ component); weight cosine $0.18\text{–}0.49$.

Task vector: full test R² $0.998$; additive prediction MSE to $c$ $0.000$; MSE to full target $6.552\pm2.458$ (gap $6.555\pm2.457$). Mean-diff geometry: L0 cosine $0.994$, $\|\delta\|=19.47$, collapse $1.81$; L2 $0.995/22.02/1.71$; L5 $0.994/27.40/1.58$; LN $0.982/1.21/2.40$. Steering: L0 val $\alpha=[1,1,1.5]$, val MSE $+34.54\pm5.77\%$, test $+18.50\pm10.89\%$, recovery $-1.489\pm1.978$ (gap>0.2: $0.270\pm0.381$); L2 val $+33.52\pm1.26\%$ / test $+18.84\pm15.65\%$; L5 val $+29.21\pm2.71\%$ / test $+17.37\pm13.13\%$; LN val $+0.30\%$ / test $+0.66\%$. L0 controls: random $\alpha=[0,10,10]$ $+9.71\pm16.42\%$, shuffled $[5,5,10]$ $+0.81\pm21.39\%$, negative $[0,0,0]$ $+0.06\pm0.04\%$. For L0, the three runs—seed pairs (42,43), (43,44), (44,45)—have val/test MSE gains: (42,43) $+32.3/+7.3\%$, (43,44) $+30.3/+29.1\%$, (44,45) $+41.1/+19.1\%$—val is stable but test variance is large, and mean test recovery is negative (per-sample ratios unstable under heavy-tailed gaps).

![Task-vector steering (hidden_quad)](../figures/fig_hidden_quad_taskvector.png)

The same confound as abs: additive queries expose $(a,0,c)$, and $E[y|a,c]=c+a^2E[b^2]+aE[b]=c+a^2$. For $y=c+a^2(b^2-1)+ab$, variance is $E[(a^2b^2+ab)^2]=E[a^4]E[b^4]+E[a^2]E[b^2]=9+1=10$, while the residual with $c+a^2$ alone has $E[(a^2(b^2-1)+ab)^2]=2E[a^4]+1=7$, giving a theoretical MSE reduction $(10-7)/10=30\%$. Steering val gains ($29\text{–}35\%$) exactly match this ceiling, and for the (42,43) run the analytic optimum $c+a^2$ gives val $+31.1\%$ but test $-1.6\%$, showing the test mean $+18\%$ is high-variance and inseparable from the conditional-mean confound.

### 3.4 Context-Dependent Coefficients: $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$

Each fit has fixed but fit-varying $(\alpha,\beta)$; the 20 probe seeds draw coefficients from an independent RNG. End-to-end test R² $0.99829\pm0.00146$, MSE $0.00522\pm0.00383$.

![Stage-level probes (context_coeff)](../figures/fig_context_coeff_stage.png)

| Stage | $ab$ | $\alpha ab$ | $y$ |
|---|---|---|---|
| E0 | $-0.031\pm0.052$ | $-0.031\pm0.052$ | $0.320\pm0.184$ |
| FD1 | $0.589\pm0.082$ | $0.589\pm0.082$ | $0.731\pm0.071$ |
| FD2 | $0.868\pm0.034$ | $0.868\pm0.034$ | $0.914\pm0.027$ |
| FD3 | $0.875\pm0.044$ | $0.875\pm0.044$ | $0.921\pm0.026$ |
| CA1 | $0.943\pm0.045$ | $0.943\pm0.045$ | $0.964\pm0.025$ |
| CA2 | $0.977\pm0.010$ | $0.977\pm0.010$ | $0.985\pm0.007$ |
| L2 | $0.995\pm0.003$ | $0.995\pm0.003$ | $0.997\pm0.002$ |
| L7 | $0.996\pm0.002$ | $0.996\pm0.002$ | $0.998\pm0.002$ |
| LN | $0.988\pm0.008$ | $0.988\pm0.008$ | $0.993\pm0.006$ |

$c$ stays linearly decodable ($\approx1.0$); raw linear baselines for `ab`/`alpha_ab` are $-0.010$, and $y$ is $0.330\pm0.170$ (from $\beta c$), with full quadratic 1.000. Within a fit $\alpha$ is constant, so a linear probe can rescale $\alpha ab$ and $ab$ into each other; hence the two columns are numerically identical per seed, and this table alone cannot tell where the coefficient is multiplied.

![Token-level probes (context_coeff)](../figures/fig_context_coeff_token.png)

Token level: `E0` $y$ is about $0.31$ only on $c$-bearing `col0/col1/col3`, while `col2={a,b,fp}` without $c$ is $-0.008$, matching linear baseline $0.33$; $ab$ is zero on all columns. `FD1` $ab$ concentrates in `col2` $0.595$ vs `col1` $0.086$; `FD2/FD3` both `col1/col2` are high ($0.792/0.815$, $0.829/0.788$), and $y$ is higher on $c$-bearing `col1` ($0.869/0.894$) than `col2` ($\approx0.50$). At `CA1`, `col0/col1` $ab$ reach $0.853/0.857$, CLS single tokens $0.508\text{–}0.663$; `FEAT_all` $0.940\pm0.041$ > `CLS_all` $0.817\pm0.048$; at `CA2`, `CLS_all` $0.975\pm0.007$ vs `FEAT_all` $0.936\pm0.040$, completing convergence.

![Cross-fit (context_coeff)](../figures/fig_context_coeff_crossfit.png)

Across the 20 fits, $\alpha$ has mean $0.711$, std $0.979$ (range $-1.585\text{–}1.705$; 16 positive, 4 negative), mean $|\alpha|$ $1.164$; $\beta$ has mean $0.208$, std $1.042$ (range $-1.541\text{–}1.555$; 13 positive). Key cross-fit results (within / pooled / cross / per-fit $\mathrm{corr}^2$ / weight cosine):

| Stage | Target | within | pooled | cross | per-fit $\mathrm{corr}^2$ | weight cosine |
|---|---|---|---|---|---|---|
| FD1 | ab | 0.589 | 0.479 | $-2.084$ | 0.396 | 0.461 |
| FD1 | y | 0.773 | 0.521 | $-0.205$ | 0.474 | 0.150 |
| FD3 | ab | 0.850 | 0.315 | $-73.9$ | 0.234 | 0.111 |
| CA1 | ab | 0.943 | 0.757 | $-180.9$ | 0.277 | 0.170 |
| CA2 | ab | 0.975 | 0.949 | $-9.682$ | 0.575 | 0.229 |
| CA3 | ab | 0.968 | 0.881 | $-0.840$ | 0.573 | 0.165 |
| L2 | ab | 0.995 | 0.920 | **0.454** | 0.685 | 0.074 |
| L2 | $\alpha ab$ | 0.995 | 0.976 | **0.785** | 0.921 | 0.226 |
| L2 | y | 0.997 | 0.987 | **0.856** | 0.968 | 0.226 |
| L4 | ab / $\alpha ab$ / y | 0.994 / 0.994 / 0.997 | 0.887 / 0.978 / 0.987 | 0.532 / 0.866 / 0.905 | 0.644 / 0.953 / 0.979 | 0.081 / 0.249 / 0.256 |
| L7 | ab / $\alpha ab$ / y | 0.997 / 0.997 / 0.998 | 0.920 / 0.982 / 0.988 | 0.684 / 0.893 / 0.923 | 0.720 / 0.959 / 0.983 | 0.086 / 0.240 / 0.259 |
| LN | ab / $\alpha ab$ / y | 0.990 / 0.990 / 0.995 | 0.795 / 0.962 / 0.979 | 0.440 / 0.890 / 0.931 | 0.643 / 0.944 / 0.981 | 0.089 / 0.305 / 0.328 |

Thus **the bare-$ab$ readout depends on context coefficients**: a single-fit probe reaches $R^2\approx0.995$, but transferring it to a fit with another $\alpha$ gives raw cross-fit only $0.454$ at `L2`; by contrast, the actual output contribution $\alpha ab$ ($0.785$) and final $y$ ($0.856$) transfer much better, reaching $0.684/0.893/0.923$ at `L7`. Different contexts therefore form an output subspace scaled by $\alpha$, while a shared "bare $ab$ subspace" is weaker—directly linking the cross-fit behavior to the context-coefficient mechanism (weight cosine still remains unreliable).

Task vector: full test R² $1.000$; additive prediction MSE to control target $0.001\pm0.001$; MSE to full target $2.022\pm1.219$ (gap $2.018\pm1.214$). Geometry: L0 cosine $0.988$, $\|\delta\|=16.63$, `psm_med=34.82`, collapse $2.10$; L2 $0.989/18.85/38.31/2.04$; L5 $0.980/21.75/51.55/2.41$; LN $0.898/0.85/4.71/5.86$. Steering: L0/L2/L5 select val $\alpha=[0,0,0]$; val MSE improvement $+0.008\pm0.134\%$, test $-0.242\pm0.425\%$, recovery $0.202\pm0.360$ (gap>0.2: $-0.003\pm0.004$); LN val $\alpha=[0,1,2]$, val $+0.207\pm0.339\%$, test $-0.486\pm0.285\%$, recovery $0.052\pm0.088$. L0 controls: random $[3,0,3]$ $-0.072\pm0.640\%$, shuffled $[5,3,3]$ $-0.361\pm0.727\%$, negative $[0.5,0.1,0.2]$ $-0.108\pm0.554\%$; LN controls random $-0.645\pm0.627\%$, shuffled $-0.401\pm0.763\%$, negative $-0.192\pm0.590\%$. There is no additive conditional-mean shortcut ($E[y|a,0,c]=\beta c=\text{baseline}$), and steering gives no generalizable gain.

![Task-vector steering (context_coeff)](../figures/fig_context_coeff_taskvector.png)

### 3.5 Multi-Step Cascade: $u=ab,\ v=u+c,\ y=vd$

$y$ is cubic in $(a,b,c,d)$; end-to-end test R² $0.98440\pm0.00730$, MSE $0.03176\pm0.01523$. Raw baselines: $u$ linear $-0.009$ / quadratic $1.000$; $v$ linear $0.490\pm0.047$ / quadratic $1.000$; $y$ linear $-0.011$ / quadratic $0.488\pm0.094$ (the quadratic family covers only the $cd$ sub-term, hence $\approx0.49$).

![Stage-level probes (cascade)](../figures/fig_cascade_stage.png)

| Stage | $u=ab$ | $v=u+c$ | $y=vd$ |
|---|---|---|---|
| E0 | $-0.080\pm0.358$ (median $-0.008$) | $0.460\pm0.124$ | $-0.018\pm0.013$ |
| FD1 | $-0.019\pm0.130$ | $0.483\pm0.071$ | $-0.018\pm0.017$ |
| FD2 | $0.411\pm0.156$ | $0.704\pm0.081$ | $0.467\pm0.099$ |
| FD3 | $0.293\pm0.186$ | $0.636\pm0.114$ | $0.467\pm0.100$ |
| CA1 | $0.933\pm0.027$ | $0.966\pm0.016$ | $0.499\pm0.049$ |
| CA2 | $0.953\pm0.012$ | $0.976\pm0.010$ | $0.535\pm0.034$ |
| CA3 | $0.885\pm0.033$ | $0.943\pm0.022$ | $0.502\pm0.035$ |
| L1 | $0.903\pm0.032$ | $0.951\pm0.018$ | $0.839\pm0.035$ |
| L2 | $0.916\pm0.030$ | $0.958\pm0.016$ | $0.945\pm0.017$ |
| L7 | $0.956\pm0.012$ | $0.978\pm0.007$ | $0.973\pm0.008$ |
| LN | $0.887\pm0.024$ | $0.940\pm0.014$ | $0.961\pm0.010$ |

Key points: `E0/FD1` $v$ ($0.46\text{–}0.48$) equals the $c$-only linear baseline $0.490$, not yet $u+c$; from `FD2`, $u$ and $v$ emerge together ($0.411/0.704$); `CA1/CA2` have high $u/v$ ($0.933/0.966$, $0.953/0.976$) while $y$ remains $\approx0.50$, matching the raw quadratic $cd$ sub-term $0.488$—so `CA` stably exposes only the $cd$ direction rather than the full three-step product; `L1/L2` $y$ jumps to $0.839/0.945$. The cross-fit recovery order differs from $u/v$ (see below: $v$ recovers before $u$, and $y$ latest).

![Token-level probes (cascade)](../figures/fig_cascade_token.png)

Corrected token semantics are `col0=b+c+d`, `col1=a+c+fp`, `col2=a+b+d`, `col3=b+c+fp`, `col4=a+d+fp`. At `E0`, $v$ appears only on $c$-bearing `col0/col1/col3` ($0.488/0.474/0.482$), while `col2/col4` without $c$ are 0; `FD1` is similar ($0.46\text{–}0.49$), and $u$ appears only on `col2={a,b,d}` ($0.121$). From `FD2`, $u$ appears only on `col2` ($0.396$), while $v$ is $0.143$ on `col2` and $0.45\text{–}0.49$ on the three $c$-bearing tokens; $y$ is $0.416$ on `col0={b,c,d}` (since $cd$ is locally readable within that token) and only $0.061$ on `col2`. At `CA1`, cross-column aggregation appears: `col1` (`a+c+fp`, lacking $b$ and $d$) reads $u=0.875$, `col2` $0.706$, while CLS tokens are only $0.000\text{–}0.050$; `FEAT_all` $0.933\pm0.027$ $\gg$ `CLS_all` $0.041\pm0.063$; at `CA2`, `CLS_all` $0.947\pm0.012$ vs `FEAT_all` $0.903\pm0.030$, with CLS $u$ $0.047\text{–}0.759$ (highest CLS2), $v$ $0.519\text{–}0.875$, and $y$ still only $0.376\text{–}0.457$; `CA3` CLS $u$ $0.080\text{–}0.385$, $v$ $0.541\text{–}0.690$, $y$ $0.439\text{–}0.474$. The full three-step interaction $abd+cd$ only jumps in linear probes at ICL layers `L1/L2`.

![Cross-fit (cascade)](../figures/fig_cascade_crossfit.png)

Key cross-fit rows (within / pooled / cross / per-fit $\mathrm{corr}^2$ / weight cosine):

| Stage | Target | within | pooled | cross | per-fit $\mathrm{corr}^2$ | weight cosine |
|---|---|---|---|---|---|---|
| FD2 | u / v / y | 0.402 / 0.701 / 0.476 | 0.100 / 0.549 / 0.453 | $-1.914$ / $-0.415$ / 0.193 | 0.047 / 0.458 / 0.382 | 0.191 / 0.191 / 0.122 |
| FD3 | u / v / y | 0.313 / 0.656 / 0.467 | 0.023 / 0.511 / 0.448 | $-66.2$ / $-31.6$ / $-117.4$ | 0.015 / 0.455 / 0.339 | 0.118 / 0.119 / 0.123 |
| CA1 | u / v / y | 0.944 / 0.972 / 0.503 | 0.614 / 0.807 / 0.493 | $-270.0$ / $-133.3$ / $-23.4$ | 0.212 / 0.458 / 0.333 | 0.134 / 0.137 / 0.117 |
| CA2 | u / v / y | 0.958 / 0.979 / 0.567 | 0.902 / 0.951 / 0.575 | $-4.235$ / $-1.518$ / $-13.59$ | 0.510 / 0.693 / 0.300 | 0.160 / 0.157 / 0.145 |
| CA3 | u / v / y | 0.897 / 0.949 / 0.531 | 0.734 / 0.867 / 0.533 | $-1.196$ / $-0.091$ / $-0.092$ | 0.416 / 0.642 / 0.389 | 0.227 / 0.229 / 0.114 |
| L2 | u / v / y | 0.920 / 0.960 / 0.937 | 0.772 / 0.886 / 0.904 | $-0.006$ / 0.499 / 0.779 | 0.613 / 0.805 / 0.853 | 0.165 / 0.166 / 0.178 |
| L4 | u / v / y | 0.897 / 0.948 / 0.937 | 0.786 / 0.892 / 0.921 | 0.608 / 0.808 / 0.876 | 0.678 / 0.836 / 0.895 | 0.190 / 0.195 / 0.223 |
| L7 | u / v / y | 0.958 / 0.979 / 0.976 | 0.911 / 0.954 / 0.969 | 0.838 / 0.911 / 0.947 | 0.863 / 0.928 / 0.962 | 0.186 / 0.174 / 0.261 |
| LN | u / v / y | 0.894 / 0.943 / 0.961 | 0.820 / 0.901 / 0.960 | 0.749 / 0.854 / 0.947 | 0.770 / 0.873 / 0.958 | 0.220 / 0.208 / 0.378 |

Cross-fit recovery order is $v$ before $u$, and $u$ before $y$: at `L2`, $v$ $0.499$, $u$ $-0.006$, $y$ $0.779$ (per-fit $0.805/0.613/0.853$), reaching $0.911/0.838/0.947$ at `L7`. Early $v$ per-fit consistency is always above $u$, consistent with $v$'s linear readout being mostly $c$; the full $u$ and $y$ subspaces stabilize across fits only in ICL.

Task vector: full test R² $0.997\pm0.001$; additive prediction MSE to control target $0.003\pm0.003$; MSE to full target $1.115\pm0.572$ (gap $1.107\pm0.552$). Geometry: L0 cosine $0.991$, $\|\delta\|=8.33$, `psm_med=26.81`, collapse $3.21$; L2 $0.991/10.18/29.81/2.92$; L5 $0.981/11.86/35.00/2.94$; LN $0.928/0.70/3.19/4.58$. Steering: L0/L2/L5 select val $\alpha=[0,0,0]$; val MSE improvement $-0.097\pm0.967\%$, test $-0.155\pm1.695\%$, recovery $0.434\pm1.492$ (gap>0.2: $0.000\pm0.008$); LN val $\alpha=[1.5,1,0]$, val $+0.270\pm1.153\%$, test $+0.257\pm3.145\%$, recovery $0.156\pm1.240$. L0 controls: random $[0,0,2]$ $-0.420\pm2.087\%$, shuffled $[0,3,0]$ $-0.220\pm1.708\%$, negative $[2,1,0.5]$ $-2.719\pm3.982\%$; LN controls random $-0.028\pm1.725\%$, shuffled $-1.028\pm2.158\%$, negative $-0.377\pm2.004\%$. With $b=0$, $v=c$ and $y=cd$ exactly equal the baseline—no conditional-mean shortcut—so steering has no gain; collapse ratios $2.9\text{–}4.6$ exceed hidden variants, but this only means per-sample activation differences are much larger than the mean-diff direction.

![Task-vector steering (cascade)](../figures/fig_cascade_taskvector.png)

### 3.6 Noise/Redundant Features and Input-Column Permutation Invariance: $y=ab+c+0\cdot n_1+0\cdot n_2$

End-to-end original-order R² $0.99863\pm0.00063$, MSE $0.00272\pm0.00120$; after permutation $[3,1,4,0,2]$, R² $0.99817\pm0.00066$, MSE $0.00364\pm0.00133$, essentially matching noiseless `ab+c` ($0.99865$). Raw linear baselines: `ab` $-0.006\pm0.014$, `y` $0.482\pm0.043$ (entirely from $c$); full quadratic 1.000.

![Stage-level probes (noise)](../figures/fig_noise_stage.png)

| Stage | $ab$ original | $ab$ permuted | $y$ original | $y$ permuted | `shuffled` original |
|---|---|---|---|---|---|
| E0 | $-0.026\pm0.062$ | $-0.009\pm0.019$ | $0.463\pm0.047$ | $0.466\pm0.042$ | $-0.017\pm0.012$ |
| FD1 | $0.002\pm0.045$ | $0.561\pm0.081$ | $0.477\pm0.048$ | $0.773\pm0.051$ | $-0.018\pm0.013$ |
| FD2 | $0.871\pm0.043$ | $0.820\pm0.048$ | $0.933\pm0.025$ | $0.907\pm0.027$ | $-0.016\pm0.012$ |
| FD3 | $0.886\pm0.041$ | $0.792\pm0.054$ | $0.941\pm0.026$ | $0.892\pm0.032$ | $-0.015\pm0.011$ |
| CA1 | $0.947\pm0.027$ | $0.940\pm0.018$ | $0.972\pm0.016$ | $0.969\pm0.010$ | $-0.019\pm0.013$ |
| CA2 | $0.960\pm0.017$ | $0.953\pm0.015$ | $0.979\pm0.009$ | $0.975\pm0.010$ | $-0.016\pm0.011$ |
| CA3 / L0 | $0.969\pm0.011$ | $0.920\pm0.023$ | $0.984\pm0.006$ | $0.958\pm0.013$ | $-0.010\pm0.008$ |
| L1 | $0.987\pm0.007$ | $0.977\pm0.010$ | $0.993\pm0.004$ | $0.988\pm0.006$ | $-0.011\pm0.009$ |
| L2 | $0.992\pm0.004$ | $0.988\pm0.006$ | $0.996\pm0.002$ | $0.994\pm0.003$ | $-0.012\pm0.009$ |
| L7 | $0.994\pm0.004$ | $0.993\pm0.005$ | $0.997\pm0.002$ | $0.996\pm0.003$ | $-0.012\pm0.008$ |
| LN | $0.985\pm0.012$ | $0.984\pm0.013$ | $0.992\pm0.007$ | $0.992\pm0.007$ | $-0.011\pm0.009$ |

Auxiliary targets $n_1,n_2,c$ (and $a,b$) remain linearly decodable at 1.000 from `E0` to `L7` (only `L8/LN` slightly decline to $0.977\text{–}0.996$): **noise features are not filtered out or discarded in the linear-decodability sense**. Yet FD still selectively forms $ab$ signals only on `{a,b}` co-occurrence tokens: original `FD1` stage-level $ab$ is only $0.002$ (far below `ab+c` $0.596$), and the token table shows only `col3={a,b,n2}` at $0.137$; `FD2/FD3` rise to $0.871/0.886$ and catch up in `CA/L` (`CA2` $0.960$, `L2` $0.992$, `L7` $0.994$). Under permutation `FD1` already reaches $0.561$, because two `{a,b}` co-occurrence tokens exist (`col1={a,b,n2}` $0.555$, `col4={a,b,fp}` $0.607$) and both are strong.

![Stage-level probes (noise, permuted input columns)](../figures/fig_noise_stage_permuted.png)

![Token-level probes (noise)](../figures/fig_noise_token.png)

Original-order token details: `E0` $y$ is $0.474$ on $c$-bearing `col1`, $0.474$ on `col2`, $0.466$ on `col5`, and $\approx0$ elsewhere; `FD1` $ab$ is only `col3` $0.137\pm0.122$ (others $\le0$), while $y$ is $0.45\text{–}0.48$ on the three $c$-bearing tokens and $0.029$ on `col3`; `FD2/FD3` `col3` $ab$ is $0.898/0.912$, $y$ on `col3` $0.424/0.422$, and $y$ on $c$-bearing tokens $0.46\text{–}0.48$; `CA1` CLS $ab$ $0.558\text{–}0.629$, feature tokens `col0/1/2/3/4/5` $ab$ $0.567/0.655/0.566/0.908/0.458/0.822$ (`col2={c,n2,fp}` without $a$ or $b$ also reads $0.566$, showing cross-column spread via aggregation), `FEAT_all` $0.938\pm0.032$ vs `CLS_all` $0.763\pm0.035$; `CA2` CLS $ab$ $0.733\text{–}0.840$, feature tokens $0.514/0.699/0.518/0.924/0.394/0.780$, `CLS_all` $0.952\pm0.018$ vs `FEAT_all` $0.941\pm0.023$; `CA3` CLS $0.859\text{–}0.906$, `CLS_all` $0.969\pm0.011$.

![Token-level probes (noise, permuted input columns)](../figures/fig_noise_token_permuted.png)

Permuted token details: `FD1–FD3` $ab$ appears only on tokens containing both `{a,b}`: `col1` ($0.555/0.794/0.778$) and `col4` ($0.607/0.756/0.722$), with others $\le0$; $c$-bearing `col0/col2/col3` show $y$ about $0.44\text{–}0.48$. `CA1` CLS $ab$ is only $0.086\text{–}0.324$ (`CLS_all` $0.571\pm0.054$); feature tokens `col0/1/2/3/4/5` $ab$ $0.834/0.720/-0.013/0.810/0.682/0.164$ (`FEAT_all` $0.935\pm0.020$); `CA2` CLS $ab$ $0.264\text{–}0.741$ (`CLS_all` $0.948\pm0.015$, `FEAT_all` $0.910\pm0.025$); `CA3` CLS $ab$ $0.422\text{–}0.596$ (`CLS_all` $0.920\pm0.023$). In the permuted order, $y$ on the $c$-free `col5={n1,n2,fp}` also rises from 0 to $0.573/0.657$ at `CA1/2`, indicating cross-column mixing after aggregation.

**Layered invariance conclusion**: end-to-end prediction is essentially unchanged; ICL mid/late trajectories converge from `L1` (`L2` $ab$ $0.992/0.988$; `L7` $0.994/0.993$); but early FD trajectories and `CA3/L0` depend on column arrangement (`FD1` $0.002$ vs $0.561$; `CA3` $0.969$ vs $0.920$). In particular, the same raw set `{a,b,n2}` reads $0.137$ in original `col3` at `FD1` but $0.555$ in permuted `col1`—about a 4× difference far beyond std. With only one permutation, we cannot distinguish token-index position, fp slot, or internal shuffle state as the cause.

![Cross-fit (noise)](../figures/fig_noise_crossfit.png)

Original-order cross-fit ($ab$ / $y$): `FD1` $-0.395$ / $0.332$ (per-fit $0.060$ / $0.511$); `FD2` $0.232$ / $0.612$ (per-fit $0.737$ / $0.867$); `FD3` $-32.64$ / $-16.38$ (per-fit $0.666$ / $0.825$); `CA1` $-15.52$ / $-6.99$ (per-fit $0.653$ / $0.812$); `CA2` $-2.027$ / $-0.508$ (per-fit $0.723$ / $0.849$); `CA3` $0.733$ / $0.864$ (per-fit $0.900$ / $0.949$); `L2` $0.958$ / $0.976$ (per-fit $0.979$ / $0.991$); `L4` $0.975$ / $0.988$; `L7` $0.987$ / $0.991$; `LN` $0.976$ / $0.988$. This matches baseline `ab+c` (`L2` $ab$ $0.958$ vs $0.957$), with weight cosine $0.04\text{–}0.36$; FD2 happens to be positive, but FD3/CA1 are deeply negative again, so one should not infer that noise recovers significantly earlier.

Task vector: full test R² $0.999$; additive prediction MSE to control target $0.000$; MSE to full target $0.963\pm0.169$ (gap $0.966\pm0.175$). Geometry: L0 cosine $0.990$, $\|\delta\|=12.03$, `psm_med=29.91`, collapse $2.49$; L2 $0.992/14.88/33.51/2.25$; L5 $0.985/18.53/44.54/2.41$; LN $0.917/0.82/4.51/5.55$. Steering: L0 val $\alpha=[0,0.2,0]$, val MSE $-0.258\pm0.450\%$, test $+0.301\pm1.019\%$, recovery $0.080\pm0.140$ (gap>0.2: $-0.000\pm0.001$); L2 $[0,0.2,0.1]$, val $-0.238\%$ / test $+0.224\%$; L5 $[0,0.2,0]$, val $-0.243\%$ / test $+0.294\%$; LN $[0,0.5,0.5]$, val $-0.236\%$ / test $+0.116\%$. L0 controls: random $[1,0,0]$ $+0.716\pm1.767\%$, shuffled $[0,0,5]$ $+0.168\pm0.921\%$, negative $[0.5,0,0.2]$ $-0.400\pm0.769\%$. For L0, the three runs—seed pairs (42,43), (43,44), (44,45)—give: (42,43) $\alpha=0$, val $-0.35\%$ / test $+0.95\%$; (43,44) $\alpha=0.2$, val $+0.23\%$ / test $+0.83\%$; (44,45) $\alpha=0$, val $-0.66\%$ / test $-0.87\%$. Even at $\alpha=0$, the (42,43) and (44,45) runs differ by about $\pm0.9\%$ in test MSE, showing the 256-row test metric has a numerical/sampling noise floor around 1%; the mean $+0.3\%$ is indistinguishable from zero. Here $E[y|a,0,c]=c=\text{baseline}$—no shortcut—consistent with other shortcut-free formulas.

![Task-vector steering (noise)](../figures/fig_noise_taskvector.png)

### 3.7 Cross-Formula Comparison

| Formula | $C$ | End-to-end R² | $ab$ (or $u$) FD1/FD2 | $ab$ CA2 / L2 | L2 cross-fit $ab$ / $y$ | Task-vector val $\alpha$ and test gain | Additive conditional-mean shortcut |
|---|---|---|---|---|---|---|---|
| `ab+c` | 4 | $0.99865$ | 0.596 / 0.839 | 0.971 / 0.993 | 0.957 / — | L0/L2 $\alpha$ 0.2, test $+0.12\%$ | None ($E[y\|a,0,c]=c$) |
| `hidden_abs` | 4 | $0.99755$ | 0.658 / 0.823 | 0.980 / 0.984 | 0.874 / 0.964 | L0 $\alpha$ 1.5–2, val $\approx+33\%$, test $+19\text{–}29\%$ | Yes: $c-0.798a$, ceiling $\approx31.8\%$ |
| `hidden_quad` | 4 | $0.97384$ | 0.552 / 0.886 | 0.977 / 0.977 | 0.648 / 0.871 | L0 $\alpha$ 1–1.5, val $+29\text{–}35\%$, test $+17\text{–}19\%$ | Yes: $c+a^2$, ceiling $30\%$ |
| `context_coeff` | 4 | $0.99829$ | 0.589 / 0.868 | 0.977 / 0.995 | bare $ab$ 0.454; $\alpha ab$ 0.785; $y$ 0.856 | L0/L2/L5 $\alpha=0$, test $-0.24\%$ | None (baseline $=\beta c$) |
| `cascade` | 5 | $0.98440$ | $u$ $-0.019$ / 0.411; $v$ 0.483 / 0.704 | $u$ 0.953 / 0.916; $v$ 0.976 / 0.958 | $u$ $-0.006$, $v$ 0.499, $y$ 0.779 | L0/L2/L5 $\alpha=0$, test $-0.16\%$ | None (baseline $=cd$) |
| `noise` | 6 | $0.99863$ (perm 0.99817) | 0.002 / 0.871 (perm 0.561 / 0.820) | 0.960 / 0.992 | 0.958 / 0.976 | L0 $\alpha$ 0/0.2, test $+0.30\%$ (within noise floor) | None (baseline $=c$) |

Cross-cutting conclusions:

1. **"FD1 exposes $ab$" is relative and grouping/arrangement-sensitive**: it is strong at `FD1` for noiseless $C=4$ and abs/context ($0.55\text{–}0.66$), but original-order `C=6` noise has stage-level `FD1` 0 (only `{a,b,n2}` token $0.137$), while permutation returns it to $0.561$; cascade $u$ emerges only at `FD2` (`FD1` $v$ is just linear $c$). Thus "FD1 completes multiplication" is not a general conclusion.
2. **Token co-occurrence is robust, but cross-column aggregation removes the constraint from `CA1`**: at `FD1–FD3`, $ab$ is positive only on tokens containing both `{a,b}` (both such tokens are high in permuted noise; only `col2={a,b,d}` in cascade); from `CA1`, feature tokens mix (e.g., hidden_quad `col0={a,c,fp}` and cascade `col1={a,c,fp}` both read $ab$), and `FEAT_all` converges to `CLS_all` (matching/exceeding at `CA2`).
3. **Linear readability of an output is not computational completion**: cascade $y$ stays $\approx0.50$ through `CA1–CA3` (matching the $cd$ quadratic baseline) until jumping to $0.84/0.945$ at `L1–L2`; hidden_abs high `E0` $f/y$ comes from linear $c,a$ components; hidden_quad's high `E0` $f/y$ mean is inflated by a few extrapolating seeds (medians are needed); noise `E0` $y=0.463$ is exactly the linear $c$ baseline $0.482$.
4. **Cross-fit lesson**: high single-fit $R^2$ does not imply a cross-support-stable direction; context_coeff most directly shows the bare $ab$ subspace (`L2` cross-fit $0.454$) is weaker than the output contribution $\alpha ab$ ($0.785$) and $y$ ($0.856$). Across tasks, $y$ often transfers better than $ab$ ($y$ has a linearly readable $c$ or $cd$ component); cascade recovery order is $v$ (mainly $c$) → $u$ → $y$; hidden_quad recovers latest (`L2` $ab$ $0.648$, $0.866$ after `L4`). Ridge weight cosines are low for every formula ($\approx0.04\text{–}0.51$) and cannot serve as a subspace-invariance criterion.
5. **The only clear signal from task vectors is a methodological warning**: mean-diff directions are highly stable (L0–L5 cosine $0.98\text{–}0.995$), yet only hidden_abs/hidden_quad (with additive conditional-mean shortcuts) obtain large val MSE gains, and large-$\alpha$ controls gain similarly; the four shortcut-free tasks select val $\alpha=0$ or near 0 and show no test gain beyond noise. LN injection is nearly ineffective everywhere. Testing genuine causal recovery for hidden variants requires replacing the baseline with the conditional mean ($c-0.798a$ / $c+a^2$) or designing hidden formulas with a zero conditional mean.

---

## 4. Discussion, Limitations, and Future Work

### 4.1 Scope and Limitations

1. **Decodability ≠ causal computation**: linear probes only state that a linearly readable component exists in a stage representation; they do not show causal dependence of the forward computation, nor separate early nonlinear encoding of raw information from "the intermediate has been computed" (an MLP probe at `E0` already reaches $0.975\text{–}0.985$).
2. **Early trajectories are sensitive to token grouping and column arrangement**: feature grouping follows `torch.roll` shifts $-(1,2,4)$; for `C=4` each token covers 3/4 columns with repeats and is not a leave-one-out design. The single input permutation in noise already shifts early `FD1` strongly ($0.002$ vs $0.561$) while end-to-end and `L2+` stay nearly unchanged; token position, fingerprint slot, and internal shuffle state cannot be separated without repeated permutations.
3. **Single model/data setting**: one checkpoint `TabPFN-3.5-fast`, `n_estimators=1`, `random_state=42`, Fingerprint ON, independent standard-normal features; context_coeff draws $(\alpha,\beta)$ once per fit over only 20 fits (mean $|\alpha|$ $1.16$, 16 positive / 4 negative); multi-estimator, correlated features, non-Gaussian distributions, and real tabular data remain untested.
4. **Cross-fit variance and metrics**: 4-fold grouped CV has few folds; early raw cross-fit R² is dominated by large $\|\mathrm{bias}\|$, so per-fit $\mathrm{corr}^2$ and $\|\mathrm{bias}\|$ should be read together. Ridge weights are non-unique in correlated high-dimensional representations, making weight cosine unreliable. hidden_quad `E0` means are affected by individual LOOCV extrapolation outlier seeds (medians reported alongside), and its quartic heavy-tailed target makes test MSE noisy.
5. **Task-vector power and confounds**: only 3 random-seed pairs and 256 test rows per run; the $\alpha=0$ runs in noise reveal an inherent $\approx\pm1\%$ noise floor in the test MSE improvement metric; the large hidden_abs/hidden_quad val gains are inseparable from the additive conditional-mean ceilings ($31.8\%/30\%$); LN and deep-site injection have no practical effect. These results do not prove the absence of any causal direction; they show mean-diff directions are not selected on val for shortcut-free tasks, and hidden variants require dedicated baseline controls.

### 4.2 Future Work

- **Conditional-mean-corrected steering**: use $c-0.798a$ / $c+a^2$ as analytic baselines for hidden_abs/quad, or design hidden formulas with $E[y|a,0,c]=c$ (e.g., an odd function of $b$ whose hidden-term conditional mean is zero) to isolate sample-specific recovery from conditional-mean shifts.
- **More random-seed repeats and proper controls**: increase the number of seed pairs, report aggregate test MSE with sampling variance/noise floor rather than only per-sample ratios, and match the random-direction control's $\alpha$-selection budget to the main direction.
- **Activation patching and structural ablation**: run activation patching/ablation across stages, tokens, and CLS blocks under the dual $X$/$X_{\text{add}}$ forward passes to separate sufficiency from causal necessity; for cascade, identify which tokens/heads carry the $y$ direction at L1/L2; for context_coeff, examine how the sign/magnitude of $\alpha$ is read from the support set and multiplied onto the $ab$ subspace.
- **Systematic arrangement/grouping study**: run multiple input-column permutations and `FEATURE_SHIFT_METHOD` controls for noise and $C=4$ tasks to pin down the source of early FD trajectory sensitivity, and report end-to-end invariance separately from representation-trajectory non-invariance.
- **More formulas and real data**: extend to deeper nesting, more noise features, noise-amplitude sweeps ($\epsilon n$), non-Gaussian/correlated inputs, and real tabular tasks to test the generality of layer gaps and cross-fit recovery order.

---

## 5. Artifacts Index

- **Detailed experiment documents (Chinese)**:
  - [Baseline ab+c improved](../docs/实验文档_从激活恢复ab_改进实验.md), [baseline initial](../docs/实验文档_从激活恢复ab.md), [formula reproduction](../docs/实验文档_公式复原.md)
  - [hidden_abs](../docs/实验文档_隐藏抵消_abs.md), [hidden_quad](../docs/实验文档_隐藏抵消_quad.md), [context_coeff](../docs/实验文档_上下文系数.md), [cascade](../docs/实验文档_多步级联.md), [noise](../docs/实验文档_噪声冗余.md)
- **Scripts and result directories**: `../experiments/ab_plus_c/` (`probe_ab_activation.py`, `probe_ab_v2.py`, `probe_ab_crossfit.py`, `probe_ab_taskvector.py`, `repro_formula.py` and result JSONs); `../experiments/{hidden_abs,hidden_quad,context_coeff,cascade,noise}/` (each with `experiment_suite.py`, `config.json`, `results_probe.json`, `results_crossfit.json`, `results_taskvector.json`; noise also has `results_probe_permuted.json`). Scripts locate weights via environment variable `TABPFN_MODEL_PATH` (default `tabpfn-v3.5-fast-20260909.safetensors`); weight files are not bundled.
- **Figures (`../figures/`)**:
  - Baseline: `fig_probe_ab_layers.png`, `fig_ab_v2_stages.png`, `fig_ab_v2_token.png`, `fig_ab_v2_controls.png`, `fig_ab_crossfit.png`, `fig_ab_taskvector.png`
  - Formula figures: `fig_hidden_abs_{stage,token,crossfit,taskvector}.png`, `fig_hidden_quad_{...}.png`, `fig_context_coeff_{...}.png`, `fig_cascade_{...}.png`, `fig_noise_{stage,token,stage_permuted,token_permuted,crossfit,taskvector}.png`
- **Language version**: Chinese report at [report_zh.md](report_zh.md).
