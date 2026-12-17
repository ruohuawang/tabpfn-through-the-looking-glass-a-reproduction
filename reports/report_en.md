# TabPFN through the Looking Glass: Reproduction and Extension — Probing, Cross-Fit, and Task-Vector Study on Compositional Arithmetic Tasks

> **Language / 语言:** **English (current)** · [简体中文](report_zh.md) · [README English](../README.md) · [README 中文](../README_zh.md)

## Abstract

In-context learning (ICL) enables tabular foundation models to infer predictive rules from a support set without parameter updates, yet how their internal representations organize intermediate computations remains poorly characterized. This report is a **reproduction and extension** of *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations* (Gupta et al., arXiv:2601.08181; hereafter **TTLG**, the initials of "Through The Looking Glass"): while reproducing its layer-wise linear probing, token-level localization, and cross-fit analyses, we extend the study to six synthetic compositional arithmetic tasks (the baseline $y=ab+c$ plus five mechanism variants: hidden/cancelled intermediates, context-dependent coefficients, a multi-step cascade, and redundant noise features), decompose cross-fit transfer into within-fit, pooled-within, and cross-fit levels, and adopt the mean-difference Task Vector / activation steering protocol from Appendix G of the follow-up *Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function* (Gupta et al., arXiv:2606.12917; hereafter **WCL**, the initials of "Where Computation Lives") to investigate conditional-mean confounding under the additive query. All experiments run on `TabPFN-3.5-fast` (`tabpfn==10.3.0`, checkpoint `tabpfn-v3.5-fast-20260909.safetensors`, 8 ICL blocks, `n_estimators=1`, `random_state=42`, Fingerprint ON), with six formulas: baseline $y=ab+c$; hidden/cancelled intermediates (abs version $y=(ab)-\mathrm{sign}(a)|ab|+c$, quad version $y=(ab)(ab+1)+c$); context-dependent coefficients $y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$; multi-step cascade $u=ab,\ v=u+c,\ y=vd$; and $y=ab+c+0\cdot n_1+0\cdot n_2$ with two zero-weight noise features plus an input-column permutation control.

In the experimental pipeline, each task uses 20 data-generation seeds and runs both stage-level probes at 17 forward nodes and token-level linear probes, with linear and full-quadratic fits on the raw inputs as reference baselines. To check whether a result depends on one particular fit, we run 4-fold grouped cross-validation over 20 independent fits, examining within-fit performance, pooled performance across fits in the same group, and transfer to unseen fits, and record per-fit agreement and weight cosine. We then perform mean-difference task-vector and activation-steering interventions at `L0/L2/L5/LN`, using additive queries with `b=0` as the contrast and including random, shuffled, and reversed directions as controls. The main results can be summarized through the following five questions:

**Stage notation**: `E0` is the input embedding stage (`x_embed`); `FD1–FD3` are the three layers of the feature-distribution embedder (`feature_distribution_embedder`); `CA1–CA3` are the column-aggregation stages, where `CA1` and `CA2` are the two aggregator blocks and `CA3` is the post-aggregation output layer norm; `L0–L8` cover the ICL blocks, where `L0` is the input to the first ICL block and `L1–L8` are the outputs of the eight ICL blocks (so `L2` is the output of the second ICL block); and `LN` is the final output layer norm (`output_norm`).

**The two source papers and how they relate**: The study this report mainly reproduces and extends is *TabPFN Through The Looking Glass: An Interpretability Study of TabPFN and Its Internal Representations* (Aviral Gupta, Armaan Sethi, Dhruv Kumar, arXiv:2601.08181; TTLG), whose linear-probing protocol covers layer-wise/token-level probing, cross-fit transfer, linear-coefficient probes, and Logit Lens analysis. The other paper, *Where Computation Lives Inside TabPFN: Causal Localisation of Attention Head Function* (Atharva Gupta, Dhruv Kumar, Murari Mandal, Saurabh Deshpande, arXiv:2606.12917, FMSD @ ICML 2026 workshop; WCL), can be viewed as an extension of TTLG: it moves from "what can be read from the representations" to "which computation actually matters", using activation patching, ablation, and attention entropy for causal localisation, and proposes the contrastive activation-steering protocol in Appendix G, which is the source of the mean-difference Task Vector intervention used here. The two papers share the author Dhruv Kumar but study different models: TTLG uses TabPFN v2, WCL uses TabPFN-2.5 (`tabpfn==6.3.1`, 18 layers), and this report runs everything on `TabPFN-3.5-fast`. We do not reproduce WCL's attention-head ablation or activation patching; we only port and extend its Appendix G steering protocol. Accordingly, statements below about the stage at which an intermediate becomes linearly readable, token co-occurrence, and cross-fit consistency target TTLG, while the design, results, and cautions concerning mean-difference Task Vectors / steering target WCL Appendix G.

1. **Reproduction of the main paper's (TTLG's) core conclusions, and where our results differ**
   - **Purpose**: The purpose of TTLG is to test, on synthetic arithmetic tasks such as $y=ab+c$ and through layer-wise linear probing, token-level localization, and cross-fit analysis, whether TabPFN progressively forms linearly readable intermediate computations (such as the product $a\cdot b$) in its internal representations, and at which layers and tokens these signals appear and whether they are consistent across contexts. Our goal here is to run the same set of analyses on `TabPFN-3.5-fast` and check which core conclusions of TTLG our results actually reproduce, and where its statements do not hold without additional conditions.
   - **Design**: Following TTLG's framework for analyzing the internal representations of tabular foundation models, we reproduced four key analyses on the synthetic task $y = ab + c$:
     1. **Layer-wise linear probing**: we attached hooks at 17 positions—from the embedding stage `E0` through the feature-distribution embedder `FD1–FD3`, the column aggregator `CA1–CA3`, the in-context-learning blocks `L0–L8`, and `LN`—and used regularized linear regression (Ridge) to test whether the intermediate product $ab$ and the final target $y$ can be read out.
     2. **Token-level localization**: we probed individual feature-column tokens and the 8 CLS tokens to see which column first carries the product signal and how it flows into the global representation.
     3. **Cross-fit transfer**: we ran 4-fold grouped cross-validation across 20 fits, each with its own independent context/query set, to test whether a linear probe trained on one fit still works on unseen fits.
     4. **Mean-difference task-vector intervention (using WCL's Appendix G protocol)**: in WCL, a task vector is formed as the mean activation difference between a "multiplicative batch" and an "additive batch" with $b$ set to `0`, and injected into the residual stream on TabPFN-2.5 to test whether the multiplicative computation can be causally recovered along this direction. We port this protocol to `TabPFN-3.5-fast`, injecting at `L0/L2/L5/LN`, to see whether the model's predictions are pulled back toward the multiplicative result.
   - **Observations**:
     - On the `y = ab + c` baseline, the layer probes show a clear three-stage pattern: at `E0`, $ab$ is almost unreadable ($R^2 \approx -0.012$); at `FD1` it jumps to `0.596`, at `FD2` to `0.839`, and at `CA1/CA2` to `0.929/0.971`; after entering the ICL layers it stabilizes at `0.989–0.995`.
     - At the token level, the `FD1` signal for $ab$ appears only on tokens that contain both $a$ and $b$ (for example `col2={a,b,fp}`), and then flows from the feature tokens into the 8 CLS tokens during `CA1–CA2`.
     - In the cross-fit test, the raw cross-fit $R^2$ at the early stages `FD1–CA2` is mostly negative (there are clear fit-level offsets and scale differences); it recovers steadily to `0.957–0.978` only from `L2` onward.
     - In the mean-difference Task Vector intervention (WCL Appendix G protocol), on the `ab+c` baseline with `TabPFN-3.5-fast` the validation set mostly selects $\alpha=0$ or `0.2`, and the test-set MSE improvement is only about `+0.12%`, roughly the same magnitude as sampling noise. WCL's own experiment on TabPFN-2.5 also covered only the multiplication task and reached a similarly negative result: at the validation-selected $\alpha$, test MSE improvement was about `+0.0%` and recovery about `-0.8%`, which the authors describe as a direction that is consistent across splits (train–val cosine `0.71`) yet ineffective as an intervention.
   - **Conclusions**:
     - **Where our results agree with TTLG**: the intermediate interaction quantity does become linearly readable gradually during the forward pass; early representations obey the `{a,b}` co-occurrence constraint and then converge into the global CLS representation during column aggregation; being linearly readable within a single early fit is not the same as having a unified direction that is stable across contexts, and the cross-fit consistency of deeper ICL representations is much better.
     - **Where our results differ from TTLG or need qualification**: first, "`FD1` has already completed the multiplication" cannot be taken as a general conclusion (it is delayed in the more complex `C=6` noise task or in the cascade task; see point 3). Second, some of TTLG's linear-coefficient experiments and its Logit Lens analyses are not covered in this report.
     - **On the steering results from WCL Appendix G**: on the baseline `ab+c` and on the tasks without a conditional-mean shortcut (`context_coeff`, `cascade`, `noise`), we see no causal gain beyond the noise floor on `TabPFN-3.5-fast`, consistent with WCL's negative result on TabPFN-2.5 (see point 5). The difference is that after extending the protocol to the hidden variants `hidden_abs` and `hidden_quad`, we observe large validation gains of `29–35%`; however, closer inspection shows that these can be explained by the conditional-mean shortcut visible under the additive query with $b=0$ ($c-0.798a$ / $c+a^2$) and cannot be taken as sample-level causal recovery. This means that across model versions (TabPFN v2 in TTLG, TabPFN-2.5 in WCL, `TabPFN-3.5-fast` here) and task settings, the effectiveness of steering requires stricter baseline controls.

2. **Whether the intermediate-learning pattern reproduces across arithmetic formulas**
   - **Purpose**: Looking only at the simplest case $y = ab + c$, one might suspect that the patterns we observe are a coincidence of that single formula. We therefore extended the study to five other arithmetic variants with different structures, to see whether the model uses the same general scheme for organizing and learning intermediate quantities.
   - **Design**: Keeping the model, weights, and probing protocol completely identical, we added five tasks to the baseline `ab+c`: a hidden/cancelled intermediate (the abs version $y=(ab)-\mathrm{sign}(a)|ab|+c$ and the quad version $y=(ab)(ab+1)+c$), context-dependent coefficients ($y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$), a multi-step cascade ($u=ab,\ v=u+c,\ y=vd$), and a task with two zero-weight noise features ($y=ab+c+0\cdot n_1+0\cdot n_2$). Each task was run with the full 20-data-seed stage-level and token-level linear probes.
   - **Observations**:
     - End-to-end prediction accuracy is high on all six tasks (except for the heavy-tailed quartic `hidden_quad` at `0.974`, all are in `0.984–0.999`).
     - Regardless of the formula, at the initial embedding stage `E0` the linear probes can hardly read the product $ab$ (all $R^2$ values are near `0`).
     - Once the representation reaches `FD1–FD2`, a linear signal for $ab$ begins to appear, and it sits almost exclusively on the feature tokens that contain both $a$ and $b$.
     - At the column-aggregation stages `CA1–CA2`, in every task the signal starts to spread from the feature tokens to the 8 CLS tokens and gather there.
     - In the middle and late ICL layers, the linear readability of $ab$ is consistently high across tasks, at about `0.98–0.995`.
   - **Conclusion**: Across different forms of compositional arithmetic, the model does reuse a very robust path of representation evolution: at `E0` it keeps the raw features without linearly exposing the product yet; at the `FD` stage it brings out the interaction signal through `{a,b}` co-occurrence; through the `CA` stage this signal is gathered into the CLS global representation; and in the ICL layers it is consolidated.

3. **When an intermediate quantity is actually computed**
   - **Purpose**: On the baseline task, a linear probe at `FD1` can already read out a fairly high $ab$ (`0.596`). We wanted to ask further whether this means the model has already "finished the multiplication" at `FD1`, or whether this timing actually depends on task complexity, the number of features, or even the order of the input columns.
   - **Design**: We focused on two tasks with more columns and more complex structure: the noise task with `C=6` columns (together with one input-column permutation control `perm=[3,1,4,0,2]`, and using the corrected `torch.roll` grouping semantics), and the three-step cascade $u=ab,\ v=u+c,\ y=vd$. At each stage we compared whole-layer readouts, single-token readouts, and the raw linear/quadratic baselines.
   - **Observations**:
     - Under the original column order of the `C=6` noise task, the whole-layer $ab$ readout at `FD1` is almost `0` (`0.002`; only the `{a,b,n2}` token reads `0.137`), and it rises to `0.871` only at `FD2`. Yet merely permuting the input-column order raises the whole-layer `FD1` readout of $ab$ to `0.561`.
     - In the cascade task, the first product $u=ab$ is still `-0.019` at `FD1` and appears only at `FD2` (`0.411`). The `FD1` readout for $v=u+c$ is `0.483`, but this number coincides with the baseline obtained by linearly predicting from the raw feature $c$ alone (`0.490`), so it does not show that the model has already computed $u+c$.
   - **Conclusion**: One cannot simply say that "the multiplication is completed at `FD1`". Whether and how well $ab$ can be read out at early `FD1` clearly depends on the number of features, on how tokens group and cover the columns, and on the order of the input columns. At the same time, a high linear probe score for an intermediate quantity at an early stage may simply reflect a component that was already linearly present (such as $c$); only comparison against raw baselines can prevent misreading this as computation.

4. **The order in which intermediates form, and their independence, in the multi-step cascade**
   - **Purpose**: When the formula is no longer a one-step "multiply then add" but a three-step chain—"multiply, add, then multiply again" ($u=ab,\ v=u+c,\ y=vd$)—does the model compute all three quantities at once, or is there a clear ordering? And do the intermediates differ in stability across different context fits?
   - **Design**: On the cascade task we placed linear probes on the intermediate $u$, the intermediate $v$, and the final output $y$ at the same time, compared all 17 stages from `E0` to `LN`, and contrasted them with the raw linear and full-quadratic baselines (in particular the $cd$ sub-term that the quadratic baseline can cover). We also ran 4-fold grouped cross-fitting across 20 fits to see which target aligns across fits first.
   - **Observations**:
     - From `CA1` to `CA3`, the intermediates $u$ and $v$ already have high linear readability (`0.885–0.976`), but the final output $y=vd$ stays stuck around `0.50`, which is exactly the level of the $cd$ sub-term in the raw quadratic baseline (`0.488`). Only at the ICL layers `L1` and `L2` does $y$ jump to `0.839` and `0.945`.
     - In cross-fit transfer (a probe trained on one fit tested on unseen fits), the order in which the three quantities recover is: $v$ first, then $u$, and $y$ last (for example, at `L2` the three show this ordering, and the within-fit correlation of early $v$ is consistently higher than that of $u$).
   - **Conclusion**: Multi-step cascade computation is not accomplished all at once inside the model. The half of the $y$ signal that can be read out at the `CA` stages comes mainly from a lower-order local term ($cd$); the full three-step interaction ($abd + cd$) takes linear-subspace shape only at `L1–L2`. In addition, the intermediates align at different speeds across contexts: early $v$ looks "steadier" largely because it contains the linearly readable $c$.

5. **Methodological cautions from context coefficients, noise features, and task-vector intervention (WCL Appendix G protocol)**
   - **Purpose**: Finally, we combined three key control and intervention experiments to ask: first, when the multiplication coefficient varies with context, does the model compute a "bare $ab$" that is invariant across contexts, or an output contribution scaled by the coefficient? Second, if we insert useless noise features, does the model simply filter them out in its representations? Third, when we use the WCL Appendix G mean-difference task-vector protocol for steering, is the test-set MSE improvement really causal evidence?
   - **Design**: We made a targeted design for each of the three tasks:
     1. In `context_coeff` ($y=\alpha_{\text{ctx}}(ab)+\beta_{\text{ctx}}c$), each of the 20 fits has its own coefficients $(\alpha_{\text{ctx}}, \beta_{\text{ctx}})$; we focused on comparing the cross-fit transfer of "bare $ab$", "$\alpha ab$", and "$y$".
     2. In the `noise` task, we probed the layer-wise linear readability of the zero-weight features $n_1, n_2$, and compared the original column order with the permuted order.
     3. On all six tasks we ran the WCL Appendix G mean-difference steering protocol. WCL ran this experiment only for the multiplication task $y=ab+c$ on TabPFN-2.5; we port it to `TabPFN-3.5-fast` and extend it to all six tasks, using 3 pairs of random seeds, `(model_seed, steering_seed) = (42,43), (43,44), (44,45)`. Using additive queries with $b=0$ as the baseline, we selected the injection strength $\alpha$ on validation, measured the MSE improvement on test, and compared it with random, shuffled, and reversed control directions as well as with the theoretical conditional-mean ceiling.
   - **Observations**:
     - **Context coefficients**: for cross-fit transfer at `L2`, bare $ab$ reaches only $R^2 = 0.454$, while the coefficient-scaled $\alpha ab$ reaches `0.785` and the final $y$ reaches `0.856` (at `L7`: `0.684 / 0.893 / 0.923`).
     - **Noise features**: from `E0` to `L7`, the linear probe readability of $n_1, n_2$ stays at about `1.000` (falling only slightly at `L8/LN` to `0.977–0.996`); nevertheless, the `FD` stages still form the $ab$ signal only on `{a,b}` co-occurrence tokens.
     - **Task-vector intervention**: among the six tasks, only `hidden_abs` and `hidden_quad` show large validation MSE improvements of `29–35%`; the other four tasks mostly select $\alpha=0$ or a very small value on validation, and their test changes stay within the roughly `±1%` sampling noise floor. A simple calculation shows why: when the additive query sets $b=0$, using only the visible $a$ and $c$ to form the conditional expectation (`hidden_abs`: $c-0.798a$; `hidden_quad`: $c+a^2$) can already give a theoretical MSE reduction ceiling of about `31.8%` and `30%`, respectively; moreover, random and shuffled directions at large $\alpha$ also produce clear improvements.
   - **Conclusion**: Context coefficients act directly on the output subspace, rather than maintaining across fits a coefficient-free "universal bare-$ab$ direction". When handling irrelevant noise, the model does not "delete" the noise features at the representation level; instead, it relies on the structural mechanisms of co-occurrence and aggregation to locate the effective interaction. Most importantly, the seemingly impressive gains of mean-difference steering on the hidden variants can largely be explained by "the visible conditional-mean shortcut when the additive query sets $b=0$", and **cannot directly be treated as causal evidence that the model recovers the hidden computation at the sample level**. Genuine causal verification in the future must first subtract the conditional-mean baseline, or switch to an experimental design in which the conditional mean does not leak.

---

## 1. Introduction

Tabular foundation models match or exceed gradient-boosted trees on small/medium structured data through in-context inference, but their internal computation on compositional arithmetic tasks remains opaque. This work is a **reproduction and extension** study built on TTLG. The framework of the main paper, TTLG (Gupta et al., arXiv:2601.08181), suggests that early layers expose an intermediate product $a\cdot b$ to linear probes, token probes reveal an `{a,b}` co-occurrence constraint, and cross-fitting separates fit-specific coordinate alignment from cross-support invariant task subspaces. Its follow-up WCL (Gupta et al., arXiv:2606.12917) further applies activation patching, attention-head ablation, and attention entropy for causal localisation, and proposes the contrastive activation-steering protocol in Appendix G to test whether a mean-difference task vector carries causal effect. We reproduce TTLG's probing and cross-fit pipeline on `TabPFN-3.5-fast`, complete the WCL Appendix G task-vector study for the baseline $y=ab+c$, extend that protocol to all six formulas, and contribute independent extensions in three areas: mechanism variants, the three-level decomposition of cross-fit transfer, and the investigation of conditional-mean confounding, to answer:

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

![TabPFN-3.5-fast model architecture and forward hook stages](../figures/fig_model_architecture.png)

**Model architecture (schematic).** Schematic of the TabPFN-3.5-Fast model architecture and its forward hook stages. It is drawn from `tabpfn/architectures/tabpfn_v3_5.py`, the configuration of `tabpfn-v3.5-fast-20260909.safetensors`, and Sections 3.1–3.2 of the TabPFN-3.5 Technical Report (Prior Labs Team, 2026). Six panels follow the forward pass: input and feature grouping, group embedding (`E0`), the feature-distribution embedder (`FD1–FD3`), the column aggregator (`CA1–CA3`), the ICL transformer (`L0–L8`, `LN`), and the prediction heads; the footer lists the 17 hooked stages, and the stage labels (`E0`, `FD1–FD3`, `CA1–CA3`, `L0–L8`, `LN`) match the probe hooks used throughout this report. A more detailed earlier schematic is retained in [`figures/fig_tabpfn_v3_5_architecture.png`](../figures/fig_tabpfn_v3_5_architecture.png).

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

**Task vector / activation steering (protocol from WCL Appendix G)**: This protocol is taken from the contrastive activation-steering experiment in Appendix G of *Where Computation Lives Inside TabPFN* (Gupta et al., arXiv:2606.12917). On TabPFN-2.5 (`tabpfn==6.3.1`, 18 layers) WCL covered only $y=a\cdot b+c$: it injected the mean activation difference $\delta$ between a multiplicative batch and an additive batch with $b=0$ into the Layer 0 residual stream and, using a 512 train / 256 val / 256 test split, reported a direction that is consistent across splits (train–val cosine `0.71`) but ineffective as an intervention (at the validation-selected $\alpha$, test MSE improvement about `+0.0%` and recovery about `-0.8%`). We port it to `TabPFN-3.5-fast` and extend it to all six tasks. We run the experiment three times with different random seeds: `(model_seed, steering_seed) = (42,43)`, `(43,44)`, and `(44,45)`; independent fit data have 2000 rows (1600 context), and the steering batch has 1024 rows split 512 train / 256 val / 256 test. We contrast the multiplicative batch $X$ with the additive batch $X_{\text{add}}$ ($b=0$, other features unchanged): `target_y = y(X)`, `baseline_y = y(X_add)`. On train, $\delta=\mathrm{mean}_i h(X_i)-\mathrm{mean}_i h(X_{\text{add},i})$. For query rows only, $\alpha\delta$ is injected at a site for $\alpha\in\{0,0.1,0.2,0.5,1,1.5,2,3,5,10\}$; $\alpha$ is selected on val by maximal MSE improvement, and test reports MSE improvement percentage `mse_impr=100*(baseline_mse-steered_mse)/baseline_mse` and per-sample recovery `recovery=mean((steered_y-baseline_y)/(target_y-baseline_y))` over $|\mathrm{gap}|>10^{-6}$ (also for `gap>0.2`). Sites are `L0` (input residual to `icl_blocks[0]`, 1024-d), `L2`, `L5` (block outputs), and `LN` (`output_norm` output). Controls use a same-norm random direction, row-shuffled $\delta$, and the negative $-\delta$. Geometry metrics are train–val cosine of $\delta$, $\|\delta\|$, median per-sample difference norm `psm_med`, and collapse ratio `psm_med/||δ||`.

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

Taken together, the six tasks share several patterns:

1. **Whether `FD1` exposes `ab` depends on the task and on how tokens are grouped.** In the noiseless `C=4` tasks and in the abs/context tasks, `FD1` already gives a fairly strong readout of `ab` (about `0.55–0.66`). In the original-order `C=6` noise task, however, the stage-level `FD1` readout is close to 0, with only the `{a,b,n2}` token reaching `0.137`; after permuting the input columns it returns to `0.561`. In the cascade task, the first product `u` appears only at `FD2`, and the `FD1` readout of `v` mainly reflects the linearly readable `c`. For these reasons, "`FD1` completes multiplication" should not be treated as a general conclusion.

2. **Token co-occurrence is robust, but cross-column aggregation removes the constraint from `CA1` onward.** During `FD1–FD3`, `ab` readouts are positive only on tokens that contain both `{a,b}` (in the permuted noise task both such tokens are high, and in cascade only `col2={a,b,d}` is high). Starting at `CA1`, feature tokens begin to mix: for example, in hidden_quad `col0={a,c,fp}` and in cascade `col1={a,c,fp}` can both read out `ab`. At the same time, information converges from `FEAT_all` into `CLS_all`, and by `CA2` the CLS readout matches or exceeds that of the feature tokens.

3. **Linear readability of an output does not mean the computation is complete.** In the cascade task, the linear readout of `y` stays near `0.50` throughout `CA1–CA3`, matching the level of the `cd` sub-term in the raw quadratic baseline; it jumps to `0.84/0.945` only at `L1–L2`. In hidden_abs, the relatively high `f/y` readout at `E0` comes from the linearly readable components `c` and `a`. In hidden_quad, the `E0` mean is inflated by a few extrapolating seeds, so medians need to be read alongside it. In noise, the `E0` readout of `y=0.463` likewise matches the linear-`c` baseline of `0.482`.

4. **Cross-fit results warn against treating a high single-fit score as a stable direction.** This is clearest in context_coeff: at `L2`, the cross-fit transfer of bare `ab` is only `0.454`, compared with `0.785` for the coefficient-scaled $\alpha ab$ and `0.856` for the final `y`. Across tasks, `y` usually transfers better than `ab`, because `y` contains a linearly readable `c` or `cd` component. In the cascade task the recovery order is `v` first (which mainly contains `c`), then `u`, and finally `y`; hidden_quad recovers latest (at `L2` its `ab` is `0.648`, reaching `0.866` only after `L4`). In addition, Ridge weight cosines are low for every formula (about `0.04–0.51`), so they cannot be used to judge subspace invariance.

5. **The clearest message from task vectors (WCL Appendix G protocol) is a methodological warning.** Mean-difference directions themselves are very stable across seeds (`L0–L5` cosine `0.98–0.995`), yet only hidden_abs and hidden_quad, which have an additive conditional-mean shortcut, obtain large MSE improvements on validation; random control directions at large $\alpha$ bring similar improvements. The other four tasks, which have no shortcut, all select $\alpha=0$ or a value near 0 on validation and show no test gain beyond the noise floor. `LN` injection has almost no effect on any formula. To test whether the hidden variants truly recover the causal computation, the baseline must be replaced by the conditional mean ($c-0.798a$ / $c+a^2$), or the task must be designed so that its conditional mean is zero and leaks no information about the hidden term.

---

## 4. Discussion, Limitations, and Future Work

### 4.1 Scope and Limitations

1. **Linear decodability is not causal computation.** A linear probe only shows that a linearly readable component exists in the representation at a given stage; it cannot show that the forward computation causally depends on that direction, nor can it separate "the model encodes raw information nonlinearly at an early stage" from "the intermediate quantity has already been computed". For example, an MLP probe at `E0` already reaches `0.975–0.985`.

2. **Early trajectories are sensitive to token grouping and column arrangement.** Feature grouping follows `torch.roll` shifts of `-(1,2,4)`; for `C=4`, each token covers 3/4 columns with repeats, so it is not a leave-one-column-out design. In the noise task, a single permutation of the input columns already moves early `FD1` from `0.002` to `0.561`, while the end-to-end result and the representations from `L2` onward stay essentially unchanged. At present we cannot tell whether this change comes from token position, fingerprint slot, or the random state of the internal shuffle; repeated permutations are needed to separate them.

3. **The model and data setting are fairly narrow.** All results come from a single checkpoint, `TabPFN-3.5-fast`, with `n_estimators=1`, `random_state=42`, Fingerprint ON, and independent standard-normal features. In context_coeff, coefficients are drawn once per fit and there are only 20 fits (the mean of $|\alpha|$ is 1.16, with 16 positive and 4 negative). Multiple estimators, correlated features, non-Gaussian distributions, and real tabular data are not yet covered.

4. **Cross-fit variance and metrics need careful interpretation.** Four-fold grouped cross-validation has few folds; early raw cross-fit $R^2$ is strongly affected by a large $\|\mathrm{bias}\|$, so within-group $\mathrm{corr}^2$ and $\|\mathrm{bias}\|$ should be read together. In high-dimensional correlated representations, Ridge weights are not unique and weight cosine is unreliable. The `E0` mean of hidden_quad is also affected by a few LOOCV extrapolation outlier seeds (medians are reported alongside), and its target contains the quartic term $a^2b^2$, which is heavy-tailed and makes test MSE noisy.

5. **Task-vector analysis has limited statistical power and confounds.** We used only 3 pairs of random seeds, one run each, with 256 test rows per run; repeated $\alpha=0$ runs on noise show that the test MSE improvement metric itself has a noise floor of about $\pm1\%$. The large validation improvements of hidden_abs and hidden_quad are entangled with the theoretical conditional-mean ceilings under the additive query (31.8%/30%) and cannot be separated. `LN` and deeper-site injection have no practical effect. These results do not show that "no causal direction exists"; they only show that mean-difference directions are not selected on validation for tasks without a shortcut, and that hidden variants require dedicated baseline controls. WCL itself also used only a single task ($y=ab+c$) and a single direction estimator (mean-diff), and explicitly labels the Appendix G result as preliminary.

### 4.2 Future Work

- **Conditional-mean-corrected steering controls.** For hidden_abs and hidden_quad, use $c-0.798a$ / $c+a^2$ as an analytic baseline, or design a new hidden formula with $E[y|a,0,c]=c$ (for example, let $b$ enter through an odd function so that the hidden term has zero conditional mean at $b=0$). This separates genuine sample-specific recovery of the computation from a shift in the conditional mean.
- **More random-seed repeats and better-matched controls.** Increase the number of seed pairs, report the average test MSE together with its sampling variance or noise floor instead of only per-sample ratios, and make the random-direction control go through the same validation $\alpha$-selection procedure as the main direction so that their selection budgets match.
- **Activation patching and structural ablation.** Under the two forward passes $X$ and $X_{\text{add}}$, run activation patching and ablation on selected stages, tokens, and CLS blocks to distinguish "this representation is sufficient for the task" from "the forward computation causally requires it". For cascade, identify which tokens or attention heads carry the $y$ direction at `L1/L2`; for context_coeff, examine how the sign and magnitude of $\alpha$ are read from the support set and multiplied onto the $ab$ subspace.
- **Systematic feature-permutation and grouping experiments.** Run multiple input-column permutations and `FEATURE_SHIFT_METHOD` controls on the noise and `C=4` tasks to pin down what causes the sensitivity of early FD trajectories, and report invariance of end-to-end results separately from non-invariance of the representation trajectory.
- **More formulas and real data.** Extend to deeper nesting, more noise features, different noise amplitudes (for example, a sweep over $\epsilon n$), non-Gaussian or correlated inputs, and real tabular tasks, to test whether the layer gaps and the cross-fit recovery order are general.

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
