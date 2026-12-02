# Paper Reading & Independent Audit Report: Infinite-Time UAP / Duffing (`arXiv:2602.08640`)

- **Authors & Venue:** Ábel Ságodi and Il Memming Park ([arXiv:2602.08640v6](https://arxiv.org/html/2602.08640v6))
- **Pinned Upstream Code:** [`Asagodi/uap-infinite-time-code`](https://github.com/Asagodi/uap-infinite-time-code/tree/6659b050b8d03e1fdf25c3baa529bbf8566de296) @ `6659b050b8d03e1fdf25c3baa529bbf8566de296`
- **Target Claim Anchor:** `Figure 4A–B` & `Appendix F.1` — Sampled finite-horizon Duffing rollout agreement, basin-switch count, error exceedance fractions, and separatrix localization
- **Reproduction Status:** **`VERIFIED` (`deterministic: true`, two matched 6-worker CPU replays complete)**
- **Primary Stack:** PyTorch `2.1.2+cpu`, NumPy `1.26.0`, SciPy `1.15.3` (`DOP853`), Matplotlib `3.5.0`, Python `3.10.16`

---

## 0. IMRaD Structural Deconstruction Map

*Why read non-linearly: IMRaD reflects paper exposition rather than numerical validation order. Recall that **R = Results (empirical evidence)**, not "Reason"—distinguishing infinite-horizon theoretical guarantees from finite-horizon numerical sampling is critical.*

| IMRaD Section | Paper Scope & What the Authors Argue | What to Extract During Audit |
|---|---|---|
| **I — Introduction** | Standard finite-horizon Universal Approximation Theorems (UAPs) fail over infinite horizons in three distinct failure modes: **B-type** (basin mismatch across separatrices), **P-type** (accumulating phase drift), and **D-type** (spurious discretization of continuous attractors). | Pinpoint the core thesis: topological/structural alignment near hyperbolic saddles and attractors—not small pointwise vector-field $L^2$ error alone—governs long-horizon rollout fidelity. |
| **M — Methodology** | Proves $C^1$ / structural UAP conditions outside sets of small Lebesgue measure and evaluates a 2D bistable damped Duffing neural ODE trained with combined value + Jacobian ($C^1$ Sobolev) loss on `duffing_w64_d2.pt`. | Extract exact Duffing parameters, MLP widths (`2 -> 64 -> 64 -> 2`), sampling domain (`[-2, 2]^2`, `90 × 90`), integration horizon (`T=30`), RK4 step (`dt=0.01`), and `Eq. (7)` exceedance convention. |
| **R — Results** | **Figure 4A–B & Appendix F.1:** Reports **3 basin switches out of 8,100 starts** (`99.96%` agreement), typical error `O(10⁻³)`, and exceedance fractions **0.014, 0.007, 0.004** at thresholds `ε = 0.05, 0.10, 0.20`, visually clustered near the saddle stable manifold. | Check precision rounding (`3/8100 = 0.000370`, `114/8100 ≈ 0.014074`), verify whether fixed-step RK4 creates numerical basin flips near the separatrix, and quantify geometric enrichment explicitly. |
| **aD — Discussion** | Interprets finite-horizon failures near boundaries as evidence of fundamental obstruction near separatrices unless boundaries have controlled measure, contrasting theoretical $T \to \infty$ bounds against empirical `T=30` rollouts. | Separate finite-horizon verification of a released checkpoint (`duffing_w64_d2.pt`) from independent $C^1$ from-scratch seed sensitivity and separatrix boundary width sensitivity. |

---

## 1. Pass 1 (10–15 min): Non-Linear Skim & 5C Map

1. **Category:** Dynamical-systems numerical validation & error localization audit (`Neural ODE / Infinite-Time UAP`).
2. **Context:** Addresses limitations of classical Cybenko/Hornik UAPs and naive finite-horizon Neural ODE approximations on multistable systems with competing attractors.
3. **Contributions (Distilled to 2 Core Falsifiable Empirical Claims):**
   - On the `90 × 90` (`8,100`-start) grid of `[-2, 2]^2` over `T = 30`, the released $C^1$-trained MLP switches final attractor sign on **exactly 3 starts** (`99.963%` basin agreement) and yields exceedance fractions matching **0.014, 0.007, 0.004** at `ε = 0.05, 0.10, 0.20`.
   - Large finite-horizon trajectory discrepancies are sharply localized in a thin neighborhood around the reference basin separatrix rather than spread across basin interiors.
4. **Correctness & First-Instinct Red Flags:**
   - **Red Flag 1 (`>` vs `≥` Inequality Mismatch):** Appendix `Eq. (7)` prints inclusive `≥`, whereas source evaluation scripts compute strict `>`; equality-boundary sensitivity must be measured explicitly.
   - **Red Flag 2 (Fixed-Step RK4 Stability Near Saddles):** Using only `dt=0.01` fixed-step RK4 on 8,100 trajectories—some starting arbitrarily close to a hyperbolic saddle boundary—can misclassify marginal starts unless cross-checked against half-step RK4 and high-order adaptive integration (`DOP853`).
   - **Red Flag 3 (Qualitative Visual vs Quantitative Enrichment):** Figure 4A relies on visual inspection of a heatmap; measuring the exact enrichment factor inside one grid spacing (`4/89 ≈ 0.04494`) of the backward-traced separatrix turns visual impression into falsifiable geometry.
5. **Clarity:** The ODE, MLP weights checkpoint (with verified SHA-256), grid coordinates, and RK4 schedule are unambiguous; only the threshold inequality sign, separatrix overlay eigenvector convention, and solver convergence tolerances required code verification.

---

## 2. Pass 2 (45–90 min): Deep Methodology, Experimental Protocol & Formula-to-Code Audit

### 2.1 Governing Equations, Data Contract & Evaluation Protocol
- **Physical System (Damped Double-Well Duffing Oscillator):**
  $$\dot{x} = y, \qquad \dot{y} = x - x^3 - 0.5 y, \qquad J_f(x, y) = \begin{pmatrix} 0 & 1 \\ 1 - 3x^2 & -0.5 \end{pmatrix}$$
  with two stable spiral attractors at $(\pm 1, 0)$ separated by the stable manifold of the saddle at $(0, 0)$, whose stable eigenvalue is $\lambda_- = (-0.5 - \sqrt{4.25})/2 \approx -1.28078$.
- **Grid & Integration Schedule:** Inclusive Cartesian `90 × 90` grid over $z_0 \in [-2, 2]^2$ (`8,100` starts, spacing $\Delta = 4/89 \approx 0.044944$). Integrated from $t = 0$ to $T = 30.0$ in `float64` using RK4 (`dt = 0.01`), saving every 5th state (`601` samples at $t_j = 0.05 j$).
- **Basin & Error Definitions:** Per-start sampled max error $e_i = \max_{0 \le j \le 600} \lVert z_i(t_j) - \hat{z}_i(t_j) \rVert_2$; basin switch compares $\operatorname{sign} x_i(30)$ vs $\operatorname{sign} \hat{x}_i(30)$.
- **Protocol Boundaries:** `Checkpoint = duffing_w64_d2.pt` (`SHA-256: 71f793...a40`) | `Primary Solver = float64 RK4 (dt=0.01)` | `Cross-Check Solvers = RK4 (dt=0.005) + SciPy DOP853 (rtol=1e-10, atol=1e-12)` | `Tolerance = exact switch count (0), ±0.0005 for 3-decimal fractions`.

### 2.2 Formula-to-Code 1-to-1 Mapping Table

| Paper Equation / Protocol Step | Mathematical Meaning | Pinned Upstream File & Lines | Human Audit Finding (Parity / Discrepancy) |
|---|---|---|---|
| Duffing field $f(x,y)$ & Jacobian $J_f$ | $\dot{x}=y$, $\dot{y}=x-x^3-0.5y$ | [`harness.py:111-126`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L111-L126) | Exact match; reimplemented independently in [`evaluate_duffing.py:34-36`](claims/duffing_fig4/src/evaluate_duffing.py). |
| $\hat{f}_\theta$ MLP & extracted NumPy eval | `2 -> 64 -> 64 -> 2`, two `tanh` layers, `float64` | [`harness.py:173-184`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L173-L184), [`L274-297`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L274-L297) | Verified SHA-256 checkpoint loading (`71f793...a40`) and float64 NumPy inference matching PyTorch weights. |
| Secondary $C^1$ Sobolev training recipe | $\mathrm{MSE}(\hat{f},f)+\mathrm{MSE}(J_{\hat{f}},J_f)$, `8,000` pts, `5,000` epochs, Adam `lr=0.002` | [`run_duffing.py:23-38`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/run_duffing.py#L23-L38), [`harness.py:193-249`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L193-L249) | Primary claim evaluates released checkpoint; the paired from-scratch comparison is described below. |
| `Eq. (7)` exceedance fraction $\hat{\delta}(\varepsilon)$ | Fraction of 8,100 starts with error above $\varepsilon$ | [`harness.py:330-332`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L330-L332), [`make_duffing_panels.py:45-50`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/make_duffing_panels.py#L45-L50) | **Minor Discrepancy:** Source code computes strict `errors > eps` whereas `Eq. (7)` prints `≥`; audit checks both (`0` ties observed). |
| Saddle separatrix trace & overlay | Backward integration from $\pm 10^{-4} v_-$ | [`run_duffing.py:41-54`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/run_duffing.py#L41-L54), [`make_duffing_panels.py:25-34`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/make_duffing_panels.py#L25-L34) | Upstream uses reference saddle `(0, 0)` and reference eigendirection for both overlays; our audit uses `DOP853` (`offset=1e-6`, refined to `1e-7`) terminated by Duffing energy threshold `156.25`. |

### 2.3 Verified Paper-vs-Code Discrepancies & Implementation Traps
1. **Strict `>` vs Inclusive `≥` Inequality:** `make_duffing_panels.py` evaluates `>` while Appendix `Eq. (7)` prints `≥`. On all 8,100 grid starts across all three solvers, **`equal_count = 0`** at `0.05, 0.10, 0.20`, so both definitions produce identical counts (`114, 54, 32`).
2. **Transient Peak Error vs Basin Diameter:** Appendix F.1 refers to a basin separation/diameter scale around `1.8`, whereas the exact maximum transient Euclidean trajectory difference we measured on a basin-flipped trajectory is **`2.28465`**—important context when interpreting asymptotic vs transient `L∞` distance.

---

## 3. Pass 3 (2–3 h): Virtual Re-Implementation, 4-Dimension Audit & Verified Evidence

### 3.1 Closed-Book Virtual Re-Implementation Contrast
- **From-scratch design:** To validate a continuous-time neural surrogate on a bistable oscillator without artifacts, one would (a) run at least two numerical ODE solvers (explicit fixed-step + dense-output adaptive `DOP853`) and flag any near-boundary grid point whose error margin falls inside the inter-solver numerical gap, (b) compute true point-to-polyline geometric distances to a refined backward-traced separatrix, and (c) verify exact binary repeatability across clean parallel CPU runs.
- **Contrast with authors' design:** The paper evaluates a single fixed-step `RK4` pass without solver-gap bounds or quantitative separatrix-enrichment ratios; our independent harness ([`claims/duffing_fig4/src/evaluate_duffing.py`](claims/duffing_fig4/src/evaluate_duffing.py)) supplies all three missing controls.

### 3.2 Four-Dimension Reviewer Audit
1. **Assumption Audit:** The empirical test measures **finite-horizon ($T = 30$) agreement** of a **single released $C^1$ checkpoint**, not asymptotic $T \to \infty$ invariance for arbitrary random seeds. Because Duffing is strongly damped ($\gamma = 0.5$), trajectories away from the separatrix relax exponentially toward $(\pm 1, 0)$ well before $T = 30$.
2. **Baseline Fairness Audit:** Because Figure 4A–B audits one released checkpoint rather than comparing multiple trained baselines, numerical fairness depends on integrating both reference $f$ and learned $\hat{f}_\theta$ on identical time grids with matched tolerances (`RK4 dt=0.01`, `RK4 dt=0.005`, `DOP853 rtol=1e-10/atol=1e-12`). All three solvers agreed on **every single start's** final sign and threshold membership (`0` solver sensitivity changes).
3. **Metric & Tradeoff Audit:** High global accuracy (**99.963%** basin agreement, median max error **`0.003686`**) masks extreme tail errors (**`2.187` to `2.285`** on the `3` flipped starts), and **`99.12%`–`100%`** of all threshold exceedances sit inside a `6.59%` geometric band around the separatrix (`15.04×`–`15.17×` enrichment vs uniform grid density).
4. **Research Transfer Hook (`ApexPINN` / Follow-up SciML):**
   > *Transfer hypothesis:* When validating `ApexPINN` on multistable or bifurcating PDE/ODE flows, global grid MSE or median rollout error hides dangerous local basin flips; pair Jacobian-regularized ($C^1$) training with **multi-solver sensitivity audits and distance-to-separatrix error binning** to detect whether remaining model error stays strictly confined to codimension-1 dynamical boundaries.

### 3.3 Human-Led Independent Checks & Verified CPU Measurements
- **Determinism Across Clean Replays (AMD Ryzen 7 250, 6 CPU workers, `float64`):**
  - `run2` (`214.934 s` wall / `207.789 s` eval) and `run3` (`213.521 s` wall / `207.109 s` eval) produced **byte-identical CSVs across same-platform replays** (`per_start.csv`: `5f30f311...`, `reference_separatrix.csv`: `7c527c31...`, `exceedance.csv`: `850e548e...`; cross-OS replays match all counts and labels identically within `<= 4e-12` rounding), establishing `deterministic: true`.
- **Three-Solver Quantitative Verification ([`claims/duffing_fig4/results.json`](claims/duffing_fig4/results.json)):**

| Metric (`8,100` starts on `[-2, 2]^2`, `T=30`) | Paper Target (App. F.1) | `RK4 (dt=0.01)` | `RK4 (dt=0.005)` | `DOP853 (1e-10/1e-12)` |
|---|---:|---:|---:|---:|
| Basin Switches (`sign x(30)`) | `3` (`99.96%` agree) | **`3`** (`99.963%`) | **`3`** (`99.963%`) | **`3`** (`99.963%`) |
| Median Max Sampled Error | `O(10⁻³)` | `0.00368638` | `0.00368638` | `0.00368638` |
| Max Sampled Error | — | `2.284649` | `2.284653` | `2.284653` |
| Exceedance `ε = 0.05` (`>` / `≥`) | `0.014` | `114 / 114` (`0.014074`) | `114 / 114` (`0.014074`) | `114 / 114` (`0.014074`) |
| Exceedance `ε = 0.10` (`>` / `≥`) | `0.007` | `54 / 54` (`0.006667`) | `54 / 54` (`0.006667`) | `54 / 54` (`0.006667`) |
| Exceedance `ε = 0.20` (`>` / `≥`) | `0.004` | `32 / 32` (`0.003951`) | `32 / 32` (`0.003951`) | `32 / 32` (`0.003951`) |

- **Solver Sensitivity & Margin Bounds:** Max reference gap across solvers was `4.92e-6`, max learned gap was `1.37e-4`; minimum margin to any exceedance threshold was `8.47e-5` (at `0.10`), and **`0` starts** fell inside the observed solver-gap bound (`final_sign_changes = 0`, `membership_changes = 0`).
- **Separatrix Enrichment Audit (`band_radius = 4/89 ≈ 0.044944`, `534 / 8,100 = 6.593%` of grid):**
  - Within band: `113/114` (`99.12%`, **`15.04×`** grid rate) at `ε > 0.05`; `54/54` (`100%`, **`15.17×`**) at `ε > 0.10`; `32/32` (`100%`, **`15.17×`**) at `ε > 0.20`.
  - All `3` basin switches lie within `9.88e-5` to `1.02e-3` of the reference separatrix (`(-1.685, 0.202)`, `(-1.461, 0.966)`, `(-0.876, 0.966)`).
  - Finer backward trace (`offset=1e-7`, `sample_step=0.001`, `rtol=1e-12`, `atol=1e-14`) shifted max distance by `6.63e-6` and changed **`0`** band assignments.
- **Validation & `NOT RUN` Scope:** `pytest tests` **`12/12 passed`** (`py_compile` passed; standalone `run.sh` directly emits `"verdict": "verified"`, tolerances, and `separatrix_enrichment`), non-consent technical validator gates passed (`layout`, `results_schema`, `env_pinned`, `entrypoints_static`). Owner `consent` / HF Space submission pending.

---

## 4. Diagnostic Figures & Methodological Notes

- **Original Diagnostic Figures (`figures/`):**
  - Plot 1: [`duffing_phase_and_separatrix.png`](figures/duffing_phase_and_separatrix.png) (Phase-plane max error map + backward-traced separatrix & 3 basin switches; backing CSVs [`phase_grid.csv`](figures/phase_grid.csv) and [`reference_separatrix.csv`](figures/reference_separatrix.csv))
  - Plot 2: [`duffing_error_vs_separatrix_distance.png`](figures/duffing_error_vs_separatrix_distance.png) (Log-binned median & 90th-percentile error vs distance to separatrix; backing CSV [`separatrix_distance_bins.csv`](figures/separatrix_distance_bins.csv))
  - Plot 3: [`duffing_exceedance_curve.png`](figures/duffing_exceedance_curve.png) (Continuous strict `>` vs inclusive `≥` empirical exceedance curve; backing CSV [`exceedance_summary.csv`](figures/exceedance_summary.csv))
- **Methodological & Precision Notes:**
  - **Tail vs. median scale:** Although basin agreement is `99.963%` and the median maximum sampled trajectory error is `0.003686`, the `3` basin-flipped starts reach a peak transient error of `2.285` (`~620×` the median), with `100%` of errors `> 0.10` (`54/54`) and `> 0.20` (`32/32`) lying inside the `6.59%` band (`534/8100` starts within one grid spacing of the saddle's stable manifold).
  - **Geometric enrichment ceiling:** `15.169×` (`8,100 / 534`) is the geometric band ceiling whenever `100%` of exceeding starts fall inside the `6.59%` one-grid-spacing band.
  - **Cross-platform vs. same-platform repeatability:** Exported CSVs are byte-identical across repeated same-platform runs, while cross-OS CPU runs preserve identical integer counts, basin labels, and threshold memberships within `<= 4e-12` floating-point rounding.
  - **5-seed retraining scope:** `C¹` outperformed paired `C⁰` in `14/15` `(seed, threshold)` exceedance comparisons (`5/5` at `ε = 0.05` and `0.10`; `4/5` at `ε = 0.20`, where seed 2 had `61` vs `55`), whereas the 5-seed basin-switch difference (`5.2 ± 3.96` vs `13.8 ± 8.93`, paired `-8.6 ± 12.03`) is not statistically significant at `n = 5`.

## Secondary From-Scratch C¹ vs. C⁰ Retraining Audit

This experiment compares Jacobian-supervised fitting (weight 1.0) with field-only fitting (weight 0.0) over five matched seeds. Each arm receives the same 8,000 locations, initialization, architecture, and Adam schedule within each pair. The released Figure 4 checkpoint serves as an additional reference. See [the audit protocol](NOTES.md#secondary-from-scratch-c¹-vs-c⁰-retraining-audit) for solver and metric definitions.

The run uses four CPU threads per fit. Checkpoints contain the optimizer, scheduler and RNG states as well as the model weights. A retry resumes from the last committed 1,000-epoch checkpoint. The pilot repeats the three-solver evaluation for the bundled checkpoint so its field and trajectory metrics use the same code as the fresh fits.

- **Measured cloud run (`duffing-retrain-c1c0-v1`, Modal app `ap-oeWauX9NsG0SeZ6Y9pZmLY`):** All 10 units (`c1` and `c0`, seeds `0..4`) completed cleanly (`1,413.472 s` controller wall time, `3,089.182 s` cumulative worker execution across `max_containers=4`, recorded billing **`$0.23550279`**), clearing the pilot gate at `711.037 s` / `$0.518071` projected.
- **Seed-0 checkpoint reproduction:** From-scratch `("c1", 0)` training matched the bundled `duffing_w64_d2.pt` parameters within **`max_abs_parameter_delta = 8.174e-15`** (`l2_parameter_delta = 3.631e-14`), reproducing exact 3-solver `3` basin switches and `114 / 54 / 32` exceedances.
- **5-seed `C¹` vs `C⁰` comparison (RK4 / RK4-half / DOP853 had `0` membership changes across all 11 grids):**

| Metric (mean ± sample SD, 5 seeds) | C¹ (`c1=1.0`) | C⁰ (`c1=0.0`) | Paired `C¹ − C⁰` | Bundled |
|---|---:|---:|---:|---:|
| `eta_c0_sup` | `0.010995 ± 0.001787` | `0.099267 ± 0.010092` | `-0.088272 ± 0.009291` | `0.009374` |
| `eta_c0_mean` | `0.001349 ± 0.000150` | `0.005661 ± 0.000901` | `-0.004312 ± 0.000972` | `0.001239` |
| `eta_c1_sup` | `0.218568 ± 0.019718` | `1.577052 ± 0.099150` | `-1.358484 ± 0.089999` | `0.193608` |
| `eta_c1_mean` | `0.010943 ± 0.000862` | `0.070817 ± 0.010534` | `-0.059874 ± 0.010614` | `0.010756` |
| Basin switches (`8,100` starts) | `5.2 ± 3.96` | `13.8 ± 8.93` | `-8.6 ± 12.03` | `3` |
| Exceedance `> 0.05` (%) | `1.877% ± 1.041%` | `5.840% ± 2.491%` | `-3.963% ± 3.307%` | `1.407%` |
| Exceedance `> 0.05` enrichment | `14.850× ± 0.188×` | `9.718× ± 0.468×` | `+5.133× ± 0.603×` | `15.035×` |
| Exceedance `> 0.10` (%) | `0.923% ± 0.543%` | `2.926% ± 1.491%` | `-2.002% ± 1.888%` | `0.667%` |
| Exceedance `> 0.10` enrichment | `15.169× ± 0.000×` | `12.242× ± 1.034×` | `+2.927× ± 1.034×` | `15.169×` |
| Exceedance `> 0.20` (%) | `0.452% ± 0.229%` | `1.314% ± 0.792%` | `-0.862% ± 0.928%` | `0.395%` |
| Exceedance `> 0.20` enrichment | `15.169× ± 0.000×` | `14.781× ± 0.291×` | `+0.388× ± 0.291×` | `15.169×` |

- **Physical takeaway & figure:** `C¹` training consistently lowers field supremum errors by `~9.0×` and Jacobian supremum errors by `~7.2×`, cuts trajectory exceedance rates roughly three-fold across all three thresholds, and confines virtually all failures into the `6.59%` separatrix band (`15.169×` ceiling at `ε ≥ 0.10` on `5/5` seeds), whereas `C⁰` training still permits substantial off-separatrix drift (`9.72×` enrichment at `ε > 0.05`). See [`figures/duffing_c1_vs_c0_retrain.png`](figures/duffing_c1_vs_c0_retrain.png) and [`figures/duffing_c1_vs_c0_retrain.csv`](figures/duffing_c1_vs_c0_retrain.csv).
