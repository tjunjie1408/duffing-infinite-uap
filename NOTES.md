# Duffing reading and audit card

## Pass 1 · Paper and claim

Ábel Ságodi and Il Memming Park study when a learned vector field can approximate a target's flow over an infinite horizon outside a set of initial conditions of small measure. They distinguish basin mismatch (B-type), accumulating phase error (P-type), and discretization of a continuous attractor (D-type). The Duffing experiment illustrates B-type error with two stable spirals and a saddle whose stable manifold divides the two basins. Small field errors can shift that boundary, sending nearby trajectories to different wells.

Figure 4A shows where the largest sampled trajectory errors occur. Figure 4B shows the fraction of starts exceeding each error threshold. Appendix F.1 reports **3 switches out of 8,100 starts**, **99.96% agreement**, typical sampled error of order `10^-3`, and exceedance fractions of **0.014**, **0.007**, and **0.004** at ε = 0.05, 0.10, and 0.20. These are paper targets. This audit covers the released fit's sampled finite-horizon behavior. The theoretical result concerns all time and the measure of a set of initial conditions. [Figure 4 and §6](https://arxiv.org/html/2602.08640v6#S6) · [Appendix F.1](https://arxiv.org/html/2602.08640v6#A6.SS1) · [Task card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.08640.json)

## Pass 2 · Formula to upstream code

The references below are at commit `6659b050b8d03e1fdf25c3baa529bbf8566de296`. Upstream uses Python 3.10.16, NumPy 1.26.0, SciPy 1.15.3, PyTorch 2.1.2 (CPU), and Matplotlib 3.5.0 in its tested setup. The numerical harness uses float64, a CPU device, and four PyTorch threads. The checkpoint is a self-trained, float64 state dict with SHA-256 `71f793b08c7eecee23f8702e6a2d58f86233e4c0154b2dcf6fda97a2a49fda40`. [Upstream setup](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/requirements.txt#L7-L14) · [Checkpoint provenance](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/models/SOURCES.md#L3-L9)

| Formula or operation | Pinned file and lines |
| --- | --- |
| Duffing field $f(x,y)=(y,x-x^3-0.5y)$ and Jacobian $J_f(x,y)=\begin{pmatrix}0&1\\1-3x^2&-0.5\end{pmatrix}$ | [`harness.py:111–126`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L111-L126) |
| $\hat f_\theta$ is an MLP with widths 2 → 64 → 64 → 2 and two tanh activations. Integrator uses the extracted weights in NumPy. | [`harness.py:173–184`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L173-L184), [`harness.py:274–297`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L274-L297) |
| Load `models/duffing_w64_d2.pt`. The fallback uses $\mathrm{MSE}(\hat f,f)+\mathrm{MSE}(J_{\hat f},J_f)$, 8,000 uniform samples, 5,000 full-batch epochs, Adam with initial learning rate 0.002 and cosine annealing, seed 0. | [`run_duffing.py:23–38`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/run_duffing.py#L23-L38), [`harness.py:193–249`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L193-L249) |
| $z_0\in[-2,2]^2$ on an inclusive 90 × 90 Cartesian grid. Classical RK4 advances by 0.01 with every fifth state saved, giving 601 samples at $t_j=0.05j$, $j=0,\ldots,600$. | [`make_duffing_panels.py:18–24`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/make_duffing_panels.py#L18-L24), [`harness.py:125`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L125), [`harness.py:300–316`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L300-L316) |
| $e_i=\max_j\lVert z_i(t_j)-\hat z_i(t_j)\rVert_2$. Basin agreement compares $\operatorname{sign} x_i(30)$ with $\operatorname{sign}\hat x_i(30)$. | [`harness.py:319–327`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L319-L327), [`make_duffing_panels.py:23–24`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/make_duffing_panels.py#L23-L24) |
| $\hat\delta(\varepsilon)=\#\{i:e_i>\varepsilon\}/8100$ in Figure 4B. The printed empirical Eq. (7) uses $\geq$. | [`harness.py:330–332`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/common/harness.py#L330-L332), [`make_duffing_panels.py:45–50`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/make_duffing_panels.py#L45-L50), [Eq. (7)](https://arxiv.org/html/2602.08640v6#A6.E7) |
| At the saddle the stable eigenvalue is $\lambda_-=(-0.5-\sqrt{4.25})/2$. The source uses a unit vector along $(1,\lambda_-)$, launches at both signed offsets of length $10^{-4}$, then traces backward using RK4. It applies the same origin and reference eigendirection to both overlays. | [`run_duffing.py:41–54`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/run_duffing.py#L41-L54), [`make_duffing_panels.py:25–34`](https://github.com/Asagodi/uap-infinite-time-code/blob/6659b050b8d03e1fdf25c3baa529bbf8566de296/uap/demos2d/make_duffing_panels.py#L25-L34) |

## Pass 3 · Independent numerical audit

1. **Replay the source protocol.** Read the hashed model and run both fields with float64 RK4 at step 0.01. Record each start, its maximum sampled Euclidean error, both final x coordinates and the basin-switch flag. Retain exact counts and fractions. Treat the sign at $x=0$ as its own label, as in the source. Compare three switches exactly and compare the fractions to their reported three-decimal precision.
2. **Establish convergence.** Integrate both fields again at RK4 step 0.005 and with SciPy DOP853 at `rtol=1e-10` and `atol=1e-12`, all on the same 601 output times. Report each flow's per-start maximum trajectory gap and label changes. DOP853 uses a shared adaptive step within each batch, so rerun numerically marginal starts individually with tighter tolerances and step 0.0025 RK4 before interpreting disagreements. Use convergence on those runs to set numerical tolerances before deciding checkpoint agreement. If labels or threshold counts remain unstable, report the affected starts and leave that part of the result inconclusive.
3. **Audit threshold membership.** For ε = 0.05, 0.10, 0.20, report both $>$ and $\geq$ counts and their difference, which is the exact-equality count. Use the strict version for comparison with the source. Check membership changes across the three solver pairs and inspect per-start distance from the threshold against the observed solver gaps. A one-point difference is $1/8100$.
4. **Locate the errors.** Trace the two reference stable-manifold branches backward from a $10^{-6}$ displacement with DOP853. The Duffing energy $E=y^2/2+x^4/4-x^2/2$ rises in backward time. Trace until $E$ reaches its maximum on $[-5,5]^2$, which covers every point that could be closer to any grid start than the origin. Use the shortest Euclidean distance to the traced line segments. Repeat with a smaller displacement and finer trace sampling for distance-sensitive points. Plot median and 90th-percentile error by distance, with counts and flipped starts. Compare the fraction of exceeding starts within one grid spacing of the boundary with the fraction of **all** starts in that region. Little or no enrichment would weigh against the claimed localization. Rebuild the phase-plane map and exceedance curve from the exported CSVs. To audit a learned overlay, solve for its own saddle and use the local stable eigenvector before comparing it with the source overlay.
5. **Record evidence.** Keep logs, per-start data, environment and checkpoint provenance, and solver sensitivity with each replay. Use three real runs for submission unless the exported evidence supports the validator's deterministic route. Keep the from-scratch paired audit under `outputs/retrain/`.

### CPU measurements

All three solvers found **3 basin switches out of 8,100** (99.963% final x-sign agreement). The primary RK4 median maximum sampled error was 0.003686 and the largest was 2.284649. The switch target is exact. The fraction tolerance is ±0.0005, half the last reported decimal place.

| ε | Strict `>` count | Inclusive `≥` count | Replay fraction | Paper fraction |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 114 | 114 | 0.014074 | 0.014 |
| 0.10 | 54 | 54 | 0.006667 | 0.007 |
| 0.20 | 32 | 32 | 0.003951 | 0.004 |

There were zero exact threshold ties, zero final-sign changes for either flow, and zero strict or inclusive threshold membership changes across solver pairs. Each start's error margin exceeded its observed solver-gap bound at all three thresholds. No individual tight-tolerance trajectory integrations were needed.

| Solver pair | Max reference trajectory gap | Max learned trajectory gap |
| --- | ---: | ---: |
| RK4 0.01 vs RK4 0.005 | 4.61e-6 | 1.28e-4 |
| RK4 0.01 vs DOP853 | 4.92e-6 | 1.37e-4 |
| RK4 0.005 vs DOP853 | 3.03e-7 | 8.55e-6 |

### Separatrix localization

The band within one grid spacing (4/89 ≈ 0.04494) contains **534 of 8,100 starts (6.59%)**. All basin switches lie within 0.00102 of the reference separatrix. The tighter reference trace, with a `1e-7` launch offset, `0.001` sampling interval and DOP853 tolerances `1e-12`/`1e-14`, changed distances by at most `6.63e-6`. All 8,100 starts retained their band assignment.

| Error threshold | Within band | Outside band | Share of exceedances within band | Within-band rate ÷ grid rate |
| ---: | ---: | ---: | ---: | ---: |
| > 0.05 | 113/534 (21.16%) | 1/7,566 (0.0132%) | 99.12% | 15.04× |
| > 0.10 | 54/534 (10.11%) | 0/7,566 | 100% | 15.17× |
| > 0.20 | 32/534 (5.99%) | 0/7,566 | 100% | 15.17× |

The appendix describes a basin diameter of approximately 1.8. The replay's largest transient Euclidean trajectory gap was 2.285, while the three reported fractions and final basin agreement reproduced to their stated precision.

### Repeatability and submission status

Two six-process replays took 214.934 s and 213.521 s wall time and completed cleanly with exit code 0. A third repeat was **NOT RUN** under the time rule, as the two full replays already matched byte for byte across all exported scientific CSVs and matched in all JSON observations apart from timing across same-platform replays (an independent Linux clean-room replay matched all counts, switches, and threshold membership identically within <= 4e-12 floating-point rounding).

The local validator accepted layout, results schema, environment pinning, and static entrypoints. The non-consent manifest fields passed. The stock manifest and consent gates remain open until the owner selects a license and completes consent.

See [submission results](claims/duffing_fig4/results.json) for the per-run provenance and unrounded measurements, and [distance bins](figures/separatrix_distance_bins.csv) for the sample sizes and quantiles.

## Secondary From-Scratch C¹ vs. C⁰ Retraining Audit

Each seed uses the same sampled locations and initial parameters for both loss weights. The target is the pinned upstream Duffing system with damping 0.5. The model has two 64-unit Tanh hidden layers, float64 CPU arithmetic, four PyTorch threads, and 5,000 full-batch updates with Adam (initial learning rate 0.002) and cosine annealing. The C⁰ label describes the objective. Both learned fields are smooth.

The upstream field metric uses a 200×200 grid and reports Euclidean field error and Frobenius Jacobian error. For each fitted field and the bundled checkpoint, we evaluate 8,100 starts on the replay grid at horizon 30 with samples every 0.05. The solvers are RK4 with steps 0.01 and 0.005, and DOP853 with relative tolerance `1e-10` and absolute tolerance `1e-12`. Basin switches compare the sign of final x. Exceedances use maximum sampled trajectory error. Terminal error uses the Euclidean gap at time 30.

The separatrix band contains starts within one grid spacing (4/89) of the reference curve. Enrichment divides the fraction of exceedances in the band by the fraction of grid starts in the band. Enrichment is undefined when there are zero exceedances.

### Measured cloud results (`duffing-retrain-c1c0-v1`)

- **Cloud provenance & pilot gate:** Executed via detached Modal app `ap-oeWauX9NsG0SeZ6Y9pZmLY` (`orchestrate_retrain`, controller call `fc-01M8RM60WH4TEY8SCZ8HRV7B78`, wall time `1,413.472 s`; 10 worker calls totaling `3,089.182 s` across `max_containers=4`, recorded Modal billing **`$0.23550279`** = `$0.17644430` CPU + `$0.05826229` memory + `$0.00079620` network egress). Seed-0 C¹ pilot (`fc-01M8RM6FEQP9S40JVY2Q8HSFEY`, `execution_time_seconds = 673.068 s`) cleared `pilot-gate.json` (`pilot_seconds = 711.037 s < 3600 s`, `projected_cost_usd = $0.518071 <= $10`).
- **Exact upstream checkpoint reproduction (`c1` seed 0 vs `duffing_w64_d2.pt`):** From-scratch C¹ retraining at seed 0 matched the bundled upstream checkpoint (`SHA-256: 71f793b08c7eecee23f8702e6a2d58f86233e4c0154b2dcf6fda97a2a49fda40`) to **`max_abs_parameter_delta = 8.174e-15`** (`l2_parameter_delta = 3.631e-14`), field error differences `<= 5.08e-15`, and identical 3-solver trajectory counts (`3` switches; `114 / 54 / 32` strict & inclusive exceedances).
- **Cross-solver sensitivity across all 11 models:** Comparing `RK4 (dt=0.01)`, `RK4 (dt=0.005)`, and `DOP853 (1e-10/1e-12)` yielded **`0` basin-membership changes** and **`0` strict or inclusive threshold-membership changes** at `0.05`, `0.10`, and `0.20` on every `90×90` grid (10 retrained fits plus the bundled reference).

| Metric (mean ± sample SD, 5 seeds) | C¹ (`c1=1.0`) | C⁰ (`c1=0.0`) | Paired `C¹ − C⁰` | Bundled (`duffing_w64_d2.pt`) |
|---|---:|---:|---:|---:|
| Training time (`s`) | `233.19 ± 72.49` | `52.03 ± 20.82` | `+181.16 ± 68.35` | — |
| Evaluation time (`s`) | `196.06 ± 109.64` | `130.90 ± 67.30` | `+65.16 ± 151.13` | — |
| `eta_c0_sup` (`200×200`) | `0.010995 ± 0.001787` | `0.099267 ± 0.010092` | `-0.088272 ± 0.009291` | `0.009374` |
| `eta_c0_mean` (`200×200`) | `0.001349 ± 0.000150` | `0.005661 ± 0.000901` | `-0.004312 ± 0.000972` | `0.001239` |
| `eta_c1_sup` (`200×200`) | `0.218568 ± 0.019718` | `1.577052 ± 0.099150` | `-1.358484 ± 0.089999` | `0.193608` |
| `eta_c1_mean` (`200×200`) | `0.010943 ± 0.000862` | `0.070817 ± 0.010534` | `-0.059874 ± 0.010614` | `0.010756` |
| Basin switches (`8,100` starts) | `5.2 ± 3.96` (`99.936%`) | `13.8 ± 8.93` (`99.830%`) | `-8.6 ± 12.03` | `3` (`99.963%`) |
| Exceedance `> 0.05` (`count / %`) | `152.0 ± 84.30` (`1.877% ± 1.041%`) | `473.0 ± 201.75` (`5.840% ± 2.491%`) | `-321.0 ± 267.86` (`-3.963% ± 3.307%`) | `114` (`1.407%`) |
| Exceedance `> 0.05` enrichment | `14.850× ± 0.188×` | `9.718× ± 0.468×` | `+5.133× ± 0.603×` | `15.035×` |
| Exceedance `> 0.10` (`count / %`) | `74.8 ± 43.96` (`0.923% ± 0.543%`) | `237.0 ± 120.81` (`2.926% ± 1.491%`) | `-162.2 ± 152.94` (`-2.002% ± 1.888%`) | `54` (`0.667%`) |
| Exceedance `> 0.10` enrichment | `15.169× ± 0.000×` | `12.242× ± 1.034×` | `+2.927× ± 1.034×` | `15.169×` |
| Exceedance `> 0.20` (`count / %`) | `36.6 ± 18.53` (`0.452% ± 0.229%`) | `106.4 ± 64.11` (`1.314% ± 0.792%`) | `-69.8 ± 75.20` (`-0.862% ± 0.928%`) | `32` (`0.395%`) |
| Exceedance `> 0.20` enrichment | `15.169× ± 0.000×` | `14.781× ± 0.291×` | `+0.388× ± 0.291×` | `15.169×` |
| Mean terminal error (`RK4`) | `0.001952 ± 0.000902` | `0.005866 ± 0.002712` | `-0.003914 ± 0.003305` | `0.001513` |

- **Diagnostic summary:** Adding Jacobian supervision (`c1=1.0`) improved `eta_c0_sup` (`~9.0×` lower mean error), `eta_c1_sup` (`~7.2×` lower), and exceedance counts on **14/15 paired `(seed, threshold)` comparisons** (**5/5** seeds at `ε = 0.05` and `0.10`, and **4/5** at `ε = 0.20`, where seed 2 had `61` vs `55`). Just as importantly, `C¹` eliminated almost all off-separatrix `>0.05` exceedances (`96.3%–99.1%` inside the `6.59%` band, enrichment `14.85×`, and `100%` / `15.17×` ceiling at `0.10` and `0.20`), whereas `C⁰` leaked `33%–41%` of its `>0.05` exceedances outside the separatrix band (`8.99×–10.12×` enrichment). Discrete basin switches improved for `C¹` on seeds `0, 1, 4` (`3 vs 17`, `2 vs 28`, `2 vs 10`) while `C⁰` had slightly fewer switches on seeds `2, 3` (`7 vs 10`, `7 vs 9`); this 5-seed paired switch difference (`-8.6 ± 12.03`) is not statistically significant at `n=5`. Per-fit training and evaluation durations in the summary table come from the Modal audit JSONs rather than [`figures/duffing_c1_vs_c0_retrain.csv`](figures/duffing_c1_vs_c0_retrain.csv). See [`figures/duffing_c1_vs_c0_retrain.png`](figures/duffing_c1_vs_c0_retrain.png) and [`figures/duffing_c1_vs_c0_retrain.csv`](figures/duffing_c1_vs_c0_retrain.csv).
