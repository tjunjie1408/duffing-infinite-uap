---
title: NeurIPS26 repro 2602.08640
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: static
license: apache-2.0
tags:
  - neurips2026-repro
  - paper-2602.08640
---

# Duffing Neural ODE · Figure 4A–B

Local CPU checkpoint replay · **Verdict: verified**

This workspace replays the released Duffing Neural ODE from *Universal Approximation Theorems for Dynamical Systems with Infinite-Time Horizon Guarantees* (arXiv:2602.08640v6). It measures sampled trajectory error, final x-sign basin agreement, exceedance fractions, and distance to the reference separatrix on the original 90 × 90 grid through time 30. Step-halved RK4 and SciPy DOP853 check how the solver affects those measurements. The evidence is finite-horizon and grid-based. [Paper](https://arxiv.org/html/2602.08640v6#S6) · [Hackathon task card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.08640.json)

The upstream revision is [`6659b050b8d03e1fdf25c3baa529bbf8566de296`](https://github.com/Asagodi/uap-infinite-time-code/tree/6659b050b8d03e1fdf25c3baa529bbf8566de296). The build fetches its MIT-licensed source and verifies the bundled checkpoint's SHA-256.

## Results

The released checkpoint reproduced the Figure 4A–B basin-switch count and the three exceedance fractions to the paper's reported precision. Each solver found **3 switches in 8,100 starts (99.963% agreement)**. Exceedance fractions at ε = 0.05, 0.10, and 0.20 were **0.014074, 0.006667, and 0.003951**. Strict and inclusive counts agreed at these thresholds.

| Metric (8,100 starts, `t ∈ [0, 30]`, 3 solvers) | Paper (Fig. 4A–B / App. F.1) | Reproduced (RK4 / RK4½ / DOP853) |
|---|---:|---:|
| Basin switches (`final x-sign` flips) | 3 (99.963% agreement) | 3 (99.963% agreement) |
| Exceedance fraction `> 0.05` | 0.014 | 0.014074 (114 / 8,100) |
| Exceedance fraction `> 0.10` | 0.007 | 0.006667 (54 / 8,100) |
| Exceedance fraction `> 0.20` | 0.004 | 0.003951 (32 / 8,100) |

One grid spacing from the reference separatrix covers 6.59% of starts and contains 99.12% of the starts exceeding 0.05. It contains all starts exceeding 0.10 or 0.20 and all three basin switches. See the [phase map](figures/duffing_phase_and_separatrix.png), [errors by distance](figures/duffing_error_vs_separatrix_distance.png), and [exceedance curve](figures/duffing_exceedance_curve.png).

The two full CPU replays produced byte-identical scientific CSVs across same-platform runs and identical JSON observations apart from timing (cross-OS replays match all counts and labels identically within <= 4e-12 rounding). Their measured wall times were 214.934 s and 213.521 s across six CPU processes. See the [submission results](claims/duffing_fig4/results.json) and [replay logs](claims/duffing_fig4/logs/).

## Local CPU replay

From this directory, use Python 3.10.16 and a Bash environment with GNU coreutils. Dependency installation and the asset fetch need network access. (On Linux CPU-only hosts, you can add `--extra-index-url https://download.pytorch.org/whl/cpu` when installing `torch==2.1.2` to avoid downloading the CUDA wheel.)

```bash
python -m pip install -r env/requirements.txt
bash data/fetch.sh
python -m pytest -q tests
```

With the build complete, run the claim offline. On Windows, use Git Bash and put the project's virtual environment on `PATH`.

```bash
set -o pipefail
export PATH="$PWD/.venv/Scripts:$PATH"  # Windows Git Bash
export PYTHONIOENCODING=utf-8
mkdir -p outputs
bash claims/duffing_fig4/run.sh --device cpu --cpu-workers 6 --output-dir outputs/replay/local \
  2>&1 | tee outputs/duffing-local-replay.log
python claims/duffing_fig4/src/plot_duffing.py outputs/replay/local
```

Each replay writes `per_start.csv`, `reference_separatrix.csv`, `exceedance.csv`, and a run-level `results.json` in a new output directory. On CPU, `--cpu-workers 6` evaluates the same 512-start batches in separate processes and preserves their output order. The plot script uses the exported CSVs and saves the phase map, distance-binned errors, exceedance curve, and their backing tables under [`figures/`](figures/).

## Modal replay

Modal checkpoint replay was **NOT RUN**.

With an authenticated Modal CLI in a Python 3.11 or newer environment, run from this directory. The remote replay image uses Python 3.10.16. The T4 executes the learned field forward pass. The solver stepping and SciPy reference calculations run on the host CPU.

```bash
python -m pip install modal==1.6.4
modal run modal_app.py::replay --device cpu
modal run modal_app.py::replay --device cuda
```

The Modal volume stores replay artifacts under `replay/<run-id>` with logs under `logs/replay/`.

See [NOTES.md](NOTES.md) for the audit protocol and the paper's reported targets. Keep fetched upstream files and scratch replay directories out of git. Consent, Apache-2.0 license, and agent trace are recorded in [submission.yaml](submission.yaml).

## Secondary From-Scratch C¹ vs. C⁰ Retraining Audit

The paired experiment holds the initialization and 8,000 training locations fixed within each seed (0–4). Both arms fit the same float64 Tanh network for 5,000 full-batch Adam updates. C¹ adds Jacobian MSE with weight 1.0. C⁰ uses field MSE alone.

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONIOENCODING=utf-8
modal run --detach modal_app.py::orchestrate_retrain --run-id duffing-retrain-c1c0-v1
```

The CPU controller audits C¹ seed 0 first and dispatches the other fits only if the pilot finishes in under one hour and the projected ten-fit compute cost is at most $10. The Volume holds per-fit checkpoints and audit outputs under `retrain/<run-id>/`. Use the same run ID to resume from saved checkpoints and reuse complete fits.

All ten fits (`duffing-retrain-c1c0-v1`, Modal app `ap-oeWauX9NsG0SeZ6Y9pZmLY`) completed cleanly in `1,413.472 s` controller wall time (`3,089.182 s` worker CPU time, `$0.2355` recorded Modal billing):
- **Bundled checkpoint reproduction:** From-scratch `C¹` seed-0 training matched `duffing_w64_d2.pt` weights to `max_abs_parameter_delta = 8.174e-15` (`3.631e-14` L2) and reproduced exact `3` switches and `114 / 54 / 32` exceedances across all three solvers.
- **5-seed `C¹` vs `C⁰` summary (`0` cross-solver membership changes across all 11 grids):** `C¹` lowered `eta_c0_sup` (`0.0110 ± 0.0018` vs `0.0993 ± 0.0101`) and `eta_c1_sup` (`0.2186 ± 0.0197` vs `1.5771 ± 0.0991`), lowered `>0.05` exceedances (`1.877% ± 1.041%` vs `5.840% ± 2.491%`), and kept `100%` of `>0.10` / `>0.20` exceedances inside the `6.59%` separatrix band (`15.169×` enrichment across all five seeds). See [`figures/duffing_c1_vs_c0_retrain.png`](figures/duffing_c1_vs_c0_retrain.png), [`figures/duffing_c1_vs_c0_retrain.csv`](figures/duffing_c1_vs_c0_retrain.csv), and [NOTES.md](NOTES.md#measured-cloud-results-duffing-retrain-c1c0-v1).
