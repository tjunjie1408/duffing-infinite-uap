# Duffing Neural ODE · Figure 4A–B

Local CPU checkpoint replay

This workspace replays the released Duffing Neural ODE from *Universal Approximation Theorems for Dynamical Systems with Infinite-Time Horizon Guarantees* (arXiv:2602.08640v6). It measures sampled trajectory error, final x-sign basin agreement, exceedance fractions, and distance to the reference separatrix on the original 90 × 90 grid through time 30. Step-halved RK4 and SciPy DOP853 check how the solver affects those measurements. The evidence is finite-horizon and grid-based. [Paper](https://arxiv.org/html/2602.08640v6#S6) · [Hackathon task card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.08640.json)

The upstream revision is [`6659b050b8d03e1fdf25c3baa529bbf8566de296`](https://github.com/Asagodi/uap-infinite-time-code/tree/6659b050b8d03e1fdf25c3baa529bbf8566de296). The build fetches its MIT-licensed source and verifies the bundled checkpoint's SHA-256.

## Results

The released checkpoint reproduced the Figure 4A–B basin-switch count and the three exceedance fractions to the paper's reported precision. Each solver found **3 switches in 8,100 starts (99.963% agreement)**. Exceedance fractions at ε = 0.05, 0.10, and 0.20 were **0.014074, 0.006667, and 0.003951**. Strict and inclusive counts agreed at these thresholds.

One grid spacing from the reference separatrix covers 6.59% of starts and contains 99.12% of the starts exceeding 0.05. It contains all starts exceeding 0.10 or 0.20 and all three basin switches. See the [phase map](figures/duffing_phase_and_separatrix.png), [errors by distance](figures/duffing_error_vs_separatrix_distance.png), and [exceedance curve](figures/duffing_exceedance_curve.png).

The two full CPU replays produced byte-identical scientific CSVs and identical JSON observations apart from timing. Their measured wall times were 228.437 s and 236.197 s across six CPU processes. See the [submission results](claims/duffing_fig4/results.json) and [replay logs](claims/duffing_fig4/logs/).

## Local CPU replay

From this directory, use Python 3.10.16 and a Bash environment with GNU coreutils. Dependency installation and the asset fetch need network access.

```bash
python -m pip install -r env/requirements.txt
bash data/fetch.sh
python -m pytest -q tests/test_duffing_metrics.py
```

With the build complete, run the claim offline. On Windows, use Git Bash and put the project's virtual environment on `PATH`.

```bash
set -o pipefail
export PATH="$PWD/.venv/Scripts:$PATH"  # Windows Git Bash
export PYTHONIOENCODING=utf-8
mkdir -p outputs
bash claims/duffing_fig4/run.sh --device cpu --output-dir outputs/replay/local \
  2>&1 | tee outputs/duffing-local-replay.log
python claims/duffing_fig4/src/plot_duffing.py outputs/replay/local
```

Each replay writes `per_start.csv`, `reference_separatrix.csv`, `exceedance.csv`, and a run-level `results.json` in a new output directory. On CPU, `--cpu-workers 6` evaluates the same 512-start batches in separate processes and preserves their output order. The plot script uses the exported CSVs and saves the phase map, distance-binned errors, exceedance curve, and their backing tables under [`figures/`](figures/).

## Modal replay and optional retraining

Modal replay and retraining were **NOT RUN**.

With an authenticated Modal CLI in a Python 3.11 or newer environment, run from this directory. The remote replay image uses Python 3.10.16. The T4 executes the learned field forward pass. The solver stepping and SciPy reference calculations run on the host CPU.

```bash
python -m pip install modal==1.6.4
modal run modal_app.py::replay --device cpu
modal run modal_app.py::replay --device cuda
# Optional C¹ retraining, with the source recipe at seed 0
modal run modal_app.py::train --seeds 0
```

The `neurips26-duffing-uap-outputs` volume stores `replay/<run-id>`, `logs/replay/<run-id>.log`, and `retrain/<run-id>`. The train entrypoint accepts comma-separated seeds for a secondary sweep and saves seed-specific checkpoints and a training log. Its outputs have separate provenance from the released checkpoint replay.

See [NOTES.md](NOTES.md) for the audit protocol and the paper's reported targets. Keep fetched upstream files and scratch replay directories out of git. Submission consent is pending human signoff.
