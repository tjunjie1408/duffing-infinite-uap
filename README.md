# Duffing Neural ODE · Figure 4A–B

Initialized — experiments not run yet

This workspace replays the released Duffing Neural ODE from *Universal Approximation Theorems for Dynamical Systems with Infinite-Time Horizon Guarantees* (arXiv:2602.08640v6). It measures sampled trajectory error, final x-sign basin agreement, exceedance fractions, and distance to the reference separatrix on the original 90 × 90 grid through time 30. Step-halved RK4 and SciPy DOP853 check how the solver affects those measurements. The evidence is finite-horizon and grid-based. [Paper](https://arxiv.org/html/2602.08640v6#S6) · [Hackathon task card](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers/resolve/main/data/p/2602.08640.json)

The upstream revision is [`6659b050b8d03e1fdf25c3baa529bbf8566de296`](https://github.com/Asagodi/uap-infinite-time-code/tree/6659b050b8d03e1fdf25c3baa529bbf8566de296). The build fetches its MIT-licensed source and verifies the bundled checkpoint's SHA-256.

## Local CPU replay

From this directory, use Python 3.10.16 and a Bash environment with GNU coreutils. Dependency installation and the asset fetch need network access.

```bash
python -m pip install -r env/requirements.txt
bash data/fetch.sh
python -m pytest -q tests/test_duffing_metrics.py
```

With the build complete, run the claim offline.

```bash
set -o pipefail
bash claims/duffing_fig4/run.sh 2>&1 | tee claims/duffing_fig4/logs/cpu-replay.log
```

Each replay prints its new `outputs/replay/<run-id>/` directory and writes `per_start.csv`, `reference_separatrix.csv`, `exceedance.csv` and `results.json`. Pass `--output-dir` to choose a new directory. The JSON contains one run's observations. Assemble the submission-level `claims/duffing_fig4/results.json` from retained runs and logs after the audit.

## Modal replay and optional retraining

With an authenticated Modal CLI in a Python 3.11 or newer environment, run from this directory. The remote replay image uses Python 3.10.16. The T4 executes the learned field forward pass. The solver stepping and SciPy reference calculations run on the host CPU.

```bash
python -m pip install modal==1.6.4
modal run modal_app.py::replay --device cpu
modal run modal_app.py::replay --device cuda
# Optional C¹ retraining, with the source recipe at seed 0
modal run modal_app.py::train --seeds 0
```

The `neurips26-duffing-uap-outputs` volume stores `replay/<run-id>`, `logs/replay/<run-id>.log`, and `retrain/<run-id>`. The train entrypoint accepts comma-separated seeds for a secondary sweep and saves seed-specific checkpoints and a training log. Its outputs have separate provenance from the released checkpoint replay.

See [NOTES.md](NOTES.md) for the audit protocol and the paper's reported targets. The draft manifest still needs real run evidence and submission consent. Keep fetched upstream files and generated output directories out of git.
