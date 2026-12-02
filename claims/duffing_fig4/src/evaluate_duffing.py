"""Replay the released Duffing checkpoint and compare three numerical solvers."""

import argparse
import csv
import hashlib
import json
import platform
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np


CHECKPOINT = Path("data/upstream/models/duffing_w64_d2.pt")
CHECKPOINT_SHA256 = "71f793b08c7eecee23f8702e6a2d58f86233e4c0154b2dcf6fda97a2a49fda40"
DOMAIN = (-2.0, 2.0)
GRID_SIZE = 90
SAVE_INTERVAL = 0.05
HORIZON = 30.0
TIMES = np.linspace(0.0, HORIZON, round(HORIZON / SAVE_INTERVAL) + 1)
DAMPING = 0.5
RK4_STEP = 0.01
FINE_STEP = RK4_STEP / 2
ADAPTIVE_RTOL = 1e-10
ADAPTIVE_ATOL = 1e-12
BATCH_SIZE = 512
PAPER_EXCEEDANCE = {0.05: 0.014, 0.10: 0.007, 0.20: 0.004}
PAPER_BASIN_SWITCHES = 3
BASIN_SWITCH_TOL = 0
EXCEEDANCE_TOL = 0.0005  # half the last reported decimal place


def duffing_field(states):
    x, y = np.moveaxis(states, -1, 0)
    return np.stack((y, x - x**3 - DAMPING * y), axis=-1)


def load_learned_field(device):
    import torch

    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
    torch.set_num_threads(4)
    layers = torch.nn.Sequential(
        torch.nn.Linear(2, 64), torch.nn.Tanh(),
        torch.nn.Linear(64, 64), torch.nn.Tanh(),
        torch.nn.Linear(64, 2),
    ).double()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"TypedStorage is deprecated.*",
            category=UserWarning,
        )
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    layers.load_state_dict({key.removeprefix("net."): value for key, value in checkpoint.items()})
    layers.eval()

    if device == "cpu":
        weights = [(layer.weight.detach().numpy(), layer.bias.detach().numpy())
                   for layer in (layers[0], layers[2], layers[4])]
        (w0, b0), (w1, b1), (w2, b2) = weights

        def learned_field(states):
            first = np.tanh(states @ w0.T + b0)
            second = np.tanh(first @ w1.T + b1)
            return second @ w2.T + b2
    else:
        layers.to(device)

        @torch.inference_mode()
        def learned_field(states):
            return layers(torch.as_tensor(states, device=device)).cpu().numpy()

    return learned_field


def rk4(field, starts, times, step):
    save_every = round((times[1] - times[0]) / step)
    if save_every < 1 or not np.allclose(np.diff(times), save_every * step, rtol=0, atol=1e-12):
        raise ValueError("Sample times must be uniformly spaced by a multiple of the RK4 step.")
    states = np.array(starts, dtype=np.float64)
    trajectory = np.empty((len(times), *states.shape), dtype=np.float64)
    trajectory[0] = states
    for i in range(1, len(times)):
        for _ in range(save_every):
            k1 = field(states)
            k2 = field(states + 0.5 * step * k1)
            k3 = field(states + 0.5 * step * k2)
            k4 = field(states + step * k3)
            states += (step / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        trajectory[i] = states
    return trajectory


def adaptive(field, starts, times, *, rtol=ADAPTIVE_RTOL, atol=ADAPTIVE_ATOL):
    from scipy.integrate import solve_ivp

    def rhs(_time, flat):
        return field(flat.reshape(starts.shape)).ravel()

    solution = solve_ivp(
        rhs, (times[0], times[-1]), starts.ravel(), method="DOP853",
        t_eval=times, rtol=rtol, atol=atol,
    )
    if not solution.success or len(solution.t) != len(times):
        raise RuntimeError(f"DOP853 did not finish the sample grid: {solution.message}")
    return solution.y.T.reshape(len(times), *starts.shape)


def max_trajectory_error(reference, prediction):
    return np.linalg.norm(reference - prediction, axis=-1).max(axis=0)


def exceedance(errors, epsilon):
    strict = int(np.count_nonzero(errors > epsilon))
    inclusive = int(np.count_nonzero(errors >= epsilon))
    return {
        "strict_count": strict,
        "inclusive_count": inclusive,
        "equal_count": inclusive - strict,
        "strict_fraction": strict / errors.size,
        "inclusive_fraction": inclusive / errors.size,
    }


def reference_separatrix(*, offset=1e-6, sample_step=0.002, rtol=ADAPTIVE_RTOL, atol=ADAPTIVE_ATOL):
    from scipy.integrate import solve_ivp

    stable_eigenvalue = (-DAMPING - np.sqrt(DAMPING**2 + 4)) / 2
    direction = np.array([1.0, stable_eigenvalue])
    start = offset * direction / np.linalg.norm(direction)

    def outer_energy(_time, state):
        x, y = state
        return 0.5 * y**2 + 0.25 * x**4 - 0.5 * x**2 - 156.25

    # Backward energy increases. Above the maximum on [-5, 5]^2 the branch cannot
    # return closer to a grid point than the saddle itself.
    outer_energy.terminal = True
    solution = solve_ivp(
        lambda _time, state: -duffing_field(state), (0, HORIZON), start,
        method="DOP853", events=outer_energy, dense_output=True,
        max_step=0.025, rtol=rtol, atol=atol,
    )
    if solution.status != 1:
        raise RuntimeError(f"Could not trace the reference separatrix: {solution.message}")
    trace_time = solution.t_events[0][0]
    sample = np.linspace(0.0, trace_time, int(np.ceil(trace_time / sample_step)) + 1)
    branch = solution.sol(sample).T
    return np.vstack((-branch[::-1], [0.0, 0.0], branch))


def distances_to_polyline(starts, curve):
    origin = curve[:-1]
    segment = np.diff(curve, axis=0)
    length_squared = np.einsum("ij,ij->i", segment, segment)
    distances = np.empty(len(starts))
    for first in range(0, len(starts), 64):
        points = slice(first, first + 64)
        offset = starts[points, None, :] - origin
        projection = np.clip((offset * segment).sum(axis=-1) / length_squared, 0, 1)
        displacement = offset - projection[..., None] * segment
        distances[points] = np.linalg.norm(displacement, axis=-1).min(axis=1)
    return distances


def evaluate_batch(starts, learned_field, separatrix):
    source_ref = rk4(duffing_field, starts, TIMES, RK4_STEP)
    source_fit = rk4(learned_field, starts, TIMES, RK4_STEP)
    fine_ref = rk4(duffing_field, starts, TIMES, FINE_STEP)
    fine_fit = rk4(learned_field, starts, TIMES, FINE_STEP)
    adaptive_ref = adaptive(duffing_field, starts, TIMES)
    adaptive_fit = adaptive(learned_field, starts, TIMES)
    flows = {
        "rk4": (source_ref, source_fit),
        "rk4_half": (fine_ref, fine_fit),
        "dop853": (adaptive_ref, adaptive_fit),
    }
    columns = {
        "x0": starts[:, 0],
        "y0": starts[:, 1],
        "reference_separatrix_distance": distances_to_polyline(starts, separatrix),
    }
    for method, (reference, prediction) in flows.items():
        columns[f"{method}_max_error"] = max_trajectory_error(reference, prediction)
        columns[f"{method}_reference_final_x"] = reference[-1, :, 0]
        columns[f"{method}_learned_final_x"] = prediction[-1, :, 0]
        columns[f"{method}_basin_switch"] = np.sign(reference[-1, :, 0]) != np.sign(prediction[-1, :, 0])
    for flow, index in (("reference", 0), ("learned", 1)):
        columns[f"{flow}_rk4_step_halving_gap"] = max_trajectory_error(flows["rk4"][index], flows["rk4_half"][index])
        columns[f"{flow}_rk4_half_to_dop853_gap"] = max_trajectory_error(flows["rk4_half"][index], flows["dop853"][index])
        columns[f"{flow}_rk4_to_dop853_gap"] = max_trajectory_error(flows["rk4"][index], flows["dop853"][index])
    for column, values in columns.items():
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Non-finite values in {column}.")
    return columns


def summarize(columns, evaluation_seconds, device):
    import scipy
    import torch

    methods = ("rk4", "rk4_half", "dop853")
    errors = np.stack([columns[f"{method}_max_error"] for method in methods])
    starts = len(columns["x0"])
    audits = {}
    for method, method_errors in zip(methods, errors):
        switches = int(columns[f"{method}_basin_switch"].sum())
        audits[method] = {
            "basin_switches": switches,
            "basin_agreement_fraction": (starts - switches) / starts,
            "median_max_sampled_error": float(np.median(method_errors)),
            "max_sampled_error": float(method_errors.max()),
            "exceedance": {epsilon: exceedance(method_errors, epsilon) for epsilon in PAPER_EXCEEDANCE},
        }
    sign_changes = {}
    for flow in ("reference", "learned"):
        signs = np.sign([columns[f"{method}_{flow}_final_x"] for method in methods])
        sign_changes[flow] = int(np.count_nonzero(np.any(signs != signs[0], axis=0)))
    strict_changes = {}
    inclusive_changes = {}
    low, high = errors.min(axis=0), errors.max(axis=0)
    for epsilon in PAPER_EXCEEDANCE:
        strict_changes[epsilon] = int(np.count_nonzero((low <= epsilon) & (high > epsilon)))
        inclusive_changes[epsilon] = int(np.count_nonzero((low < epsilon) & (high >= epsilon)))

    def quantity(key, paper_value, value, unit, tol_abs):
        return {
            "key": key, "paper_value": paper_value, "measured": [value],
            "unit": unit, "direction": "match", "tolerance": {"abs": tol_abs},
        }

    primary = audits["rk4"]
    converged = (
        sign_changes["reference"] == 0
        and sign_changes["learned"] == 0
        and all(v == 0 for v in strict_changes.values())
        and all(v == 0 for v in inclusive_changes.values())
    )
    matches_targets = (
        abs(primary["basin_switches"] - PAPER_BASIN_SWITCHES) <= BASIN_SWITCH_TOL
        and all(
            abs(primary["exceedance"][epsilon]["strict_fraction"] - target) <= EXCEEDANCE_TOL
            for epsilon, target in PAPER_EXCEEDANCE.items()
        )
    )
    verdict = ("verified" if matches_targets else "refuted") if converged else "inconclusive"

    band_radius = (DOMAIN[1] - DOMAIN[0]) / (GRID_SIZE - 1)
    distances = np.asarray(columns["reference_separatrix_distance"], dtype=np.float64)
    in_band = distances <= band_radius
    within_band = int(np.count_nonzero(in_band))
    outside_band = starts - within_band
    baseline_frac = within_band / starts if starts else 0.0
    rk4_errors = errors[0]
    thresholds_strict = {}
    for epsilon in PAPER_EXCEEDANCE:
        exceed_mask = rk4_errors > epsilon
        exc_within = int(np.count_nonzero(exceed_mask & in_band))
        exc_outside = int(np.count_nonzero(exceed_mask & ~in_band))
        total_exc = exc_within + exc_outside
        within_rate = (exc_within / within_band) if within_band else 0.0
        outside_rate = (exc_outside / outside_band) if outside_band else 0.0
        all_grid_rate = total_exc / starts if starts else 0.0
        thresholds_strict[f"{epsilon:.2f}"] = {
            "exceeding_within": exc_within,
            "exceeding_outside": exc_outside,
            "within_rate": within_rate,
            "outside_rate": outside_rate,
            "all_grid_rate": all_grid_rate,
            "fraction_of_exceedances_within": (exc_within / total_exc) if total_exc else None,
            "enrichment_vs_all_grid": (
                (within_rate / all_grid_rate) if (within_band > 0 and all_grid_rate > 0.0) else None
            ),
            "enrichment_vs_outside": (
                (within_rate / outside_rate) if (outside_band > 0 and outside_rate > 0.0) else None
            ),
        }

    return {
        "claim_id": "2602.08640/duffing_fig4",
        "verdict": verdict,
        "quantities": [
            quantity("basin_switches", PAPER_BASIN_SWITCHES, primary["basin_switches"], "starts", BASIN_SWITCH_TOL),
            *(quantity(f"strict_exceedance_{epsilon:.2f}", target,
                       primary["exceedance"][epsilon]["strict_fraction"], "fraction", EXCEEDANCE_TOL)
              for epsilon, target in PAPER_EXCEEDANCE.items()),
        ],
        "run": {
            "device": device, "platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "torch": torch.__version__, "evaluation_seconds": evaluation_seconds,
            "checkpoint_sha256": CHECKPOINT_SHA256, "grid_size": GRID_SIZE, "starts": starts,
            "domain": DOMAIN, "horizon": HORIZON, "save_interval": SAVE_INTERVAL,
            "rk4_step": RK4_STEP, "rk4_half_step": FINE_STEP,
            "dop853_rtol": ADAPTIVE_RTOL, "dop853_atol": ADAPTIVE_ATOL, "batch_size": BATCH_SIZE,
            "tolerance_basis": "Exact switch count and half the last reported decimal place for fractions.",
        },
        "methods": audits,
        "solver_sensitivity": {
            "final_sign_changes": sign_changes,
            "strict_membership_changes": strict_changes,
            "inclusive_membership_changes": inclusive_changes,
            "max_trajectory_gaps": {
                name: float(values.max()) for name, values in columns.items() if name.endswith("_gap")
            },
        },
        "separatrix_enrichment": {
            "band_radius": band_radius,
            "within_band": within_band,
            "outside_band": outside_band,
            "baseline_grid_fraction_in_band": baseline_frac,
            "thresholds_strict": thresholds_strict,
        },
    }


def write_csv(path, columns):
    with path.open("w", encoding="utf-8", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(columns)
        rows.writerows(zip(*columns.values(), strict=True))


def export_run(destination, columns, separatrix, summary):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        staging = Path(staging)
        payload = staging / "run"
        payload.mkdir()
        write_csv(payload / "per_start.csv", columns)
        write_csv(payload / "reference_separatrix.csv", {"x": separatrix[:, 0], "y": separatrix[:, 1]})
        source_errors = columns["rk4_max_error"]
        eps = np.unique(np.r_[np.logspace(-4, np.log10(3.0), 80), list(PAPER_EXCEEDANCE)])
        profiles = [exceedance(source_errors, threshold) for threshold in eps]
        write_csv(payload / "exceedance.csv", {
            "epsilon": eps,
            **{key: [row[key] for row in profiles] for key in profiles[0]},
        })
        (payload / "results.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        payload.rename(destination)


def evaluate_cpu_batch(starts, separatrix):
    # Load both BLAS libraries before limiting their threads in this process.
    import scipy.integrate
    from threadpoolctl import threadpool_limits

    learned = load_learned_field("cpu")
    with threadpool_limits(limits=1, user_api="blas"):
        return evaluate_batch(starts, learned, separatrix)


def evaluate_grid(grid, separatrix, device, cpu_workers):
    from threadpoolctl import threadpool_limits

    chunks = [grid[start:start + BATCH_SIZE] for start in range(0, len(grid), BATCH_SIZE)]
    if cpu_workers > 1:
        with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
            evaluate = partial(evaluate_cpu_batch, separatrix=separatrix)
            batches = []
            for index, batch in enumerate(pool.map(evaluate, chunks), start=1):
                print(f"Completed {index}/{len(chunks)} grid batches", flush=True)
                batches.append(batch)
    else:
        learned = load_learned_field(device)
        with threadpool_limits(limits=1, user_api="blas"):
            batches = []
            for start, chunk in enumerate(chunks):
                first = start * BATCH_SIZE
                print(f"Evaluating grid rows {first + 1}–{first + len(chunk)} of {len(grid)}", flush=True)
                batches.append(evaluate_batch(chunk, learned, separatrix))
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, help="New directory for one run's artifacts.")
    parser.add_argument("--cpu-workers", type=int, default=1, help="Processes for independent grid batches.")
    args = parser.parse_args()
    if args.cpu_workers < 1 or (args.device != "cpu" and args.cpu_workers != 1):
        parser.error("Use one or more workers on CPU and exactly one on CUDA.")
    destination = args.output_dir or Path("outputs/replay") / uuid4().hex
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}")

    started = perf_counter()
    axis = np.linspace(*DOMAIN, GRID_SIZE)
    x, y = np.meshgrid(axis, axis)
    grid = np.column_stack((x.ravel(), y.ravel()))
    separatrix = reference_separatrix()
    columns = evaluate_grid(grid, separatrix, args.device, args.cpu_workers)
    summary = summarize(columns, perf_counter() - started, args.device)
    export_run(destination, columns, separatrix, summary)
    print(f"Wrote {destination / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
