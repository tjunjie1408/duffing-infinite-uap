"""Resumable Duffing fitting and the secondary three-solver audit."""

import hashlib
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from claims.duffing_fig4.src import evaluate_duffing as replay


ARMS = {"c1": 1.0, "c0": 0.0}
SEEDS = range(5)
METHODS = ("rk4", "rk4_half", "dop853")
EPOCHS = 5000
N_SAMPLES = 8000
LEARNING_RATE = 2e-3
CHECKPOINT_INTERVAL = 1000


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def train_model(system, harness, arm, seed, checkpoint, commit, log):
    import torch

    started = perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    points = harness.sample_domain(system.domain, N_SAMPLES, seed=seed)
    x = torch.tensor(points)
    target = torch.tensor(system.f_np(points))
    jacobian = torch.tensor(system.jac_np(points))
    model = harness.MLPField(dim=2, width=64, depth=2, act=torch.nn.Tanh)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    epoch = elapsed = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (state["arm"], state["seed"]) != (arm, seed):
            raise ValueError(f"Checkpoint arm or seed mismatch: {checkpoint}")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        epoch, elapsed = state["epoch"], state["training_seconds"]
        log(f"Resuming from epoch {epoch}/{EPOCHS}")

    training_seconds = elapsed
    c1 = ARMS[arm]
    for epoch in range(epoch + 1, EPOCHS + 1):
        # Preserve upstream full-batch indexing and update order.
        indices = torch.arange(N_SAMPLES)
        xb, yb, jb = x[indices], target[indices], jacobian[indices]
        optimizer.zero_grad()
        loss_f = ((model(xb) - yb) ** 2).mean()
        loss = loss_f
        if c1:
            loss_j = ((harness.model_jacobian(model, xb) - jb) ** 2).mean()
            loss = loss_f + c1 * loss_j
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch % CHECKPOINT_INTERVAL == 0 or epoch == EPOCHS:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            training_seconds = elapsed + perf_counter() - started
            pending = checkpoint.with_suffix(".tmp")
            torch.save({
                "arm": arm, "seed": seed, "epoch": epoch,
                "training_seconds": training_seconds,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "numpy_rng": np.random.get_state(),
            }, pending)
            pending.replace(checkpoint)
            log(f"Epoch {epoch}/{EPOCHS}: loss={loss.item():.6g}, elapsed={training_seconds:.1f}s")
            commit()
    return model.eval(), training_seconds


def model_weights(model):
    return [(layer.weight.detach().numpy(), layer.bias.detach().numpy())
            for layer in model.net[::2]]


def audit_batch(starts, separatrix, weights):
    import scipy.integrate
    from threadpoolctl import threadpool_limits

    def learned_field(states, parameters):
        for weight, bias in parameters[:-1]:
            states = np.tanh(states @ weight.T + bias)
        weight, bias = parameters[-1]
        return states @ weight.T + bias

    shared = {
        "x0": starts[:, 0],
        "y0": starts[:, 1],
        "reference_separatrix_distance": replay.distances_to_polyline(starts, separatrix),
    }
    results = {name: shared.copy() for name in weights}
    solvers = (
        partial(replay.rk4, step=replay.RK4_STEP),
        partial(replay.rk4, step=replay.FINE_STEP),
        replay.adaptive,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        for name, solve in zip(METHODS, solvers, strict=True):
            truth = solve(replay.duffing_field, starts, replay.TIMES)
            for model, parameters in weights.items():
                predicted = solve(partial(learned_field, parameters=parameters), starts, replay.TIMES)
                columns = results[model]
                columns[f"{name}_max_error"] = replay.max_trajectory_error(truth, predicted)
                columns[f"{name}_terminal_error"] = np.linalg.norm(truth[-1] - predicted[-1], axis=1)
                columns[f"{name}_reference_final_x"] = truth[-1, :, 0].copy()
                columns[f"{name}_learned_final_x"] = predicted[-1, :, 0].copy()
                columns[f"{name}_basin_switch"] = np.sign(truth[-1, :, 0]) != np.sign(predicted[-1, :, 0])
    if any(not np.isfinite(column).all() for columns in results.values() for column in columns.values()):
        raise FloatingPointError("Non-finite trajectory audit output")
    return results


def audit_grid(weights, log):
    axis = np.linspace(*replay.DOMAIN, replay.GRID_SIZE)
    x, y = np.meshgrid(axis, axis)
    starts = np.column_stack((x.ravel(), y.ravel()))
    separatrix = replay.reference_separatrix()
    chunks = [starts[i:i + replay.BATCH_SIZE] for i in range(0, len(starts), replay.BATCH_SIZE)]
    evaluate = partial(audit_batch, separatrix=separatrix, weights=weights)
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        batches = []
        for index, batch in enumerate(pool.map(evaluate, chunks), 1):
            batches.append(batch)
            log(f"Audited {index}/{len(chunks)} grid batches")
    return {
        name: {key: np.concatenate([batch[name][key] for batch in batches]) for key in batches[0][name]}
        for name in weights
    }


def summarize_grid(columns):
    radius = (replay.DOMAIN[1] - replay.DOMAIN[0]) / (replay.GRID_SIZE - 1)
    inside = columns["reference_separatrix_distance"] <= radius
    starts = inside.size
    band_count = int(inside.sum())
    occupancy = band_count / starts
    methods = {}
    for method in METHODS:
        error = columns[f"{method}_max_error"]
        terminal = columns[f"{method}_terminal_error"]
        switches = int(columns[f"{method}_basin_switch"].sum())
        thresholds = {}
        for eps in replay.PAPER_EXCEEDANCE:
            entry = replay.exceedance(error, eps)
            for label, exceeds in (("strict", error > eps), ("inclusive", error >= eps)):
                count = int((exceeds & inside).sum())
                share = count / entry[f"{label}_count"] if entry[f"{label}_count"] else None
                entry[f"{label}_within_band_count"] = count
                entry[f"{label}_within_band_share"] = share
                entry[f"{label}_band_enrichment"] = share / occupancy if share is not None and occupancy else None
            thresholds[f"{eps:.2f}"] = entry
        methods[method] = {
            "basin_switches": switches, "basin_agreement_fraction": 1 - switches / starts,
            "max_terminal_error": float(terminal.max()), "mean_terminal_error": float(terminal.mean()),
            "max_sampled_error": float(error.max()), "exceedance": thresholds,
        }
    return {"starts": starts, "band_radius": radius, "band_count": band_count,
            "band_fraction": occupancy, "methods": methods}


def write_grid(path, columns):
    pending = path.with_suffix(".tmp")
    replay.write_csv(pending, columns)
    pending.replace(path)


def metric_delta(fit, reference):
    return {
        key: metric_delta(value, reference[key]) if isinstance(value, dict)
        else value - reference[key] if value is not None and reference[key] is not None else None
        for key, value in fit.items()
    }


def fit_and_audit(directory, arm, seed, commit, log):
    import torch

    sys.path.insert(0, str(Path("data/upstream").resolve()))
    from uap.common import harness

    started = perf_counter()
    system = harness._duffing(replay.DAMPING)
    model, training_seconds = train_model(system, harness, arm, seed, directory / "last.ckpt", commit, log)
    log("Starting the 200x200 field and 90x90 trajectory audits")
    models = {"fit": model}
    if (arm, seed) == ("c1", 0):
        digest = hashlib.sha256(replay.CHECKPOINT.read_bytes()).hexdigest()
        if digest != replay.CHECKPOINT_SHA256:
            raise ValueError(f"Bundled checkpoint SHA-256 mismatch: {digest}")
        bundled = harness.MLPField(dim=2, width=64, depth=2, act=torch.nn.Tanh)
        bundled.load_state_dict(torch.load(replay.CHECKPOINT, map_location="cpu", weights_only=True))
        models["bundled"] = bundled.eval()

    evaluation_start = perf_counter()
    field_errors = {name: harness.field_errors(system, value, n_grid=200) for name, value in models.items()}
    grids = audit_grid({name: model_weights(value) for name, value in models.items()}, log)
    trajectory = {name: summarize_grid(grid) for name, grid in grids.items()}
    write_grid(directory / "eval_90x90.csv", grids["fit"])
    metrics = {
        "arm": arm, "seed": seed, "c1": ARMS[arm], "epochs": EPOCHS,
        "training_seconds": training_seconds, "evaluation_seconds": perf_counter() - evaluation_start,
        "attempt_seconds": perf_counter() - started,
        "field_errors": field_errors["fit"], "trajectory": trajectory["fit"],
    }
    if "bundled" in models:
        write_grid(directory / "bundled_eval_90x90.csv", grids["bundled"])
        diff = np.concatenate([(a.detach() - b.detach()).numpy().ravel()
                               for a, b in zip(model.parameters(), bundled.parameters(), strict=True)])
        metrics["bundled_comparison"] = {
            "checkpoint_sha256": digest,
            "max_abs_parameter_delta": float(np.abs(diff).max()),
            "l2_parameter_delta": float(np.linalg.norm(diff)),
            "reference": {"field_errors": field_errors["bundled"], "trajectory": trajectory["bundled"]},
            "delta_from_reference": {
                "field_errors": metric_delta(field_errors["fit"], field_errors["bundled"]),
                "trajectory": metric_delta(trajectory["fit"], trajectory["bundled"]),
            },
        }
    return metrics
