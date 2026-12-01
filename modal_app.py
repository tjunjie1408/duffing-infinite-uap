"""Run the offline Duffing replay or the optional C¹ seed sweep on Modal."""

import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from uuid import uuid4

import modal


app = modal.App("neurips26-duffing-uap")
volume = modal.Volume.from_name("neurips26-duffing-uap-outputs", create_if_missing=True)
local_root = Path(__file__).resolve().parent
root = PurePosixPath("/workspace")
output_mount = "/outputs"
claim = PurePosixPath("claims/duffing_fig4")
base_image = "docker.io/library/python@sha256:f9fd9a142c9e3bc54d906053b756eb7e7e386ee1cf784d82c251cf640c502512"
image = (
    modal.Image.from_registry(base_image)
    .apt_install("ca-certificates", "curl")
    .pip_install_from_requirements(local_root / "env/requirements.txt")
    .workdir(str(root))
    .add_local_file(local_root / "data/fetch.sh", str(root / "data/fetch.sh"), copy=True)
    .run_commands("bash data/fetch.sh")
    .add_local_file(local_root / claim / "run.sh", str(root / claim / "run.sh"))
    .add_local_dir(local_root / claim / "src", str(root / claim / "src"), ignore=["**/__pycache__/**"])
)
resources = dict(image=image, volumes={output_mount: volume}, cpu=4, memory=4096, block_network=True)


def run_logged(command, log_path, env=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    volume.commit()
    if completed.returncode:
        raise RuntimeError(f"Process exited {completed.returncode}. See {log_path} on the Volume.")


def replay_checkpoint(device):
    run_id = uuid4().hex
    outputs = Path(output_mount)
    directory = outputs / "replay" / run_id
    run_logged(
        ["bash", str(claim / "run.sh"), "--device", device, "--output-dir", str(directory)],
        outputs / "logs/replay" / f"{run_id}.log",
    )
    return str(directory)


@app.function(**resources, timeout=3600)
def replay_cpu():
    return replay_checkpoint("cpu")


@app.function(**resources, gpu="T4", timeout=3600)
def replay_t4():
    return replay_checkpoint("cuda")


@app.local_entrypoint()
def replay(device: str = "cpu"):
    jobs = {"cpu": replay_cpu, "cuda": replay_t4}
    if device not in jobs:
        raise ValueError("Use --device cpu or --device cuda.")
    print(jobs[device].remote())


@app.function(**resources, timeout=7200)
def retrain_c1(seeds: list[int]):
    directory = Path(output_mount) / "retrain" / uuid4().hex
    directory.mkdir(parents=True)
    trainer = """
import sys
from pathlib import Path

import torch
from uap.common.harness import _duffing, train_field

output = Path(sys.argv[1])
for seed_arg in sys.argv[2:]:
    seed = int(seed_arg)
    print(f"Training C1 Duffing checkpoint, seed={seed}", flush=True)
    model = train_field(_duffing(), width=64, depth=2, n_samples=8000,
                        c1=1.0, epochs=5000, lr=2e-3, seed=seed)
    torch.save(model.state_dict(), output / f"duffing_w64_d2_seed{seed}.pt")
"""
    env = dict(os.environ, PYTHONPATH=str(root / "data/upstream"), PYTHONUNBUFFERED="1")
    run_logged(
        [sys.executable, "-c", trainer, str(directory), *map(str, seeds)],
        directory / "train.log",
        env=env,
    )
    return str(directory)


@app.local_entrypoint()
def train(seeds: str = "0"):
    selected = list(dict.fromkeys(int(seed.strip()) for seed in seeds.split(",")))
    if any(seed < 0 or seed >= 2**32 for seed in selected):
        raise ValueError("Seeds must be integers from 0 to 4294967295.")
    print(retrain_c1.remote(selected))


retrain_mount = "/vol"
retrain_image = image.add_local_file(local_root / "duffing_retrain.py", str(root / "duffing_retrain.py"))
worker_cpu = 4
worker_memory = 8192
controller_cpu = 0.125
controller_memory = 256
cpu_rate = 0.0000131
memory_rate = 0.00000222
scaledown_seconds = 5


@app.function(
    image=retrain_image, volumes={retrain_mount: volume},
    timeout=7200, cpu=worker_cpu, memory=worker_memory, max_containers=4,
    block_network=True, retries=modal.Retries(max_retries=1), scaledown_window=scaledown_seconds,
)
def run_retrain_unit(run_id: str, arm: str, seed: int):
    import json

    from duffing_retrain import fit_and_audit, write_json

    volume.reload()
    directory = Path(retrain_mount) / "retrain" / run_id / arm / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "metrics.json"
    if marker.is_file() and (directory / "eval_90x90.csv").is_file():
        return json.loads(marker.read_text(encoding="utf-8"))

    def log(message):
        print(f"{arm} seed {seed}: {message}", flush=True)
        with (directory / "run.log").open("a", encoding="utf-8") as stream:
            print(message, file=stream)

    try:
        log(f"Starting worker call {modal.current_function_call_id()}")
        metrics = fit_and_audit(directory, arm, seed, volume.commit, log)
        metrics["modal_call_id"] = modal.current_function_call_id()
        log("Fit and audit complete")
        volume.commit()
        write_json(marker, metrics)
        return metrics
    finally:
        volume.commit()


@app.function(
    image=retrain_image, volumes={retrain_mount: volume}, timeout=12 * 3600,
    cpu=controller_cpu, memory=controller_memory, block_network=False,
    scaledown_window=scaledown_seconds,
)
def orchestrate_retrain(run_id: str):
    import csv
    import json
    import re
    from time import perf_counter

    from duffing_retrain import ARMS, SEEDS, write_json

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("Run ID must use ASCII letters, digits, underscores or hyphens.")

    started = perf_counter()
    volume.reload()
    directory = Path(retrain_mount) / "retrain" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "retrain-complete.json"
    gate_path = directory / "pilot-gate.json"
    call_id = modal.current_function_call_id()
    print(f"Duffing run {run_id}, controller call {call_id}", flush=True)
    if complete_path.is_file():
        return json.loads(complete_path.read_text(encoding="utf-8"))

    try:
        pilot = run_retrain_unit.remote(run_id, "c1", 0)
        if gate_path.is_file():
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
        else:
            # Budget the full observed pilot RPC time per fit, including the extra bundled audit.
            pilot_seconds = max(perf_counter() - started, pilot["training_seconds"] + pilot["evaluation_seconds"])
            worker_rate = worker_cpu * cpu_rate + worker_memory / 1024 * memory_rate
            controller_rate = controller_cpu * cpu_rate + controller_memory / 1024 * memory_rate
            projected = 10 * (pilot_seconds + scaledown_seconds) * (worker_rate + controller_rate)
            gate = {
                "pilot_seconds": pilot_seconds, "projected_cost_usd": projected,
                "passed": pilot_seconds < 3600 and projected <= 10,
                "worker_usd_per_second": worker_rate, "controller_usd_per_second": controller_rate,
                "pilot_call_id": pilot["modal_call_id"], "controller_call_id": call_id,
            }
            write_json(gate_path, gate)
            volume.commit()
        print(f"Pilot gate: {gate}", flush=True)
        if not gate["passed"]:
            raise RuntimeError(f"Pilot exceeded the 3600 s or $10 projection gate: {gate}")

        units = [(run_id, arm, seed) for arm in ARMS for seed in SEEDS if (arm, seed) != ("c1", 0)]
        metrics = [pilot, *run_retrain_unit.starmap(units, order_outputs=True)]
        volume.reload()
        write_json(directory / "retrain_summary.json", {
            "run_id": run_id, "pilot_gate": gate, "units": metrics,
            "bundled_reference": pilot["bundled_comparison"]["reference"],
        })

        def flatten(values, prefix=""):
            for name, value in values.items():
                key = f"{prefix}{name}"
                if isinstance(value, dict):
                    yield from flatten(value, f"{key}.")
                else:
                    yield key, value

        rows = [dict(flatten({k: v for k, v in unit.items() if k != "bundled_comparison"})) for unit in metrics]
        reference = {"arm": "bundled", **pilot["bundled_comparison"]["reference"]}
        rows.append(dict(flatten(reference)))
        with (directory / "retrain_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        volume.commit()
        completion = {
            "run_id": run_id, "fits": len(metrics), "controller_call_id": call_id,
            "wall_seconds": perf_counter() - started,
            "worker_call_ids": [unit["modal_call_id"] for unit in metrics],
        }
        write_json(complete_path, completion)
        print(f"Retraining audit complete: {completion}", flush=True)
        return completion
    finally:
        volume.commit()
