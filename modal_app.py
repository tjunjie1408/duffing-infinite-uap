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
