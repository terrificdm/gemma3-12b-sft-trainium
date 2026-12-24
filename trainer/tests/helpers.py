"""Shared helpers for the CPU tests: launch trainer entry points with torchrun on gloo, compare dumps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
LOG_DIR = Path(os.environ.get("CPU_TEST_LOG_DIR", "/tmp/gemma3_cpu_tests_logs"))


def cpu_env():
    env = dict(os.environ)
    # Never touch Neuron cores: do not auto-load the torch-neuronx backend at all.
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH', '')}"
    return env


def torchrun(name: str, nproc: int, module: str, args: list[str], fp64_entry: bool = False):
    """Run `python -m torch.distributed.run --standalone --nproc_per_node N -m <module> args`; log to LOG_DIR."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if fp64_entry:
        cmd_mod = ["-m", "trainer.tests.fp64_entry", module.rsplit(".", 1)[-1]]
    else:
        cmd_mod = ["-m", module]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
           *cmd_mod, "--device", "cpu", *map(str, args)]
    log = LOG_DIR / f"{name}.log"
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, cwd=REPO, env=cpu_env(), stdout=f, stderr=subprocess.STDOUT, timeout=900)
    if r.returncode != 0:
        raise AssertionError(f"{name} failed (exit {r.returncode}), see {log}:\n" + log.read_text()[-4000:])
    return log


def read_metrics(out_dir) -> list[dict]:
    return [json.loads(line) for line in (Path(out_dir) / "metrics.jsonl").read_text().splitlines()]


def max_rel(a: dict, b: dict, scale: dict | None = None) -> tuple[float, str]:
    """max over tensors of max|a - b| / max|scale| (scale defaults to b)."""
    assert set(a) == set(b), set(a) ^ set(b)
    worst, name = 0.0, ""
    for k in a:
        s = (scale or b)[k].abs().max().item()
        r = (a[k] - b[k]).abs().max().item() / max(s, 1e-300)
        if r > worst:
            worst, name = r, k
    return worst, name


def record(name: str, result) -> None:
    """Keep a test's key numbers as evidence: LOG_DIR/<name>.result.json."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"{name}.result.json").write_text(json.dumps(result, indent=2, default=str))


def load(path):
    return torch.load(path, weights_only=True)
