"""Multi-process CPU (gloo) tests of --attn_bwd varlen (trainer/varlen_attn.py): trainer.train and
trainer.isolation_check --attn_path final with the CPU reference backward, on a tiny random Gemma 3 whose attention
scale is the 12B model's 1/16 (query_pre_attn_scalar 256; the varlen entry refuses any other).

float64 as in test_parity_dist.py: the sharded varlen runs (mask pairs built per micro-batch, inline and in the
prefetch thread, the recompute cache's full-row slot, the reference backward) vs the unsharded single-process reference;
step 1's loss bitwise equal to the same run on the SDPA backward (the forward is unchanged); every rank prints the
reference-backward marker once.
"""

import json
import re

import pytest

from trainer.tests.helpers import read_metrics, record, torchrun
from trainer.tests.test_parity_dist import COMMON, _compare

VARLEN = ["--sdpa_qsplit", 1, "--attn_recompute_cache", 1, "--masks_on_device", 1, "--attn_bwd", "varlen"]
MARK = re.compile(r"^\[varlen_bwd\] reference backward ran: rank=(\d+)$")


@pytest.fixture(scope="module")
def tiny256(tiny):
    import torch

    from trainer.tests.tiny import make_checkpoint

    root = tiny["root"]
    return {**tiny, "model64": str(make_checkpoint(root / "model64_qs256", torch.float64, query_pre_attn_scalar=256)),
            "model32": str(make_checkpoint(root / "model32_qs256", torch.float32, query_pre_attn_scalar=256))}


def _run(t, name, nproc, args, out):
    return torchrun(name, nproc, "trainer.train",
                    ["--model_dir", t["model64"], "--data", t["data"], "--output_dir", out, "--dump_dir",
                     f"{out}/dump", *COMMON, *args], fp64_entry=True)


def _markers(log, nproc):
    ranks = sorted(int(m.group(1)) for line in log.read_text().splitlines() if (m := MARK.match(line.strip())))
    kernel = [line for line in log.read_text().splitlines() if "kernel backward ran" in line]
    return ranks == list(range(nproc)) and not kernel


@pytest.fixture(scope="module")
def ref256(tiny256):
    out = tiny256["root"] / "ref256_token"
    _run(tiny256, "varlen_ref256_token", 1, ["--no_fsdp", "--micro_batch", 2, "--loss_norm", "token"], out)
    return out


@pytest.mark.parametrize("name,nproc,tp,mb,extra", [
    ("dp2_tp2", 4, 2, 2, []),
    ("dp2_tp4_mb4_sp_prefetch", 8, 4, 4, ["--sequence_parallel", 1, "--prefetch_batch", 1]),
])
def test_varlen_bwd_matches_unsharded_fp64(tiny256, ref256, name, nproc, tp, mb, extra):
    common = ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", "token", *extra]
    out = tiny256["root"] / f"varlen_{name}"
    log = _run(tiny256, f"varlen_{name}", nproc, [*common, *VARLEN], out)
    _compare(f"varlen_{name}", tiny256, ref256, out, tol_grad=1e-11, tol_param=1e-9)
    assert _markers(log, nproc)
    # the same run on the SDPA backward: step 1's loss (forward only) bitwise equal
    out_s = tiny256["root"] / f"sdpa_{name}"
    _run(tiny256, f"varlen_sdpa_{name}", nproc, [*common, *VARLEN[:-2]], out_s)
    a, b = read_metrics(out)[0], read_metrics(out_s)[0]
    record(f"varlen_{name}_step1_vs_sdpa", {"loss_varlen": a["loss"], "loss_sdpa": b["loss"]})
    assert a["loss"] == b["loss"]


def test_varlen_bwd_requires_masks_on_device(tiny256):
    out = tiny256["root"] / "varlen_no_mod"
    with pytest.raises(AssertionError, match="--attn_bwd varlen needs --attn sdpa --sdpa_qsplit 1"):
        _run(tiny256, "varlen_no_mod", 1, ["--no_fsdp", "--micro_batch", 2, "--sdpa_qsplit", 1,
                                           "--attn_recompute_cache", 1, "--attn_bwd", "varlen"], out)


def _iso(t, name, nproc, extra):
    """trainer.isolation_check on the CPU in FP32 (master and compute), tp 2, the FP32 tolerances of
    scripts/isolation_check.sh."""
    out = t["root"] / name
    # (the control's loss differs by ~2e-4 here: the tiny model with scale 1/16 attends almost uniformly)
    log = torchrun(name, nproc, "trainer.isolation_check",
                   ["--model_dir", t["model32"], "--data", t["data"], "--output_dir", out, "--pack_len", 64,
                    "--seq_len", 32, "--micro_batch", 2, "--tp", 2, "--no_mixed_precision", "--tol_loss_rel", "1e-5",
                    "--tol_grad_rel", "1e-4", "--min_grad_cos", str(1 - 1e-6), "--control_min_loss_rel", "1e-4",
                    *extra])
    return out, log


def test_isolation_check_final_attn_path(tiny256):
    """trainer.isolation_check --attn_path final (the attention of --config final; on the CPU with the reference
    backward): the check passes, every rank ran the reference backward, and the loss sums of all three passes equal
    those of the default attention path within 1e-5 (same math, other rounding)."""
    out_v, log_v = _iso(tiny256, "iso_attn_final", 4, ["--attn_path", "final"])
    out_d, _ = _iso(tiny256, "iso_attn_default", 4, [])
    rv = json.loads((out_v / "isolation_result.json").read_text())
    rd = json.loads((out_d / "isolation_result.json").read_text())
    keys = ("pass", "per_sample", "packed_isolated", "control_not_isolated")
    record("iso_attn_final", {"final": {k: rv[k] for k in keys}, "default": {k: rd[k] for k in keys}})
    assert rv["pass"] and rd["pass"]
    assert rv["attn_path"] == "final" and rd["attn_path"] == "default"
    assert _markers(log_v, 4)
    for k in ("per_sample", "packed_isolated", "control_not_isolated"):
        assert abs(rv[k]["loss_sum"] - rd[k]["loss_sum"]) <= 1e-5 * abs(rd[k]["loss_sum"]), k


def test_isolation_check_final_needs_sdpa(tiny256):
    with pytest.raises(AssertionError, match="--attn_path final needs --attn sdpa"):
        _iso(tiny256, "iso_attn_final_eager", 1, ["--attn_path", "final", "--attn", "eager"])
