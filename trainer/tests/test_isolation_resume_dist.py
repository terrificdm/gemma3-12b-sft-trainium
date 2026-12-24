"""Multi-process CPU (gloo) tests: isolation check, checkpoint save/resume + HF export/reload, metrics."""

import json
import subprocess
import sys

import pytest

from trainer.tests.helpers import REPO, cpu_env, load, read_metrics, record, torchrun


def _iso(tiny, name, nproc, args, fp64):
    out = tiny["root"] / name
    model = tiny["model64"] if fp64 else tiny["model32"]
    torchrun(name, nproc, "trainer.isolation_check",
             ["--model_dir", model, "--data", tiny["data"], "--output_dir", out, "--pack_len", 64, "--seq_len", 32,
              "--micro_batch", 2, *args], fp64_entry=fp64)
    r = json.loads((out / "isolation_result.json").read_text())
    record(name, {k: v for k, v in r.items() if k not in ("args", "versions")})
    return r


@pytest.mark.parametrize("name,nproc,args", [
    ("iso_unsharded_fp64", 1, ["--no_fsdp"]),
    ("iso_dp2_tp2_fp64", 4, ["--tp", 2, "--no_mixed_precision"]),
    ("iso_dp4_tp2_fp64", 8, ["--tp", 2, "--no_mixed_precision"]),  # 4 DP ranks: some get a dummy pack
])
def test_isolation_fp64(tiny, name, nproc, args):
    r = _iso(tiny, name, nproc, [*args, "--master_dtype", "fp64", "--tol_loss_rel", 1e-12, "--tol_grad_rel", 1e-10,
                                 "--min_grad_cos", 1 - 1e-12], fp64=True)
    print({k: r[k] for k in ("pass", "n_packs", "pack_samples")}, r["packed_isolated"], r["control_not_isolated"])
    assert r["n_packs"] >= 3 and sum(r["pack_samples"]) == 24
    assert r["pass"], r


def test_isolation_bf16_default_tolerances(tiny):
    """Production precision on CPU (bf16 compute) with the script's default tolerances."""
    r = _iso(tiny, "iso_dp2_tp2_bf16", 4, ["--tp", 2], fp64=False)
    print(r["packed_isolated"], r["control_not_isolated"])
    assert r["pass"], r


@pytest.fixture(scope="module")
def runs(tiny):
    """A: 3 uninterrupted steps (fp32 master, bf16 compute, dp2 x tp2), checkpoints after steps 1 and 3, HF export.
    B: new process, resume from A's step-1 checkpoint, steps 2-3."""
    common = ["--model_dir", tiny["model32"], "--data", tiny["data"], "--global_batch", 8, "--seq_len", 32,
              "--micro_batch", 2, "--tp", 2]
    a, b = tiny["root"] / "run_a", tiny["root"] / "run_b"
    torchrun("resume_A_uninterrupted", 4, "trainer.train",
             [*common, "--output_dir", a, "--save_steps", "1,3", "--ckpt_dir", a / "ckpt", "--export_hf", a / "hf",
              "--dump_dir", a / "dump"])
    torchrun("resume_B_resumed", 4, "trainer.train",
             [*common, "--output_dir", b, "--resume_from", a / "ckpt" / "step_1", "--dump_dir", b / "dump"])
    return a, b


def test_resume_matches_uninterrupted(runs):
    a, b = runs
    ma, mb = read_metrics(a), read_metrics(b)
    record("resume", {"uninterrupted": [{k: m[k] for k in ("step", "loss", "grad_norm")} for m in ma],
                      "resumed": [{k: m[k] for k in ("step", "loss", "grad_norm")} for m in mb]})
    assert [m["step"] for m in ma] == [1, 2, 3] and [m["step"] for m in mb] == [2, 3]
    for x, y in zip(ma[1:], mb):
        print(x["step"], x["loss"], y["loss"], x["grad_norm"], y["grad_norm"])
        assert x["loss"] == y["loss"] and x["grad_norm"] == y["grad_norm"]  # bit-identical on CPU
        assert x["first_sample_idx"] == y["first_sample_idx"] and x["data_cursor"] == y["data_cursor"]
    pa, pb = load(a / "dump" / "params_step3.pt"), load(b / "dump" / "params_step3.pt")
    assert all((pa[k] == pb[k]).all() for k in pa)
    st = json.loads((a / "ckpt" / "step_1" / "trainer_state.json").read_text())
    assert st["step"] == 1 and st["cursor"] == 8
    assert sorted(p.name for p in (a / "ckpt" / "step_1" / "rng").iterdir()) == [f"rank{r}.pt" for r in range(4)]


def test_hf_export_reloads_and_matches_checkpoint(tiny, runs):
    a, _ = runs
    out = tiny["root"] / "verify_export.json"
    r = subprocess.run([sys.executable, "-m", "trainer.verify_export", "--export_dir", str(a / "hf"),
                        "--dcp", str(a / "ckpt" / "step_3" / "dcp"), "--data", tiny["data"], "--output", str(out)],
                       cwd=REPO, env=cpu_env(), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads(out.read_text())
    record("verify_export", res)
    print(res)
    assert res["pass"] and res["dcp_compared_tensors"] == 54 and res["tied"]
    assert res["dtype"] == "torch.bfloat16"


def test_metrics_and_summary(runs):
    a, _ = runs
    m = read_metrics(a)[0]
    for k in ("loss", "token_mean_loss", "loss_sum", "n_supervised_tokens", "n_samples", "n_nonpad_tokens",
              "grad_norm", "clip_coef", "lr", "step_time_s", "fwd_bwd_time_s", "optim_time_s", "finite"):
        assert k in m, k
    assert m["n_samples"] == 8 and m["finite"] and m["lr"] == 1e-5
    s = json.loads((a / "summary.json").read_text())
    for k in ("env_init", "model_build_shard", "weight_load", "model_load", "export_hf", "steps", "total"):
        assert k in s["timings_s"], k
    assert s["nonfinite_steps"] == 0 and s["skipped_steps"] == 0 and len(s["steps"]) == 3
    assert s["dp_shard"] == 2 and s["tp"] == 2 and s["args"]["loss_norm"] == "sample"
