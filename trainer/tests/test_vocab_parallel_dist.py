"""Multi-process CPU (gloo) tests of --vocab_parallel 1: tied embedding / lm_head split by vocab rows over TP,
vocab-parallel lookup and cross-entropy.

Tiny model with vocab 308 (divisible by tp 2 and 4; the pad id 0 and tokens of every vocab shard occur in the data).
Checked: float64 parity with the unsharded reference (both loss normalizations), the production precision path with
the persistent root reduce-scatter buffer (sized from the TP-local embedding), resume and HF export on the 2-D mesh.
With --sequence_parallel 1 as well: float64 parity (several loss chunks per TP rank, a token split crossing rows),
the pre-packed data path with the partial last step, and the bf16 path with the persistent buffer.
"""

import json
import subprocess
import sys

import pytest
import torch

from trainer.tests.helpers import REPO, cpu_env, load, max_rel, read_metrics, record, torchrun
from trainer.tests.test_packed_data import G, packed  # noqa: F401  (module fixture: the packed tiny dataset)
from trainer.tests.test_parity_dist import COMMON, _compare
from trainer.tests.test_sequence_parallel_dist import _assert_sp_active

VOCAB_VP = 308


@pytest.fixture(scope="module")
def vp(tiny):
    from trainer.tests.tiny import make_checkpoint

    root = tiny["root"] / "vp"
    return {"model64": str(make_checkpoint(root / "model64", torch.float64, vocab=VOCAB_VP)),
            "model32": str(make_checkpoint(root / "model32", torch.float32, vocab=VOCAB_VP)),
            "data": tiny["data"], "root": root}


def _run64(vp, name, nproc, args, out):
    return torchrun(name, nproc, "trainer.train",
                    ["--model_dir", vp["model64"], "--data", vp["data"], "--output_dir", out, "--dump_dir",
                     f"{out}/dump", *COMMON, *args], fp64_entry=True)


def _assert_vp_active(log, tp):
    text = log.read_text()
    assert f"vocab_parallel: tied embedding / lm_head split over tp {tp}: {VOCAB_VP // tp} vocab rows" in text, \
        text[-2000:]


@pytest.fixture(scope="module")
def vp_refs(vp):
    out = {}
    for norm in ("sample", "token"):
        out[norm] = vp["root"] / f"ref_{norm}"
        _run64(vp, f"vp_ref_{norm}", 1, ["--no_fsdp", "--micro_batch", 2, "--loss_norm", norm], out[norm])
    return out


@pytest.mark.parametrize("name,nproc,tp,mb,norm", [
    ("dp2_tp2", 4, 2, 2, "token"),
    ("dp2_tp4_mb4", 8, 4, 4, "token"),
    ("dp4_tp2_mb1", 8, 2, 1, "sample"),
])
def test_vocab_parallel_matches_unsharded_fp64(vp, vp_refs, name, nproc, tp, mb, norm):
    out = vp["root"] / f"vp_{name}_{norm}"
    log = _run64(vp, f"vp_{name}_{norm}", nproc,
                 ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", norm, "--vocab_parallel", 1],
                 out)
    _assert_vp_active(log, tp)
    _compare(f"vp_{name}_{norm}", vp, vp_refs[norm], out, tol_grad=1e-11, tol_param=1e-9)


def test_vocab_parallel_bf16_close_to_fp32_persistent_buffer(vp):
    """fp32 master, bf16 compute, --root_rs_buffer persistent: the buffer must match the TP-local root input (hits)."""
    common = ["--model_dir", vp["model32"], "--data", vp["data"], "--global_batch", 8, "--seq_len", 32,
              "--max_steps", 2]
    ref, out = vp["root"] / "fp32_ref", vp["root"] / "vp_bf16_dp2_tp2"
    torchrun("vp_bf16_ref_fp32_unsharded", 1, "trainer.train",
             [*common, "--output_dir", ref, "--no_fsdp", "--micro_batch", 2])
    log = torchrun("vp_bf16_dp2_tp2", 4, "trainer.train",
                   [*common, "--output_dir", out, "--tp", 2, "--micro_batch", 2, "--vocab_parallel", 1,
                    "--root_rs_buffer", "persistent"])
    _assert_vp_active(log, 2)
    pairs = list(zip(read_metrics(ref), read_metrics(out)))
    hits = json.loads((out / "summary.json").read_text())["root_rs_buffer"]["hits_rank0"]
    record("vp_bf16_dp2_tp2_vs_fp32", {"steps": [{"step": a["step"], "loss_fp32_ref": a["loss"], "loss_bf16": b["loss"],
                                                  "gn_fp32_ref": a["grad_norm"], "gn_bf16": b["grad_norm"]}
                                                 for a, b in pairs], "root_rs_hits_rank0": hits})
    for a, b in pairs:
        assert abs(a["loss"] - b["loss"]) < 2e-2 * abs(a["loss"])
        assert abs(a["grad_norm"] - b["grad_norm"]) < 5e-2 * a["grad_norm"]
    assert hits == 2 * 2  # 2 steps x 2 micro-batches per DP group, one root reduce-scatter per backward


def test_vocab_parallel_resume_and_export(vp):
    """Resume checkpoints and the HF export with the embedding on the (dp_shard, tp) mesh."""
    common = ["--model_dir", vp["model32"], "--data", vp["data"], "--global_batch", 8, "--seq_len", 32,
              "--micro_batch", 2, "--tp", 2, "--vocab_parallel", 1]
    a, b = vp["root"] / "vp_run_a", vp["root"] / "vp_run_b"
    torchrun("vp_resume_A_uninterrupted", 4, "trainer.train",
             [*common, "--output_dir", a, "--max_steps", 3, "--save_steps", "1,3", "--ckpt_dir", a / "ckpt",
              "--export_hf", a / "hf", "--dump_dir", a / "dump"])
    torchrun("vp_resume_B_resumed", 4, "trainer.train",
             [*common, "--output_dir", b, "--max_steps", 3, "--resume_from", a / "ckpt" / "step_1", "--dump_dir",
              b / "dump"])
    ma, mb = read_metrics(a), read_metrics(b)
    assert [m["step"] for m in ma] == [1, 2, 3] and [m["step"] for m in mb] == [2, 3]
    for x, y in zip(ma[1:], mb):
        assert x["loss"] == y["loss"] and x["grad_norm"] == y["grad_norm"]  # bit-identical on CPU
    pa, pb = load(a / "dump" / "params_step3.pt"), load(b / "dump" / "params_step3.pt")
    assert all((pa[k] == pb[k]).all() for k in pa)
    res_file = vp["root"] / "vp_verify_export.json"
    r = subprocess.run([sys.executable, "-m", "trainer.verify_export", "--export_dir", str(a / "hf"),
                        "--dcp", str(a / "ckpt" / "step_3" / "dcp"), "--data", vp["data"], "--output", str(res_file)],
                       cwd=REPO, env=cpu_env(), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads(res_file.read_text())
    record("vp_resume_export", {"uninterrupted": [{k: m[k] for k in ("step", "loss", "grad_norm")} for m in ma],
                                "resumed": [{k: m[k] for k in ("step", "loss", "grad_norm")} for m in mb],
                                "verify_export": res})
    assert res["pass"] and res["dcp_compared_tensors"] == 54 and res["tied"]
    assert pa["model.embed_tokens.weight"].shape == (VOCAB_VP, 64)


# --- vocab_parallel together with sequence_parallel ------------------------------------------------------------------

SP_VP = ["--sequence_parallel", 1, "--vocab_parallel", 1]


@pytest.mark.parametrize("name,nproc,tp,mb,norm,chunk", [
    ("dp2_tp2", 4, 2, 2, "token", 12),  # 32 tokens per TP rank: loss chunks 12, 12, 8
    ("dp2_tp4_mb4", 8, 4, 4, "token", 256),
    ("dp4_tp2_mb1", 8, 2, 1, "sample", 5),  # 16 tokens per TP rank: chunks 5, 5, 5, 1
])
def test_vocab_parallel_sequence_parallel_matches_unsharded_fp64(vp, vp_refs, name, nproc, tp, mb, norm, chunk):
    out = vp["root"] / f"vpsp_{name}_{norm}"
    log = _run64(vp, f"vpsp_{name}_{norm}", nproc,
                 ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", norm, "--loss_chunk", chunk,
                  *SP_VP], out)
    _assert_vp_active(log, tp)
    _assert_sp_active(log, tp)
    _compare(f"vpsp_{name}_{norm}", vp, vp_refs[norm], out, tol_grad=1e-11, tol_param=1e-9)


def test_vocab_parallel_sequence_parallel_split_crosses_rows_fp64(vp):
    """6 rows per step, dp 2, micro-batch 3 rows of 32 tokens, tp 4: each TP rank holds 24 consecutive tokens of the
    flattened micro-batch (ranks 1 and 2 span two rows); loss chunks of 10 (10, 10, 4) per TP rank."""
    ref, out = vp["root"] / "vpsp_ref_gb6_token", vp["root"] / "vpsp_dp2_tp4_mb3_gb6_token"
    _run64(vp, "vpsp_ref_gb6_token", 1, ["--global_batch", 6, "--no_fsdp", "--micro_batch", 3, "--loss_norm", "token"],
           ref)
    log = _run64(vp, "vpsp_dp2_tp4_mb3_gb6_token", 8,
                 ["--global_batch", 6, "--tp", 4, "--micro_batch", 3, "--no_mixed_precision", "--loss_norm", "token",
                  "--loss_chunk", 10, *SP_VP], out)
    _assert_vp_active(log, 4)
    _compare("vpsp_dp2_tp4_mb3_gb6_token", vp, ref, out, tol_grad=1e-11, tol_param=1e-9)


def test_vocab_parallel_sequence_parallel_packed_every_step_fp64(vp, packed):  # noqa: F811
    """Pre-packed rows (isolation, window, position resets), token loss, the full epoch of 3 steps (step 3: 1 real pack
    + 3 empty placeholders; with dp4 three DP groups hold only placeholders)."""
    common = ["--model_dir", vp["model64"], "--packed_data", packed["dir"], "--global_batch", G, "--max_steps", -1,
              "--master_dtype", "fp64", "--loss_norm", "token"]
    runs = {"ref": (1, ["--no_fsdp", "--micro_batch", 2]),
            "vpsp_dp2_tp2_mb2": (4, ["--tp", 2, "--micro_batch", 2, "--no_mixed_precision", "--loss_chunk", 24,
                                     *SP_VP]),
            "vpsp_dp4_tp2_mb1": (8, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", *SP_VP])}
    dirs = {}
    for name, (nproc, args) in runs.items():
        d = dirs[name] = vp["root"] / f"vpsp_packed_{name}"
        log = torchrun(f"vpsp_packed_{name}", nproc, "trainer.train",
                       [*common, "--output_dir", d, "--dump_dir", d / "dump", *args], fp64_entry=True)
        if name != "ref":
            _assert_vp_active(log, 2)
            _assert_sp_active(log, 2)
    ma = read_metrics(dirs["ref"])
    res = {}
    for name in ("vpsp_dp2_tp2_mb2", "vpsp_dp4_tp2_mb1"):
        mb = read_metrics(dirs[name])
        assert [r["step"] for r in mb] == [1, 2, 3] and mb[2]["n_placeholder_rows"] == G - 1
        for a, b in zip(ma, mb):
            k = a["step"]
            for key in ("n_supervised_tokens", "n_samples", "n_nonpad_tokens", "first_sample_id", "data_cursor"):
                assert a[key] == b[key], (name, k, key)
            res[f"{name}_step{k}"] = {
                "loss_rel": abs(a["loss"] - b["loss"]) / a["loss"],
                "gn_rel": abs(a["grad_norm"] - b["grad_norm"]) / a["grad_norm"],
                "grad_rel": max_rel(load(dirs[name] / "dump" / f"grads_step{k}.pt"),
                                    load(dirs["ref"] / "dump" / f"grads_step{k}.pt"))}
    record("vpsp_packed_vs_unsharded", res)
    print(res)
    for k, r in res.items():
        assert r["loss_rel"] < 1e-12 and r["gn_rel"] < 1e-11 and r["grad_rel"][0] < 1e-11, (k, r)


def test_vocab_parallel_sequence_parallel_bf16_persistent_buffer(vp):
    """fp32 master, bf16 compute, --root_rs_buffer persistent with both options (buffer = TP-local root input)."""
    common = ["--model_dir", vp["model32"], "--data", vp["data"], "--global_batch", 8, "--seq_len", 32,
              "--max_steps", 2]
    ref, out = vp["root"] / "vpsp_fp32_ref", vp["root"] / "vpsp_bf16_dp2_tp2"
    torchrun("vpsp_bf16_ref_fp32_unsharded", 1, "trainer.train",
             [*common, "--output_dir", ref, "--no_fsdp", "--micro_batch", 2])
    log = torchrun("vpsp_bf16_dp2_tp2", 4, "trainer.train",
                   [*common, "--output_dir", out, "--tp", 2, "--micro_batch", 2, "--loss_chunk", 16, *SP_VP,
                    "--root_rs_buffer", "persistent"])
    _assert_vp_active(log, 2)
    _assert_sp_active(log, 2)
    pairs = list(zip(read_metrics(ref), read_metrics(out)))
    hits = json.loads((out / "summary.json").read_text())["root_rs_buffer"]["hits_rank0"]
    record("vpsp_bf16_dp2_tp2_vs_fp32", {"steps": [{"step": a["step"], "loss_fp32_ref": a["loss"],
                                                    "loss_bf16": b["loss"], "gn_fp32_ref": a["grad_norm"],
                                                    "gn_bf16": b["grad_norm"]} for a, b in pairs],
                                         "root_rs_hits_rank0": hits})
    for a, b in pairs:
        assert abs(a["loss"] - b["loss"]) < 2e-2 * abs(a["loss"])
        assert abs(a["grad_norm"] - b["grad_norm"]) < 5e-2 * a["grad_norm"]
    assert hits == 2 * 2  # 2 steps x 2 micro-batches per DP group, one root reduce-scatter per backward


# --- --loss_supervised_only 1 (with sequence_parallel + vocab_parallel) ----------------------------------------------

LSO = [*SP_VP, "--loss_supervised_only", 1]


def _assert_lso_active(log):
    assert "loss_supervised_only: lm_head + cross-entropy only on the" in log.read_text()


@pytest.mark.parametrize("name,nproc,tp,mb,norm,chunk", [
    ("dp2_tp2", 4, 2, 2, "token", 12),  # 32 tokens per TP rank: up to 3 chunks of 12
    ("dp2_tp4_mb4", 8, 4, 4, "token", 256),
    ("dp4_tp2_mb1", 8, 2, 1, "sample", 5),  # 16 tokens per TP rank: up to 4 chunks of 5
])
def test_loss_supervised_only_matches_unsharded_fp64(vp, vp_refs, name, nproc, tp, mb, norm, chunk):
    out = vp["root"] / f"lso_{name}_{norm}"
    log = _run64(vp, f"lso_{name}_{norm}", nproc,
                 ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", norm, "--loss_chunk", chunk,
                  *LSO], out)
    _assert_vp_active(log, tp)
    _assert_sp_active(log, tp)
    _assert_lso_active(log)
    _compare(f"lso_{name}_{norm}", vp, vp_refs[norm], out, tol_grad=1e-11, tol_param=1e-9)


def test_loss_supervised_only_packed_every_step_fp64(vp, packed):  # noqa: F811
    """As test_vocab_parallel_sequence_parallel_packed_every_step_fp64 with --loss_supervised_only 1 (step 3: three
    DP groups of dp4 hold only placeholders, i.e. one chunk without supervised positions)."""
    common = ["--model_dir", vp["model64"], "--packed_data", packed["dir"], "--global_batch", G, "--max_steps", -1,
              "--master_dtype", "fp64", "--loss_norm", "token"]
    runs = {"ref": (1, ["--no_fsdp", "--micro_batch", 2]),
            "lso_dp2_tp2_mb2": (4, ["--tp", 2, "--micro_batch", 2, "--no_mixed_precision", "--loss_chunk", 24, *LSO]),
            "lso_dp4_tp2_mb1": (8, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_chunk", 16,
                                    *LSO])}
    dirs = {}
    for name, (nproc, args) in runs.items():
        d = dirs[name] = vp["root"] / f"lso_packed_{name}"
        log = torchrun(f"lso_packed_{name}", nproc, "trainer.train",
                       [*common, "--output_dir", d, "--dump_dir", d / "dump", *args], fp64_entry=True)
        if name != "ref":
            _assert_lso_active(log)
    ma = read_metrics(dirs["ref"])
    res = {}
    for name in ("lso_dp2_tp2_mb2", "lso_dp4_tp2_mb1"):
        mb = read_metrics(dirs[name])
        assert [r["step"] for r in mb] == [1, 2, 3] and mb[2]["n_placeholder_rows"] == G - 1
        for a, b in zip(ma, mb):
            k = a["step"]
            for key in ("n_supervised_tokens", "n_samples", "n_nonpad_tokens", "first_sample_id", "data_cursor"):
                assert a[key] == b[key], (name, k, key)
            res[f"{name}_step{k}"] = {
                "loss_rel": abs(a["loss"] - b["loss"]) / a["loss"],
                "gn_rel": abs(a["grad_norm"] - b["grad_norm"]) / a["grad_norm"],
                "grad_rel": max_rel(load(dirs[name] / "dump" / f"grads_step{k}.pt"),
                                    load(dirs["ref"] / "dump" / f"grads_step{k}.pt"))}
    record("lso_packed_vs_unsharded", res)
    print(res)
    for k, r in res.items():
        assert r["loss_rel"] < 1e-12 and r["gn_rel"] < 1e-11 and r["grad_rel"][0] < 1e-11, (k, r)


# --- --compile_loss 1 (compiled cross-entropy element-wise regions) --------------------------------------------------

CL = [*LSO, "--compile_loss", 1]


@pytest.mark.parametrize("name,nproc,tp,mb,norm,chunk", [
    ("dp2_tp2", 4, 2, 2, "token", 12),
    ("dp4_tp2_mb1", 8, 2, 1, "sample", 5),
])
def test_compile_loss_matches_unsharded_fp64(vp, vp_refs, name, nproc, tp, mb, norm, chunk):
    """aot_eager (Dynamo graphs of the FusedLoss functions) on SP + VP + --loss_supervised_only: float64 parity."""
    out = vp["root"] / f"cl_{name}_{norm}"
    log = _run64(vp, f"cl_{name}_{norm}", nproc,
                 ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", norm, "--loss_chunk", chunk,
                  *CL, "--compile_backend", "aot_eager"], out)
    assert "compile_loss: vocab-parallel cross-entropy element-wise regions compiled (backend aot_eager)" in \
        log.read_text()
    _compare(f"cl_{name}_{norm}", vp, vp_refs[norm], out, tol_grad=1e-11, tol_param=1e-9)


def test_compile_loss_eager_backend_bitwise(vp):
    """FusedLoss functions uncompiled (backend eager) give the eager cross-entropy's numbers bitwise (fp64): loss,
    grad norm and every parameter after 2 steps."""
    dirs = {}
    for name, extra in (("plain", LSO), ("fused", [*CL, "--compile_backend", "eager"])):
        d = dirs[name] = vp["root"] / f"cl_bitwise_{name}"
        _run64(vp, f"cl_bitwise_{name}", 4, ["--tp", 2, "--micro_batch", 2, "--no_mixed_precision", "--loss_norm",
                                             "token", "--loss_chunk", 12, *extra], d)
    ma, mb = read_metrics(dirs["plain"]), read_metrics(dirs["fused"])
    assert len(ma) == len(mb) > 0
    for x, y in zip(ma, mb):
        assert x["loss"] == y["loss"] and x["grad_norm"] == y["grad_norm"], (x["step"], x, y)
        k = x["step"]
        for kind in ("grads", "params"):
            assert max_rel(load(dirs["fused"] / "dump" / f"{kind}_step{k}.pt"),
                           load(dirs["plain"] / "dump" / f"{kind}_step{k}.pt"))[0] == 0.0, (k, kind)
