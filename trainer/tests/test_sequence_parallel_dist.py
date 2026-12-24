"""Multi-process CPU (gloo) tests of --sequence_parallel 1: embedding, layer norms, residual adds, final norm and loss
on 1/tp of each micro-batch's tokens per TP rank; all-gather / reduce-scatter around attention and MLP.

Checked: float64 parity with the unsharded reference (both loss normalizations, micro-batches of 1-4 rows, and a
token split that crosses row boundaries); the pre-packed data path (isolation masks, sliding window, position resets,
the partial last step with empty placeholder rows, DP groups holding only placeholders); the production precision path
with the persistent root reduce-scatter buffer.
"""

import json

import pytest

from trainer.tests.helpers import LOG_DIR, load, max_rel, read_metrics, record, torchrun
from trainer.tests.test_packed_data import G, packed  # noqa: F401  (module fixture: the packed tiny dataset)
from trainer.tests.test_parity_dist import _compare, _run, refs  # noqa: F401  (refs: unsharded fp64 references)

SP_LOG = "sequence_parallel: embedding, layer norms, final norm and loss on 1/{tp} of each micro-batch's tokens"


def _assert_sp_active(log, tp):
    text = log.read_text()
    assert SP_LOG.format(tp=tp) in text, text[-2000:]


@pytest.mark.parametrize("name,nproc,tp,mb,norm", [
    ("dp2_tp2", 4, 2, 2, "token"),
    ("dp2_tp4_mb4", 8, 4, 4, "token"),
    ("dp4_tp2_mb1", 8, 2, 1, "sample"),
])
def test_sequence_parallel_matches_unsharded_fp64(tiny, refs, name, nproc, tp, mb, norm):  # noqa: F811
    out = tiny["root"] / f"sp_{name}_{norm}"
    _run(tiny, f"sp_{name}_{norm}", nproc,
         ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", norm, "--sequence_parallel", 1], out)
    _assert_sp_active(LOG_DIR / f"sp_{name}_{norm}.log", tp)
    _compare(f"sp_{name}_{norm}", tiny, refs[norm], out, tol_grad=1e-11, tol_param=1e-9)


def test_sequence_parallel_split_crosses_rows_fp64(tiny):
    """6 rows per step, dp 2, micro-batch 3 rows of 32 tokens, tp 4: each TP rank holds 24 consecutive tokens of the
    flattened micro-batch, so the shards of TP ranks 1 and 2 span two rows (as in production: 7 x 2048 / 4)."""
    ref, out = tiny["root"] / "sp_ref_gb6_token", tiny["root"] / "sp_dp2_tp4_mb3_gb6_token"
    _run(tiny, "sp_ref_gb6_token", 1, ["--global_batch", 6, "--no_fsdp", "--micro_batch", 3, "--loss_norm", "token"],
         ref)
    _run(tiny, "sp_dp2_tp4_mb3_gb6_token", 8, ["--global_batch", 6, "--tp", 4, "--micro_batch", 3,
                                               "--no_mixed_precision", "--loss_norm", "token", "--sequence_parallel", 1],
         out)
    _assert_sp_active(LOG_DIR / "sp_dp2_tp4_mb3_gb6_token.log", 4)
    _compare("sp_dp2_tp4_mb3_gb6_token", tiny, ref, out, tol_grad=1e-11, tol_param=1e-9)


def test_sequence_parallel_packed_every_step_fp64(tiny, packed):  # noqa: F811
    """Pre-packed rows (sample isolation, sliding window, positions restarting per sample), token loss, the full epoch
    of 3 steps (step 3: 1 real pack + 3 empty placeholders; with dp4 three DP groups hold only placeholders)."""
    common = ["--model_dir", tiny["model64"], "--packed_data", packed["dir"], "--global_batch", G, "--max_steps", -1,
              "--master_dtype", "fp64", "--loss_norm", "token"]
    runs = {"ref": (1, ["--no_fsdp", "--micro_batch", 2]),
            "sp_dp2_tp2_mb2": (4, ["--tp", 2, "--micro_batch", 2, "--no_mixed_precision", "--sequence_parallel", 1]),
            "sp_dp4_tp2_mb1": (8, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--sequence_parallel", 1])}
    dirs = {}
    for name, (nproc, args) in runs.items():
        d = dirs[name] = tiny["root"] / f"sp_packed_{name}"
        log = torchrun(f"sp_packed_{name}", nproc, "trainer.train",
                       [*common, "--output_dir", d, "--dump_dir", d / "dump", *args], fp64_entry=True)
        if name != "ref":
            _assert_sp_active(log, 2)
    ma = read_metrics(dirs["ref"])
    res = {}
    for name in ("sp_dp2_tp2_mb2", "sp_dp4_tp2_mb1"):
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
    record("sp_packed_vs_unsharded", res)
    print(res)
    for k, r in res.items():
        assert r["loss_rel"] < 1e-12 and r["gn_rel"] < 1e-11 and r["grad_rel"][0] < 1e-11, (k, r)


def test_sequence_parallel_bf16_close_to_fp32_persistent_buffer(tiny):
    """fp32 master, bf16 compute, --root_rs_buffer persistent (root reduce-scatter input unchanged by SP: hits)."""
    common = ["--model_dir", tiny["model32"], "--data", tiny["data"], "--global_batch", 8, "--seq_len", 32,
              "--max_steps", 2]
    ref, out = tiny["root"] / "sp_fp32_ref", tiny["root"] / "sp_bf16_dp2_tp2"
    torchrun("sp_bf16_ref_fp32_unsharded", 1, "trainer.train",
             [*common, "--output_dir", ref, "--no_fsdp", "--micro_batch", 2])
    log = torchrun("sp_bf16_dp2_tp2", 4, "trainer.train",
                   [*common, "--output_dir", out, "--tp", 2, "--micro_batch", 2, "--sequence_parallel", 1,
                    "--root_rs_buffer", "persistent"])
    _assert_sp_active(log, 2)
    pairs = list(zip(read_metrics(ref), read_metrics(out)))
    hits = json.loads((out / "summary.json").read_text())["root_rs_buffer"]["hits_rank0"]
    record("sp_bf16_dp2_tp2_vs_fp32", {"steps": [{"step": a["step"], "loss_fp32_ref": a["loss"], "loss_bf16": b["loss"],
                                                  "gn_fp32_ref": a["grad_norm"], "gn_bf16": b["grad_norm"]}
                                                 for a, b in pairs], "root_rs_hits_rank0": hits})
    for a, b in pairs:
        assert abs(a["loss"] - b["loss"]) < 2e-2 * abs(a["loss"])
        assert abs(a["grad_norm"] - b["grad_norm"]) < 5e-2 * a["grad_norm"]
    assert hits == 2 * 2  # 2 steps x 2 micro-batches per DP group, one root reduce-scatter per backward
