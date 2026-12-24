"""Multi-process CPU (gloo) tests of trainer.train: sharded FSDP2 + TP vs the unsharded single-process reference.

float64 everywhere (master weights, compute, gradient reduction), 2 optimizer steps of 8 samples each, gradient
clipping active. Compared after every step: loss, grad norm, every full gradient (after TP sync, before clipping)
and every full parameter.
"""

import pytest

from trainer.tests.helpers import load, max_rel, read_metrics, record, torchrun

COMMON = ["--global_batch", 8, "--seq_len", 32, "--max_steps", 2, "--master_dtype", "fp64"]

# name: (nproc, tp, micro_batch, extra args). The eager case is compared with the sdpa reference: HF eager attention
# runs its softmax in float32, so it gets float32-level tolerances (the first Adam update ~ lr * g / |g| amplifies
# tiny-gradient differences, hence the loose parameter tolerance; the gradient check is the strict one).
SHARDED = {
    "dp2_tp2": (4, 2, 2, []),
    "dp4_tp2_mb1": (8, 2, 1, []),
    "dp2_tp4_mb4": (8, 4, 4, []),
    "dp4_tp1_fsdp_only": (4, 1, 2, []),
    "dp2_tp2_no_act_ckpt": (4, 2, 2, ["--no_act_ckpt"]),
    "dp2_tp2_eager_attn": (4, 2, 2, ["--attn", "eager"]),
}


def _run(tiny, name, nproc, args, out):
    torchrun(name, nproc, "trainer.train",
             ["--model_dir", tiny["model64"], "--data", tiny["data"], "--output_dir", out, "--dump_dir", f"{out}/dump",
              *COMMON, *args], fp64_entry=True)


@pytest.fixture(scope="module")
def refs(tiny):
    """Unsharded single-process float64 reference runs, one per loss normalization."""
    out = {}
    for norm in ("sample", "token"):
        out[norm] = tiny["root"] / f"ref_{norm}"
        _run(tiny, f"parity_ref_{norm}", 1, ["--no_fsdp", "--micro_batch", 2, "--loss_norm", norm], out[norm])
    return out


def _compare(name, tiny, ref_dir, out, tol_grad, tol_param):
    from trainer.model import CheckpointReader

    r = CheckpointReader(tiny["model64"])
    init = {k: r.read(k) for k in r.weight_map}
    res = {}
    ma, mb = read_metrics(ref_dir), read_metrics(out)
    for step in (1, 2):
        a, b = ma[step - 1], mb[step - 1]
        res[f"loss_rel_step{step}"] = abs(a["loss"] - b["loss"]) / abs(a["loss"])
        res[f"gn_rel_step{step}"] = abs(a["grad_norm"] - b["grad_norm"]) / a["grad_norm"]
        res[f"grad_rel_step{step}"] = max_rel(load(f"{out}/dump/grads_step{step}.pt"),
                                              load(f"{ref_dir}/dump/grads_step{step}.pt"))
        pa, pb = load(f"{out}/dump/params_step{step}.pt"), load(f"{ref_dir}/dump/params_step{step}.pt")
        # parameter error relative to the size of the update since the initial weights
        res[f"param_rel_update_step{step}"] = max_rel(pa, pb, {k: pb[k] - init[k] for k in pb})
        assert a["clip_coef"] < 1.0  # clipping is exercised
    print(res)
    record(name, {"result": res, "tol_grad_loss_gn": tol_grad, "tol_param": tol_param,
                  "ref_metrics": ma, "metrics": mb})
    for k, v in res.items():
        v = v[0] if isinstance(v, tuple) else v
        tol = tol_grad if k.startswith(("grad_rel", "gn", "loss")) else tol_param
        assert v < tol, (k, res[k])
    return res


CASES = [(n, "sample") for n in SHARDED] + [("dp2_tp2", "token"), ("dp2_tp4_mb4", "token")]


@pytest.mark.parametrize("name,norm", CASES)
def test_sharded_matches_unsharded_fp64(tiny, refs, name, norm):
    ref_dir = refs[norm]
    nproc, tp, mb, extra = SHARDED[name]
    out = tiny["root"] / f"{name}_{norm}"
    _run(tiny, f"parity_{name}_{norm}", nproc,
         ["--tp", tp, "--micro_batch", mb, "--no_mixed_precision", "--loss_norm", norm, *extra], out)
    if "eager" in name:
        _compare(f"parity_{name}_{norm}", tiny, ref_dir, out, tol_grad=1e-5, tol_param=1e-2)
    else:
        _compare(f"parity_{name}_{norm}", tiny, ref_dir, out, tol_grad=1e-11, tol_param=1e-9)


def test_loss_norm_modes_differ(refs):
    """The two normalizations are really different objectives on this data (so the switch matters)."""
    a = read_metrics(refs["sample"])[0]
    b = read_metrics(refs["token"])[0]
    record("loss_norm_modes", {"sample_mode_loss": a["loss"], "token_mode_loss": b["loss"],
                               "token_mean_loss": b["token_mean_loss"]})
    assert abs(a["loss"] - b["loss"]) > 1e-3 * abs(b["loss"])
    assert abs(b["loss"] - b["token_mean_loss"]) < 1e-12 * b["loss"]


def test_bf16_mixed_precision_close_to_fp32(tiny):
    """Production precision path (fp32 master, bf16 compute, fp32 reduce; HF RMSNorm as is) vs fp32 unsharded."""
    common = ["--model_dir", tiny["model32"], "--data", tiny["data"], "--global_batch", 8, "--seq_len", 32,
              "--max_steps", 2]
    ref, out = tiny["root"] / "fp32_ref", tiny["root"] / "bf16_dp2_tp2"
    torchrun("bf16_ref_fp32_unsharded", 1, "trainer.train",
             [*common, "--output_dir", ref, "--no_fsdp", "--micro_batch", 2])
    torchrun("bf16_dp2_tp2", 4, "trainer.train", [*common, "--output_dir", out, "--tp", 2, "--micro_batch", 2])
    pairs = list(zip(read_metrics(ref), read_metrics(out)))
    record("bf16_dp2_tp2_vs_fp32", [{"step": a["step"], "loss_fp32_ref": a["loss"], "loss_bf16": b["loss"],
                                     "gn_fp32_ref": a["grad_norm"], "gn_bf16": b["grad_norm"]} for a, b in pairs])
    for a, b in pairs:
        assert abs(a["loss"] - b["loss"]) < 2e-2 * abs(a["loss"])
        assert abs(a["grad_norm"] - b["grad_norm"]) < 5e-2 * a["grad_norm"]
