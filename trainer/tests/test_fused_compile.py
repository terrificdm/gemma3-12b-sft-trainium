"""CPU tests of --compile_layers (trainer/fused.py): the fused regions compute what the HF modules compute.

Backend "eager" runs the fused functions uncompiled (the same op sequence as HF, the layer norms' backward replayed
from the autograd formulas). With a bf16 compute dtype (as in production) the loss is bitwise the same and so is every
gradient except the q_norm / k_norm weights (their weight-gradient sum runs over [batch, seq, heads] instead of
[batch, heads, seq]). In fp32 the norms' x.float() is a no-op, so the input gradient of a layer norm reaches the
residual stream as one sum instead of two terms: same loss, gradients equal to fp32 rounding. Backend "aot_eager" goes
through Dynamo + AOTAutograd as on the device (one graph per function, no graph break) and agrees to rounding.
Activation checkpointing still wraps every layer (the layers keep their class forward). Both part sets are tested:
norm,qk,act and norm2,qk,act2 (the larger regions; same numbers).
"""

import json

import pytest
import torch

from trainer.tests.helpers import load, max_rel, read_metrics, record, torchrun

PARTS = "norm,qk,act"
PART_SETS = (PARTS, "norm2,qk,act2")
QK_NORM = ("q_norm", "k_norm")


def _model(tiny, parts, backend, dtype):
    from trainer.fused import parse_parts
    from trainer.model import build_model, load_config, load_weights

    config = load_config(tiny["model32"], "sdpa")
    m = build_model(config, None, master_dtype=dtype, mixed_precision=False, act_ckpt=True, loss_chunk=16,
                    use_fsdp=False, device=torch.device("cpu"), compile_layers=parse_parts(parts),
                    compile_backend=backend)
    load_weights(m, tiny["model32"], None, False, config)
    return m


def _fwd_bwd(m, tiny):
    from trainer.data import attention_masks, load_export, padded_batch, step_loss_weights

    s = load_export(tiny["data"])[:8]
    b = padded_batch(s, step_loss_weights(s, "token"), 32, 0)
    calls = []
    for layer in m.model.layers:  # count the activation-checkpoint wraps of the layer forwards
        f = layer._gradient_checkpointing_func
        layer._gradient_checkpointing_func = lambda *a, _f=f, **k: (calls.append(1), _f(*a, **k))[1]
    out = m(input_ids=b.input_ids, attention_mask=attention_masks(b.segment_ids, m.config.sliding_window, torch.bool),
            position_ids=b.position_ids, shift_labels=b.shift_labels, loss_weights=b.loss_weights.float())
    out[0].backward()
    return out.detach().float(), {n: p.grad.float() for n, p in m.named_parameters()}, len(calls)


@pytest.mark.parametrize("parts", PART_SETS)
@pytest.mark.parametrize("backend,dtype", [("eager", "bf16"), ("eager", "fp32"), ("aot_eager", "bf16")])
def test_fused_matches_hf_modules(tiny, backend, dtype, parts):
    import torch._dynamo

    torch._dynamo.reset()
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    ref_out, ref_g, ref_calls = _fwd_bwd(_model(tiny, "", "eager", dt), tiny)
    out, g, calls = _fwd_bwd(_model(tiny, parts, backend, dt), tiny)
    n_layers = len(_model(tiny, "", "eager", dt).model.layers)
    assert ref_calls == calls == n_layers  # checkpointing still wraps every layer
    qk = {n for n in g if any(q in n for q in QK_NORM)}
    rest = {n: g[n] for n in g if n not in qk}
    res = {"loss": out.tolist(), "loss_ref": ref_out.tolist(),
           "grad_rel_qk_norm": max_rel({n: g[n] for n in qk}, {n: ref_g[n] for n in qk}),
           "grad_rel_rest": max_rel(rest, {n: ref_g[n] for n in rest}),
           "not_bitwise_rest": [n for n in rest if not torch.equal(rest[n], ref_g[n])]}
    record(f"fused_vs_hf_{backend}_{dtype}" + ("" if parts == PARTS else "_" + parts.replace(",", "_")), res)
    print(res)
    if backend == "eager":
        assert torch.equal(out, ref_out)
        if dtype == "bf16":
            assert res["not_bitwise_rest"] == [] and res["grad_rel_qk_norm"][0] < 1e-2
        else:
            assert res["grad_rel_rest"][0] < 1e-5 and res["grad_rel_qk_norm"][0] < 1e-5
    else:
        assert (out - ref_out).abs().max().item() < 1e-2 * ref_out.abs().max().item()
        assert res["grad_rel_rest"][0] < 5e-2 and res["grad_rel_qk_norm"][0] < 5e-2


@pytest.mark.parametrize("parts", PART_SETS)
def test_fused_sequence_parallel_dist(tiny, parts):
    """dp2 x tp2, sequence parallel, activation checkpointing, fp32 master + bf16 compute (production precision path),
    2 steps: HF modules vs fused (eager: bitwise up to the q/k-norm weight gradients; aot_eager: Dynamo graphs on
    SP-local tensors, close to bf16 rounding)."""
    common = ["--model_dir", tiny["model32"], "--data", tiny["data"], "--global_batch", 8, "--seq_len", 32,
              "--max_steps", 2, "--tp", 2, "--micro_batch", 2, "--loss_norm", "token", "--sequence_parallel", 1]
    dirs = {}
    tag = "" if parts == PARTS else "_" + parts.replace(",", "_")
    for name, extra in (("ref", []), ("eager", ["--compile_layers", parts, "--compile_backend", "eager"]),
                        ("aot_eager", ["--compile_layers", parts, "--compile_backend", "aot_eager"])):
        d = dirs[name] = tiny["root"] / f"fused_sp{tag}_{name}"
        log = torchrun(f"fused_sp{tag}_{name}", 4, "trainer.train",
                       [*common, "--output_dir", d, "--dump_dir", d / "dump", *extra])
        if name != "ref":
            assert f"compile_layers: {parts} of every decoder layer" in log.read_text()
    ma = read_metrics(dirs["ref"])
    res = {}
    for name in ("eager", "aot_eager"):
        mb = read_metrics(dirs[name])
        for a, b in zip(ma, mb):
            k = a["step"]
            ga, gb = load(dirs["ref"] / "dump" / f"grads_step{k}.pt"), load(dirs[name] / "dump" / f"grads_step{k}.pt")
            qk = [n for n in ga if any(q in n for q in QK_NORM)]
            res[f"{name}_step{k}"] = {
                "loss_rel": abs(a["loss"] - b["loss"]) / a["loss"], "loss_bitwise": a["loss"] == b["loss"],
                "gn_rel": abs(a["grad_norm"] - b["grad_norm"]) / a["grad_norm"],
                "grad_rel_rest": max_rel({n: gb[n] for n in ga if n not in qk}, {n: ga[n] for n in ga if n not in qk}),
                "grad_rel_qk_norm": max_rel({n: gb[n] for n in qk}, {n: ga[n] for n in qk})}
        res[f"{name}_compile_layers"] = json.loads((dirs[name] / "summary.json").read_text())["compile_layers"]
    record(f"fused_sp_dist{tag}", res)
    print(res)
    s1 = res["eager_step1"]
    assert s1["loss_bitwise"] and s1["grad_rel_rest"][0] == 0.0 and s1["grad_rel_qk_norm"][0] < 1e-2, s1
    for name in ("eager", "aot_eager"):
        for k in (1, 2):
            r = res[f"{name}_step{k}"]
            assert r["loss_rel"] < 1e-2 and r["gn_rel"] < 5e-2 and r["grad_rel_rest"][0] < 5e-2, (name, k, r)
    c = res["aot_eager_compile_layers"]["dynamo_counters_rank0"]
    assert not c.get("graph_break"), c
    # one graph per fused function: the 5 regions of the layer and final norms (mean_sq, rsqrt_eps, norm_scale and the
    # 2 backward regions), qk_norm_rope, gelu_tanh_mul; norm2,qk,act2: the 4 norm2 regions (mean_sq_b, norm_out and the
    # 2 backward regions), qk_norm_rope, gelu_tanh_mul (forward only) and gelu_tanh_mul_bwd
    assert c["stats"]["unique_graphs"] == 7, c
