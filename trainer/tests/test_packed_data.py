"""Pre-packed data read in manifest order, partial last step with empty placeholder rows,
global token-mean loss, continuous-window timing, per-step log line, resume, default hyperparameters.

Fixture: the 24-sample tiny export packed longest-that-fits like scripts/prepare_data.py (so the pack order is not
the file order) into 9 packs of 64; 4 packs per step -> steps of 4, 4 and 1 real packs (step 3: 1 real + 3 empty
placeholders). The loss checks use an independent reference: HF Gemma3ForCausalLM (float64) on every sample alone,
the sum of the cross-entropy of all supervised tokens of the step divided by their count.
"""

import json
import re

import numpy as np
import pytest
import torch

import trainer.tests.fp64_entry  # noqa: F401  (float64 RMSNorm, as the fp64 trainer runs below)
from trainer.data import PackedDataset, attention_masks, load_export, rows_batch
from trainer.model import Gemma3ForSFT
from trainer.tests.helpers import LOG_DIR, load, max_rel, read_metrics, record, torchrun
from trainer.tests.tiny import knapsack_plan, write_packed

G, PACK = 4, 64


@pytest.fixture(scope="module")
def packed(tiny):
    export = tiny["data"]
    lengths = [len(s.input_ids) for s in load_export(export)]
    plan = knapsack_plan(lengths, PACK - 1)
    d = write_packed(tiny["root"] / "packed", export, plan, PACK, packs_per_step=G)
    assert len(plan) == 9 and len(plan) % G == 1  # steps of 4, 4, 1 real packs
    assert [i for p in plan for i in p] != sorted(i for p in plan for i in p)  # not the file order
    return {"dir": str(d), "plan": plan}


def test_dataset_reads_manifest_order(tiny, packed):
    ds = PackedDataset(packed["dir"])
    ex = load_export(tiny["data"])
    assert len(ds) == 9 and ds.pack_len == PACK and ds.pad_id == 0
    for r, members in enumerate(packed["plan"]):
        got = ds.samples(r)
        assert [s.idx for s in got] == [ex[i].idx for i in members]
        assert [s.sid for s in got] == [f"s-{ex[i].idx}" for i in members]
        assert [s.input_ids for s in got] == [ex[i].input_ids for i in members]
        assert [s.labels for s in got] == [ex[i].labels for i in members]
        assert ds.lengths(r) == [len(ex[i].input_ids) for i in members]
        assert ds.first(r) == (ex[members[0]].idx, f"s-{ex[members[0]].idx}")
    assert ds.supervised_counts(range(4, 9)) == [[ex[i].n_supervised for i in p] for p in packed["plan"][4:]]


@pytest.mark.parametrize("field,row,col,value", [
    ("segment_ids", 2, 5, 9),      # inside a sample
    ("position_ids", 1, 3, 0),     # inside a sample
    ("labels", 3, 62, -100),       # last supervised token of a full pack: count != packs.jsonl n_supervised
    ("labels", 0, 62, 5),          # padding with a label
    ("input_ids", 0, 63, 7),       # padding that is not pad_id
])
def test_dataset_rejects_inconsistent_rows(tiny, packed, tmp_path, field, row, col, value):
    import shutil

    d = tmp_path / "bad"
    shutil.copytree(packed["dir"], d)
    a = np.load(d / f"{field}.npy")
    assert a[row, col] != value
    a[row, col] = value
    np.save(d / f"{field}.npy", a)
    ds = PackedDataset(d)
    with pytest.raises(ValueError):
        ds.samples(row)
        ds.supervised_counts([row])


def test_placeholder_row_is_empty_and_contributes_zero(tiny, packed):
    """An empty placeholder row: all padding, no supervised position, weight 0, finite outputs, zero gradient."""
    ds = PackedDataset(packed["dir"])
    real = [(s, 0.01) for s in ds.samples(0)]
    b = rows_batch([real, []], PACK, 0)
    assert (b.input_ids[1] == 0).all() and (b.shift_labels[1] == -100).all() and (b.loss_weights[1] == 0).all()
    assert (b.segment_ids[1] == 0).all() and b.position_ids[1].tolist() == list(range(PACK))
    model = Gemma3ForSFT.from_pretrained(tiny["model64"], dtype=torch.float64)
    model.config.use_cache = False
    masks = lambda bb: attention_masks(bb.segment_ids, model.config.sliding_window)  # noqa: E731
    one = rows_batch([real], PACK, 0)
    out2 = model(b.input_ids, masks(b), b.position_ids, b.shift_labels, b.loss_weights)
    out1 = model(one.input_ids, masks(one), one.position_ids, one.shift_labels, one.loss_weights)
    assert torch.isfinite(out2).all()
    assert abs(out2[0].item() - out1[0].item()) < 1e-13 * abs(out1[0].item())
    empty = rows_batch([[]], PACK, 0)
    out0 = model(empty.input_ids, masks(empty), empty.position_ids, empty.shift_labels, empty.loss_weights)
    out0[0].backward()
    assert out0.abs().max().item() == 0.0
    assert all(p.grad is None or p.grad.abs().max().item() == 0.0 for p in model.parameters())


# --- multi-process runs on the fixture (gloo, float64) ---------------------------------------------------------

COMMON = ["--global_batch", G, "--max_steps", -1, "--master_dtype", "fp64", "--steady_from", 2,
          "--dump_batch_steps", "1,3"]
RUNS = {  # name: (nproc, args)
    "ref_token": (1, ["--no_fsdp", "--micro_batch", 2, "--loss_norm", "token"]),
    "dp2_tp2_token": (4, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm", "token",
                          "--save_steps", 2]),
    "dp4_tp2_token": (8, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm", "token"]),
    "ref_sample": (1, ["--no_fsdp", "--micro_batch", 2, "--loss_norm", "sample"]),
    "dp2_tp2_sample": (4, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm", "sample"]),
    "dp2_tp2_token_prefetch": (4, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm", "token",
                                   "--save_steps", 2, "--prefetch_batch", 1]),
    "dp2_tp2_token_fbsync0": (4, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm", "token",
                                  "--save_steps", 2, "--fb_sync", 0]),
    "dp2_tp2_token_gcfreeze_ckskip": (4, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm",
                                          "token", "--save_steps", 2, "--gc_mode", "freeze", "--act_ckpt_skip", 1]),
    "dp2_tp2_token_qsplit_prefetch_mod": (4, ["--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm",
                                              "token", "--sdpa_qsplit", 1, "--prefetch_batch", 1,
                                              "--masks_on_device", 1]),
}


@pytest.fixture(scope="module")
def runs(tiny, packed):
    out = {}
    for name, (nproc, args) in RUNS.items():
        d = tiny["root"] / f"packed_{name}"
        torchrun(f"packed_{name}", nproc, "trainer.train",
                 ["--model_dir", tiny["model64"], "--packed_data", packed["dir"], "--output_dir", d,
                  "--dump_dir", d / "dump", "--dump_batch_dir", d / "batches", "--ckpt_dir", d / "ckpt",
                  *COMMON, *args], fp64_entry=True)
        out[name] = d
    # resume: new process from dp2_tp2_token's checkpoint after step 2, runs the partial step 3
    d = tiny["root"] / "packed_resumed"
    torchrun("packed_resumed", 4, "trainer.train",
             ["--model_dir", tiny["model64"], "--packed_data", packed["dir"], "--output_dir", d,
              "--resume_from", out["dp2_tp2_token"] / "ckpt" / "step_2", "--global_batch", G, "--max_steps", -1,
              "--master_dtype", "fp64", "--tp", 2, "--micro_batch", 1, "--no_mixed_precision", "--loss_norm", "token"],
             fp64_entry=True)
    out["resumed"] = d
    return out


def _reference(tiny, packed, step, mode, params=None):
    """Independent step loss and gradient: HF model on every real sample of the step alone (float64)."""
    from transformers import Gemma3ForCausalLM

    model = Gemma3ForCausalLM.from_pretrained(tiny["model64"], dtype=torch.float64)
    model.config.use_cache = False
    model.train()
    if params is not None:
        named = dict(model.named_parameters())
        assert set(named) == set(params)
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(params[n])
    ex = load_export(tiny["data"])
    members = [i for p in packed["plan"][(step - 1) * G:step * G] for i in p]
    sums, counts = [], []
    for i in members:
        x = ex[i]
        logits = model(input_ids=torch.tensor([x.input_ids])).logits[0, :-1]
        y = torch.tensor(x.labels[1:])
        sums.append(torch.nn.functional.cross_entropy(logits, y, ignore_index=-100, reduction="sum"))
        counts.append(int((y != -100).sum()))
    if mode == "token":
        loss = sum(sums) / sum(counts)
    else:
        loss = sum(s / c for s, c in zip(sums, counts)) / len(counts)
    loss.backward()
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters()}, sum(counts), len(members)


@pytest.mark.parametrize("name", ["ref_token", "dp2_tp2_token", "dp4_tp2_token", "ref_sample", "dp2_tp2_sample"])
def test_step_loss_and_grads_equal_independent_reference(tiny, packed, runs, name):
    """Token mode: numerator and denominator over all DP groups and micro-batches (and TP replicas once) -- the step
    loss and the full gradient equal the global token mean computed independently; the placeholder rows of the
    partial step 3 contribute nothing (in dp4 three DP groups hold only placeholders in step 3)."""
    mode = RUNS[name][1][RUNS[name][1].index("--loss_norm") + 1]
    d = runs[name]
    m = read_metrics(d)
    res = {}
    for step in (1, 3):
        params = None if step == 1 else load(d / "dump" / f"params_step{step - 1}.pt")
        loss, grads, n_sup, n_samples = _reference(tiny, packed, step, mode, params)
        rec = m[step - 1]
        assert rec["n_supervised_tokens"] == n_sup and rec["n_samples"] == n_samples
        res[f"loss_rel_step{step}"] = abs(rec["loss"] - loss) / loss
        res[f"grad_rel_step{step}"] = max_rel(load(d / "dump" / f"grads_step{step}.pt"), grads)
        if mode == "token":
            assert abs(rec["token_mean_loss"] - loss) < 1e-12 * loss
    record(f"packed_reference_{name}", res)
    print(name, res)
    for k, v in res.items():
        v = v[0] if isinstance(v, tuple) else v
        assert v < (1e-12 if k.startswith("loss") else 1e-10), (k, res[k])


@pytest.mark.parametrize("name,ref", [("dp2_tp2_token", "ref_token"), ("dp4_tp2_token", "ref_token"),
                                      ("dp2_tp2_sample", "ref_sample")])
def test_sharded_matches_unsharded_every_step(runs, name, ref):
    ma, mb = read_metrics(runs[ref]), read_metrics(runs[name])
    assert [r["step"] for r in mb] == [1, 2, 3]
    for a, b in zip(ma, mb):
        k = a["step"]
        assert abs(a["loss"] - b["loss"]) < 1e-12 * a["loss"] and abs(a["grad_norm"] - b["grad_norm"]) < 1e-11 * a[
            "grad_norm"]
        assert max_rel(load(runs[name] / "dump" / f"grads_step{k}.pt"),
                       load(runs[ref] / "dump" / f"grads_step{k}.pt"))[0] < 1e-11
        for key in ("n_supervised_tokens", "n_samples", "n_nonpad_tokens", "first_sample_id", "data_cursor"):
            assert a[key] == b[key], key


def test_prefetch_batch_is_bitwise_identical(runs):
    """--prefetch_batch 1 (next step's CPU batches and masks built in a background thread): same rows, batches, loss,
    grads and params at every step, including the partial last step and a checkpoint save while a prefetch is pending."""
    a, b = runs["dp2_tp2_token"], runs["dp2_tp2_token_prefetch"]
    ma, mb = read_metrics(a), read_metrics(b)
    assert [r["step"] for r in mb] == [1, 2, 3]
    for x, y in zip(ma, mb):
        for key in ("loss", "loss_sum", "grad_norm", "clip_coef", "n_supervised_tokens", "n_samples", "n_real_rows",
                    "n_nonpad_tokens", "first_row", "first_sample_id", "data_cursor"):
            assert x[key] == y[key], (x["step"], key)
        for kind in ("grads", "params"):
            assert max_rel(load(b / "dump" / f"{kind}_step{x['step']}.pt"),
                           load(a / "dump" / f"{kind}_step{x['step']}.pt"))[0] == 0.0, (x["step"], kind)
    for f in sorted((a / "batches").glob("*.pt")):
        ba, bb = torch.load(f, weights_only=False), torch.load(b / "batches" / f.name, weights_only=False)
        assert len(ba) == len(bb)
        for u, v in zip(ba, bb):
            assert u["rows"] == v["rows"] and u["sample_ids"] == v["sample_ids"]
            for k, t in u["batch"].items():
                assert torch.equal(t, v["batch"][k]), (f.name, k)
    assert (b / "ckpt" / "step_2").is_dir()


def test_fb_sync_0_is_bitwise_identical(runs):
    """--fb_sync 0 (no device wait after the micro-batch loop): same loss, grads and params at every step."""
    a, b = runs["dp2_tp2_token"], runs["dp2_tp2_token_fbsync0"]
    ma, mb = read_metrics(a), read_metrics(b)
    assert [r["step"] for r in mb] == [1, 2, 3]
    for x, y in zip(ma, mb):
        for key in ("loss", "loss_sum", "grad_norm", "clip_coef", "n_supervised_tokens", "data_cursor"):
            assert x[key] == y[key], (x["step"], key)
        for kind in ("grads", "params"):
            assert max_rel(load(b / "dump" / f"{kind}_step{x['step']}.pt"),
                           load(a / "dump" / f"{kind}_step{x['step']}.pt"))[0] == 0.0, (x["step"], kind)
    assert json.loads((b / "summary.json").read_text())["args"]["fb_sync"] == 0


def test_gc_freeze_and_act_ckpt_skip_are_bitwise_identical(runs):
    """--gc_mode freeze (host garbage collector only) with --act_ckpt_skip 1 (the last decoder layer keeps its
    activations instead of recomputing them in the backward): same loss, grads and params at every step."""
    a, b = runs["dp2_tp2_token"], runs["dp2_tp2_token_gcfreeze_ckskip"]
    ma, mb = read_metrics(a), read_metrics(b)
    assert [r["step"] for r in mb] == [1, 2, 3]
    for x, y in zip(ma, mb):
        for key in ("loss", "loss_sum", "grad_norm", "clip_coef", "n_supervised_tokens", "data_cursor"):
            assert x[key] == y[key], (x["step"], key)
        for kind in ("grads", "params"):
            assert max_rel(load(b / "dump" / f"{kind}_step{x['step']}.pt"),
                           load(a / "dump" / f"{kind}_step{x['step']}.pt"))[0] == 0.0, (x["step"], kind)
    args = json.loads((b / "summary.json").read_text())["args"]
    assert args["gc_mode"] == "freeze" and args["act_ckpt_skip"] == 1


def test_masks_on_device_with_prefetch_matches(runs):
    """--sdpa_qsplit 1 --prefetch_batch 1 --masks_on_device 1 (masks built in the step from the segment ids, the
    prefetch thread builds none): every step as the plain run within float64 rounding."""
    a, b = runs["dp2_tp2_token"], runs["dp2_tp2_token_qsplit_prefetch_mod"]
    ma, mb = read_metrics(a), read_metrics(b)
    assert [r["step"] for r in mb] == [1, 2, 3]
    for x, y in zip(ma, mb):
        for key in ("n_supervised_tokens", "n_samples", "n_real_rows", "first_sample_id", "data_cursor"):
            assert x[key] == y[key], (x["step"], key)
        assert abs(x["loss"] - y["loss"]) < 1e-12 * x["loss"] and abs(x["grad_norm"] - y["grad_norm"]) < 1e-11 * x[
            "grad_norm"]
        assert max_rel(load(b / "dump" / f"grads_step{x['step']}.pt"),
                       load(a / "dump" / f"grads_step{x['step']}.pt"))[0] < 1e-11


def test_loss_modes_differ_on_packed_data(runs):
    a, b = read_metrics(runs["ref_token"])[0], read_metrics(runs["ref_sample"])[0]
    assert abs(a["loss"] - b["loss"]) > 1e-3 * a["loss"]


def test_full_epoch_with_partial_last_step(tiny, packed, runs):
    ex = load_export(tiny["data"])
    m = read_metrics(runs["dp4_tp2_token"])
    s = json.loads((runs["dp4_tp2_token"] / "summary.json").read_text())
    assert s["epoch_steps"] == 3 and s["n_rows_in_data"] == 9 and s["n_samples_in_data"] == 24
    assert [r["n_real_rows"] for r in m] == [4, 4, 1] and [r["n_placeholder_rows"] for r in m] == [0, 0, 3]
    assert [r["partial_step"] for r in m] == [False, False, True] and all(r["n_rows"] == G for r in m)
    assert [r["first_row"] for r in m] == [0, 4, 8] and [r["data_cursor"] for r in m] == [4, 8, 9]
    plan = packed["plan"]
    for r in m:
        rows = plan[r["first_row"]:r["first_row"] + r["n_real_rows"]]
        assert r["n_supervised_tokens"] == sum(ex[i].n_supervised for p in rows for i in p)
        assert r["n_nonpad_tokens"] == sum(len(ex[i].input_ids) for p in rows for i in p)
        assert r["n_nominal_tokens"] == r["n_real_rows"] * PACK
        assert r["first_sample_id"] == f"s-{ex[rows[0][0]].idx}" and r["first_sample_idx"] == ex[rows[0][0]].idx
    assert sum(r["n_samples"] for r in m) == 24  # every sample once, none repeated in the partial step


def test_dumped_batches_follow_manifest(packed, runs):
    """dp4 x micro_batch 1: DP group d gets row d of the step; step 3's groups 1-3 get empty placeholders."""
    ds = PackedDataset(packed["dir"])
    d = runs["dp4_tp2_token"] / "batches"
    for step in (1, 3):
        for dp in range(4):
            (mb,) = torch.load(d / f"step{step}_dp{dp}.pt", weights_only=False)
            row = (step - 1) * G + dp
            b = mb["batch"]
            if row < len(ds):
                assert mb["rows"] == [row] and mb["sample_ids"] == [ds.packs[row]["ids"]]
                n = ds.packs[row]["n_tokens"]
                for k in ("input_ids", "position_ids"):
                    assert b[k][0, :n].tolist() == ds.arrays[k][row, :n].tolist()
                assert (b["segment_ids"][0, :n] + 1).tolist() == ds.arrays["segment_ids"][row, :n].tolist()
                lab = ds.arrays["labels"][row]
                for st, ln in zip(ds.packs[row]["starts"], ds.packs[row]["lengths"]):
                    assert b["shift_labels"][0, st:st + ln].tolist() == lab[st + 1:st + ln].tolist() + [-100]
                assert (b["loss_weights"][0] > 0).sum().item() == ds.packs[row]["n_supervised"]
            else:
                assert mb["rows"] == [None] and mb["sample_ids"] == [[]]
                assert (b["shift_labels"] == -100).all() and (b["loss_weights"] == 0).all()
                assert (b["input_ids"] == 0).all()


def test_resume_into_partial_step(runs):
    a, b = read_metrics(runs["dp2_tp2_token"]), read_metrics(runs["resumed"])
    assert [r["step"] for r in b] == [3]
    for k in ("loss", "grad_norm", "n_supervised_tokens", "first_sample_id", "data_cursor", "n_real_rows"):
        assert a[2][k] == b[0][k], k


def test_continuous_timing_and_throughput_window(runs):
    m = read_metrics(runs["dp2_tp2_token"])
    s = json.loads((runs["dp2_tp2_token"] / "summary.json").read_text())
    t = s["timings_s"]
    ends = [r["step_end_epoch"] for r in m]
    assert ends == sorted(ends) and t["loop_start_epoch"] < ends[0]
    prev = [t["loop_start_epoch"], *ends[:-1]]
    for r, p in zip(m, prev):
        assert r["wall_time_s"] == r["step_end_epoch"] - p and r["wall_time_s"] >= r["step_time_s"] > 0
    w, a = s["throughput"]["steady_window"], s["throughput"]["all_steps"]
    # --steady_from 2: the window is step 2 only (step 3 is partial and excluded); all_steps covers 1..3
    assert (w["first_step"], w["last_step"], w["n_steps"]) == (2, 2, 1)
    assert w["wall_s"] == ends[1] - ends[0] and w["supervised_tokens"] == m[1]["n_supervised_tokens"]
    assert w["supervised_tok_s"] == m[1]["n_supervised_tokens"] / w["wall_s"]
    assert w["nominal_tok_s"] == G * PACK / w["wall_s"] and w["step_wall_s"]["median"] == m[1]["wall_time_s"]
    assert (a["first_step"], a["last_step"]) == (1, 3) and a["wall_s"] == ends[2] - t["loop_start_epoch"]
    assert a["nonpad_tokens"] == sum(r["n_nonpad_tokens"] for r in m)
    assert abs(a["wall_s"] - sum(r["wall_time_s"] for r in m)) < 1e-6


def test_native_log_lines(runs):
    """Rank-0 stdout: a header saying the loss is per step, then one 'step k/n loss L' line per optimizer step."""
    text = (LOG_DIR / "packed_dp4_tp2_token.log").read_text()
    assert re.search(r"'step k/n loss L': L is the training loss of step k alone \(mean over all supervised tokens "
                     r"of the step's rows\), not a mean over an interval of steps", text)
    lines = re.findall(r"^\[\d\d:\d\d:\d\d\] step (\d+)/3 loss (\S+) .* wall \S+s(.*)$", text, re.M)
    m = read_metrics(runs["dp4_tp2_token"])
    assert [int(k) for k, _, _ in lines] == [1, 2, 3]
    for (k, loss, tail), r in zip(lines, m):
        assert loss == f"{r['loss']:.6f}"
    assert "[partial step: 1 real rows + 3 empty placeholders]" in lines[2][2] and "partial" not in lines[0][2]


def test_default_hyperparameters():
    """Defaults of the validated configuration (scripts/train.sh adds --loss_norm token explicitly)."""
    from trainer.train import parse_args

    a = parse_args(["--model_dir", "m", "--packed_data", "d", "--output_dir", "o"])
    assert (a.lr, a.weight_decay, a.adam_beta1, a.adam_beta2, a.adam_eps, a.max_grad_norm) == (
        1e-5, 0.1, 0.9, 0.999, 1e-8, 1.0)
    assert a.seed == 42 and a.master_dtype == "fp32" and not a.no_mixed_precision and not a.no_act_ckpt
    assert a.global_batch == 112 and a.tp == 4 and a.max_steps == -1


def test_lr_constant_every_step(runs):
    assert [r["lr"] for r in read_metrics(runs["dp4_tp2_token"])] == [1e-5] * 3
