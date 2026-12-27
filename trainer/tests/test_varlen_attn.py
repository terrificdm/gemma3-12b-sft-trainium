"""--attn_bwd varlen (trainer/varlen_attn.py): CPU tests of the varlen attention backward.

The kernel tests run the NKI backward kernel in the CPU simulator (nki.simulate) with fp32 inputs and compare its dq,
dk, dv with the FP64 backward computed from the same given forward (out, lse). The table tests compare the trainer's
table builder with the independent numpy reference trainer/tests/kernel_ref.py. The integration tests (mask pairs,
the sdpa_qsplit + attn_bwd varlen entry, the full-row cache, the CPU reference backward) run the trainer code on the
CPU. Every layout is synthetic: fixed pack-like rows drawn with a seed, and random rows of several kinds.
"""

from __future__ import annotations

import os
import random
import types

import numpy as np
import pytest
import torch

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")  # the kernels' launch grid is [2] (one program per kv head)

import nki  # noqa: E402

from trainer import attention as A  # noqa: E402
from trainer import varlen_attn as V  # noqa: E402
from trainer.tests import kernel_ref as kref  # noqa: E402
from trainer.data import QSplitMask, attention_masks, qsplit_bias_masks  # noqa: E402

T, HQ, HKV, D = 128, 4, 2, 256
WINDOW = 1024


# ---- numpy helpers (FP64 references, layouts, simulator wrapper) ----

def seg_of_layout(rows, L):
    return np.frombuffer(kref.canonical_ids(rows, L).tobytes(), dtype=np.int32).reshape(len(rows), L).copy()


def seg_of_lengths(lengths_per_row, L, pad_first=None):
    rows = []
    for r, lengths in enumerate(lengths_per_row):
        row, pos = [], 0
        if pad_first and pad_first[r]:
            row.append([0, pad_first[r], True])
            pos = pad_first[r]
        for n in lengths:
            row.append([pos, int(n), False])
            pos += int(n)
        if pos < L:
            row.append([pos, L - pos, True])
        rows.append(row)
    return rows


def mask_np(seg, window):
    """[B, L, L] bool, the trainer's rule (trainer.data.attention_masks)."""
    L = seg.shape[1]
    i = np.arange(L)[:, None]
    j = np.arange(L)[None, :]
    m = (seg[:, :, None] == seg[:, None, :]) & (j <= i)
    if window:
        m = m & (i - j < window)
    return m


def fwd64(q, k, v, m, scale=V.SCALE):
    """q [B, Hq, L, d], k / v [B, Hkv, L, d] -> FP64 out [B, Hq, L, d], lse [B, Hq, L]."""
    rep = q.shape[1] // k.shape[1]
    kk, vv = np.repeat(k, rep, axis=1).astype(np.float64), np.repeat(v, rep, axis=1).astype(np.float64)
    s = np.where(m[:, None], np.einsum("bhid,bhjd->bhij", q.astype(np.float64), kk) * scale, -np.inf)
    mx = s.max(-1, keepdims=True)
    p = np.exp(s - mx)
    ls = p.sum(-1, keepdims=True)
    return np.einsum("bhij,bhjd->bhid", p / ls, vv), (mx + np.log(ls))[..., 0]


def bwd64_given(q, k, v, dout, o, lse, m, scale=V.SCALE):
    """FP64 backward from the given (o, lse): P = exp(scale s - lse) on the mask, D = rowsum(dout * o), the GQA head
    pair summed -> dq [B, Hq, L, d], dk, dv [B, Hkv, L, d], D [B, Hq, L]."""
    rep = q.shape[1] // k.shape[1]
    q64, do64, o64 = (x.astype(np.float64) for x in (q, dout, o))
    kk, vv = np.repeat(k, rep, axis=1).astype(np.float64), np.repeat(v, rep, axis=1).astype(np.float64)
    s = np.einsum("bhid,bhjd->bhij", q64, kk) * scale
    p = np.where(m[:, None], np.exp(s - lse.astype(np.float64)[..., None]), 0.0)
    Dr = (do64 * o64).sum(-1)
    dp = np.einsum("bhid,bhjd->bhij", do64, vv)
    ds = p * (dp - Dr[..., None])
    dq = scale * np.einsum("bhij,bhjd->bhid", ds, kk)
    dk = scale * np.einsum("bhij,bhid->bhjd", ds, q64)
    dv = np.einsum("bhij,bhid->bhjd", p, do64)
    B, Hq, L, d = q.shape
    return dq, dk.reshape(B, Hq // rep, rep, L, d).sum(2), dv.reshape(B, Hq // rep, rep, L, d).sum(2), Dr


def rel_l2(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def gen_inputs(seed, B, L, hq=HQ, hkv=HKV, d=D):
    """fp32 q, k, v, dout [B, H, L, d] (q, k = 1.5 N(0, 1), v, dout = N(0, 1))."""
    rng = np.random.default_rng(seed)
    q = (1.5 * rng.standard_normal((B, hq, L, d))).astype(np.float32)
    k = (1.5 * rng.standard_normal((B, hkv, L, d))).astype(np.float32)
    v = rng.standard_normal((B, hkv, L, d)).astype(np.float32)
    dout = rng.standard_normal((B, hq, L, d)).astype(np.float32)
    return q, k, v, dout


def given_fwd(q, k, v, seg, window):
    """The given (out, lse) of the simulator tests: the FP64 forward of the trainer's rule rounded to fp32."""
    o64, l64 = fwd64(q, k, v, mask_np(seg, window))
    return o64.astype(np.float32), l64.astype(np.float32)


def to_tiles(x):
    """[B, H, L, d] -> [B, NT, 128, H, d] (contiguous [B, L, H, d] memory viewed by tile)."""
    B, H, L, d = x.shape
    return np.ascontiguousarray(x.transpose(0, 2, 1, 3)).reshape(B, L // T, T, H, d)


def cache_pair(out, lse):
    """Full-row (out, lse) pair in the kernels' ABI: out [B NT, 128, Hq, d], lse [Hq, B NT, 128] fp32."""
    B, Hq, L, d = out.shape
    o = np.ascontiguousarray(out.transpose(0, 2, 1, 3)).reshape(B * (L // T), T, Hq, d)
    ls = np.ascontiguousarray(lse.transpose(1, 0, 2)).reshape(Hq, B * (L // T), T)
    return o, ls


def run_bwd_sim(q, k, v, dout, o_c, lse_c, tables, out_fp32=True, neg_control=False):
    """The backward kernel in the CPU simulator. q, dout [B, Hq, L, d], k, v [B, Hkv, L, d] (numpy); (o_c, lse_c) in
    the kernel's ABI (cache_pair) -> dq [B, Hq, L, d], dk, dv [B, Hkv, L, d], D_buf [Hq, B NT, 128]."""
    B, Hq, L, d = q.shape
    Hkv = k.shape[1]
    NT = L // T
    ridx = np.arange(T, dtype=np.float32).reshape(T, 1)
    q5, k5, v5, do5 = (to_tiles(x) for x in (q, k, v, dout))
    dq_buf, dk_buf, dv_buf, D_buf = nki.simulate(V._bwd[2])(
        q5, k5, v5, do5, o_c, lse_c, tables["lo_q"], tables["kv_idx"], tables["kv_val"], tables["kv_n"],
        tables["fq_idx"], tables["fq_val"], tables["fq_n"], ridx, out_fp32=out_fp32, neg_control=neg_control)

    def back(buf, H):
        return np.asarray(buf)[:B * NT].reshape(B, L, H, d).transpose(0, 2, 1, 3)

    return back(dq_buf, Hq), back(dk_buf, Hkv), back(dv_buf, Hkv), np.asarray(D_buf)


def check_vs_given(seg, window, NL_f, NL_b, seed, given_seg=None, given_window="same", limit=1e-5, B=None):
    """Kernel backward vs the FP64 backward from the same given (out, lse); returns (results, references, rel L2)."""
    B_, L = seg.shape
    q, k, v, dout = gen_inputs(seed, B_, L)
    gs = seg if given_seg is None else given_seg
    gw = window if given_window == "same" else given_window
    o, ls = given_fwd(q, k, v, gs, gw)
    tabs = V.build_tables(seg, window, NL_f, NL_b)
    got = run_bwd_sim(q, k, v, dout, *cache_pair(o, ls), tabs)
    ref = bwd64_given(q, k, v, dout, o, ls, mask_np(gs, gw))
    return got, ref, {n: rel_l2(g, r) for n, g, r in zip(("dq", "dk", "dv"), got[:3], ref[:3])}


def random_layout_rows(rng, kind, B, L):
    """Random layout rows of one kind: packs, per-sample, padding-first, edge lengths."""
    rows = []
    for _ in range(B):
        if kind == "packs":
            lengths, pos = [], 0
            while True:
                n = rng.choice([1, 2, 5, 17, 60, 115, 127, 128, 129, 300, 700, 1100])
                if pos + n > L:
                    break
                lengths.append(n)
                pos += n
                if rng.random() < 0.08:
                    break
            rows.append(seg_of_lengths([lengths], L)[0])
        elif kind == "per_sample":
            rows.append(seg_of_lengths([[rng.randint(1, L)]], L)[0])
        elif kind == "padding_first":
            pad = rng.randint(1, L - 1)
            rows.append(seg_of_lengths([[rng.randint(1, L - pad)]], L, pad_first=[pad])[0])
        else:  # edge lengths
            lengths = [L] if rng.random() < 0.2 else [x for x in (128, 1, 127, 129, 256, 1024, 1025) if x <= L][:3]
            while sum(lengths) > L:
                lengths.pop()
            rows.append(seg_of_lengths([lengths], L)[0])
    return rows


KINDS = ("packs", "per_sample", "padding_first", "edge")


def synthetic_pack_rows(seed, B, L=2048):
    """B synthetic packed rows: a first sample of 54-78 % of L (1,105-1,597 tokens at L 2,048), then samples of 5-300
    tokens until the next one does not fit, then padding."""
    rng = random.Random(seed)
    rows = []
    for _ in range(B):
        lengths = [rng.randint(L * 54 // 100, L * 78 // 100)]
        while (n := rng.randint(5, 300)) + sum(lengths) <= L:
            lengths.append(n)
        rows.append(lengths)
    return seg_of_lengths(rows, L)


def fixed_layouts():
    """Fixed synthetic layouts (name, rows, L): pack-like micro-batches of 7 rows and of 1 row at L 2,048 (the
    training shape), pack-like rows at L 1,152 and 384, one sample per row of edge lengths, padding-first rows."""
    out = [(f"packs_b7_seed{s}", synthetic_pack_rows(s, 7), 2048) for s in range(4)]
    out += [("packs_b1", synthetic_pack_rows(10, 1), 2048),
            ("packs_l1152", synthetic_pack_rows(11, 2, 1152), 1152),
            ("packs_l384", synthetic_pack_rows(12, 3, 384), 384),
            ("per_sample", seg_of_lengths([[2048], [1], [1500], [129], [128], [127], [1024]], 2048), 2048),
            ("padding_first", seg_of_lengths([[300], [2047]], 2048, pad_first=[100, 1]), 2048)]
    return out


# ---- tables ----

def test_sched_tables_host_checker():
    """Random layouts of every kind and every NL: the reference host checker accepts the trainer's tables (every real
    tile written exactly once by the last step of its item, every other store to the lane's scratch tile, exact
    dummies); the tables hold exactly the reference device fields (no field addresses D_buf)."""
    rng = random.Random(1)
    for kind in KINDS:
        for L in (128, 256, 512, 1152, 2048):
            for _ in range(3):
                rows = random_layout_rows(rng, kind, 3, L)
                seg = seg_of_layout(rows, L)
                for window in (None, WINDOW):
                    for nl_ in (1, 2, 4, 8):
                        t = V.build_tables(seg, window, nl_, nl_)
                        assert tuple(t) == V.TABLE_FIELDS == kref.FIELDS
                        assert kref.check_tables(t, 3, L, nl_, nl_)


def test_tables_match_reference():
    """The trainer's table builder gives exactly the tables of kernel_ref.build_tables (canonical hash) for the fixed
    synthetic layouts and 50 random layouts of every kind, both bounds, NL 1, 2, 4, 8; kernel_ref.check_tables accepts
    every built table set."""
    layouts = fixed_layouts()
    rng = random.Random(2)
    for i in range(50):
        L = rng.choice([128, 256, 384, 640, 1152, 2048, 200, 1000])
        layouts.append((f"random_{i}", random_layout_rows(rng, KINDS[i % len(KINDS)], rng.randint(1, 4), L), L))
    for name, rows, L in layouts:
        seg = seg_of_layout(rows, L)
        for window in (None, WINDOW):
            for nl_ in (1, 2, 4, 8):
                for NL_f, NL_b in ((nl_, nl_), (V.LANES["bfloat16"]["NL_f"], nl_)):
                    got = V.build_tables(seg, window, NL_f, NL_b)
                    ref = kref.build_tables(rows, L, window, NL_f, NL_b)
                    assert kref.tables_sha256(got) == kref.tables_sha256(ref), (name, window, NL_f, NL_b)
                    assert kref.check_tables(got, len(rows), L, NL_f, NL_b)


def test_tables_reject_noncontiguous_segment():
    seg = np.array([[0, 0, 1, 1, 0, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="more than one contiguous run"):
        V.build_tables(seg, None, 2, 2)


# ---- kernels in the CPU simulator (fp32 inputs) ----

def test_sched_bwd_d_single_writer():
    """One causal segment at L 512: with NL_b 2 the assignment rule puts lane 0 on key tiles 0, 3 and lane 1 on
    key tiles 1, 2, so in iteration 4 both lanes are on query tile 3. D_buf vs FP64 rowsum(dout x out) <= 1e-6;
    D_buf, dq, dk, dv bitwise equal across NL_b 1, 2, 4 and two calls; dq, dk, dv vs the FP64 backward from the same
    given (out, lse) <= 1e-5."""
    L = 512
    seg = np.zeros((1, L), dtype=np.int32)
    t2 = V.build_tables(seg, None, 2, 2)
    assert t2["kv_idx"][0, 4, 0, 1] == 3 and t2["kv_idx"][0, 4, 1, 1] == 3  # (c, a, dst): both lanes on query tile 3
    assert t2["kv_idx"][0, 4, 0, 0] == 3 and t2["kv_idx"][0, 4, 1, 0] == 2
    q, k, v, dout = gen_inputs(7, 1, L)
    o, ls = given_fwd(q, k, v, seg, None)
    ref = bwd64_given(q, k, v, dout, o, ls, mask_np(seg, None))
    res = []
    for nl_b in (1, 2, 4, 2):
        tabs = V.build_tables(seg, None, 2, nl_b)
        res.append(run_bwd_sim(q, k, v, dout, *cache_pair(o, ls), tabs))
    D_ref = np.ascontiguousarray(ref[3].transpose(1, 0, 2)).reshape(HQ, L // T, T)
    assert rel_l2(res[0][3], D_ref) <= 1e-6
    for r in res[1:]:
        for x, y in zip(r, res[0]):
            assert np.array_equal(x, y)
    for name, x, y in zip(("dq", "dk", "dv"), res[0][:3], ref[:3]):
        assert rel_l2(x, y) <= 1e-5, name


def test_sched_bwd_empty_lane():
    """L 256, NL 4: two items per table, so lanes 2 and 3 run dummies only; vs FP64 given <= 1e-5."""
    seg = seg_of_layout(seg_of_lengths([[100, 120], [256]], 256), 256)
    tabs = V.build_tables(seg, None, 4, 4)
    assert (tabs["kv_val"][:, :, 2:, 2] == V.DUMMY_DLO).all() and (tabs["fq_val"][:, :, 2:, 2] == V.DUMMY_DLO).all()
    _, _, rl = check_vs_given(seg, None, 4, 4, seed=3)
    assert max(rl.values()) <= 1e-5, rl


def test_sched_bwd_tail_not_multiple_of_nl():
    """One causal segment at L 512, NL 4: lane loads 4, 3, 2, 1 (lanes 1-3 end with dummies); vs FP64 given."""
    seg = np.zeros((1, 512), dtype=np.int32)
    tabs = V.build_tables(seg, None, 4, 4)
    assert tabs["kv_n"][0] == 4 and tabs["fq_n"][0] == 4
    assert [(tabs["kv_val"][0, :, ln, 2] != V.DUMMY_DLO).sum() for ln in range(4)] == [4, 3, 2, 1]
    _, _, rl = check_vs_given(seg, None, 4, 4, seed=4)
    assert max(rl.values()) <= 1e-5, rl


def test_sched_bwd_nl_independence():
    """dq, dk, dv bitwise equal for NL 1, 2, 4 (both tables) on one synthetic pack-like row at L 2,048, full and
    sliding bounds; and vs FP64 given <= 1e-5."""
    rows = synthetic_pack_rows(20, 1)
    seg = seg_of_layout(rows, 2048)
    q, k, v, dout = gen_inputs(16, 1, 2048)
    for window in (None, WINDOW):
        o, ls = given_fwd(q, k, v, seg, window)
        ref = bwd64_given(q, k, v, dout, o, ls, mask_np(seg, window))
        res = [run_bwd_sim(q, k, v, dout, *cache_pair(o, ls), V.build_tables(seg, window, nl_, nl_))
               for nl_ in (1, 2, 4)]
        for r in res[1:]:
            for x, y in zip(r, res[0]):
                assert np.array_equal(x, y)
        for name, x, y in zip(("dq", "dk", "dv"), res[0][:3], ref[:3]):
            assert rel_l2(x, y) <= 1e-5, (window, name)


def test_sched_bwd_detects_definition_mismatch():
    """(1) one 1,152-token sample at L 1,152, given (out, lse) of the sliding forward, the backward with the full
    bounds; (2) samples of 100, 150 and 262 tokens at L 512, given (out, lse) of that layout, the backward with the
    second boundary one token earlier. Each mismatch differs from the FP64-given reference by rel L2 > 1e-4 (10x the
    limit of the other kernel tests); the matching definition gives <= 1e-5."""
    seg1 = np.zeros((1, 1152), dtype=np.int32)
    _, _, ok1 = check_vs_given(seg1, WINDOW, 2, 2, seed=5)
    _, _, bad1 = check_vs_given(seg1, None, 2, 2, seed=5, given_seg=seg1, given_window=WINDOW)
    seg2 = seg_of_layout(seg_of_lengths([[100, 150, 262]], 512), 512)
    seg2m = seg_of_layout(seg_of_lengths([[100, 149, 263]], 512), 512)
    _, _, ok2 = check_vs_given(seg2, None, 2, 2, seed=6)
    _, _, bad2 = check_vs_given(seg2m, None, 2, 2, seed=6, given_seg=seg2, given_window=None)
    for ok in (ok1, ok2):
        assert max(ok.values()) <= 1e-5, ok
    for bad in (bad1, bad2):
        assert min(bad.values()) > 1e-4, bad


# ---- trainer integration (CPU): mask pairs, the sdpa_qsplit + attn_bwd varlen entry, the full-row cache ----

PAIR_KINDS = KINDS + ("shifted",)


def pair_layout_rows(rng, kind, B, L):
    """random_layout_rows plus "shifted": a padding run, then one sample that ends the row."""
    if kind != "shifted":
        return random_layout_rows(rng, kind, B, L)
    rows = []
    for _ in range(B):
        n = rng.randint(1, L - 1)
        rows.append([[0, L - n, True], [L - n, n, False]])
    return rows


def seg_t(rows, L):
    """CPU int64 segment ids [B, L] of a layout, as trainer.data.Batch.segment_ids."""
    return torch.from_numpy(seg_of_layout(rows, L).astype(np.int64))


def qsplit_dense(qm):
    """bool [B, 1, L, L] of a QSplitMask: additive bias == 0, keys >= L/2 excluded for the first query half."""
    B, _, s, _ = qm.lo.shape
    L = s + qm.hi.shape[2]
    m = torch.zeros(B, 1, L, L, dtype=torch.bool)
    m[:, :, :s, :s] = qm.lo == 0
    m[:, :, s:, :] = qm.hi == 0
    return m


def pairs_of(seg, dtype, window=WINDOW):
    return V.mask_pairs(qsplit_bias_masks(seg, window, dtype), V.build_bounds(seg, window, dtype), seg)


class AttnMod(torch.nn.Module):
    """The attributes the attention entry reads from the HF attention module (build_model sets them)."""

    def __init__(self, n_rep=2, cache=True, attn_bwd="varlen"):
        super().__init__()
        self.num_key_value_groups = n_rep
        self.attn_recompute_cache = cache
        if attn_bwd is not None:
            self.attn_bwd = attn_bwd
        self._attn_cache = []
        self._attn_bufs = []


def qkv_leaves(seed, B, L, dtype, hq=HQ, hkv=HKV, d=64):
    """q, k, v as the training path passes them: x.transpose(1, 2) of contiguous [B, L, H, d] leaves; dout [B, L, Hq,
    d]. Returns (leaves, (q, k, v), dout)."""
    g = torch.Generator().manual_seed(seed)
    leaves = [(s * torch.randn(B, L, h, d, generator=g, dtype=torch.float64)).to(dtype).requires_grad_(True)
              for s, h in ((1.5, hq), (1.5, hkv), (1.0, hkv))]
    dout = torch.randn(B, L, hq, d, generator=g, dtype=torch.float64).to(dtype)
    return leaves, tuple(x.transpose(1, 2) for x in leaves), dout


def entry(mod, q, k, v, mask, scaling=V.SCALE):
    out, _ = A.sdpa_qsplit_forward(mod, q, k, v, mask, dropout=0.0, scaling=scaling, sliding_window=None)
    return out


def ref_dense64(q, k, v, dout, mask, scale=V.SCALE):
    """FP64 dense attention of the trainer's rule (mask [B, 1, L, L] bool), autograd: out [B, L, Hq, d], dq [B, Hq, L,
    d], dk, dv [B, Hkv, L, d]."""
    q, k, v = (x.detach().double().requires_grad_(True) for x in (q, k, v))
    rep = q.shape[1] // k.shape[1]
    kk, vv = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    s = (q @ kk.transpose(-1, -2)) * scale
    p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
    out = (p @ vv).transpose(1, 2)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout.double())
    return out.detach(), dq, dk, dv


def rel_t(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm())


def test_mask_pair_agreement():
    """For the fixed synthetic layouts and random layouts of every kind (packs, per-sample,
    shifted, padding-first, edge lengths): the forward mask of the pair (QSplitMask halves, bias == 0 reassembled to
    [B, 1, L, L], keys >= L/2 excluded for the first half) == BoundsMask.dense() == trainer.data.attention_masks bool,
    exactly (both pairs of mask_pairs, bf16 and fp32 forward masks)."""
    layouts = fixed_layouts()
    rng = random.Random(4)
    for i in range(40):
        L = rng.choice([128, 256, 384, 640, 1152, 2048, 200, 1000, 96])
        kind = PAIR_KINDS[i % len(PAIR_KINDS)]
        layouts.append((f"random_{kind}_{i}", pair_layout_rows(rng, kind, rng.randint(1, 4), L), L))
    for name, rows, L in layouts:
        seg = seg_t(rows, L)
        ref = attention_masks(seg, WINDOW)
        for dtype in (torch.bfloat16, torch.float32):
            pairs = pairs_of(seg, dtype)
            assert set(pairs) == set(ref) == {"full_attention", "sliding_attention"}, name
            for lt, pr in pairs.items():
                assert pr.bwd.window == (WINDOW if lt == "sliding_attention" else None)
                assert torch.equal(qsplit_dense(pr.fwd), ref[lt]), (name, lt, dtype)
                assert torch.equal(pr.bwd.dense(), ref[lt]), (name, lt, dtype)


def test_varlen_bwd_entry_single_source(monkeypatch):
    """The sdpa_qsplit + attn_bwd varlen entry: one scaling value reaches both SDPA forward halves, any other value
    than 0.0625 raises; mismatched pair parts raise (B, L, window, a BoundsMask built from another segment-id tensor);
    the window-effect full-entry swap replaces both parts; the forward output is bitwise the default sdpa_qsplit
    cached forward; build_bounds builds the tables at the compiled lane counts eagerly, MaskPair.to moves them, the
    kernel's accessor never builds and raises for tables not built eagerly or not on the query's device (meta
    device); the device-path argument check raises unless the persisted lse is float32."""
    rng = random.Random(5)
    B, L = 3, 384
    orig_build_tables = V.build_tables
    rows = pair_layout_rows(rng, "packs", B, L)
    seg = seg_t(rows, L)

    # one scaling value reaches both halves
    seen = []
    orig = A._sdpa_fwd

    def spy(q, k, v, bias, scale):
        seen.append(scale)
        return orig(q, k, v, bias, scale)

    monkeypatch.setattr(A, "_sdpa_fwd", spy)
    pairs = pairs_of(seg, torch.float32)
    _, (q, k, v), dout = qkv_leaves(1, B, L, torch.float32)
    entry(AttnMod(), q, k, v, pairs["sliding_attention"])
    assert seen == [V.SCALE, V.SCALE]
    monkeypatch.setattr(A, "_sdpa_fwd", orig)
    for bad in (0.125, V.SCALE * (1 + 2 ** -20), None, 256 ** -0.5 * 2):
        with pytest.raises(ValueError, match="scaling"):
            entry(AttnMod(), q, k, v, pairs["sliding_attention"], scaling=bad)

    # mismatched parts raise
    qs, bd = qsplit_bias_masks(seg, WINDOW, torch.float32), V.build_bounds(seg, WINDOW, torch.float32)
    with pytest.raises(ValueError, match="another segment-id tensor"):
        V.mask_pairs(qs, V.build_bounds(seg.clone(), WINDOW, torch.float32), seg)
    with pytest.raises(ValueError, match="BoundsMask of"):  # window: the full and sliding bounds swapped
        V.mask_pairs(qs, {"full_attention": bd["sliding_attention"], "sliding_attention": bd["full_attention"]}, seg)
    seg_b = seg[:2]
    with pytest.raises(ValueError, match="backward B"):  # B
        V.mask_pairs(qs, V.build_bounds(seg_b, WINDOW, torch.float32), seg_b)
    seg_l = seg[:, :256].contiguous()
    with pytest.raises(ValueError, match="backward B"):  # L
        V.mask_pairs(qs, V.build_bounds(seg_l, WINDOW, torch.float32), seg_l)
    with pytest.raises(ValueError, match="layer types"):
        V.mask_pairs(qs, V.build_bounds(seg, None, torch.float32), seg)
    for bad_pair in (V.MaskPair(qs["full_attention"], V.build_bounds(seg_b, WINDOW, torch.float32)["full_attention"]),
                     V.MaskPair(qs["full_attention"], V.build_bounds(seg_l, WINDOW, torch.float32)["full_attention"])):
        with pytest.raises(ValueError, match="masks"):
            entry(AttnMod(), q, k, v, bad_pair)
    with pytest.raises(TypeError, match="MaskPair"):
        entry(AttnMod(), q, k, v, qs["full_attention"])

    # the window-effect full-entry swap (m["sliding_attention"] = m["full_attention"], as a check of the sliding
    # window's effect does) gives the sliding layers both parts of the full pair; the gradients are then those of the
    # full mask
    seg_w = seg_t([[[0, 1152, False]]], 1152)
    m = pairs_of(seg_w, torch.float64)
    full = m["full_attention"]
    m["sliding_attention"] = m["full_attention"]
    assert m["sliding_attention"].fwd is full.fwd and m["sliding_attention"].bwd is full.bwd
    _, (q, k, v), dout = qkv_leaves(2, 1, 1152, torch.float64)
    res = {}
    for name, pr in (("swapped", m["sliding_attention"]), ("sliding", pairs_of(seg_w, torch.float64)[
            "sliding_attention"])):
        out = entry(AttnMod(), q, k, v, pr)
        res[name] = (out.detach(), *torch.autograd.grad(out, (q, k, v), dout))
    ref = ref_dense64(q, k, v, dout, attention_masks(seg_w, None)["full_attention"])
    for got, want in zip(res["swapped"], ref):
        assert rel_t(got, want) <= 1e-12
    assert all(rel_t(a, b) > 1e-3 for a, b in zip(res["sliding"][1:], res["swapped"][1:]))

    # the forward output is bitwise the default sdpa_qsplit cached forward (two _CachedSDPA halves)
    for dtype in (torch.bfloat16, torch.float32, torch.float64):
        pr = pairs_of(seg, dtype)
        for lt in ("full_attention", "sliding_attention"):
            _, (q, k, v), _ = qkv_leaves(3, B, L, dtype)
            new = entry(AttnMod(), q, k, v, pr[lt])
            old = entry(AttnMod(attn_bwd=None), q, k, v, pr[lt].fwd)
            assert torch.equal(new, old), (dtype, lt)

    # the tables exist before any attention call, at the compiled lane counts, and are only read
    bb = V.build_bounds(seg, WINDOW, torch.bfloat16)
    for lt, bm in bb.items():
        nl_ = V.LANES["bfloat16"]
        assert bm.nl == (nl_["NL_f"], nl_["NL_b"])
        assert tuple(bm._dev) == V.TABLE_FIELDS and all(t.device.type == "cpu" for t in bm._dev.values())
        assert kref.check_tables({k: t.numpy() for k, t in bm._dev.items()}, B, L, *bm.nl)
    pm = V.mask_pairs(qsplit_bias_masks(seg, WINDOW, torch.bfloat16), bb, seg)["full_attention"].to(
        torch.device("meta"))
    assert pm.bwd.src is seg and all(t.device.type == "meta" for t in pm.bwd._dev.values())

    def no_build(*a, **kw):
        raise AssertionError("the accessor built tables")

    monkeypatch.setattr(V, "build_tables", no_build)
    got = pm.bwd.device_tables(torch.device("meta"))
    assert tuple(got) == V.TABLE_FIELDS
    with pytest.raises(RuntimeError, match="tables on"):
        pm.bwd.device_tables(torch.device("cpu"))
    monkeypatch.setattr(V, "build_tables", orig_build_tables)
    b64 = V.build_bounds(seg, WINDOW, torch.float64)["full_attention"]
    assert b64._dev is None and b64.nl is None
    monkeypatch.setattr(V, "build_tables", no_build)
    with pytest.raises(RuntimeError, match="no tables were built eagerly"):
        b64.to(torch.device("meta")).device_tables(torch.device("meta"))
    monkeypatch.setattr(V, "build_tables", orig_build_tables)

    # the device-path argument check (CPU tensors) raises unless the persisted lse is float32
    Bd, Ld = 2, 256
    segd = seg_t(pair_layout_rows(rng, "packs", Bd, Ld), Ld)
    bmd = V.build_bounds(segd, WINDOW, torch.bfloat16)["full_attention"]
    qd = torch.zeros(Bd, HQ, Ld, D, dtype=torch.bfloat16)
    kd = torch.zeros(Bd, HKV, Ld, D, dtype=torch.bfloat16)
    gd = torch.zeros(Bd, Ld, HQ, D, dtype=torch.bfloat16)
    lse32 = torch.zeros(HQ, Bd, Ld, dtype=torch.float32)
    V.check_device_args(qd, kd, kd, gd, gd, lse32, bmd, V.SCALE)  # valid: no exception
    for ldt in (torch.float64, torch.bfloat16):
        with pytest.raises(ValueError, match="persisted lse"):
            V.check_device_args(qd, kd, kd, gd, gd, lse32.to(ldt), bmd, V.SCALE)
    with pytest.raises(ValueError, match="neuron device"):
        V.kernel_bwd(qd, kd, kd, gd, gd, lse32, bmd, V.SCALE)



def test_varlen_bwd_full_row_cache():
    """_SdpaFwdVarlenBwd at L 128 (NT 1, the qsplit split at row 64 inside query tile 0), 384 (split 192), 1,152 (split
    576) and 2,048, B 2 and 7: the persisted out [B, L, Hq, d] equals the returned forward output bitwise; the persisted
    lse (viewed as [Hq, B, L] = the kernels' [Hq, B NT, 128]) has lse[:, :, :s] = lse_lo.permute(1, 0, 2) and
    lse[:, :, s:] = lse_hi.permute(1, 0, 2) of the two halves' SDPA calls, bitwise, in the op's lse dtype (float32 for
    bf16 and fp32 inputs, float64 for fp64 inputs); the two halves' outputs differ; the CPU reference backward reading
    tile a at row 128 a of the persisted pair equals the FP64 backward of the dense trainer-rule attention (fp64 inputs:
    rel L2 <= 1e-10 per query tile and tensor; fp32 inputs: <= 1e-5, information)."""
    for dtype in (torch.float64, torch.float32, torch.bfloat16):  # one test for the three dtypes
        _full_row_cache(dtype)


def _full_row_cache(dtype):
    from transformers.integrations.sdpa_attention import repeat_kv

    rng = random.Random(6)
    for L in (128, 384, 1152, 2048):
        for B in (2, 7):
            rows = pair_layout_rows(rng, "packs", B, L)
            seg = seg_t(rows, L)
            s = L // 2
            for window in ((None, WINDOW) if L > WINDOW else (WINDOW,)):
                lt = "sliding_attention" if window else "full_attention"
                pr = pairs_of(seg, dtype)[lt]
                leaves, (q, k, v), dout = qkv_leaves(L + B, B, L, dtype)
                mod = AttnMod()
                out = entry(mod, q, k, v, pr)
                assert len(mod._attn_cache) == 1 and len(mod._attn_bufs) == 1
                out_c, lse_c = mod._attn_cache[0]
                assert out_c.shape == (B, L, HQ, 64) and lse_c.shape == (HQ, B, L)
                assert lse_c.view(HQ, B * (L // T), T).shape == (HQ, B * (L // T), T)
                assert torch.equal(out_c, out.detach())
                _, lse_lo, _ = A._sdpa_fwd(q[:, :, :s], repeat_kv(k[:, :, :s], 2), repeat_kv(v[:, :, :s], 2),
                                           pr.fwd.lo, V.SCALE)
                o_hi, lse_hi, _ = A._sdpa_fwd(q[:, :, s:], repeat_kv(k, 2), repeat_kv(v, 2), pr.fwd.hi, V.SCALE)
                want_dt = torch.float64 if dtype == torch.float64 else torch.float32
                assert lse_c.dtype == lse_lo.dtype == want_dt
                assert torch.equal(lse_c[:, :, :s], lse_lo.permute(1, 0, 2))
                assert torch.equal(lse_c[:, :, s:], lse_hi.permute(1, 0, 2))
                assert torch.equal(out_c[:, s:], o_hi.transpose(1, 2))
                assert not torch.equal(out_c[:, :s], out_c[:, s:])
                if dtype == torch.bfloat16:
                    continue
                g = torch.autograd.grad(out, leaves, dout)  # the CPU reference backward from the pair
                got = [x.transpose(1, 2) for x in g]
                ref = ref_dense64(q, k, v, dout, attention_masks(seg, window)[lt])
                lim = 1e-10 if dtype == torch.float64 else 1e-5
                assert rel_t(out, ref[0]) <= lim
                for a in range(L // T):
                    rs = slice(a * T, (a + 1) * T)
                    for name, x, r in zip(("dq", "dk", "dv"), got, ref[1:]):
                        assert rel_t(x[:, :, rs], r[:, :, rs]) <= lim, (L, B, window, name, a)


def test_sched_bwd_full_row_cache_odd_nt():
    """Simulator, fp32: the dK/dV and dQ kernels given the full-row pair persisted by _SdpaFwdVarlenBwd from its two
    separate half forwards at L 128 (B 2; split inside query tile 0) and L 384 (B 2; split inside query tile 1), with
    the eagerly built fp32 tables: dq, dk, dv vs the FP64 backward from the same given (out, lse), rel L2 <= 1e-5 for
    every query tile (dq) and key tile (dk, dv) separately."""
    lays = {128: [[[0, 50, False], [50, 40, False], [90, 38, True]], [[0, 128, False]]],
            384: [[[0, 384, False]], [[0, 150, False], [150, 100, False], [250, 134, True]]]}
    for L, rows in lays.items():
        seg = seg_t(rows, L)
        B, NT = 2, L // T
        pr = pairs_of(seg, torch.float32)["full_attention"]
        leaves, (q, k, v), dout = qkv_leaves(40 + L, B, L, torch.float32, d=D)
        mod = AttnMod()
        entry(mod, q, k, v, pr)
        out_c, lse_c = mod._attn_cache[0]
        o_np = out_c.detach().numpy().reshape(B * NT, T, HQ, D)
        l_np = lse_c.detach().numpy().reshape(HQ, B * NT, T)
        tabs = {k_: t.numpy() for k_, t in pr.bwd.device_tables(torch.device("cpu")).items()}
        qn, kn, vn = (x.detach().numpy() for x in (q, k, v))
        dn = dout.transpose(1, 2).contiguous().numpy()
        got = run_bwd_sim(qn, kn, vn, dn, o_np, l_np, tabs)
        o_g = out_c.detach().transpose(1, 2).numpy()
        l_g = lse_c.detach().permute(1, 0, 2).numpy()
        ref = bwd64_given(qn, kn, vn, dn, o_g, l_g, mask_np(seg.numpy(), None))
        for name, x, r in zip(("dq", "dk", "dv"), got[:3], ref[:3]):
            for a in range(NT):
                rs = slice(a * T, (a + 1) * T)
                assert rel_l2(x[:, :, rs], r[:, :, rs]) <= 1e-5, (L, name, a)


def _toy(seed, B, L, H=HQ, Hkv=HKV, d=16, hidden=32):
    g = torch.Generator().manual_seed(seed)
    w = {n: torch.randn(h * d, hidden, generator=g, dtype=torch.float64) * hidden ** -0.5
         for n, h in (("q", H), ("k", Hkv), ("v", Hkv))}
    w["o"] = torch.randn(hidden, H * d, generator=g, dtype=torch.float64) * (H * d) ** -0.5
    return w, torch.randn(B, L, hidden, generator=g, dtype=torch.float64), torch.randn(B, L, hidden, generator=g,
                                                                                         dtype=torch.float64)


def _run_toy(mod, w, x, dy, mask, H=HQ, Hkv=HKV, d=16, tamper=None):
    """A checkpointed toy layer (q / k / v projections, the attention entry, o projection): output and gradients."""
    from torch.utils.checkpoint import checkpoint

    B, L, _ = x.shape
    params = {n: t.clone().requires_grad_() for n, t in w.items()}
    xi = x.clone().requires_grad_()

    def block(x):
        q = torch.nn.functional.linear(x, params["q"]).view(B, L, H, d).transpose(1, 2)
        k = torch.nn.functional.linear(x, params["k"]).view(B, L, Hkv, d).transpose(1, 2)
        v = torch.nn.functional.linear(x, params["v"]).view(B, L, Hkv, d).transpose(1, 2)
        a = entry(mod, q, k, v, mask)
        return x + torch.nn.functional.linear(a.reshape(B, L, H * d), params["o"])

    y = checkpoint(block, xi, use_reentrant=False)
    n_fwd = len(mod._attn_cache)
    if tamper is not None:
        tamper(mod._attn_cache)
    y.backward(dy)
    return y.detach(), {"x": xi.grad, **{n: p.grad for n, p in params.items()}}, n_fwd, len(mod._attn_cache)


@pytest.mark.parametrize("L", [96, 256, 200])
def test_varlen_bwd_checkpointed_layer_fp64(L):
    """Through a checkpointed toy layer (float64): attn_bwd varlen (cached forward, the recompute pops the one
    full-row slot, the CPU reference backward) gives the outputs and every gradient of the default path (sdpa_qsplit
    with the recompute cache and the SDPA backward) within float64 rounding; the persistent slot is reused."""
    rng = random.Random(L)
    for seed in range(2):
        seg = seg_t(pair_layout_rows(rng, "packs", 3, L), L)
        w, x, dy = _toy(seed, 3, L)
        for window in (None, 24):
            pairs = V.mask_pairs(qsplit_bias_masks(seg, window, torch.float64),
                                 V.build_bounds(seg, window, torch.float64), seg)
            for lt, pr in pairs.items():
                y0, g0, n0, a0 = _run_toy(AttnMod(attn_bwd=None), w, x, dy, pr.fwd)
                mod = AttnMod()
                y1, g1, n1, a1 = _run_toy(mod, w, x, dy, pr)
                slot = mod._attn_bufs[0]
                y2, g2, _, _ = _run_toy(mod, w, x, dy, pr)
                assert (n0, a0, n1, a1) == (2, 0, 1, 0)
                assert mod._attn_bufs[0] is slot and torch.equal(y1, y2)
                assert torch.equal(y1, y0), (seed, lt)
                for key in g0:
                    assert rel_t(g1[key], g0[key]) <= 1e-12, (seed, lt, key)
                    assert torch.equal(g1[key], g2[key])


def test_varlen_bwd_recompute_errors_and_no_grad():
    """The recompute without a cached slot, or with a slot of another shape, raises; without grad (no backward) the
    entry runs the default uncached sdpa_qsplit forward on the pair's forward part (bitwise) and caches nothing; the
    default path refuses a MaskPair."""
    seg = seg_t(pair_layout_rows(random.Random(9), "packs", 3, 96), 96)
    pr = V.mask_pairs(qsplit_bias_masks(seg, None, torch.float64), V.build_bounds(seg, None, torch.float64), seg)[
        "full_attention"]
    w, x, dy = _toy(0, 3, 96)
    with pytest.raises(RuntimeError, match="recompute without a cached attention output"):
        _run_toy(AttnMod(), w, x, dy, pr, tamper=lambda fifo: fifo.clear())

    def wrong(fifo):
        out, lse = fifo[0]
        fifo[0] = (out[:, :-1], lse)

    with pytest.raises(RuntimeError, match="attn_recompute_cache: cached output"):
        _run_toy(AttnMod(), w, x, dy, pr, tamper=wrong)
    _, (q, k, v), _ = qkv_leaves(4, 3, 96, torch.float64)
    with torch.no_grad():
        mod = AttnMod()
        new = entry(mod, q, k, v, pr)
        old = entry(AttnMod(attn_bwd=None, cache=False), q, k, v, pr.fwd)
    assert torch.equal(new, old) and mod._attn_cache == [] and mod._attn_bufs == []
    with pytest.raises(TypeError, match="sdpa_qsplit needs the dense causal mask"):
        entry(AttnMod(attn_bwd=None), q, k, v, pr)
    with pytest.raises(TypeError):
        entry(types.SimpleNamespace(num_key_value_groups=2), q, k, v, pr)
