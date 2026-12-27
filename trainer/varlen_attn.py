"""Varlen attention backward for Gemma 3 on Neuron (--attn_bwd varlen).

The SDPA forward of `sdpa_qsplit` stays as it is; the backward runs one NKI kernel that visits only the 128 x 128 tile
pairs inside a packed sample (block-diagonal causal attention, the 1,024-token window of the local layers applied by
the per-row key bounds), with FP32-level internals: S and dP from input-dtype operands into fp32 PSUM, P, D, dS in
fp32, every gradient matmul on fp32 operands with fp32 accumulation, the GQA head pair summed in fp32.

  rule        query i attends key j iff lo(i) <= j <= i, lo(i) = start of i's contiguous run (sample or padding),
              raised to i - 1,023 on sliding layers. Equal to trainer.data.attention_masks whenever every segment id
              is one contiguous run, which build_tables checks.
  tables      (BoundsMask) lo_q, fq_idx / fq_val / fq_n (dQ lanes: query tiles), kv_idx / kv_val / kv_n (dK / dV
              lanes: key tiles); the reference builder is trainer/tests/kernel_ref.py (test_tables_match_reference).
  kernel      _bwd, one launch: per row a shared prologue (row loads, transposes; D = rowsum(dout * out) once per
              query tile and head, the only writer of D_buf), the dK / dV lane loop (lanes = key tiles) and the dQ
              lane loop (lanes = query tiles). Every lane step is branch-free: the key bounds (dlo, dhi) mask partial
              tiles exactly (P = 0; a dummy entry is fully masked), and the step's contribution is added to the
              row-resident fp32 accumulator of its item's output tile; the row's outputs are stored once after each
              lane loop. Each output tile's accumulation order depends only on its item, so the results are bitwise
              independent of the lane count and assignment.
  ABI         q, dout [B, NT, 128, Hq, d]; k, v [B, NT, 128, Hkv, d] (contiguous [B, L, H, d] memory viewed by tile);
              out [X, 128, Hq, d] and lse [Hq, X, 128] fp32 with X >= B NT, tile a of row b at b NT + a (the full-row
              (out, lse) pair of the forward); outputs dk / dv [B NT + NL_b, 128, Hkv, d], dq [B NT + NL_f, 128, Hq,
              d] (prefix = [B, L, H, d]; the NL tail is scratch), D_buf [Hq, B NT, 128] fp32. One program per kv head
              (LNC = 2 = Hkv), its query heads 2p, 2p + 1.

Trainer integration (--attn_bwd varlen with --sdpa_qsplit 1 --attn_recompute_cache 1 --masks_on_device 1):
  BoundsMask  the backward's mask of one layer type and micro-batch, built on the host from the CPU segment ids
              (build_bounds, in the prefetch thread with --prefetch_batch 1); its device tables at the lane counts the
              kernels of the compute dtype are compiled with are built eagerly in the constructor and uploaded once
              per micro-batch (MaskPair.to / mask_pairs); the kernel call only reads them (device_tables).
  MaskPair    one layer type's forward mask (trainer.data.QSplitMask) and backward mask (BoundsMask), both built
              from the same segment-id tensor in the same call (mask_pairs checks it).
  entry       sdpa_qsplit_varlen_forward (trainer.attention.sdpa_qsplit_forward dispatches to it when the module's
              attn_bwd is "varlen"): _SdpaFwdVarlenBwd runs both SDPA query halves op for op, persists ONE
              full-row pair per layer call (out [B, L, Hq, d], lse [Hq, B, L] = the kernels' [Hq, B NT, 128]) in the
              module's persistent buffers for the checkpoint recompute, and runs the kernel backward from that pair
              (device) or the same math in PyTorch (CPU reference). The first kernel backward of a process prints the
              kernel-ran marker.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

T = 128
HEAD_DIM = 256
SCALE = 0.0625  # query_pre_attn_scalar ** -0.5 of Gemma 3 12B; the kernels' compile-time scale
NEG = np.float32(-1e30)
DUMMY_DLO = np.float32(1e9)
TABLE_FIELDS = ("lo_q", "fq_idx", "fq_val", "fq_n", "kv_idx", "kv_val", "kv_n")
# lane counts the device kernels are compiled with, per input dtype name
LANES = {"bfloat16": {"NL_f": 4, "NL_b": 4}, "float32": {"NL_f": 2, "NL_b": 2}}


# ---------------------------------------------------------------------------------------------------------------------
# tables (host, numpy)

def n_tiles(L):
    return -(-L // T)


def run_starts(segment_ids):
    """[B, L] int -> [B, L] int64 start of each position's contiguous run; raises if a segment id occurs in two
    separate runs of a row (the bound rule equals the trainer's rule only for contiguous segments)."""
    seg = np.asarray(segment_ids)
    if seg.ndim != 2:
        raise ValueError(f"segment_ids must be [B, L], got {seg.shape}")
    B, L = seg.shape
    new = np.ones((B, L), dtype=bool)
    new[:, 1:] = seg[:, 1:] != seg[:, :-1]
    for b in range(B):
        ids = seg[b][new[b]]
        if np.unique(ids).size != ids.size:
            raise ValueError(f"row {b}: a segment id occurs in more than one contiguous run")
    pos = np.arange(L)
    return np.maximum.accumulate(np.where(new, pos, 0), axis=1)


def _lpt(steps, NL):
    """steps[x] = step count of item x -> per lane the items in assignment order and the lane loads (rule:
    by steps descending, ties by ascending tile, each to the least-loaded lane, ties to the lowest lane)."""
    lanes, load = [[] for _ in range(NL)], [0] * NL
    for x in sorted(range(len(steps)), key=lambda i: (-steps[i], i)):
        ln = min(range(NL), key=lambda i: (load[i], i))
        lanes[ln].append(x)
        load[ln] += steps[x]
    return lanes, load


def _lane_tables(kind, ktab, qtab, b, B, NT, NL, idx, val, n):
    """Fill row b of one table kind (fq: lanes over query tiles, kv: lanes over key tiles)."""
    if kind == "fq":
        first_mv = ktab
        steps = [a - ktab[a] + 1 for a in range(NT)]
    else:
        first_mv = np.arange(NT)
        steps = [qtab[c] - c + 1 for c in range(NT)]
    lanes, load = _lpt(steps, NL)
    for ln in range(NL):
        if not lanes[ln]:
            continue
        item = np.concatenate([np.full(steps[x], x) for x in lanes[ln]])
        mv = np.concatenate([np.arange(first_mv[x], first_mv[x] + steps[x]) for x in lanes[ln]])
        k = np.concatenate([np.arange(steps[x]) for x in lanes[ln]])
        lens = np.concatenate([np.full(steps[x], steps[x]) for x in lanes[ln]])
        first, last = k == 0, k == lens - 1
        a, c = (item, mv) if kind == "fq" else (mv, item)
        m = item.size
        idx[b, :m, ln, 0] = item  # fq: (a, c, dst); kv: (c, a, dst)
        idx[b, :m, ln, 1] = mv
        idx[b, :m, ln, 2] = np.where(last, b * NT + item, B * NT + ln)
        dl = (T * (a - c)).astype(np.float32)
        val[b, :m, ln, 0] = np.where(first, np.float32(0.0), np.float32(1.0))
        val[b, :m, ln, 1] = np.where(first, NEG, np.float32(0.0)) if kind == "fq" else np.float32(0.0)
        val[b, :m, ln, 2] = dl
        val[b, :m, ln, 3] = dl
    n[b] = max(load)


def build_tables(segment_ids, window, NL_f, NL_b):
    """The device tables of one micro-batch and one bound (window None = full layers), as numpy arrays (fields and
    dtypes of TABLE_FIELDS; equal to trainer/tests/kernel_ref.build_tables of the same layout)."""
    for v in (NL_f, NL_b):
        if not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
            raise ValueError(f"lane count {v!r}")
    st = run_starts(segment_ids)
    B, L = st.shape
    NT = n_tiles(L)
    S = NT * (NT + 1) // 2
    stp = np.full((B, NT * T), L, dtype=np.int64)
    stp[:, :L] = st
    pos = np.arange(NT * T)
    lo = np.maximum(stp, pos - window + 1) if window else stp
    t = {"lo_q": (lo - T * (pos // T)).reshape(B, NT, T).astype(np.float32)}
    for kind, NL in (("fq", NL_f), ("kv", NL_b)):
        idx = np.zeros((B, S, NL, 3), np.int32)
        idx[:, :, :, 2] = B * NT + np.arange(NL, dtype=np.int32)
        val = np.zeros((B, S, NL, 4), np.float32)
        val[:, :, :, 1] = NEG if kind == "fq" else np.float32(0.0)
        val[:, :, :, 2] = DUMMY_DLO
        t[f"{kind}_idx"], t[f"{kind}_val"], t[f"{kind}_n"] = idx, val, np.zeros((B,), np.int32)
    for b in range(B):
        ktab = stp[b, ::T] // T
        qtab = np.searchsorted(ktab, np.arange(NT), side="right") - 1
        for kind, NL in (("fq", NL_f), ("kv", NL_b)):
            _lane_tables(kind, ktab, qtab, b, B, NT, NL, t[f"{kind}_idx"], t[f"{kind}_val"], t[f"{kind}_n"])
    return t


# ---------------------------------------------------------------------------------------------------------------------
# NKI kernels
#
# Structure: one launch; per row b (static
# loop) a prologue loads the row into SBUF in row-resident layouts (whole-row or 4-tile DMAs), transposes the S / dP
# operands on TensorE, computes D, and then runs two lane loops (nl.fori_loop over the row's iterations, the row's
# tables loaded before each: index entries on one partition for the register loads, bound values broadcast to all
# partitions): dK / dV (lanes = key tiles) and dQ (lanes = query tiles). A loop runs its NL lanes breadth first, so
# the engines overlap the lanes: (A) per lane, copies of the step's operands out of the row-resident tensors (dynamic
# offsets a / c) into the lane's own static staging tiles on GpSimd, ScalarE and VectorE, so no TensorE operand has a
# dynamic address (each one cost 2-3 register ALU instructions on the TensorE queue); (B) per lane and query head, S
# and dP (TensorE), P = exp(scale S_masked - lse) and dS = P (dP - D); (C) per lane, the fp32 gradient matmuls and the
# addition of the step's contribution into the row accumulator of its item's output tile (dynamic offset). Every
# lane's staging and P / dS tiles are slices of per-row tensors with a lane dimension, so no two lanes share an
# address (no false dependency between lanes). After each loop the row's outputs are scaled, cast and stored once (no
# store inside the loop). A dummy entry is fully masked (dlo 1e9), so its P and dS are exactly +-0 and it adds +-0
# into tile 0's accumulator, which changes no value.
#
# Row-resident layouts (SBUF, per partition r = row within a tile):
#   qd_r [T, 2, NT, G d]   input dtype  the Q (j 0) and dO (j 1) rows of the program's query heads (bf16 inputs)
#   kv_r [T, 2, NT, d]     input dtype  the K (j 0) and V (j 1) rows of its kv head (bf16 inputs)
#   qdT [T, NT, 2 G DC T]  input dtype  ((j G + g) DC + ch) T + col: j 0 = Q^T, j 1 = dO^T of head g, d chunk ch
#   kvT [T, NT, 2 DC T]    input dtype  (j DC + ch) T + col: j 0 = K^T, j 1 = V^T
#   cols [T, NT, 5]        fp32         (lo, -lse head 0, -lse head 1, D head 0, D head 1) per query tile
#   acc_row [T, NT, 2 d]   fp32         dK / dV loop: dV (0:d) and dK (d:2d) per key tile; dQ loop: dQ (G d = 2 d)

# Engines of the per-lane staging copies (all bit-accurate; the upcast bf16 -> fp32 is exact), as the kernel argument
# stage = "<qd><kv><cl><up>" with g = GpSimd, s = ScalarE, v = VectorE for Q^T / dO^T of query tile a, K^T / V^T of
# key tile c, the query tile's columns, and the gradient-matmul moving operands. svgg was the fastest assignment in a
# sweep; the outputs are bitwise equal for every assignment.
STAGE_DEFAULT = "svgg"
_ENGINES = {"g": nisa.engine.gpsimd, "s": nisa.engine.scalar, "v": nisa.engine.vector}
# Lane-loop iterations per loop body (kernel argument unroll; outputs bitwise equal to unroll 1 for every value). 8 was
# the fastest of 1, 2, 4 and 8 in a sweep; remainders in loops of U / 2, U / 4, ... were slower.
UNROLL_DEFAULT = 8
# Descriptor generation of the static DMAs (no dynamic offset: row loads, tables, D_buf and output stores; kernel
# argument dma): "hw" = hardware DGE issued by the Sync engine, "sw" = the compiler's choice (software DGE on GpSimd,
# the instruction occupies GpSimd while it generates the descriptors). "hw" was faster than "sw" on top of unroll 8,
# outputs bitwise equal.
DMA_DEFAULT = "hw"


def _dcopy(dst, src, dma):
    """A static DMA (no dynamic offset), with the descriptor generation of `dma` (DMA_DEFAULT)."""
    if dma == "hw":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
    else:
        nisa.dma_copy(dst=dst, src=src)


def _row_prologue(q5, dout5, k5, v5, lse, lo_q, b, hk, G, NT, DC, d, X, dt, cols, qdT, kvT, qd_r, kv_r, CH, dma):
    """Static per-row loads shared by both kernels: Q^T, dO^T and K^T, V^T into qdT / kvT (TensorE transposes, four
    128 x 128 transposes evacuated per PSUM copy) and the columns lo and -lse of cols (D is filled by the caller).
    qd_r / kv_r: the row-resident Q / dO [T, 2, NT, G d] and K / V [T, 2, NT, d] rows (one DMA per input and row), or
    None: then those rows are loaded CH tiles at a time into a temporary."""
    Hq, Hkv = q5.shape[3], k5.shape[3]
    # lo and the two heads' lse as contiguous [NT, 128] rows (a DMA of [128, NT] columns moves 4-byte elements one by
    # one), then one bit-exact fp32 TensorE transpose to [128, (k, t)] and the copy into cols (k 1, 2 negated: -lse)
    f32 = nl.float32
    raw = nl.ndarray(((1 + G) * NT, T), dtype=f32, buffer=nl.sbuf)
    _dcopy(raw[0:NT, 0:T], lo_q.ap([[T, NT], [1, T]], offset=b * NT * T), dma)
    for g in range(G):
        _dcopy(raw[(1 + g) * NT:(2 + g) * NT, 0:T], lse.ap([[T, NT], [1, T]], offset=((G * hk + g) * X + b * NT) * T),
               dma)
    rawT = nl.ndarray((T, (1 + G) * NT), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=rawT, data=raw)
    nisa.tensor_copy(dst=cols[0:T, 0:NT, 0], src=rawT[0:T, 0:NT])
    for g in range(G):
        nisa.tensor_scalar(dst=cols[0:T, 0:NT, 1 + g], data=rawT[0:T, (1 + g) * NT:(2 + g) * NT], op0=nl.multiply,
                           operand0=-1.0)
    qbase, kbase = (b * NT * T * Hq + G * hk) * d, (b * NT * T * Hkv + hk) * d
    groups = ((qd_r, (q5, dout5), Hq, G * d, qbase), (kv_r, (k5, v5), Hkv, d, kbase))
    for res, srcs, H, W, base in groups:
        if res is not None:
            for j, src in enumerate(srcs):
                _dcopy(res[0:T, j, 0:NT, 0:W], src.ap([[H * d, T], [T * H * d, NT], [1, W]], offset=base), dma)
    QW, KW1 = G * DC * T, DC * T
    for t0 in range(0, NT, CH):
        nc = min(CH, NT - t0)
        rows = []
        for res, srcs, H, W, base in groups:
            if res is not None:
                rows.append((res, t0))
            else:
                tmp = nl.ndarray((T, 2, CH, W), dtype=dt, buffer=nl.sbuf)
                for j, src in enumerate(srcs):
                    _dcopy(tmp[0:T, j, 0:nc, 0:W], src.ap([[H * d, T], [T * H * d, nc], [1, W]],
                                                          offset=base + t0 * T * H * d), dma)
                rows.append((tmp, 0))
        (qsrc, qo), (ksrc, ko) = rows
        for tt in range(nc):
            t = t0 + tt
            for j in range(2):
                tp = nl.ndarray((T, QW), dtype=dt, buffer=nl.psum)
                for g in range(G):
                    for ch in range(DC):
                        nisa.nc_transpose(dst=tp[0:T, (g * DC + ch) * T:(g * DC + ch + 1) * T],
                                          data=qsrc[0:T, j, qo + tt, g * d + ch * T:g * d + (ch + 1) * T])
                nisa.tensor_copy(dst=qdT[0:T, t, j * QW:(j + 1) * QW], src=tp)
            tk = nl.ndarray((T, 2 * KW1), dtype=dt, buffer=nl.psum)
            for j in range(2):
                for ch in range(DC):
                    nisa.nc_transpose(dst=tk[0:T, (j * DC + ch) * T:(j * DC + ch + 1) * T],
                                      data=ksrc[0:T, j, ko + tt, ch * T:(ch + 1) * T])
            nisa.tensor_copy(dst=kvT[0:T, t, 0:2 * KW1], src=tk)


def _row_tables(idx_hbm, val_hbm, b, S, NL, f32, dma):
    """The row's table entries: index fields [1, S, 3 NL] int32 on one partition (register loads) and value fields
    broadcast to all partitions [128, S, 4 NL] fp32."""
    idx_sb = nl.ndarray((1, S, 3 * NL), dtype=nl.int32, buffer=nl.sbuf)
    _dcopy(idx_sb, idx_hbm.ap([[S * 3 * NL, 1], [3 * NL, S], [1, 3 * NL]], offset=b * S * 3 * NL), dma)
    val_sb = nl.ndarray((T, S, 4 * NL), dtype=f32, buffer=nl.sbuf)
    _dcopy(val_sb, val_hbm.ap([[0, T], [4 * NL, S], [1, 4 * NL]], offset=b * S * 4 * NL), dma)
    return idx_sb, val_sb


def _iteration_entries(idx_sb, it, S, NL):
    """This iteration's index entries [1, 3 NL] int32, copied (bit-accurate, GpSimd) out of the row's table to a static
    tile, so the register loads read fixed addresses (scalar_load takes no dynamic offset)."""
    e_sb = nl.ndarray((1, 3 * NL), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e_sb, src=idx_sb.ap([[S * 3 * NL, 1], [1, 3 * NL]], offset=0, scalar_offset=it,
                                             indirect_dim=1), engine=nisa.engine.gpsimd)
    return e_sb


def _entry(e_sb, ln, k):
    """Register: field k of lane ln's entry (fq: a, c, dst; kv: c, a, dst). (A 1 x 1 offset tensor instead makes every
    engine load it once per use: 20 instead of 8 loads per engine and iteration at NL 4.)"""
    return nisa.scalar_load(e_sb[0:1, 3 * ln + k:3 * ln + k + 1])


class _Lanes:
    """Per-row tensors with a lane dimension, shared by the two lane loops of a row: the lanes' staging tiles,
    query-tile columns, key bounds and P / dS / dS^T tiles (static, distinct addresses per lane)."""

    def __init__(self, NL, G, DC, d, dt, gdt, f32, neg_control):
        QW2, KW = 2 * G * DC * T, 2 * DC * T
        self.cl = nl.ndarray((T, NL, 5), dtype=f32, buffer=nl.sbuf)
        self.bnd = nl.ndarray((T, 2, NL), dtype=f32, buffer=nl.sbuf)
        self.qd = nl.ndarray((T, NL, QW2), dtype=dt, buffer=nl.sbuf)
        self.kv = nl.ndarray((T, NL, KW), dtype=dt, buffer=nl.sbuf)
        # gradient-matmul moving operands: dK / dV loop Q rows (j 0) and dO rows (j 1); dQ loop K rows (j 0, 0:d)
        self.mv = nl.ndarray((T, NL, 2, G * d), dtype=gdt, buffer=nl.sbuf)
        self.dsT = nl.ndarray((T, NL, G, T), dtype=gdt, buffer=nl.sbuf)
        self.s = nl.ndarray((T, NL, G, T), dtype=f32, buffer=nl.sbuf)
        self.p = nl.ndarray((T, NL, G, T), dtype=f32, buffer=nl.sbuf)
        self.ds = nl.ndarray((T, NL, G, T), dtype=f32, buffer=nl.sbuf)
        if neg_control:
            self.p_g = nl.ndarray((T, NL, G, T), dtype=gdt, buffer=nl.sbuf)
            self.ds_g = nl.ndarray((T, NL, G, T), dtype=gdt, buffer=nl.sbuf)
        else:
            self.p_g, self.ds_g = self.p, self.ds


def _stage(ln, lanes, cols, qdT, kvT, a, c, NT, QW2, KW, eng):
    """Phase A of lane ln: the S / dP operands (Q^T, dO^T of query tile a, K^T, V^T of key tile c) and the columns
    (lo, -lse, D) of query tile a into the lane's static tiles."""
    nisa.tensor_copy(dst=lanes.qd[0:T, ln, 0:QW2], src=qdT.ap([[NT * QW2, T], [1, QW2]], offset=0, scalar_offset=a,
                                                              indirect_dim=1), engine=eng[0])
    nisa.tensor_copy(dst=lanes.cl[0:T, ln, 0:5], src=cols.ap([[NT * 5, T], [1, 5]], offset=0, scalar_offset=a,
                                                             indirect_dim=1), engine=eng[2])
    nisa.tensor_copy(dst=lanes.kv[0:T, ln, 0:KW], src=kvT.ap([[NT * KW, T], [1, KW]], offset=0, scalar_offset=c,
                                                             indirect_dim=1), engine=eng[1])


def _bounds(lanes, ri, val_sb, it, S, NL, f32):
    """The key bounds of every lane of iteration it: bound0 = lo + dlo, bound1 = r + dhi ([128, NL] fp32 each): key
    kk of a lane's key tile is used iff bound0 <= kk <= bound1."""
    nisa.tensor_tensor(dst=lanes.bnd[0:T, 0, 0:NL], data1=lanes.cl[0:T, 0:NL, 0],
                       data2=val_sb.ap([[S * 4 * NL, T], [4, NL]], offset=2, scalar_offset=it, indirect_dim=1),
                       op=nl.add)
    nisa.tensor_scalar(dst=lanes.bnd[0:T, 1, 0:NL],
                       data=val_sb.ap([[S * 4 * NL, T], [4, NL]], offset=3, scalar_offset=it, indirect_dim=1),
                       op0=nl.add, operand0=ri)


def _p_ds(ln, lanes, G, DC, f32, neg_control, gdt):
    """Phase B of lane ln: per query head g, P = exp(scale S_masked - lse_a) and dS = P (dP - D_a), both [128 q, 128 k]
    fp32 in SBUF; S and dP from input-dtype operands accumulated in fp32 PSUM over the two d chunks."""
    sdp = nl.ndarray((T, 2, G, T), dtype=f32, buffer=nl.psum)  # S (0) and dP (1) of both heads: one PSUM bank
    for g in range(G):
        for kind in range(2):  # 0: S = Q K^T, 1: dP = dO V^T
            for ch in range(DC):
                o = ((kind * G + g) * DC + ch) * T
                nisa.nc_matmul(dst=sdp[0:T, kind, g, 0:T], stationary=lanes.qd[0:T, ln, o:o + T],
                               moving=lanes.kv[0:T, ln, (kind * DC + ch) * T:(kind * DC + ch + 1) * T],
                               accumulate=(ch > 0))
        nisa.range_select(dst=lanes.s[0:T, ln, g, 0:T], on_true_tile=sdp[0:T, 0, g, 0:T], comp_op0=nl.greater_equal,
                          comp_op1=nl.less_equal, bound0=lanes.bnd[0:T, 0, ln:ln + 1],
                          bound1=lanes.bnd[0:T, 1, ln:ln + 1], range_start=0)
        nisa.activation(dst=lanes.p[0:T, ln, g, 0:T], op=nl.exp, data=lanes.s[0:T, ln, g, 0:T],
                        bias=lanes.cl[0:T, ln, 1 + g:2 + g], scale=SCALE)
        nisa.scalar_tensor_tensor(dst=lanes.ds[0:T, ln, g, 0:T], data=sdp[0:T, 1, g, 0:T], op0=nl.subtract,
                                  operand0=lanes.cl[0:T, ln, 3 + g:4 + g], op1=nl.multiply,
                                  operand1=lanes.p[0:T, ln, g, 0:T])
        if neg_control:
            nisa.tensor_copy(dst=lanes.p_g[0:T, ln, g, 0:T], src=lanes.p[0:T, ln, g, 0:T])
            nisa.tensor_copy(dst=lanes.ds_g[0:T, ln, g, 0:T], src=lanes.ds[0:T, ln, g, 0:T])


def _zero_rows(acc, NT, W):
    """acc [T, NT, W] = 0, the halves on VectorE and GpSimd (one 32 KB-per-partition memset is ~8.6 us on VectorE)."""
    if NT < 2:
        nisa.memset(dst=acc, value=0.0, engine=nisa.engine.vector)
        return
    h = NT // 2
    nisa.memset(dst=acc[0:T, 0:h, 0:W], value=0.0, engine=nisa.engine.vector)
    nisa.memset(dst=acc[0:T, h:NT, 0:W], value=0.0, engine=nisa.engine.gpsimd)


def _row_loop(idx_hbm, val_hbm, n_hbm, b, S, NL, f32, body_fn, unroll, dma):
    """One lane loop of row b: the row's tables, then the row's iterations it = 0 .. n - 1 in order: `unroll`
    iterations per nl.fori_loop body (fewer loop barriers; the engines overlap consecutive iterations), then the last
    n mod unroll iterations one per body in a second loop. Every output tile's contributions are added in the same
    order for every unroll value."""
    idx_sb, val_sb = _row_tables(idx_hbm, val_hbm, b, S, NL, f32, dma)
    n_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    _dcopy(n_sb, n_hbm.ap([[1, 1], [1, 1]], offset=b), dma)
    n = nisa.scalar_load(n_sb)
    if unroll == 1:
        nl.fori_loop(0, n, lambda it: body_fn(it, idx_sb, val_sb))
        return

    def body_u(it):
        for u in range(unroll):
            body_fn(it + u if u else it, idx_sb, val_sb)

    nu = (n // unroll) * unroll
    nl.fori_loop(0, nu, body_u, step=unroll)
    nl.fori_loop(nu, n, lambda it: body_fn(it, idx_sb, val_sb))


def _bwd_impl(q5, k5, v5, dout5, out, lse, lo_q, kv_idx, kv_val, kv_n, fq_idx, fq_val, fq_n, ridx, out_fp32=False,
              neg_control=False, stage=STAGE_DEFAULT, unroll=UNROLL_DEFAULT, dma=DMA_DEFAULT):
    """dQ, dK, dV and D of the varlen backward (module docstring), one launch: per row the shared prologue (row loads,
    transposes, D, the only writer of D_buf), the dK / dV lane loop (lanes = key tiles) and the dQ lane loop (lanes =
    query tiles). out_fp32: the outputs in fp32 (the f32out build of the numerics); neg_control (bf16 inputs only):
    P, dS and the moving operands of the gradient matmuls in bf16 (a negative control for the numerics checks); stage: the
    engines of the staging copies (STAGE_DEFAULT; results do not depend on it); unroll: lane-loop iterations per loop
    body (UNROLL_DEFAULT; results do not depend on it); dma: descriptor generation of the static DMAs (DMA_DEFAULT;
    results do not depend on it)."""
    B, NT, _, Hq, d = q5.shape
    Hkv = k5.shape[3]
    G = Hq // Hkv
    DC = d // T
    S, NLb = kv_idx.shape[1], kv_idx.shape[2]
    NLf = fq_idx.shape[2]
    X = lse.shape[1]
    f32 = nl.float32
    dt = q5.dtype
    odt = f32 if out_fp32 else dt
    gdt = nl.bfloat16 if neg_control else f32
    stream = dt == f32  # fp32 inputs: the Q / dO rows are streamed per step from HBM (SBUF budget)
    out_f32 = out_fp32 or stream  # fp32 outputs: stored straight from the fp32 accumulators
    QW2, KW = 2 * G * DC * T, 2 * DC * T
    hk = nl.program_id(0)
    eng = [_ENGINES[x] for x in stage]
    dq_buf = nl.ndarray((B * NT + NLf, T, Hq, d), dtype=odt, buffer=nl.shared_hbm)
    dk_buf = nl.ndarray((B * NT + NLb, T, Hkv, d), dtype=odt, buffer=nl.shared_hbm)
    dv_buf = nl.ndarray((B * NT + NLb, T, Hkv, d), dtype=odt, buffer=nl.shared_hbm)
    D_buf = nl.ndarray((Hq, B * NT, T), dtype=f32, buffer=nl.shared_hbm)

    ri = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
    _dcopy(ri, ridx, dma)

    CH = 1 if stream else 4  # tiles per prologue load of the non-resident rows
    for b in range(B):
        qd_r = None if stream else nl.ndarray((T, 2, NT, G * d), dtype=dt, buffer=nl.sbuf)
        kv_r = None if stream else nl.ndarray((T, 2, NT, d), dtype=dt, buffer=nl.sbuf)
        qdT = nl.ndarray((T, NT, QW2), dtype=dt, buffer=nl.sbuf)
        kvT = nl.ndarray((T, NT, KW), dtype=dt, buffer=nl.sbuf)
        cols = nl.ndarray((T, NT, 5), dtype=f32, buffer=nl.sbuf)
        _row_prologue(q5, dout5, k5, v5, lse, lo_q, b, hk, G, NT, DC, d, X, dt, cols, qdT, kvT, qd_r, kv_r, CH, dma)
        # D = rowsum(fp32(dout) * fp32(out)) per query tile and head: the only writer of D_buf
        qbase = (b * NT * T * Hq + G * hk) * d
        for t0 in range(0, NT, CH):
            nc = min(CH, NT - t0)
            o_c = nl.ndarray((T, CH, G * d), dtype=dt, buffer=nl.sbuf)
            _dcopy(o_c[0:T, 0:nc, 0:G * d], out.ap([[Hq * d, T], [T * Hq * d, nc], [1, G * d]],
                                                  offset=qbase + t0 * T * Hq * d), dma)
            if stream:
                do_c = nl.ndarray((T, CH, G * d), dtype=dt, buffer=nl.sbuf)
                _dcopy(do_c[0:T, 0:nc, 0:G * d], dout5.ap([[Hq * d, T], [T * Hq * d, nc], [1, G * d]],
                                                         offset=qbase + t0 * T * Hq * d), dma)
            for tt in range(nc):
                t = t0 + tt
                do_t = do_c[0:T, tt, 0:G * d] if stream else qd_r[0:T, 1, t, 0:G * d]
                prod = nl.ndarray((T, G, d), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=do_t, data2=o_c[0:T, tt, 0:G * d], op=nl.multiply)
                for g in range(G):
                    nisa.tensor_reduce(dst=cols[0:T, t, 3 + g:4 + g], data=prod[0:T, g, 0:d], op=nl.add, axis=(1,))
        for g in range(G):  # D_buf rows [NT, 128] contiguous (bit-exact fp32 transpose of the D columns)
            dT_ps = nl.ndarray((NT, T), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=dT_ps, data=cols[0:T, 0:NT, 3 + g])
            dT = nl.ndarray((NT, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dT, src=dT_ps)
            _dcopy(D_buf.ap([[T, NT], [1, T]], offset=((G * hk + g) * B * NT + b * NT) * T), dT, dma)
        if stream:  # fp32 inputs: the K rows of the row, for the dQ moving operand
            k_r = nl.ndarray((T, NT, d), dtype=dt, buffer=nl.sbuf)
            _dcopy(k_r, k5.ap([[Hkv * d, T], [T * Hkv * d, NT], [1, d]], offset=(b * NT * T * Hkv + hk) * d), dma)
        lanes = _Lanes(max(NLb, NLf), G, DC, d, dt, gdt, f32, neg_control)
        acc_row = nl.ndarray((T, NT, 2 * d), dtype=f32, buffer=nl.sbuf)  # dV | dK per key tile, then dQ per query tile

        # ---- dK / dV lane loop: lanes = key tiles c, steps = query tiles a ----
        _zero_rows(acc_row, NT, 2 * d)

        def body_kv(it, idx_sb, val_sb):
            e_sb = _iteration_entries(idx_sb, it, S, NLb)
            ca = [(_entry(e_sb, ln, 0), _entry(e_sb, ln, 1)) for ln in range(NLb)]
            for ln, (c, a) in enumerate(ca):  # phase A
                _stage(ln, lanes, cols, qdT, kvT, a, c, NT, QW2, KW, eng)
            for ln, (c, a) in enumerate(ca):
                if stream:
                    for j, src in enumerate((q5, dout5)):
                        nisa.dma_copy(dst=lanes.mv[0:T, ln, j, 0:G * d],
                                      src=src.ap([[Hq * d, T], [1, G * d]], offset=(b * NT * T * Hq + G * hk) * d,
                                                 scalar_offset=a, indirect_dim=1))
                else:
                    nisa.tensor_copy(dst=lanes.mv[0:T, ln, 0:2, 0:G * d],
                                     src=qd_r.ap([[2 * NT * G * d, T], [NT * G * d, 2], [1, G * d]], offset=0,
                                                 scalar_offset=a, indirect_dim=2), engine=eng[3])
            _bounds(lanes, ri, val_sb, it, S, NLb, f32)
            for ln in range(NLb):  # phase B
                _p_ds(ln, lanes, G, DC, f32, neg_control, gdt)
            for ln, (c, a) in enumerate(ca):  # phase C
                # dV = sum_g P_g^T dO_g (0:d), dK = sum_g dS_g^T Q_g (d:2d); each accumulation group contiguous
                dkv = nl.ndarray((T, 2 * d), dtype=f32, buffer=nl.psum)
                for j, (stat, mv) in enumerate(((lanes.p_g, 1), (lanes.ds_g, 0))):
                    for g in range(G):
                        nisa.nc_matmul(dst=dkv[0:T, j * d:(j + 1) * d], stationary=stat[0:T, ln, g, 0:T],
                                       moving=lanes.mv[0:T, ln, mv, g * d:(g + 1) * d], accumulate=(g > 0))
                acc = acc_row.ap([[NT * 2 * d, T], [1, 2 * d]], offset=0, scalar_offset=c, indirect_dim=1)
                nisa.tensor_tensor(dst=acc, data1=acc, data2=dkv, op=nl.add)

        _row_loop(kv_idx, kv_val, kv_n, b, S, NLb, f32, body_kv, unroll, dma)
        if out_f32:  # fp32 outputs: scale in place, store straight from the accumulator (no staging tiles; SBUF)
            nisa.tensor_scalar(dst=acc_row[0:T, 0:NT, d:2 * d], data=acc_row[0:T, 0:NT, d:2 * d], op0=nl.multiply,
                               operand0=SCALE)
            rk, rv = acc_row[0:T, 0:NT, d:2 * d], acc_row[0:T, 0:NT, 0:d]
        else:
            rk = nl.ndarray((T, NT, d), dtype=odt, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rk, data=acc_row[0:T, 0:NT, d:2 * d], op0=nl.multiply, operand0=SCALE)
            rv = nl.ndarray((T, NT, d), dtype=odt, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rv, src=acc_row[0:T, 0:NT, 0:d])
        _dcopy(dk_buf.ap([[Hkv * d, T], [T * Hkv * d, NT], [1, d]], offset=(b * NT * T * Hkv + hk) * d), rk, dma)
        _dcopy(dv_buf.ap([[Hkv * d, T], [T * Hkv * d, NT], [1, d]], offset=(b * NT * T * Hkv + hk) * d), rv, dma)

        # ---- dQ lane loop: lanes = query tiles a, steps = key tiles c ----
        _zero_rows(acc_row, NT, 2 * d)

        def body_q(it, idx_sb, val_sb):
            e_sb = _iteration_entries(idx_sb, it, S, NLf)
            ac = [(_entry(e_sb, ln, 0), _entry(e_sb, ln, 1)) for ln in range(NLf)]
            for ln, (a, c) in enumerate(ac):  # phase A
                _stage(ln, lanes, cols, qdT, kvT, a, c, NT, QW2, KW, eng)
            for ln, (a, c) in enumerate(ac):
                if stream:
                    src = k_r.ap([[NT * d, T], [1, d]], offset=0, scalar_offset=c, indirect_dim=1)
                else:
                    src = kv_r.ap([[2 * NT * d, T], [1, d]], offset=0, scalar_offset=c, indirect_dim=2)
                nisa.tensor_copy(dst=lanes.mv[0:T, ln, 0, 0:d], src=src, engine=eng[3])
            _bounds(lanes, ri, val_sb, it, S, NLf, f32)
            for ln in range(NLf):  # phase B, and dS^T
                _p_ds(ln, lanes, G, DC, f32, neg_control, gdt)
                for g in range(G):
                    dsT_ps = nl.ndarray((T, T), dtype=gdt, buffer=nl.psum)
                    nisa.nc_transpose(dst=dsT_ps, data=lanes.ds_g[0:T, ln, g, 0:T])
                    nisa.tensor_copy(dst=lanes.dsT[0:T, ln, g, 0:T], src=dsT_ps, engine=nisa.engine.scalar)
            for ln, (a, c) in enumerate(ac):  # phase C
                dq_ps = nl.ndarray((T, G * d), dtype=f32, buffer=nl.psum)
                for g in range(G):
                    nisa.nc_matmul(dst=dq_ps[0:T, g * d:(g + 1) * d], stationary=lanes.dsT[0:T, ln, g, 0:T],
                                   moving=lanes.mv[0:T, ln, 0, 0:d], accumulate=False)
                acc = acc_row.ap([[NT * G * d, T], [1, G * d]], offset=0, scalar_offset=a, indirect_dim=1)
                nisa.tensor_tensor(dst=acc, data1=acc, data2=dq_ps, op=nl.add)

        _row_loop(fq_idx, fq_val, fq_n, b, S, NLf, f32, body_q, unroll, dma)
        if out_f32:
            nisa.tensor_scalar(dst=acc_row, data=acc_row, op0=nl.multiply, operand0=SCALE)
            rq = acc_row
        else:
            rq = nl.ndarray((T, NT, G * d), dtype=odt, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rq, data=acc_row, op0=nl.multiply, operand0=SCALE)
        _dcopy(dq_buf.ap([[Hq * d, T], [T * Hq * d, NT], [1, G * d]], offset=(b * NT * T * Hq + G * hk) * d), rq, dma)
    return dq_buf, dk_buf, dv_buf, D_buf



# The new NKI compile flow (linear-scan allocation and NKI's own ASAP scheduling before the rest of compilation) was
# faster than the default flow, outputs bitwise equal. element_widening runs the bit-exact bf16 staging copies on
# 4-byte elements.
BWD_COMPILE_CONFIG = CompileConfig(allocation=Allocation.LINEAR, scheduling=True, element_widening=True)
_bwd = nki.jit(_bwd_impl, compile_config=BWD_COMPILE_CONFIG)


# ---------------------------------------------------------------------------------------------------------------------
# trainer integration (--attn_bwd varlen)

KERNEL_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this file as imported (the marker)


def _dtype_name(dtype):
    return str(dtype).replace("torch.", "")


class BoundsMask:
    """The backward's mask of one layer type and micro-batch: key j is allowed for query i iff lo(i) <= j <= i (module
    docstring, "rule"). Built from a CPU segment-id tensor [B, L] (kept as `src`; the constructor raises unless every
    segment id of a row is one contiguous run). The device tables at the lane counts the kernels of `dtype` are
    compiled with (LANES) are built eagerly here, as CPU tensors; for a dtype without a device kernel (float64) none
    are built. .to(device) moves them (the one upload per micro-batch); device_tables(device) only reads them."""

    def __init__(self, segment_ids, window, dtype, layer_type):
        if not isinstance(segment_ids, torch.Tensor) or segment_ids.dim() != 2 or segment_ids.device.type != "cpu":
            raise ValueError("BoundsMask needs the CPU segment ids [B, L] of the micro-batch")
        if window is not None and not (isinstance(window, int) and window >= 1):
            raise ValueError(f"BoundsMask: sliding window {window!r}")
        seg = segment_ids.numpy()
        self.src = segment_ids
        self.B, self.L = seg.shape
        self.NT = n_tiles(self.L)
        self.S = self.NT * (self.NT + 1) // 2
        self.window = window
        self.dtype = dtype
        self.layer_type = layer_type
        self._starts = run_starts(seg)
        self._lazy = {}
        lanes = LANES.get(_dtype_name(dtype))
        self.nl = None if lanes is None else (lanes["NL_f"], lanes["NL_b"])
        self._dev = None
        if self.nl is not None:
            t = build_tables(seg, window, *self.nl)
            self._dev = {k: torch.from_numpy(t[k]) for k in TABLE_FIELDS}

    def to(self, device):
        """A BoundsMask with the eager tables on `device` (src stays the CPU tensor); without tables: self."""
        if self._dev is None:
            return self
        new = object.__new__(BoundsMask)
        new.__dict__.update(self.__dict__)
        new._dev = {k: v.to(device) for k, v in self._dev.items()}
        return new

    def device_tables(self, device):
        """The eagerly built tables on `device`, as the kernel call reads them; never builds or uploads."""
        if self._dev is None:
            raise RuntimeError(f"BoundsMask: no tables were built eagerly for dtype {self.dtype}")
        on = {str(v.device) for v in self._dev.values()}
        if on != {str(device)}:
            raise RuntimeError(f"BoundsMask: tables on {sorted(on)}, the query on {device}")
        return self._dev

    def tables(self, NL_f, NL_b):
        """numpy tables at any lane counts (tests, CPU checks; built lazily and kept). The device path never calls it."""
        key = (NL_f, NL_b)
        if key not in self._lazy:
            self._lazy[key] = build_tables(self.src.numpy(), self.window, NL_f, NL_b)
        return self._lazy[key]

    def lo(self):
        """[B, L] int64: lo(i), the lowest key query i attends (start of its run, raised to i - window + 1)."""
        if not self.window:
            return self._starts
        return np.maximum(self._starts, np.arange(self.L) - self.window + 1)

    def dense(self):
        """[B, 1, L, L] bool, True = attend: lo(i) <= j <= i (= trainer.data.attention_masks for contiguous runs)."""
        lo = torch.from_numpy(self.lo())
        j = torch.arange(self.L)
        return ((j[None, None, :] >= lo[:, :, None]) & (j[None, None, :] <= j[None, :, None]))[:, None]


def build_bounds(segment_ids, sliding_window, dtype):
    """trainer.data.attention_masks in the BoundsMask form: {"full_attention": .., "sliding_attention": ..} (the
    sliding entry only with a window), tables at the compiled lane counts of `dtype` built eagerly (on the training
    path in the prefetch thread with --prefetch_batch 1)."""
    out = {"full_attention": BoundsMask(segment_ids, None, dtype, "full_attention")}
    if sliding_window is not None:
        out["sliding_attention"] = BoundsMask(segment_ids, sliding_window, dtype, "sliding_attention")
    return out


@dataclass
class MaskPair:
    """One layer type's masks for --attn_bwd varlen: fwd = the QSplitMask of the SDPA forward halves, bwd = the
    BoundsMask of the kernel backward, built from the same segment ids (mask_pairs)."""
    fwd: object  # trainer.data.QSplitMask
    bwd: BoundsMask

    @property
    def shape(self):
        """[B, 1, L, L] of the dense mask it stands for."""
        return self.fwd.shape

    def to(self, device) -> "MaskPair":
        return MaskPair(self.fwd.to(device), self.bwd.to(device))


def mask_pairs(qsplit, bounds, segment_ids):
    """{layer type: MaskPair(qsplit[t], bounds[t] on the QSplitMask's device)}. Raises unless both dicts hold the same
    layer types, each BoundsMask is of its layer type (window None on full, a window on sliding layers), the two parts
    have the same B and L, and every BoundsMask was built from `segment_ids` (the CPU tensor object the QSplitMasks
    were built from, or its device copy was)."""
    from .data import QSplitMask

    if set(qsplit) != set(bounds):
        raise ValueError(f"mask_pairs: layer types {sorted(qsplit)} (forward) vs {sorted(bounds)} (backward)")
    out = {}
    for lt, qm in qsplit.items():
        bm = bounds[lt]
        if not isinstance(qm, QSplitMask) or not isinstance(bm, BoundsMask):
            raise TypeError(f"mask_pairs: {lt}: {type(qm).__name__} / {type(bm).__name__}")
        if bm.layer_type != lt or (lt == "full_attention") != (bm.window is None):
            raise ValueError(f"mask_pairs: {lt} got the BoundsMask of {bm.layer_type} (window {bm.window})")
        if tuple(qm.shape) != (bm.B, 1, bm.L, bm.L):
            raise ValueError(f"mask_pairs: {lt}: forward mask {tuple(qm.shape)}, backward B {bm.B} L {bm.L}")
        if bm.src is not segment_ids:
            raise ValueError(f"mask_pairs: {lt}: the BoundsMask was built from another segment-id tensor")
        out[lt] = MaskPair(qm, bm.to(qm.lo.device))
    return out


# ---- the varlen path: SDPA forward (the two query halves), kernel backward from the full-row pair ----

def qsplit_fwd(q, k, v, qmask, scale, n_rep):
    """The forward of sdpa_qsplit with the recompute cache, op for op (trainer.attention: per query half repeat_kv of
    the key / value slice, _sdpa_fwd with the half's additive mask, transpose(1, 2).contiguous(); torch.cat along L).
    Returns out [B, L, Hq, d] and the two halves' lse [B, Hq, rows]."""
    from transformers.integrations.sdpa_attention import repeat_kv

    from . import attention as A

    s = q.shape[2] // 2
    outs, lses = [], []
    for qh, kh, vh, bias in ((q[:, :, :s], k[:, :, :s], v[:, :, :s], qmask.lo), (q[:, :, s:], k, v, qmask.hi)):
        if n_rep > 1:
            kh, vh = repeat_kv(kh, n_rep), repeat_kv(vh, n_rep)
        o, lse, _ = A._sdpa_fwd(qh, kh, vh, bias, scale)
        outs.append(o.transpose(1, 2).contiguous())
        lses.append(lse)
    return torch.cat(outs, dim=1), lses[0], lses[1]


def _persist_pair(bufs, out, lse_lo, lse_hi):
    """Copy the forward output and the two halves' lse into the module's persistent full-row slot (allocated once per
    shape and dtype, as trainer.attention._persist): out_c [B, L, Hq, d] and lse_c [Hq, B, L] with
    lse_c[:, :, :s] = lse_lo.permute(1, 0, 2), lse_c[:, :, s:] = lse_hi.permute(1, 0, 2), in the op's lse dtype."""
    B, L, Hq, _ = out.shape
    s = lse_lo.shape[2]
    if not bufs:
        bufs.append(None)
    cur = bufs[0]
    if cur is None or any((c.shape, c.dtype, c.device) != (shp, dt, out.device) for c, shp, dt in
                          zip(cur, (out.shape, torch.Size((Hq, B, L))), (out.dtype, lse_lo.dtype))):
        cur = bufs[0] = (torch.empty(out.shape, dtype=out.dtype, device=out.device),
                         torch.empty((Hq, B, L), dtype=lse_lo.dtype, device=out.device))
    out_c, lse_c = cur
    out_c.copy_(out)
    lse_c[:, :, :s].copy_(lse_lo.permute(1, 0, 2))
    lse_c[:, :, s:].copy_(lse_hi.permute(1, 0, 2))
    return out_c, lse_c


def reference_bwd(q, k, v, g, out_c, lse_c, bounds, scale):
    """CPU reference of the kernel backward (any L), the same math from the persisted full-row pair, query tile by
    query tile (tile a = rows 128 a .. 128 a + 127 of out_c / lse_c): P = exp(scale S - lse) on bounds.dense(),
    D = rowsum(dout * out), dS = P (dP - D), dq = scale dS K, dk = scale dS^T Q and dv = P^T dO with the GQA head
    pair summed; in float64 for float64 inputs, else float32; returned in the input dtype."""
    B, Hq, L, d = q.shape
    Hkv = k.shape[1]
    rep = Hq // Hkv
    wdt = torch.float64 if q.dtype == torch.float64 else torch.float32
    qw = q.to(wdt)
    kr, vr = k.to(wdt).repeat_interleave(rep, dim=1), v.to(wdt).repeat_interleave(rep, dim=1)
    dout = g.to(wdt).transpose(1, 2)
    o = out_c.to(wdt).transpose(1, 2)
    lse = lse_c.reshape(Hq, B, L).permute(1, 0, 2).to(wdt)
    mask = bounds.dense()
    dq = torch.empty_like(qw)
    dk = torch.zeros_like(kr)
    dv = torch.zeros_like(vr)
    zero = torch.zeros((), dtype=wdt)
    for r0 in range(0, L, T):
        r1 = min(r0 + T, L)
        s = torch.matmul(qw[:, :, r0:r1], kr.transpose(-1, -2)) * scale
        p = torch.where(mask[:, :, r0:r1], torch.exp(s - lse[:, :, r0:r1, None]), zero)
        D = (dout[:, :, r0:r1] * o[:, :, r0:r1]).sum(-1, keepdim=True)
        ds = p * (torch.matmul(dout[:, :, r0:r1], vr.transpose(-1, -2)) - D)
        dq[:, :, r0:r1] = torch.matmul(ds, kr) * scale
        dk += torch.matmul(ds.transpose(-1, -2), qw[:, :, r0:r1]) * scale
        dv += torch.matmul(p.transpose(-1, -2), dout[:, :, r0:r1])
    dk = dk.view(B, Hkv, rep, L, d).sum(2)
    dv = dv.view(B, Hkv, rep, L, d).sum(2)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


def lnc():
    """Logical cores per program grid (NEURON_LOGICAL_NC_CONFIG, 2 on the trainer's configuration)."""
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


def check_device_args(q, k, v, g, out_c, lse_c, bounds, scale):
    """The device path's argument checks (ValueError before any kernel call; also callable on CPU tensors): q
    [B, Hq, L, d], k / v [B, Hkv, L, d], dout g [B, L, Hq, d] contiguous, the full-row pair out_c [B, L, Hq, d] and
    lse_c [Hq, B, L] float32, one dtype in {bf16, fp32}, d 256, Hq = 2 Hkv, Hkv = LNC, L = 128 n <= 2,048, scale 1/16,
    a BoundsMask of the same B and L with the tables of the dtype's kernels."""
    if not (q.dtype == k.dtype == v.dtype == g.dtype == out_c.dtype) or q.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"varlen backward: dtypes q {q.dtype} k {k.dtype} v {v.dtype} dout {g.dtype} out {out_c.dtype}")
    if lse_c.dtype != torch.float32:
        raise ValueError(f"varlen backward: persisted lse is {lse_c.dtype}, the kernels read float32")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("varlen backward: q, k, v must be 4-D [B, H, L, d]")
    B, Hq, L, d = q.shape
    Hkv = k.shape[1]
    if tuple(k.shape) != (B, Hkv, L, d) or tuple(v.shape) != tuple(k.shape):
        raise ValueError(f"varlen backward: q {tuple(q.shape)} k {tuple(k.shape)} v {tuple(v.shape)}")
    if d != HEAD_DIM or Hq != 2 * Hkv or Hkv != lnc():
        raise ValueError(f"varlen backward: head_dim {d} (256), Hq {Hq} = 2 x Hkv {Hkv}, Hkv = LNC {lnc()} required")
    if L % T or not T <= L <= 16 * T:
        raise ValueError(f"varlen backward: L {L} must be a multiple of 128 in [128, 2048]")
    if scale != SCALE:
        raise ValueError(f"varlen backward: scaling {scale!r}, the kernels' compile-time scale is {SCALE}")
    for name, x, shp in (("dout", g, (B, L, Hq, d)), ("out", out_c, (B, L, Hq, d)), ("lse", lse_c, (Hq, B, L))):
        if tuple(x.shape) != shp or not x.is_contiguous():
            raise ValueError(f"varlen backward: {name} {tuple(x.shape)} (contiguous {x.is_contiguous()}), want {shp}")
    want = LANES[_dtype_name(q.dtype)]
    if not isinstance(bounds, BoundsMask) or (bounds.B, bounds.L) != (B, L) or bounds.nl != (want["NL_f"],
                                                                                              want["NL_b"]):
        raise ValueError(f"varlen backward: mask {type(bounds).__name__} B {getattr(bounds, 'B', None)} L "
                         f"{getattr(bounds, 'L', None)} lanes {getattr(bounds, 'nl', None)} for q B {B} L {L} "
                         f"{q.dtype} (lanes {want})")


_RIDX = {}
_MARKED = set()


def _say(line):
    """One line to stdout in a single write (with unbuffered stdout, print writes the text and the newline separately,
    so the lines of 64 ranks could run together in the shared log)."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _mark(kind, text):
    """Print a [varlen_bwd] marker once per process and kind."""
    if kind not in _MARKED:
        _MARKED.add(kind)
        _say(f"[varlen_bwd] {text}")


def kernel_bwd(q, k, v, g, out_c, lse_c, bounds, scale):
    """The kernel backward on the device: dq [B, Hq, L, d], dk, dv [B, Hkv, L, d] (views of the kernels' prefix
    tiles, in the input dtype) from the full-row pair."""
    g = g.contiguous()
    check_device_args(q, k, v, g, out_c, lse_c, bounds, scale)
    if q.device.type != "neuron":
        raise ValueError(f"varlen backward kernels run on the neuron device, got {q.device}")
    tabs = bounds.device_tables(q.device)
    B, Hq, L, d = q.shape
    Hkv = k.shape[1]
    NT = L // T
    x5 = []
    for x in (q, k, v):
        xt = x.transpose(1, 2)
        if not xt.is_contiguous():
            _mark_copy(x)
        x5.append(xt.contiguous().view(B, NT, T, x.shape[1], d))
    ridx = _RIDX.get(str(q.device))
    if ridx is None:
        ridx = _RIDX[str(q.device)] = torch.arange(T, dtype=torch.float32).view(T, 1).to(q.device)
    dq_b, dk_b, dv_b, _ = _bwd[Hkv](x5[0], x5[1], x5[2], g.view(B, NT, T, Hq, d), out_c.view(B * NT, T, Hq, d),
                                    lse_c.view(Hq, B * NT, T), tabs["lo_q"], tabs["kv_idx"], tabs["kv_val"],
                                    tabs["kv_n"], tabs["fq_idx"], tabs["fq_val"], tabs["fq_n"], ridx)
    _mark("kernel", f"kernel backward ran: rank={os.environ.get('RANK', '0')} kernel_source_sha256="
                    f"{KERNEL_SOURCE_SHA256} B={B} L={L} dtype={q.dtype} NL_f={bounds.nl[0]} NL_b={bounds.nl[1]}")
    n = B * NT
    return (dq_b[:n].view(B, L, Hq, d).transpose(1, 2), dk_b[:n].view(B, L, Hkv, d).transpose(1, 2),
            dv_b[:n].view(B, L, Hkv, d).transpose(1, 2))


_COPIED = set()


def _mark_copy(x):
    """Log once per process and shape that the glue copied an input (never on the training path)."""
    key = tuple(x.shape)
    if key not in _COPIED:
        _COPIED.add(key)
        _say(f"varlen_attn: rank {os.environ.get('RANK', '0')} copies a {tuple(x.shape)} input to [B, L, H, d] "
             f"(not contiguous in that layout)")


class _SdpaFwdVarlenBwd(torch.autograd.Function):
    """One layer's attention call on the varlen path: the forward is the default sdpa_qsplit forward with
    the recompute cache (qsplit_fwd, op for op); it persists one full-row pair (out_c, lse_c) in the module's
    persistent slot and pushes it onto `fifo`; the activation-checkpoint recompute (inside the backward graph task)
    pops it and returns out_c without running SDPA. The backward (on the original forward's node) runs the NKI
    backward kernels from the pair and the pair's BoundsMask (device) or reference_bwd (CPU)."""

    @staticmethod
    def forward(ctx, q, k, v, pair, scale, n_rep, fifo, bufs):
        ctx.save_for_backward(q, k, v)
        if torch._C._current_graph_task_id() != -1:  # checkpoint recompute during backward
            if not fifo:
                raise RuntimeError("attn_recompute_cache: recompute without a cached attention output")
            out_c, lse_c = fifo.pop(0)
            if tuple(out_c.shape) != (q.shape[0], q.shape[2], q.shape[1], v.shape[-1]):
                raise RuntimeError(f"attn_recompute_cache: cached output {tuple(out_c.shape)} for q {tuple(q.shape)}")
            ctx.cache = None  # the backward runs on the original forward's node, which holds the cache
            return out_c.detach()  # a new alias of the persisted output
        out, lse_lo, lse_hi = qsplit_fwd(q, k, v, pair.fwd, scale, n_rep)
        out_c, lse_c = _persist_pair(bufs, out, lse_lo, lse_hi)
        fifo.append((out_c, lse_c))
        ctx.cache = (out_c, lse_c, pair.bwd, scale)
        return out

    @staticmethod
    def backward(ctx, g):
        q, k, v = ctx.saved_tensors
        out_c, lse_c, bounds, scale = ctx.cache
        ctx.cache = None  # free the cache reference now (the graph may stay referenced after backward)
        if q.device.type == "cpu":
            dq, dk, dv = reference_bwd(q, k, v, g, out_c, lse_c, bounds, scale)
            _mark("reference", f"reference backward ran: rank={os.environ.get('RANK', '0')}")
        else:
            dq, dk, dv = kernel_bwd(q, k, v, g, out_c, lse_c, bounds, scale)
        return dq, dk, dv, None, None, None, None, None


def sdpa_qsplit_varlen_forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """The sdpa_qsplit attention with the varlen backward (module.attn_bwd == "varlen", set by build_model): needs a
    MaskPair (mask_pairs) and scaling == 1/16. With the recompute cache, grad enabled and query requiring grad (every
    training forward and its checkpoint recompute) it runs _SdpaFwdVarlenBwd; otherwise (no backward) the default
    sdpa_qsplit forward on the pair's forward part. Returns ([B, L, Hq, d], None) as HF expects."""
    from . import attention as A

    if not isinstance(attention_mask, MaskPair):
        raise TypeError(f"attn_bwd varlen needs the MaskPair masks of trainer.varlen_attn.mask_pairs, got "
                        f"{type(attention_mask).__name__}")
    if kwargs.get("dropout", 0.0) or kwargs.get("softcap") is not None:
        raise ValueError("attn_bwd varlen: dropout and softcap are not supported")
    if scaling != SCALE:
        raise ValueError(f"attn_bwd varlen: scaling {scaling!r}, the backward kernels' compile-time scale is {SCALE}")
    B, _, L, _ = query.shape
    bm, qm = attention_mask.bwd, attention_mask.fwd
    if (bm.B, bm.L) != (B, L) or tuple(qm.shape) != (B, 1, L, L):
        raise ValueError(f"attn_bwd varlen: masks {tuple(qm.shape)} / B {bm.B} L {bm.L} for queries [{B}, {L}]")
    if not (getattr(module, "attn_recompute_cache", False) and torch.is_grad_enabled() and query.requires_grad):
        return A._sdpa_qsplit(module, query, key, value, qm, scaling=scaling, **kwargs)
    s = L // 2
    if s == 0 or key.shape[2] != L:
        raise ValueError(f"sdpa_qsplit expects self-attention over one length, got q {L}, k {key.shape[2]}")
    if qm.lo.shape[-1] != s or qm.lo.dtype != query.dtype:
        raise ValueError(f"QSplitMask halves {tuple(qm.lo.shape)} {qm.lo.dtype} for queries {L} {query.dtype}")
    out = _SdpaFwdVarlenBwd.apply(query, key, value, attention_mask, scaling, getattr(module, "num_key_value_groups", 1),
                                  module._attn_cache, module._attn_bufs)
    return out, None
