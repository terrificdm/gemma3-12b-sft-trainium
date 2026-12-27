"""Training data: per-sample exports, pre-packed datasets, fixed-length padded batches, packs and attention masks.

Export format (one JSON object per line, in training order):
    {"idx": int, "input_ids": [int, ...], "labels": [int, ...]}
`labels` has the same length as `input_ids` and is -100 where a token is not supervised (HF convention: the label at
position t is the token the model should predict at position t, so the loss compares logits[t - 1] with labels[t]).

Every batch row is described by a segment id per token. A segment is one sample, or the padding after the samples.
Attention is allowed from query i to key j only when both are in the same segment and j <= i; sliding-window layers
also need i - j < window (the HF Gemma 3 rule `kv_idx > q_idx - sliding_window`). Position ids restart at 0 in
every segment.

`PackedDataset` reads pre-packed rows (written by scripts/prepare_data.py) instead of packing an export;
`ExportRows` gives export rows (one sample per row, or `pack_samples`) the same interface, so the training loop treats
both alike.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

IGNORE = -100


@dataclass
class Sample:
    idx: int
    input_ids: list[int]
    labels: list[int]
    sid: str | None = None  # sample ID of a pre-packed dataset (e.g. "unpc-12345-enzh"); None for an export

    @property
    def n_supervised(self) -> int:
        """Tokens that enter the loss: labels[1:] != -100 (labels[0] has no preceding position to predict it)."""
        return sum(1 for y in self.labels[1:] if y != IGNORE)


def load_export(path: str | Path) -> list[Sample]:
    samples = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            ids, labels = row["input_ids"], row["labels"]
            if len(ids) != len(labels) or not ids:
                raise ValueError(f"{path}:{line_no}: input_ids and labels must be non-empty and the same length")
            if row["idx"] in seen:
                raise ValueError(f"{path}:{line_no}: duplicate idx {row['idx']}")
            seen.add(row["idx"])
            samples.append(Sample(int(row["idx"]), [int(t) for t in ids], [int(t) for t in labels]))
    if not samples:
        raise ValueError(f"{path}: no samples")
    return samples


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Batch:
    input_ids: torch.Tensor      # [B, L] long
    position_ids: torch.Tensor   # [B, L] long
    segment_ids: torch.Tensor    # [B, L] long; one id per sample, padding gets its own id
    shift_labels: torch.Tensor   # [B, L] long; shift_labels[t] = labels[t + 1], -100 at the last position
    loss_weights: torch.Tensor   # [B, L] float64; weight of the token predicted at position t (0 where ignored)

    def to(self, device) -> "Batch":
        return Batch(*(getattr(self, k).to(device) for k in self.__dataclass_fields__))


def _rows_to_batch(rows: list[list[tuple[Sample, float]]], seq_len: int, pad_id: int, isolate: bool) -> Batch:
    """rows: per batch row, the samples placed back to back and the per-token loss weight of each sample."""
    B = len(rows)
    ids = torch.full((B, seq_len), pad_id, dtype=torch.long)
    pos = torch.zeros((B, seq_len), dtype=torch.long)
    seg = torch.zeros((B, seq_len), dtype=torch.long)
    shift = torch.full((B, seq_len), IGNORE, dtype=torch.long)
    wts = torch.zeros((B, seq_len), dtype=torch.float64)
    for b, row in enumerate(rows):
        start = 0
        for s, (sample, w) in enumerate(row):
            n = len(sample.input_ids)
            end = start + n
            if end > seq_len:
                raise ValueError(f"sample idx {sample.idx} ({n} tokens) does not fit in row of {seq_len}")
            ids[b, start:end] = torch.tensor(sample.input_ids)
            pos[b, start:end] = torch.arange(n)
            seg[b, start:end] = s
            y = torch.tensor(sample.labels[1:] + [IGNORE])  # the last token of a sample predicts nothing
            shift[b, start:end] = y
            wts[b, start:end] = torch.where(y != IGNORE, torch.tensor(w, dtype=torch.float64), 0.0)
            start = end
        if start < seq_len:  # trailing padding: its own segment, positions from 0, no loss
            seg[b, start:] = len(row)
            pos[b, start:] = torch.arange(seq_len - start)
        if not isolate:  # control for the isolation test: plain causal attention over the row, positions 0..L-1
            seg[b] = 0
            pos[b] = torch.arange(seq_len)
    return Batch(ids, pos, seg, shift, wts)


def padded_batch(samples: list[Sample], weights: list[float], seq_len: int, pad_id: int) -> Batch:
    """One sample per row, right-padded to seq_len."""
    return _rows_to_batch([[(s, w)] for s, w in zip(samples, weights)], seq_len, pad_id, isolate=True)


def rows_batch(rows: list[list[tuple[Sample, float]]], seq_len: int, pad_id: int) -> Batch:
    """Training batch: per row, (sample, per-token loss weight) pairs back to back, isolated, padded to seq_len."""
    return _rows_to_batch(rows, seq_len, pad_id, isolate=True)


def pack_samples(samples: list[Sample], pack_len: int) -> list[list[Sample]]:
    """Greedy packing in the given order: a new pack starts when the next sample does not fit. Order is kept."""
    packs, cur, used = [], [], 0
    for s in samples:
        n = len(s.input_ids)
        if n > pack_len:
            raise ValueError(f"sample idx {s.idx} ({n} tokens) longer than pack_len {pack_len}")
        if used + n > pack_len:
            packs.append(cur)
            cur, used = [], 0
        cur.append(s)
        used += n
    if cur:
        packs.append(cur)
    return packs


def packed_batch(packs: list[list[Sample]], weight: float, pack_len: int, pad_id: int, isolate: bool = True) -> Batch:
    return _rows_to_batch([[(s, weight) for s in p] for p in packs], pack_len, pad_id, isolate=isolate)


def attention_masks(segment_ids: torch.Tensor, sliding_window: int | None, dtype: torch.dtype = torch.bool):
    """Explicit 4D masks [B, 1, L, L] for HF Gemma 3: {"full_attention": ..., "sliding_attention": ...}.

    dtype=torch.bool: True = attend (for SDPA). A floating dtype gives an additive mask (0 / most negative value),
    which is what the HF `eager` attention expects.
    """
    L = segment_ids.shape[-1]
    i = torch.arange(L, device=segment_ids.device).view(L, 1)
    j = torch.arange(L, device=segment_ids.device).view(1, L)
    same = segment_ids[:, None, :, None] == segment_ids[:, None, None, :]
    full = same & (j <= i)
    masks = {"full_attention": full}
    if sliding_window is not None:
        masks["sliding_attention"] = full & ((i - j) < sliding_window)
    if dtype != torch.bool:
        neg = torch.finfo(dtype).min
        masks = {k: torch.zeros(m.shape, dtype=dtype).masked_fill(~m, neg) for k, m in masks.items()}
    return masks


@dataclass
class QSplitMask:
    """--masks_on_device: one layer type's mask in the form the sdpa_qsplit attention passes to the SDPA op, built
    once per micro-batch: the additive mask (0 = attend, -inf = masked, in the compute dtype; the conversion
    F.scaled_dot_product_attention applies to a bool mask) of the two query halves, contiguous:
    lo [B, 1, s, s] (queries [0, s) against keys [0, s)) and hi [B, 1, L - s, L], s = L // 2."""
    lo: torch.Tensor
    hi: torch.Tensor

    @property
    def shape(self):
        """[B, 1, L, L] of the dense mask it stands for."""
        B, _, s, _ = self.lo.shape
        return torch.Size((B, 1, s + self.hi.shape[2], self.hi.shape[3]))

    def to(self, device) -> "QSplitMask":
        return QSplitMask(self.lo.to(device), self.hi.to(device))


def qsplit_bias_masks(segment_ids: torch.Tensor, sliding_window: int | None, dtype: torch.dtype):
    """attention_masks in the QSplitMask form, built on segment_ids.device: {"full_attention": QSplitMask, ...}."""
    L = segment_ids.shape[-1]
    s = L // 2
    out = {}
    for k, m in attention_masks(segment_ids, sliding_window).items():
        zero = torch.zeros((), dtype=dtype, device=m.device)
        neg = torch.full((), float("-inf"), dtype=dtype, device=m.device)
        out[k] = QSplitMask(torch.where(m[:, :, :s, :s], zero, neg).contiguous(),
                            torch.where(m[:, :, s:, :], zero, neg).contiguous())
    return out


@dataclass
class LossRows:
    """--loss_supervised_only: per TP rank r (its contiguous 1/tp slice of the flattened micro-batch) a permutation of
    its local positions, supervised ones first (ascending), then the others (ascending); `inv` its inverse; `n_chunks`
    = loss chunks needed to cover the supervised positions of the fullest TP rank (at least 1)."""
    perm: torch.Tensor  # [tp, n] long
    inv: torch.Tensor   # [tp, n] long
    n_chunks: int

    def to(self, device) -> "LossRows":
        return LossRows(self.perm.to(device), self.inv.to(device), self.n_chunks)


def supervised_rows(shift_labels: torch.Tensor, tp: int, chunk: int) -> LossRows:
    """LossRows of a micro-batch's shift_labels [B, L] (CPU). Every shape stays fixed (a full permutation), so the
    loss chunks keep their size; only the number of chunks run depends on the data."""
    y = shift_labels.reshape(tp, -1)
    n = y.shape[1]
    sup = y != IGNORE
    perm = torch.argsort((~sup).to(torch.int8), dim=1, stable=True)
    inv = torch.argsort(perm, dim=1)
    n_chunks = max(1, max(-(-int(c) // chunk) for c in sup.sum(dim=1)))
    return LossRows(perm, inv, min(n_chunks, -(-n // chunk)))


def step_loss_weights(step_samples: list[Sample], mode: str) -> list[float]:
    """Per-token loss weight of each sample so that sum(weight * token_loss) over the step is the step loss.

    token:  mean over all supervised tokens of the step (every token weighs 1 / N_step).
    sample: mean over samples of each sample's mean token loss (1 / (n_s * S), S = samples with n_s > 0).
    """
    return loss_weights_from_counts([s.n_supervised for s in step_samples], mode)


def loss_weights_from_counts(counts: list[int], mode: str) -> list[float]:
    """step_loss_weights from the supervised-token count of every sample of the step (same order)."""
    if mode == "token":
        n = sum(counts)
        if n == 0:
            raise ValueError("step has no supervised tokens")
        return [1.0 / n] * len(counts)
    if mode == "sample":
        S = sum(1 for c in counts if c > 0)
        if S == 0:
            raise ValueError("step has no supervised tokens")
        return [1.0 / (c * S) if c > 0 else 0.0 for c in counts]
    raise ValueError(f"unknown loss normalization {mode}")


class ExportRows:
    """Export rows held in memory: one export sample per row, or packs from `pack_samples` (--pack_len)."""

    def __init__(self, units: list[list[Sample]]):
        self.units = units

    def __len__(self) -> int:
        return len(self.units)

    def samples(self, r: int) -> list[Sample]:
        return self.units[r]

    def supervised_counts(self, rows) -> list[list[int]]:
        return [[s.n_supervised for s in self.units[r]] for r in rows]

    def lengths(self, r: int) -> list[int]:
        return [len(s.input_ids) for s in self.units[r]]

    def first(self, r: int) -> tuple[int, str | None]:
        s = self.units[r][0]
        return s.idx, s.sid


class PackedDataset:
    """Pre-packed rows on disk, read in row order (row r = line r of packs.jsonl = global pack order).

    Directory layout: int32 .npy arrays [n_packs, pack_len] `input_ids`, `labels`
    (unshifted, HF convention, -100 = ignored), `position_ids` (0 at every sample's first token), `segment_ids`
    (1..k per sample in the pack, 0 = padding); `packs.jsonl` (per pack: sample `ids`, `export_idx`, `starts`,
    `lengths`, `n_tokens`, `n_supervised`); `meta.json` (`pad_id`, ...); `SHA256SUMS` (its sha256 identifies the data).

    `samples(r)` rebuilds the pack's samples from the arrays and checks them against packs.jsonl, position_ids and
    segment_ids; the trainer then builds every row exactly as for `pack_samples` packs (`rows_batch`): the padding becomes its
    own segment, so no query row is fully masked (it carries no loss and no real token attends to it).
    """

    ARRAYS = ("input_ids", "labels", "position_ids", "segment_ids")

    def __init__(self, path: str | Path):
        d = Path(path)
        self.path = d
        self.meta = json.loads((d / "meta.json").read_text())
        self.arrays = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in self.ARRAYS}
        shapes = {k: a.shape for k, a in self.arrays.items()}
        if len(set(shapes.values())) != 1 or len(shapes["input_ids"]) != 2:
            raise ValueError(f"{d}: arrays must all be [n_packs, pack_len], got {shapes}")
        with open(d / "packs.jsonl", encoding="utf-8") as f:
            self.packs = [json.loads(line) for line in f if line.strip()]
        self.n_packs, self.pack_len = shapes["input_ids"]
        if len(self.packs) != self.n_packs or any(p["pack"] != r for r, p in enumerate(self.packs)):
            raise ValueError(f"{d}: packs.jsonl must have one line per array row, in row order")
        self.pad_id = int(self.meta.get("pad_id", 0))
        self.sha256 = file_sha256(d / "SHA256SUMS")

    def __len__(self) -> int:
        return self.n_packs

    def samples(self, r: int) -> list[Sample]:
        p = self.packs[r]
        ids, lab, pos, seg = (np.asarray(self.arrays[k][r]) for k in self.ARRAYS)
        out, end = [], 0
        for k, (sid, ei, st, n) in enumerate(zip(p["ids"], p["export_idx"], p["starts"], p["lengths"], strict=True)):
            if st != end or n <= 0 or not (seg[st:st + n] == k + 1).all() or not (pos[st:st + n] == np.arange(n)).all():
                raise ValueError(f"{self.path}: pack {r} sample {k} ({sid}): starts/lengths, segment_ids or "
                                 f"position_ids inconsistent")
            out.append(Sample(int(ei), ids[st:st + n].tolist(), lab[st:st + n].tolist(), sid))
            end = st + n
        if (end != p["n_tokens"] or (seg[end:] != 0).any() or (ids[end:] != self.pad_id).any()
                or (lab[end:] != IGNORE).any()):
            raise ValueError(f"{self.path}: pack {r}: padding after {end} tokens inconsistent with packs.jsonl")
        return out

    def supervised_counts(self, rows) -> list[list[int]]:
        """Per pack of `rows` (consecutive), the supervised tokens of each sample after the causal shift
        (labels[1:] != -100 within the sample), read from labels.npy and checked against packs.jsonl n_supervised."""
        rows = list(rows)
        if not rows:
            return []
        lab = np.asarray(self.arrays["labels"][rows[0]:rows[-1] + 1])
        out = []
        for r in rows:
            p = self.packs[r]
            sup = lab[r - rows[0]] != IGNORE
            c = [int(sup[st + 1:st + n].sum()) for st, n in zip(p["starts"], p["lengths"])]
            if sum(c) != p["n_supervised"]:
                raise ValueError(f"{self.path}: pack {r}: {sum(c)} supervised labels vs n_supervised "
                                 f"{p['n_supervised']} in packs.jsonl")
            out.append(c)
        return out

    def lengths(self, r: int) -> list[int]:
        return list(self.packs[r]["lengths"])

    def first(self, r: int) -> tuple[int, str | None]:
        p = self.packs[r]
        return int(p["export_idx"][0]), p["ids"][0]
