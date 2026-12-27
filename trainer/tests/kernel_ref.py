"""Reference builder of the varlen-kernel backward tables (BoundsMask) and their canonical hash, plus the layout
helpers of the kernel tests; numpy only, no torch. test_tables_match_reference requires trainer/varlen_attn.py's
table builder to produce exactly these tables for fixed and random layouts, both bounds and NL 1, 2, 4, 8.

Layout: rows of contiguous runs [[start, length, is_padding], ...] covering [0, L). Each run
is its own segment (the trainer's rule equals the bound rule exactly when every segment id is one contiguous run).
Positions L .. 128 NT - 1 (only when L % 128 != 0; the device path refuses such L) form one more padding run.

  T = 128, NT = ceil(L / 128), S = NT (NT + 1) / 2 table iterations
  lo(i)        start of i's run; on sliding layers max(start, i - window + 1)
  ktab[a]      start(128 a) // 128: the first key tile any row of query tile a needs (from the run starts only, never
               from the window, so full and sliding layers visit the same tiles)
  qtab[c]      the last query tile a >= c with ktab[a] <= c (ktab is non-decreasing)
  items        forward / dQ: query tiles a with n_a = a - ktab[a] + 1 steps c = ktab[a] .. a (ascending)
               dK / dV:      key tiles c with n_c = qtab[c] - c + 1 steps a = c .. qtab[c] (ascending)
  assignment   items sorted by steps descending, ties by ascending tile; each to the lane with the smallest current
               load, ties to the lowest lane; a lane runs its items in assignment order
  n[b]         the largest lane load of row b (the runtime trip count); entries at iterations >= a lane's load are
               dummies (up to S)

Tables (device fields; host-only first / last / valid are not part of the hash):
  lo_q   [B, NT, 128] float32   lo(128 a + r) - 128 a
  fq_idx [B, S, NL_f, 3] int32  (a, c, dst)                 forward and dQ lanes
  fq_val [B, S, NL_f, 4] float32 (keep, negf, dlo, dhi)
  fq_n   [B] int32
  kv_idx [B, S, NL_b, 3] int32  (c, a, dst)                 dK / dV lanes
  kv_val [B, S, NL_b, 4] float32 (keep, 0, dlo, dhi)
  kv_n   [B] int32
  real entry   keep = 0 on the item's first step else 1; negf = -1e30 on the first step else +0.0 (forward / dQ; the
               second kv field is always +0.0); dlo = dhi = 128 (a - c); dst = b NT + a (forward / dQ) or b NT + c
               (dK / dV) on the item's last step, else B NT + lane
  dummy entry  idx (0, 0, B NT + lane), val (0, -1e30, 1e9, 0) (forward / dQ) or (0, 0, 1e9, 0) (dK / dV)

Canonical hash (tables_sha256): sha256 over the device fields in order; per field the ASCII header
"<name>:<numpy dtype str, little-endian>:<shape joined by ','>\\n" followed by the C-contiguous little-endian bytes.
Torch tensors are hashed through .cpu().numpy() (same dtypes).
"""

from __future__ import annotations

import hashlib
from array import array

import numpy as np

T = 128
NEG = np.float32(-1e30)
DUMMY_DLO = np.float32(1e9)
FIELDS = ("lo_q", "fq_idx", "fq_val", "fq_n", "kv_idx", "kv_val", "kv_n")
DTYPES = {"lo_q": np.float32, "fq_idx": np.int32, "fq_val": np.float32, "fq_n": np.int32, "kv_idx": np.int32,
          "kv_val": np.float32, "kv_n": np.int32}


def n_tiles(L):
    return -(-L // T)


def run_starts(layout_row, L):
    """start of each position's run, positions 0 .. 128 NT - 1 (beyond L: one padding run)."""
    NT = n_tiles(L)
    st = np.empty(NT * T, dtype=np.int64)
    pos = 0
    for start, length, _ in layout_row:
        if start != pos or length < 1:
            raise ValueError(f"layout run {[start, length]} at {pos}: runs must be contiguous and non-empty")
        st[start:start + length] = start
        pos += length
    if pos != L:
        raise ValueError(f"layout covers {pos} != L {L}")
    st[L:] = L
    return st


def lpt(items, NL):
    """items: [(tile, steps)] -> per lane the list of tiles in assignment order (the assignment rule above)."""
    lanes, load = [[] for _ in range(NL)], [0] * NL
    for tile, steps in sorted(items, key=lambda x: (-x[1], x[0])):
        ln = min(range(NL), key=lambda i: (load[i], i))
        lanes[ln].append(tile)
        load[ln] += steps
    return lanes, load


def build_tables(layout, L, window, NL_f, NL_b):
    """The reference tables of one micro-batch (layout = rows of runs) for one bound (window None = full)."""
    B, NT = len(layout), n_tiles(L)
    S = NT * (NT + 1) // 2
    for nl in (NL_f, NL_b):
        if not (isinstance(nl, int) and not isinstance(nl, bool) and nl >= 1):
            raise ValueError(f"NL {nl!r}")
    t = {"lo_q": np.zeros((B, NT, T), np.float32),
         "fq_idx": np.zeros((B, S, NL_f, 3), np.int32), "fq_val": np.zeros((B, S, NL_f, 4), np.float32),
         "fq_n": np.zeros((B,), np.int32),
         "kv_idx": np.zeros((B, S, NL_b, 3), np.int32), "kv_val": np.zeros((B, S, NL_b, 4), np.float32),
         "kv_n": np.zeros((B,), np.int32)}
    pos = np.arange(NT * T)
    for b, row in enumerate(layout):
        st = run_starts(row, L)
        lo = np.maximum(st, pos - window + 1) if window else st
        t["lo_q"][b] = (lo - T * (pos // T)).reshape(NT, T).astype(np.float32)
        ktab = [int(st[T * a]) // T for a in range(NT)]
        qtab = [max(a for a in range(c, NT) if ktab[a] <= c) for c in range(NT)]
        for kind, NL in (("fq", NL_f), ("kv", NL_b)):
            if kind == "fq":
                steps = {a: [(a, c) for c in range(ktab[a], a + 1)] for a in range(NT)}
            else:
                steps = {c: [(a, c) for a in range(c, qtab[c] + 1)] for c in range(NT)}
            lanes, load = lpt([(x, len(s)) for x, s in steps.items()], NL)
            idx, val = t[f"{kind}_idx"][b], t[f"{kind}_val"][b]
            for ln in range(NL):
                seq = [(x, k, k == 0, k == len(steps[x]) - 1) for x in lanes[ln] for k in range(len(steps[x]))]
                for it in range(S):
                    scratch = B * NT + ln
                    if it < len(seq):
                        x, k, first, last = seq[it]
                        a, c = steps[x][k]
                        dst = b * NT + x if last else scratch
                        idx[it, ln] = (a, c, dst) if kind == "fq" else (c, a, dst)
                        d = np.float32(T * (a - c))
                        val[it, ln] = (0.0 if first else 1.0, (NEG if first else 0.0) if kind == "fq" else 0.0, d, d)
                    else:
                        idx[it, ln] = (0, 0, scratch)
                        val[it, ln] = (0.0, NEG if kind == "fq" else 0.0, DUMMY_DLO, 0.0)
            t[f"{kind}_n"][b] = max(load)
    return t


def as_numpy(x):
    """numpy view of a numpy array or a torch tensor (CPU copy), without importing torch."""
    if isinstance(x, np.ndarray):
        return x
    return x.detach().cpu().contiguous().numpy()


def tables_sha256(tables, fields=FIELDS):
    h = hashlib.sha256()
    for name in fields:
        a = np.ascontiguousarray(as_numpy(tables[name]))
        if a.dtype != np.dtype(DTYPES[name]):
            raise ValueError(f"{name}: dtype {a.dtype} != {np.dtype(DTYPES[name])}")
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        h.update(f"{name}:{a.dtype.str}:{','.join(map(str, a.shape))}\n".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def check_tables(t, B, L, NL_f, NL_b):
    """Host checker of the device fields alone (no layout): raises ValueError. Every real tile is the dst of exactly
    one entry of its row; every other dst is the lane's scratch tile; items are consecutive steps from a first step
    (keep 0) to a last step at the diagonal (forward / dQ: c == a; dK / dV: the item's last query tile) addressing the
    real tile; dummies are exact."""
    NT = n_tiles(L)
    S = NT * (NT + 1) // 2
    shapes = {"lo_q": (B, NT, T), "fq_idx": (B, S, NL_f, 3), "fq_val": (B, S, NL_f, 4), "fq_n": (B,),
              "kv_idx": (B, S, NL_b, 3), "kv_val": (B, S, NL_b, 4), "kv_n": (B,)}
    for name, shape in shapes.items():
        a = as_numpy(t[name])
        if a.shape != shape or a.dtype != np.dtype(DTYPES[name]):
            raise ValueError(f"{name}: {a.shape} {a.dtype} != {shape} {np.dtype(DTYPES[name])}")
    for kind, NL in (("fq", NL_f), ("kv", NL_b)):
        idx, val, n = as_numpy(t[f"{kind}_idx"]), as_numpy(t[f"{kind}_val"]), as_numpy(t[f"{kind}_n"])
        for b in range(B):
            if not 0 <= int(n[b]) <= S:
                raise ValueError(f"{kind}_n[{b}] = {n[b]} outside [0, {S}]")
            hits = [0] * NT
            for ln in range(NL):
                scratch = B * NT + ln
                cur = None  # (item tile, previous step's moving tile)
                for it in range(S):
                    x0, x1, dst = (int(v) for v in idx[b, it, ln])
                    keep, f2, dlo, dhi = (np.float32(v) for v in val[b, it, ln])
                    if dlo == DUMMY_DLO:
                        exp2 = NEG if kind == "fq" else np.float32(0.0)
                        if (x0, x1, dst) != (0, 0, scratch) or keep != 0 or f2 != exp2 or dhi != 0 or cur is not None:
                            raise ValueError(f"{kind} row {b} lane {ln} it {it}: malformed dummy or item cut short")
                        continue
                    if it >= int(n[b]):
                        raise ValueError(f"{kind} row {b} lane {ln} it {it}: real entry beyond the trip count")
                    a, c = (x0, x1) if kind == "fq" else (x1, x0)
                    if not (0 <= c <= a < NT) or dlo != np.float32(T * (a - c)) or dhi != dlo:
                        raise ValueError(f"{kind} row {b} lane {ln} it {it}: tiles / bounds ({a}, {c}, {dlo}, {dhi})")
                    item = a if kind == "fq" else c
                    move = c if kind == "fq" else a
                    if keep == 0:
                        if cur is not None or f2 != (NEG if kind == "fq" else 0.0) or (kind == "kv" and a != c):
                            raise ValueError(f"{kind} row {b} lane {ln} it {it}: first step inside an item or a "
                                             f"key-tile item not starting at the diagonal")
                    elif keep != 1 or f2 != 0 or cur is None or cur != (item, move - 1):
                        raise ValueError(f"{kind} row {b} lane {ln} it {it}: step not consecutive in its item")
                    last = (c == a) if kind == "fq" else (dst == b * NT + c)
                    if last:
                        if dst != b * NT + item:
                            raise ValueError(f"{kind} row {b} lane {ln} it {it}: last step dst {dst}")
                        hits[item] += 1
                        cur = None
                    else:
                        if dst != scratch:
                            raise ValueError(f"{kind} row {b} lane {ln} it {it}: non-final dst {dst} != scratch")
                        cur = (item, move)
                if cur is not None:
                    raise ValueError(f"{kind} row {b} lane {ln}: item without a last step")
            if hits != [1] * NT:
                raise ValueError(f"{kind} row {b}: real tiles written {hits} (each exactly once expected)")
    return True


# ---- layouts: rows of contiguous runs [[start, length, is_padding], ...] covering [0, L) ----

def check_layout(rows, L):
    for r, row in enumerate(rows):
        pos = 0
        for run in row:
            if not (isinstance(run, list) and len(run) == 3 and run[0] == pos and isinstance(run[1], int)
                    and not isinstance(run[1], bool) and run[1] >= 1 and isinstance(run[2], bool)):
                raise ValueError(f"row {r}: malformed run {run!r} at {pos}")
            pos += run[1]
        if pos != L:
            raise ValueError(f"row {r}: covers {pos} != L {L}")


def canonical_ids(rows, L):
    """Canonical segment ids as one flat int32 array (row-major)."""
    check_layout(rows, L)
    a = array("i")
    for row in rows:
        for idx, (_, n, _) in enumerate(row):
            a.extend([idx] * n)
    return a
