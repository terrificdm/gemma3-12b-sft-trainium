"""Prepare the training data: a public English-Chinese parallel corpus -> translation SFT samples -> tokens -> packs.

Corpus: the United Nations Parallel Corpus v1.0, English-Chinese, Moses format from OPUS (17.45 M aligned
lines). Source: United Nations; cite Ziemski, Junczys-Dowmunt and Pouliquen, "The United Nations Parallel Corpus v1.0",
LREC 2016. The corpus is provided as is, without warranty (see the LICENSE in the archive).

Steps (run them one by one, or `all`):
  build     download the archive if needed; draw a seeded random sample of line numbers; clean each pair (repair
            GBK mojibake on the Chinese side, unescape HTML entities, fix tokenized apostrophes); filter; drop exact
            duplicates; assign directions alternately (en->zh, zh->en); write the training samples (ShareGPT JSONL)
            and a disjoint held-out set (pairs whose English or Chinese text occurs in the training samples removed).
  tokenize  encode every sample with the Gemma 3 tokenizer and the Gemma 3 chat template; only the response
            (translation + <end_of_turn> + newline) is supervised; overlong samples are truncated with LLaMA-Factory's
            rule. Output: flat token arrays (the same format scripts/llamafactory/tokenize_lf.py writes).
  pack      greedy longest-that-fits packing (LLaMA-Factory's greedy_knapsack, per block of samples) into packs of
            pack_len tokens (capacity pack_len - 1, then right padding), written in the format trainer.data.
            PackedDataset reads.
  compare   check that two token directories are identical (for example this script's and LLaMA-Factory's).

    python scripts/prepare_data.py all --model_dir $MODELS_DIR/gemma-3-12b-pt --out $DATA_DIR

Only the standard library, numpy and the `tokenizers` package are needed (no torch, no device lock).
"""

import argparse
import bisect
import collections
import hashlib
import html
import io
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

OPUS_URL = "https://object.pouta.csc.fi/OPUS-UNPC/v1.0/moses/en-zh.txt.zip"
MEMBERS = {"en": "UNPC.en-zh.en", "zh": "UNPC.en-zh.zh"}
NAMES = {"en": "English", "zh": "Chinese"}
IGNORE = -100

# Gemma 3 chat template (as LLaMA-Factory's "gemma3" template; no system prompt): <bos> is prepended to the prompt.
USER_FMT = "<start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n"
ASSISTANT_FMT = "{content}<end_of_turn>\n"
INSTRUCTION = "Translate the following {src} text into {tgt}.\n\n{text}"

# Chinese text that was GBK-encoded and then read as UTF-16 code points shows up as Hangul syllables, Yi syllables
# and private-use characters; each such character is one GBK byte pair (lead byte = high byte).
MOJIBAKE = re.compile(r"[\uac00-\ud7af\ua000-\ua4cf\ue000-\uf8ff]")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATIN = re.compile(r"[A-Za-z]")
APOSTROPHE = re.compile(r"(\w) ' (s|t|re|ve|ll|d|m)\b")
SPACES = re.compile(r"\s+")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- build

def repair_gbk(s: str):
    """(text, repaired) with mojibake re-decoded as GBK; None when the line cannot be repaired."""
    if len(MOJIBAKE.findall(s)) < 2:
        return s, False
    out = bytearray()
    for ch in s:
        o = ord(ch)
        lo = o & 0xFF
        if o < 0x80:
            out.append(o)
        elif 0x8100 <= o <= 0xFEFF and 0x40 <= lo <= 0xFE and lo != 0x7F:
            out += bytes((o >> 8, lo))
        else:
            return None
    try:
        return out.decode("gbk"), True
    except UnicodeDecodeError:
        return None


def normalize(s: str) -> str:
    s = html.unescape(s)
    s = APOSTROPHE.sub(r"\1'\2", s)
    return SPACES.sub(" ", s).strip()


def clean_pair(en: str, zh: str, stats: collections.Counter):
    r = repair_gbk(zh)
    if r is None:
        stats["drop_unrepairable_mojibake"] += 1
        return None
    zh, repaired = r
    stats["repaired_gbk"] += repaired
    en0, zh0 = en, zh
    en, zh = normalize(en), normalize(zh)
    stats["normalized"] += (en != en0.strip()) or (zh != zh0.strip())
    if not en or not zh:
        stats["drop_empty"] += 1
        return None
    zh_chars = [c for c in zh if not c.isspace()]
    if (len(LATIN.findall(en)) < 3 or CJK.search(en) or MOJIBAKE.search(en) or MOJIBAKE.search(zh)
            or len(CJK.findall(zh)) < 0.3 * len(zh_chars)):
        stats["drop_language"] += 1
        return None
    if len(en) > 1500 or len(zh) > 1000 or not 0.08 <= len(zh) / len(en) <= 1.5:
        stats["drop_length"] += 1
        return None
    return en, zh


def download(dst: Path):
    log(f"downloading {OPUS_URL} -> {dst}")
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(OPUS_URL) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(16 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    tmp.rename(dst)


def read_lines(zf: zipfile.ZipFile, lang: str):
    return io.TextIOWrapper(zf.open(MEMBERS[lang]), encoding="utf-8", newline="\n")


def sample_record(line: int, direction: str, src: str, tgt: str) -> dict:
    s, t = direction.split("-")
    return {"id": f"unpc-{line}-{s}{t}", "line": line, "direction": direction, "system": "",
            "conversations": [{"from": "human", "value": INSTRUCTION.format(src=NAMES[s], tgt=NAMES[t], text=src)},
                              {"from": "gpt", "value": tgt}]}


def cmd_build(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = Path(a.archive) if a.archive else out / "en-zh.txt.zip"
    if not archive.exists():
        download(archive)
    log(f"archive {archive} sha256 {(arch_sha := sha256(archive))}")
    with zipfile.ZipFile(archive) as zf:
        total = sum(1 for _ in read_lines(zf, "en"))
    log(f"{total:,} aligned lines")
    rng = random.Random(a.seed)
    want = 2 * (a.pairs_per_direction + a.heldout_per_direction)
    order = rng.sample(range(1, total + 1), min(total, int(want * 1.3) + 1000))  # 1-based line numbers, random order
    rank = {line: i for i, line in enumerate(order)}
    stats = collections.Counter()
    kept = {}
    with zipfile.ZipFile(archive) as zf:
        for line, (en, zh) in enumerate(zip(read_lines(zf, "en"), read_lines(zf, "zh")), start=1):
            if line in rank:
                pair = clean_pair(en.rstrip("\r\n"), zh.rstrip("\r\n"), stats)
                if pair:
                    kept[line] = pair
    stats["sampled_lines"] = len(order)
    seen, pairs = set(), []
    for line in order:  # random order of the sample
        if line in kept:
            if kept[line] in seen:
                stats["drop_duplicate"] += 1
                continue
            seen.add(kept[line])
            pairs.append((line, *kept[line]))
    n_train = 2 * a.pairs_per_direction
    if len(pairs) < n_train + 2 * a.heldout_per_direction:
        sys.exit(f"only {len(pairs)} clean pairs; lower --pairs_per_direction or raise the sample")
    train, rest = pairs[:n_train], pairs[n_train:]
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        for k, (line, en, zh) in enumerate(train):
            d = "en-zh" if k % 2 == 0 else "zh-en"
            src, tgt = (en, zh) if d == "en-zh" else (zh, en)
            f.write(json.dumps(sample_record(line, d, src, tgt), ensure_ascii=False) + "\n")
    train_en, train_zh = {p[1] for p in train}, {p[2] for p in train}
    held = {"en-zh": [], "zh-en": []}
    for line, en, zh in rest:
        if en in train_en or zh in train_zh:
            stats["heldout_overlap_removed"] += 1
            continue
        d = "en-zh" if len(held["en-zh"]) <= len(held["zh-en"]) else "zh-en"
        if len(held[d]) < a.heldout_per_direction:
            src, tgt = (en, zh) if d == "en-zh" else (zh, en)
            held[d].append({"id": f"unpc-{line}-{d.replace('-', '')}", "line": line, "direction": d,
                            "source": src, "reference": tgt})
        if all(len(v) >= a.heldout_per_direction for v in held.values()):
            break
    with open(out / "heldout.jsonl", "w", encoding="utf-8") as f:
        for d in ("en-zh", "zh-en"):
            for r in held[d]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"corpus": "UNPC v1.0 en-zh (OPUS Moses)", "url": OPUS_URL, "archive_sha256": arch_sha,
            "aligned_lines": total, "seed": a.seed, "pairs_per_direction": a.pairs_per_direction,
            "train_samples": len(train), "heldout_per_direction": {d: len(v) for d, v in held.items()},
            "stats": dict(stats), "instruction": INSTRUCTION, "user_format": USER_FMT, "assistant_format": ASSISTANT_FMT}
    (out / "build_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    log(f"build: {len(train):,} training samples, held-out {info['heldout_per_direction']}, stats {dict(stats)}")


# ---------------------------------------------------------------- tokenize

def infer_seqlen(source_len: int, target_len: int, cutoff_len: int):
    """LLaMA-Factory's truncation rule for one turn (llamafactory.data.processor.processor_utils.infer_seqlen)."""
    if target_len * 2 < cutoff_len:
        max_target_len = cutoff_len
    elif source_len * 2 < cutoff_len:
        max_target_len = cutoff_len - source_len
    else:
        max_target_len = int(cutoff_len * (target_len / (source_len + target_len)))
    new_target_len = min(max_target_len, target_len)
    new_source_len = min(max(cutoff_len - new_target_len, 0), source_len)
    return new_source_len, new_target_len


def read_samples(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_tokens(out: Path, seqs, labs, meta):
    out.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(s) for s in seqs])
    np.save(out / "input_ids_flat.npy", np.fromiter((t for s in seqs for t in s), np.int32, offsets[-1]))
    np.save(out / "labels_flat.npy", np.fromiter((t for s in labs for t in s), np.int32, offsets[-1]))
    np.save(out / "offsets.npy", offsets)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def cmd_tokenize(a):
    from tokenizers import Tokenizer

    tok_path = Path(a.model_dir) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    bos, pad = tok.token_to_id("<bos>"), tok.token_to_id("<pad>")
    samples = read_samples(Path(a.out) / "samples.jsonl")
    log(f"tokenizing {len(samples):,} samples")
    prompts = [USER_FMT.format(content=s["conversations"][0]["value"]) for s in samples]
    targets = [ASSISTANT_FMT.format(content=s["conversations"][1]["value"]) for s in samples]
    p_ids = [e.ids for e in tok.encode_batch(prompts, add_special_tokens=False)]
    t_ids = [e.ids for e in tok.encode_batch(targets, add_special_tokens=False)]
    cutoff = a.pack_len - 1
    seqs, labs, truncated = [], [], 0
    for p, t in zip(p_ids, t_ids):
        p = [bos] + p
        n_p, n_t = infer_seqlen(len(p), len(t), cutoff)
        truncated += (n_p, n_t) != (len(p), len(t))
        seqs.append(p[:n_p] + t[:n_t])
        labs.append([IGNORE] * n_p + t[:n_t])
    meta = {"tokenizer": "tokenizers (scripts/prepare_data.py)", "tokenizer_sha256": sha256(tok_path),
            "cutoff_len": cutoff, "bos_id": bos, "pad_id": pad, "samples": len(seqs), "truncated": truncated}
    write_tokens(Path(a.out) / "tokens", seqs, labs, meta)
    log(f"tokenize: {sum(map(len, seqs)):,} tokens, {truncated} samples truncated to {cutoff}")


# ---------------------------------------------------------------- pack

def knapsack(lengths, capacity):
    """LLaMA-Factory's greedy_knapsack: repeatedly the longest remaining sample that fits (ties: the last index)."""
    by_len = collections.defaultdict(list)
    for i, n in enumerate(lengths):
        by_len[n].append(i)
    remaining, packs = sorted(lengths), []
    while remaining:
        cap, pack = capacity, []
        while (j := bisect.bisect_right(remaining, cap)) > 0:
            n = remaining.pop(j - 1)
            cap -= n
            pack.append(by_len[n].pop())
        packs.append(pack)
    return packs


def cmd_pack(a):
    root = Path(a.out)
    tdir = Path(a.tokens) if a.tokens else root / "tokens"
    tmeta = json.loads((tdir / "meta.json").read_text())
    ids = np.load(tdir / "input_ids_flat.npy")
    lab = np.load(tdir / "labels_flat.npy")
    off = np.load(tdir / "offsets.npy")
    samples = read_samples(root / "samples.jsonl")
    if len(samples) != len(off) - 1:
        sys.exit(f"{tdir}: {len(off) - 1} token rows vs {len(samples)} samples")
    L, cap, pad = a.pack_len, a.pack_len - 1, int(tmeta.get("pad_id", 0))
    lengths = np.diff(off).tolist()
    if max(lengths) > cap:
        sys.exit(f"a sample has {max(lengths)} tokens > capacity {cap}")
    plan = []
    for b0 in range(0, len(lengths), a.block):
        plan += [[b0 + i for i in p] for p in knapsack(lengths[b0:b0 + a.block], cap)]
    out = Path(a.packed) if a.packed else root / "packed"
    out.mkdir(parents=True, exist_ok=True)
    P = len(plan)
    arr = {k: np.full((P, L), v, dtype=np.int32) for k, v in
           (("input_ids", pad), ("labels", IGNORE), ("position_ids", 0), ("segment_ids", 0))}
    n_sup_total = n_tok_total = 0
    with open(out / "packs.jsonl", "w") as f:
        for r, pack in enumerate(plan):
            pos, starts, lens, sup = 0, [], [], 0
            for k, i in enumerate(pack):
                n = lengths[i]
                arr["input_ids"][r, pos:pos + n] = ids[off[i]:off[i + 1]]
                lb = lab[off[i]:off[i + 1]]
                arr["labels"][r, pos:pos + n] = lb
                arr["position_ids"][r, pos:pos + n] = np.arange(n)
                arr["segment_ids"][r, pos:pos + n] = k + 1
                sup += int((lb[1:] != IGNORE).sum())
                starts.append(pos)
                lens.append(n)
                pos += n
            n_sup_total += sup
            n_tok_total += pos
            f.write(json.dumps({"pack": r, "ids": [samples[i]["id"] for i in pack], "export_idx": pack,
                                "starts": starts, "lengths": lens, "n_tokens": pos, "n_supervised": sup}) + "\n")
    for k, v in arr.items():
        np.save(out / f"{k}.npy", v)
    meta = {"format": "packed rows for trainer.data.PackedDataset", "pack_len": L, "capacity": cap, "pad_id": pad,
            "packs": P, "samples": len(lengths), "nonpad_tokens": n_tok_total, "supervised_tokens": n_sup_total,
            "fill": n_tok_total / (P * L), "block": a.block, "tokens": tmeta, "global_batch_112_steps": -(-P // 112)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    names = sorted(p.name for p in out.iterdir() if p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in names))
    log(f"pack: {P:,} packs of {L}, fill {meta['fill']:.4f}, {n_tok_total:,} non-pad tokens, "
        f"{n_sup_total:,} supervised tokens -> {out}")


# ---------------------------------------------------------------- compare

def cmd_compare(a):
    da, db = Path(a.a), Path(a.b)
    bad = 0
    for name in ("offsets.npy", "input_ids_flat.npy", "labels_flat.npy"):
        x, y = np.load(da / name), np.load(db / name)
        same = x.shape == y.shape and np.array_equal(x, y)
        bad += not same
        print(f"{name}: {'identical' if same else 'DIFFERENT'} ({x.shape} vs {y.shape})")
    if bad:
        offa, offb = np.load(da / "offsets.npy"), np.load(db / "offsets.npy")
        ia, ib = np.load(da / "input_ids_flat.npy"), np.load(db / "input_ids_flat.npy")
        n = min(len(offa), len(offb)) - 1
        diff = [i for i in range(n) if not np.array_equal(ia[offa[i]:offa[i + 1]], ib[offb[i]:offb[i + 1]])]
        print(f"{len(diff)} of {n} samples differ; first: {diff[:10]}")
    print("RESULT", "IDENTICAL" if not bad else "DIFFERENT")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, help="data directory (samples, tokens/, packed/, held-out set)")
    common.add_argument("--pack_len", type=int, default=2048)
    b = argparse.ArgumentParser(add_help=False)
    b.add_argument("--archive", default=None, help="local en-zh.txt.zip (default: <out>/en-zh.txt.zip, downloaded)")
    b.add_argument("--pairs_per_direction", type=int, default=200_000)
    b.add_argument("--heldout_per_direction", type=int, default=500)
    b.add_argument("--seed", type=int, default=1234)
    t = argparse.ArgumentParser(add_help=False)
    t.add_argument("--model_dir", required=True, help="directory with the Gemma 3 tokenizer.json")
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--tokens", default=None, help="token directory (default <out>/tokens)")
    p.add_argument("--packed", default=None, help="output directory (default <out>/packed)")
    p.add_argument("--block", type=int, default=8192, help="samples per packing block")
    sub.add_parser("build", parents=[common, b])
    sub.add_parser("tokenize", parents=[common, t])
    sub.add_parser("pack", parents=[common, p])
    sub.add_parser("all", parents=[common, b, t, p])
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "compare":
        return cmd_compare(a)
    if a.cmd in ("build", "all"):
        cmd_build(a)
    if a.cmd in ("tokenize", "all"):
        cmd_tokenize(a)
    if a.cmd in ("pack", "all"):
        cmd_pack(a)


if __name__ == "__main__":
    main()
