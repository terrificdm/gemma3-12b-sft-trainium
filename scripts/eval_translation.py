"""Translation check of a model (base or fine-tuned) on CPU: held-out loss, greedy translations, BLEU and chrF.

    python scripts/eval_translation.py run --name tuned --model $RUNS_DIR/<run>/hf --data $DATA_DIR --out $RUNS_DIR/eval
    python scripts/eval_translation.py run --name base  --model $MODELS_DIR/gemma-3-12b-text --data $DATA_DIR --out ...
    python scripts/eval_translation.py report --out $RUNS_DIR/eval          # compares every <name>.json there

Test sets, both directions (English->Chinese, Chinese->English):
  heldout   pairs of the training corpus that are not in the training samples (prepare_data.py build)
  wmt22     the WMT22 general-task test sets (downloaded by sacrebleu: `sacrebleu -t wmt22 -l en-zh --echo src`);
            any other sacrebleu test set with --testset <name>
The prompt is the training prompt (scripts/prepare_data.py: instruction + Gemma 3 chat template). Greedy decoding stops
at <end_of_turn>; new tokens are capped at 2 x the source tokens + 32 (at most --max_new). BLEU: sacrebleu corpus BLEU
(tokenize "zh" for Chinese output, "13a" for English); chrF: sacrebleu chrF. Loss: token mean of the teacher-forced
cross-entropy over the supervised tokens (translation + <end_of_turn> + newline), as in training.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# CPU only: the Neuron backend is not loaded (the caller still holds the device lock while torch runs)
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import ASSISTANT_FMT, INSTRUCTION, NAMES, USER_FMT  # noqa: E402

END_OF_TURN, EOS = 106, 1


def prompt_ids(tok, direction, src):
    s, t = direction.split("-")
    text = USER_FMT.format(content=INSTRUCTION.format(src=NAMES[s], tgt=NAMES[t], text=src))
    return [tok.bos_token_id] + tok(text, add_special_tokens=False)["input_ids"]


def sacrebleu_set(name, direction, n):
    lp = direction
    src = subprocess.run(["sacrebleu", "-t", name, "-l", lp, "--echo", "src"], capture_output=True, text=True, check=True)
    ref = subprocess.run(["sacrebleu", "-t", name, "-l", lp, "--echo", "ref"], capture_output=True, text=True, check=True)
    s, r = src.stdout.splitlines(), ref.stdout.splitlines()
    return [{"id": f"{name}-{lp}-{i}", "direction": direction, "source": a, "reference": b}
            for i, (a, b) in enumerate(zip(s, r)) if a.strip() and b.strip()][:n]


def load_sets(a):
    held = [json.loads(line) for line in open(Path(a.data) / "heldout.jsonl", encoding="utf-8") if line.strip()]
    sets = {}
    for d in ("en-zh", "zh-en"):
        sets[f"heldout/{d}"] = [r for r in held if r["direction"] == d][:a.n]
        if a.testset != "none":
            sets[f"{a.testset}/{d}"] = sacrebleu_set(a.testset, d, a.n)
    loss_items = [r for d in ("en-zh", "zh-en") for r in [x for x in held if x["direction"] == d][:a.loss_n]]
    return sets, loss_items


def cmd_run(a):
    import torch
    from transformers import AutoTokenizer, Gemma3ForCausalLM

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets, loss_items = load_sets(a)
    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = time.time()
    model = Gemma3ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).eval()
    res = {"name": a.name, "model": a.model, "load_s": time.time() - t0, "sets": {}}

    with torch.no_grad():
        # held-out loss (teacher forcing), per direction
        tot = {}
        for i in range(0, len(loss_items), a.batch):
            chunk = loss_items[i:i + a.batch]
            seqs, labs = [], []
            for r in chunk:
                p = prompt_ids(tok, r["direction"], r["source"])
                t = tok(ASSISTANT_FMT.format(content=r["reference"]), add_special_tokens=False)["input_ids"]
                seqs.append(p + t)
                labs.append([-100] * len(p) + t)
            L = max(map(len, seqs))
            ids = torch.zeros(len(seqs), L, dtype=torch.long)
            att = torch.zeros_like(ids)
            lab = torch.full_like(ids, -100)
            for b, (s, lb) in enumerate(zip(seqs, labs)):
                ids[b, :len(s)], att[b, :len(s)], lab[b, :len(lb)] = torch.tensor(s), 1, torch.tensor(lb)
            logits = model(input_ids=ids, attention_mask=att).logits.float()
            ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1),
                                                   ignore_index=-100, reduction="none").view(len(seqs), -1)
            for b, r in enumerate(chunk):
                d = tot.setdefault(r["direction"], [0.0, 0])
                d[0] += float(ce[b].sum())
                d[1] += int((lab[b, 1:] != -100).sum())
        res["heldout_loss"] = {d: v[0] / v[1] for d, v in tot.items()}
        res["heldout_loss"]["all"] = sum(v[0] for v in tot.values()) / sum(v[1] for v in tot.values())
        res["loss_s"] = time.time() - t0 - res["load_s"]
        print(f"{a.name}: held-out loss {res['heldout_loss']}", flush=True)

        # greedy translations
        for key, items in sets.items():
            t1 = time.time()
            enc = [prompt_ids(tok, r["direction"], r["source"]) for r in items]
            order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
            outs = [None] * len(enc)
            for k in range(0, len(order), a.batch):
                idx = order[k:k + a.batch]
                L = max(len(enc[i]) for i in idx)
                ids = torch.zeros(len(idx), L, dtype=torch.long)
                att = torch.zeros_like(ids)
                for b, i in enumerate(idx):  # left padding
                    ids[b, L - len(enc[i]):], att[b, L - len(enc[i]):] = torch.tensor(enc[i]), 1
                src_len = max(len(tok(items[i]["source"], add_special_tokens=False)["input_ids"]) for i in idx)
                gen = model.generate(input_ids=ids, attention_mask=att, do_sample=False,
                                     max_new_tokens=min(a.max_new, 2 * src_len + 32),
                                     eos_token_id=[END_OF_TURN, EOS], pad_token_id=tok.pad_token_id)
                for b, i in enumerate(idx):
                    new = gen[b, L:].tolist()
                    cut = next((j for j, t in enumerate(new) if t in (END_OF_TURN, EOS)), None)
                    outs[i] = {"text": tok.decode(new[:cut] if cut is not None else new, skip_special_tokens=True),
                               "stopped": cut is not None, "new_tokens": len(new) if cut is None else cut}
            res["sets"][key] = [dict(r, output=o) for r, o in zip(items, outs)]
            print(f"{a.name}: {key} {len(items)} sentences in {time.time() - t1:.0f} s", flush=True)
    res["total_s"] = time.time() - t0
    (out / f"{a.name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def cmd_report(a):
    import sacrebleu

    out = Path(a.out)
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.name != "report.json"]
    rows, summary = [], {}
    for r in runs:
        m = {"heldout_loss": r["heldout_loss"]}
        for key, items in r["sets"].items():
            d = key.split("/")[1]
            hyp = [x["output"]["text"].strip() for x in items]
            ref = [x["reference"] for x in items]
            m[key] = {"n": len(items), "bleu": sacrebleu.corpus_bleu(hyp, [ref], tokenize="zh" if d == "en-zh" else "13a").score,
                      "chrf": sacrebleu.corpus_chrf(hyp, [ref]).score,
                      "stopped": sum(x["output"]["stopped"] for x in items)}
        summary[r["name"]] = m
    keys = sorted({k for m in summary.values() for k in m if k != "heldout_loss"})
    rows.append("| Model | Held-out loss | " + " | ".join(f"{k} BLEU / chrF" for k in keys) + " |")
    rows.append("|---|---:|" + "---:|" * len(keys))
    for name, m in summary.items():
        rows.append(f"| {name} | {m['heldout_loss']['all']:.3f} | " +
                    " | ".join(f"{m[k]['bleu']:.1f} / {m[k]['chrf']:.1f}" for k in keys) + " |")
    rows.append("")
    rows.append("Stopped at <end_of_turn>: " + "; ".join(
        f"{name} {sum(m[k]['stopped'] for k in keys)}/{sum(m[k]['n'] for k in keys)}" for name, m in summary.items()))
    (out / "report.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--data", required=True, help="data directory with heldout.jsonl")
    r.add_argument("--out", required=True)
    r.add_argument("--testset", default="wmt22", help="sacrebleu test set name, or none")
    r.add_argument("--n", type=int, default=100, help="sentences per test set and direction")
    r.add_argument("--loss_n", type=int, default=200, help="held-out pairs per direction for the loss")
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--max_new", type=int, default=256)
    r.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8),
                   help="CPU threads (default 32: on a trn2.48xlarge, 32 threads decode about 35x faster than all 192)")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    main()
