"""Tokenize the training samples with LLaMA-Factory 0.9.4 (template gemma3, packing off; CPU only, no weights).

Output: the same token directory format as `scripts/prepare_data.py tokenize` (input_ids_flat.npy, labels_flat.npy,
offsets.npy, meta.json), one row per sample in file order, so the two can be compared and either can be packed:
    $LF_VENV/bin/python scripts/llamafactory/tokenize_lf.py --model_dir $MODELS_DIR/gemma-3-12b-pt \
        --samples $DATA_DIR/samples.jsonl --out $DATA_DIR/tokens_lf --work_dir $DATA_DIR/lf_work
    python scripts/prepare_data.py compare $DATA_DIR/tokens $DATA_DIR/tokens_lf
    python scripts/prepare_data.py pack --out $DATA_DIR --tokens $DATA_DIR/tokens_lf --packed $DATA_DIR/packed_lf
cutoff_len 2047 = pack length 2048 - 1, the same truncation as prepare_data.py.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model_dir", required=True, help="Gemma 3 checkpoint directory (tokenizer files)")
ap.add_argument("--samples", type=Path, required=True, help="ShareGPT JSONL from prepare_data.py build")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--work_dir", type=Path, required=True)
ap.add_argument("--cutoff_len", type=int, default=2047)
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()

t0 = time.time()
ds_dir = args.work_dir / "data"
ds_dir.mkdir(parents=True, exist_ok=True)
link = ds_dir / args.samples.name
if not link.exists():
    link.symlink_to(args.samples.resolve())
info = {"sft_samples": {"file_name": args.samples.name, "formatting": "sharegpt",
                        "columns": {"messages": "conversations", "system": "system"},
                        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}}
(ds_dir / "dataset_info.json").write_text(json.dumps(info, indent=2))
cfg = dict(model_name_or_path=args.model_dir, stage="sft", do_train=True, finetuning_type="full", template="gemma3",
           dataset="sft_samples", dataset_dir=str(ds_dir), cutoff_len=args.cutoff_len, packing=False,
           train_on_prompt=False, preprocessing_num_workers=args.workers, overwrite_cache=True,
           output_dir=str(args.work_dir / "out"), report_to="none")

from llamafactory.data import get_dataset, get_template_and_fix_tokenizer  # noqa: E402
from llamafactory.hparams import get_train_args  # noqa: E402
from llamafactory.model import load_tokenizer  # noqa: E402
import numpy as np  # noqa: E402

model_args, data_args, training_args, finetuning_args, _ = get_train_args(cfg)
tok_module = load_tokenizer(model_args)
tokenizer = tok_module["tokenizer"]
template = get_template_and_fix_tokenizer(tokenizer, data_args)
ds = get_dataset(template, model_args, data_args, training_args, "sft", **tok_module)["train_dataset"]
assert ds._indices is None, "dataset must keep the file order"


def column(name):
    col = ds.data.column(name).combine_chunks()
    return col.values.to_numpy(zero_copy_only=False).astype(np.int32), col.offsets.to_numpy().astype(np.int64)


args.out.mkdir(parents=True, exist_ok=True)
ids, offs = column("input_ids")
labels, offs_l = column("labels")
assert np.array_equal(offs, offs_l)
np.save(args.out / "input_ids_flat.npy", ids)
np.save(args.out / "labels_flat.npy", labels)
np.save(args.out / "offsets.npy", offs)
from importlib.metadata import version  # noqa: E402

meta = {"tokenizer": "LLaMA-Factory get_dataset (template gemma3)", "cutoff_len": data_args.cutoff_len,
        "bos_id": tokenizer.bos_token_id, "pad_id": tokenizer.pad_token_id, "samples": len(offs) - 1,
        "versions": {p: version(p) for p in ["llamafactory", "transformers", "tokenizers", "datasets"]},
        "seconds": round(time.time() - t0, 1)}
(args.out / "meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
