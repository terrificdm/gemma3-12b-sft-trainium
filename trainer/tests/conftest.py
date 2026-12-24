import os

import pytest

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")  # in-process tests: never load the Neuron backend


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """Tiny random Gemma 3 checkpoints (fp64 and fp32) and a 24-sample export file."""
    import torch

    from trainer.tests.tiny import make_checkpoint, make_export

    root = tmp_path_factory.mktemp("tiny")
    return {
        "model64": str(make_checkpoint(root / "model64", torch.float64)),
        "model32": str(make_checkpoint(root / "model32", torch.float32)),
        "data": str(make_export(root / "data.jsonl", n=24)),
        "root": root,
    }
