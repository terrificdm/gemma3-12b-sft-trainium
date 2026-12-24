"""Test entry point: run a trainer module with HF Gemma3RMSNorm computing in the input dtype.

HF's Gemma3RMSNorm always computes in float32 (`x.float()`), even for a float64 model. That caps sharded-vs-
unsharded agreement at float32 rounding (~1e-7), because TP sums the q/k-norm gradients in a different order. For
the float64 parity tests the norm computes in float64 instead (same formula), so any real bug stands out against
~1e-15 noise. Production runs never import this module.

    torchrun ... -m trainer.tests.fp64_entry train|isolation_check <args>
"""

import sys

import torch
from transformers.models.gemma3 import modeling_gemma3


def _forward(self, x):
    dt = torch.promote_types(x.dtype, torch.float32)
    out = self._norm(x.to(dt)) * (1.0 + self.weight.to(dt))
    return out.type_as(x)


modeling_gemma3.Gemma3RMSNorm.forward = _forward

if __name__ == "__main__":
    which = sys.argv.pop(1)
    if which == "train":
        from trainer.train import main
    elif which == "isolation_check":
        from trainer.isolation_check import main
    else:
        raise SystemExit(f"unknown entry {which}")
    main()
