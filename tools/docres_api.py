"""Shared helper: import the upstream DocRes inference functions without modifying them.

Upstream quirks handled here:
- inference.py uses relative paths (checkpoints, MBD weights, restorted/) -> we chdir into DocRes/.
- two utils.py files exist (DocRes/ and DocRes/data/MBD/) -> DocRes/ must be first on sys.path.
- inference.DEVICE is only defined under __main__ -> we set it after import.
"""
import os
import sys
import types
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
DOCRES = PROJECT / "DocRes"

_cwd_set = False


def setup():
    global _cwd_set
    if not _cwd_set:
        os.chdir(DOCRES)
        sys.path.insert(0, str(DOCRES))
        _cwd_set = True
    import inference  # noqa: E402  (upstream module)
    inference.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return inference


def load_model(inference, model_path="./checkpoints/docres.pkl"):
    args = types.SimpleNamespace(model_path=model_path)
    return inference.model_init(args)


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
