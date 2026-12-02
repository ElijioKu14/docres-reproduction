"""Download DocRes checkpoints from the HF Space mirror and copy them into the DocRes repo.

Usage (from the repository root): python tools/download_weights.py
"""
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "qubvel-hf/documents-restoration"
FILES = ["checkpoints/docres.pkl", "data/MBD/checkpoint/mbd.pkl"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


for fn in FILES:
    src = Path(hf_hub_download(repo_id=REPO, repo_type="space", filename=fn))
    dst = ROOT / "DocRes" / fn
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"{fn}\t{dst.stat().st_size}\t{sha256(dst)}")
