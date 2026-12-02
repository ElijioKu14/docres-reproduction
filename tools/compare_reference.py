"""Compare our smoke-test outputs with the authors' outputs shipped in DocRes/restorted/.

Before running the six upstream inference commands, copy the shipped DocRes/restorted/ to
results/00_author_reference/ (scripts/setup_docres.sh does this). Copies our outputs (from the six smoke commands) into results/01_smoke/images/ and writes
results/01_smoke/compare_author.csv with PSNR / max abs diff / %pixels differing per file.

Usage (from the repository root): python tools/compare_reference.py
"""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "DocRes" / "restorted"
REF_DIR = ROOT / "results" / "00_author_reference"
OUT = ROOT / "results" / "01_smoke"
(OUT / "images").mkdir(parents=True, exist_ok=True)

STEMS = {
    "dewarping": "for_dewarping_dewarping",
    "deshadowing": "for_deshadowing_deshadowing",
    "appearance": "for_appearance_appearance",
    "deblurring": "for_debluring_deblurring",
    "binarization": "for_binarization_binarization",
    "end2end": "for_end2end_end2end",
}

rows = []
for task, stem in STEMS.items():
    suffixes = [""] if task == "end2end" else ["", "_prompt1", "_prompt2", "_prompt3"]
    for suf in suffixes:
        cands = list(OURS_DIR.glob(stem + suf + ".*"))
        if not cands:
            rows.append(dict(task=task, file=stem + suf, note="missing"))
            continue
        ours_p = cands[0]
        shutil.copyfile(ours_p, OUT / "images" / ours_p.name)
        ref_p = REF_DIR / ours_p.name
        a = cv2.imread(str(ours_p), cv2.IMREAD_UNCHANGED)
        b = cv2.imread(str(ref_p), cv2.IMREAD_UNCHANGED)
        if a.shape != b.shape:
            rows.append(dict(task=task, file=ours_p.name, ours_shape=a.shape, ref_shape=b.shape, note="shape mismatch"))
            continue
        diff = np.abs(a.astype(int) - b.astype(int))
        psnr = float("inf") if diff.max() == 0 else peak_signal_noise_ratio(b, a, data_range=255)
        rows.append(dict(task=task, file=ours_p.name, shape="x".join(map(str, a.shape)),
                         psnr_db=round(psnr, 2), max_abs_diff=int(diff.max()),
                         pct_pixels_diff=round(100 * float((diff > 0).mean()), 3), note=""))

keys = ["task", "file", "shape", "psnr_db", "max_abs_diff", "pct_pixels_diff", "ours_shape", "ref_shape", "note"]
with open(OUT / "compare_author.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow(r)
        print(r)
