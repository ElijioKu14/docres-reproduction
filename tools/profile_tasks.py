"""Time + peak VRAM per task on the repo samples, and max square size for deshadow/appearance.

Usage (from the repository root): python tools/profile_tasks.py
Writes results/01_smoke/profile.csv and results/01_smoke/size_sweep.csv
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import docres_api

inf = docres_api.setup()
model = docres_api.load_model(inf)
OUT = docres_api.PROJECT / "results" / "01_smoke"
OUT.mkdir(parents=True, exist_ok=True)

FUN = {"dewarping": inf.dewarping, "deshadowing": inf.deshadowing, "appearance": inf.appearance,
       "deblurring": inf.deblurring, "binarization": inf.binarization}
SAMPLES = {"dewarping": "./input/for_dewarping.png", "deshadowing": "./input/for_deshadowing.jpg",
           "appearance": "./input/for_appearance.png", "deblurring": "./input/for_debluring.png",
           "binarization": "./input/for_binarization.png"}


def timed(task, path):
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    FUN[task](model, path)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20


# warm-up (cuDNN autotune, first-call overhead) on the small deblurring sample
FUN["deblurring"](model, SAMPLES["deblurring"])

rows = []
for task, p in SAMPLES.items():
    h, w = cv2.imread(p).shape[:2]
    for rep in range(3):
        try:
            t, pk, rs = timed(task, p)
            rows.append(dict(task=task, image=Path(p).name, h=h, w=w, rep=rep, seconds=round(t, 3),
                             peak_alloc_mib=round(pk), peak_reserved_mib=round(rs), status="ok"))
        except RuntimeError as e:
            if not docres_api.is_oom(e):
                raise
            rows.append(dict(task=task, image=Path(p).name, h=h, w=w, rep=rep, status="OOM"))
            torch.cuda.empty_cache()
        print(rows[-1], flush=True)
with open(OUT / "profile.csv", "w", newline="") as f:
    w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)

# size sweep: square crops/resizes of the deshadowing / appearance samples.
# Note: max(w,h) >= 1600 is always resized to 1600x1600 by upstream, so 1600 is the cap of the native path.
sweep = []
tmp = OUT / "_sweep_tmp.png"
for task in ["deshadowing", "appearance"]:
    src = cv2.imread(SAMPLES[task])
    for s in [800, 1200, 1592, 1600]:
        cv2.imwrite(str(tmp), cv2.resize(src, (s, s), interpolation=cv2.INTER_AREA))
        try:
            t, pk, rs = timed(task, str(tmp))
            sweep.append(dict(task=task, size=s, seconds=round(t, 3), peak_alloc_mib=round(pk),
                              peak_reserved_mib=round(rs), status="ok"))
        except RuntimeError as e:
            if not docres_api.is_oom(e):
                raise
            sweep.append(dict(task=task, size=s, status="OOM"))
            torch.cuda.empty_cache()
            print(sweep[-1], flush=True)
            break
        print(sweep[-1], flush=True)
tmp.unlink(missing_ok=True)
with open(OUT / "size_sweep.csv", "w", newline="") as f:
    w_ = csv.DictWriter(f, fieldnames=["task", "size", "seconds", "peak_alloc_mib", "peak_reserved_mib", "status"])
    w_.writeheader(); w_.writerows(sweep)
print("total GPU MiB:", torch.cuda.get_device_properties(0).total_memory / 2**20)
