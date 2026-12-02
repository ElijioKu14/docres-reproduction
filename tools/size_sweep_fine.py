"""Fine square-size sweep for deshadowing to locate where peak memory exceeds
dedicated VRAM and the Windows driver starts spilling into shared system memory (sudden slowdown).

Usage (from the repository root): python tools/size_sweep_fine.py
Writes results/01_smoke/size_sweep_fine.csv
"""
import csv
import time

import cv2
import torch

import docres_api

inf = docres_api.setup()
model = docres_api.load_model(inf)
OUT = docres_api.PROJECT / "results" / "01_smoke"
src = cv2.imread("./input/for_deshadowing.jpg")
tmp = OUT / "_sweep_tmp.png"
inf.deblurring(model, "./input/for_debluring.png")  # warm-up
rows = []
for s in [800, 960, 1040, 1120, 1200, 1280, 1360, 1440, 1520]:
    cv2.imwrite(str(tmp), cv2.resize(src, (s, s), interpolation=cv2.INTER_AREA))
    ts = []
    for _ in range(2):
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter(); inf.deshadowing(model, str(tmp)); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    r = dict(size=s, seconds=round(min(ts), 3), ms_per_mpix=round(1000 * min(ts) / (s * s / 1e6)),
             peak_alloc_mib=round(torch.cuda.max_memory_allocated() / 2**20),
             peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
    rows.append(r); print(r, flush=True)
tmp.unlink(missing_ok=True)
with open(OUT / "size_sweep_fine.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
