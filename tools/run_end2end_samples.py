"""Run the upstream end2end chain (dewarp -> deshadow -> appearance) on the repo's *_in.png and
189_origin.png samples and keep every intermediate.

Uses upstream inference.inference_one_im(..., 'end2end') unchanged; it writes restorted/step1.jpg and step2.jpg
(JPEG, as upstream does), which we copy out after each image. Restore restorted/ afterwards with
`git -C DocRes checkout -- restorted` (done at the end of this script).

Usage (from the repository root): python tools/run_end2end_samples.py
Output: results/03_figures/images/e2e/<id>_{input,step1,step2,final}.* and e2e_times.csv
"""
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docres_api  # noqa: E402

inf = docres_api.setup()
model = docres_api.load_model(inf)
out = docres_api.PROJECT / "results" / "03_figures" / "images" / "e2e"
out.mkdir(parents=True, exist_ok=True)
rows = []
for name in ["151_in.png", "189_origin.png", "190_in.png", "208_in.png", "218_in.png"]:
    p = Path("input") / name
    pid = p.stem
    h, w = cv2.imread(str(p)).shape[:2]
    torch.cuda.synchronize(); t0 = time.perf_counter()
    _, _, _, final = inf.inference_one_im(model, str(p), "end2end")
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    shutil.copyfile(p, out / f"{pid}_input.png")
    shutil.copyfile("restorted/step1.jpg", out / f"{pid}_step1.jpg")
    shutil.copyfile("restorted/step2.jpg", out / f"{pid}_step2.jpg")
    cv2.imwrite(str(out / f"{pid}_final.png"), final)
    rows.append(dict(id=pid, h=h, w=w, seconds=round(dt, 2)))
    print(rows[-1], flush=True)
with open(out.parent.parent / "e2e_times.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
subprocess.run(["git", "-C", str(docres_api.DOCRES), "checkout", "--", "restorted"], check=True)
