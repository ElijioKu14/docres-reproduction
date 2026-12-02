"""First-pass MS-SSIM for DIR300 dewarping outputs.

!! Python re-implementation, NOT directly comparable to the paper's MATLAB numbers. !!
It follows the structure of the DocUNet MATLAB evaluation (evalUnwarp.m) as we understand it, without having
been checked against the MATLAB code:
  * grey-scale images; GT resized to a total area of 598,400 px (aspect kept), prediction resized to the GT size;
  * MS-SSIM = weighted SUM of SSIM over 5 pyramid levels, weights [0.0448, 0.2856, 0.3001, 0.2363, 0.1333],
    pyramid 'reduce' = cv2.pyrDown (5-tap binomial, like MATLAB impyramid);
  * SSIM: Gaussian window sigma 1.5, K1=0.01, K2=0.03, data range 255 (MATLAB ssim defaults), via scikit-image.
Differences from MATLAB in resize interpolation, borders and rgb2gray weights are expected.
LD / AD (SIFT-flow based) are not computed.

Usage: python tools/eval_msssim.py [--run dir300]
Writes results/02_benchmark/<run>/msssim.csv and msssim_summary.json
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
W = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
TAREA = 598400


def msssim(x, y):
    ss = []
    for _ in range(5):
        ss.append(structural_similarity(x, y, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                                        data_range=255, K1=0.01, K2=0.03))
        x, y = cv2.pyrDown(x), cv2.pyrDown(y)
    return float(W @ np.array(ss)), ss


def prep(pred_bgr, gt_bgr):
    gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
    s = np.sqrt(TAREA / (gt.shape[0] * gt.shape[1]))
    gt = cv2.resize(gt, (round(gt.shape[1] * s), round(gt.shape[0] * s)), interpolation=cv2.INTER_AREA)
    pr = cv2.resize(cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
    return pr.astype(np.float64), gt.astype(np.float64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="dir300"); a = ap.parse_args()
    ev = ROOT / "datasets" / "eval" / "dir300"
    run = ROOT / "results" / "02_benchmark" / a.run
    rows = []
    for p in sorted((run / "images").glob("*_docres.*"), key=lambda q: int(q.name.split("_")[0])):
        pid = p.name.split("_docres")[0]
        gt = cv2.imread(str(next(ev.glob(pid + "_gt.*"))))
        inp = cv2.imread(str(next(ev.glob(pid + "_in.*"))))
        m, ss = msssim(*prep(cv2.imread(str(p)), gt))
        mi, _ = msssim(*prep(inp, gt))
        rows.append(dict(id=pid, msssim=round(m, 5), msssim_identity=round(mi, 5),
                         **{f"ssim_l{k}": round(v, 4) for k, v in enumerate(ss)}))
        print(rows[-1]["id"], rows[-1]["msssim"], rows[-1]["msssim_identity"], flush=True)
    with open(run / "msssim.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = dict(label="Python re-implementation, not directly comparable to the paper's MATLAB numbers",
                n=len(rows), msssim_mean=float(np.mean([r["msssim"] for r in rows])),
                msssim_identity_mean=float(np.mean([r["msssim_identity"] for r in rows])),
                paper_msssim=0.6264, date=datetime.now().isoformat(timespec="seconds"),
                command=f"python tools/eval_msssim.py --run {a.run}")
    (run / "msssim_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
