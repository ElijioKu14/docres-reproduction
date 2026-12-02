"""DIR300 (Python route, no MATLAB): MS-SSIM, LD and AD following the official MATLAB code as closely as
possible. !! Approximate Python re-implementation; not directly comparable to the paper. !!

Reference code (official MATLAB evaluation; sources listed in tools/matlab_eval/README.md):
  * DocGeoNet ssim_ld_eval_DIR300.m + evalUnwarp.m  -> MS-SSIM, LD
  * PaperEdge evalAlignedUnwarp.m + alignLD.m + siftFlow.m -> AD
What is mirrored:
  * rgb2gray weights (0.2989, 0.5870, 0.1140); GT resized to area 598,400 with MATLAB-like antialiased bicubic
    imresize (PIL BICUBIC with reducing filter); prediction resized to the GT size; uint8 rounding like MATLAB
  * MS-SSIM: MATLAB ssim (Gaussian sigma 1.5, 11x11 window, replicate padding, mean over ALL pixels,
    C1=(0.01*255)^2, C2=(0.03*255)^2) at 5 impyramid('reduce') levels ([1 4 6 4 1]/16, symmetric padding, take
    every 2nd pixel, uint8), weights [0.0448 0.2856 0.3001 0.2363 0.1333], weighted SUM
  * LD: both images Gaussian-filtered (7x7, sigma 1, replicate), bicubic 0.5x, double; flow from ref to pred;
    LD = mean displacement magnitude (in half-resolution pixels)
  * AD: g = imgradient(ref) (Sobel magnitude) / max; mask g>0.5 (resized to flow size); least-squares
    x1 = a*(x1+vx) + c, y1 = b*(y1+vy) + d; residual flow weighted by g; AD = mean magnitude
What is NOT the same: SIFT flow (Ce Liu, MEX) is replaced by OpenCV dense optical flow
  (DIS, preset MEDIUM, as the main estimate; Farneback as a sensitivity check). Flow quality and large-displacement
  behaviour differ, so LD/AD values are approximate.

Usage: python tools/eval_dir300_py.py [--limit N]
Writes results/02_benchmark/dir300/py_metrics.csv and py_metrics_summary.json
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import correlate1d, gaussian_filter, sobel

ROOT = Path(__file__).resolve().parents[1]
TAREA = 598400
WT = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])


def rgb2gray(bgr):
    b, g, r = [bgr[..., k].astype(np.float64) for k in range(3)]
    return np.clip(np.round(0.2989 * r + 0.5870 * g + 0.1140 * b), 0, 255).astype(np.uint8)


def imresize(u8, size_wh):
    """MATLAB-like imresize (bicubic, antialiased when shrinking) for uint8 grey images."""
    return np.asarray(Image.fromarray(u8).resize(size_wh, Image.BICUBIC))


def ssim_matlab(x, y):
    x = x.astype(np.float64); y = y.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    f = lambda a: gaussian_filter(a, 1.5, mode="nearest", truncate=5 / 1.5)  # 11x11 window, replicate padding
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return float(s.mean())


def impyramid_reduce(u8):
    k = np.array([1, 4, 6, 4, 1], np.float64) / 16
    a = correlate1d(u8.astype(np.float64), k, axis=0, mode="reflect")
    a = correlate1d(a, k, axis=1, mode="reflect")
    return np.clip(np.round(a[::2, ::2]), 0, 255).astype(np.uint8)


def msssim(x, y):
    ss = []
    for _ in range(5):
        ss.append(ssim_matlab(x, y))
        x, y = impyramid_reduce(x), impyramid_reduce(y)
    return float(WT @ np.array(ss))


def prep_pair(pred_bgr, gt_bgr):
    ref = rgb2gray(gt_bgr)
    b = np.sqrt(TAREA / ref.shape[0] / ref.shape[1])
    ref = imresize(ref, (round(ref.shape[1] * b), round(ref.shape[0] * b)))
    x = imresize(rgb2gray(pred_bgr), (ref.shape[1], ref.shape[0]))
    return x, ref


def half(u8):
    g = cv2.GaussianBlur(u8, (7, 7), 1.0, borderType=cv2.BORDER_REPLICATE)
    return imresize(g, (int(np.ceil(u8.shape[1] / 2)), int(np.ceil(u8.shape[0] / 2))))


_DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def flow(ref_h, x_h, method):
    if method == "dis":
        f = _DIS.calc(ref_h, x_h, None)
    else:
        f = cv2.calcOpticalFlowFarneback(ref_h, x_h, None, 0.5, 5, 21, 5, 7, 1.5, 0)
    return f[..., 0].astype(np.float64), f[..., 1].astype(np.float64)


def ld_ad(x, ref, method):
    rh, xh = half(ref), half(x)
    vx, vy = flow(rh, xh, method)
    ld = float(np.sqrt(vx ** 2 + vy ** 2).mean())
    # AD (PaperEdge evalAlignedUnwarp / alignLD)
    rf = ref.astype(np.float64)
    g = np.hypot(sobel(rf, 1, mode="nearest"), sobel(rf, 0, mode="nearest"))
    g = g / max(g.max(), 1e-12)
    gs = cv2.resize(g, (vx.shape[1], vx.shape[0]), interpolation=cv2.INTER_CUBIC)
    m = gs > 0.5
    yy, xx = np.mgrid[0:vx.shape[0], 0:vx.shape[1]].astype(np.float64)
    x2, y2 = xx + vx, yy + vy
    if m.sum() < 10:
        return ld, float("nan")
    A = np.zeros((2 * m.sum(), 4)); B = np.zeros(2 * m.sum())
    A[0::2, 0] = x2[m]; A[0::2, 2] = 1; B[0::2] = xx[m]
    A[1::2, 1] = y2[m]; A[1::2, 3] = 1; B[1::2] = yy[m]
    a, b_, c, d = np.linalg.lstsq(A, B, rcond=None)[0]
    vxa = a * (xx + vx) + c - xx
    vya = b_ * (yy + vy) + d - yy
    ad = float(np.sqrt((gs * vxa) ** 2 + (gs * vya) ** 2).mean())
    return ld, ad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    ev = ROOT / "datasets" / "eval" / "dir300"
    run = ROOT / "results" / "02_benchmark" / "dir300"
    ids = sorted((int(p.name.split("_")[0]) for p in (run / "images").glob("*_docres.png")))
    if a.limit:
        ids = ids[: a.limit]
    rows = []
    for i in ids:
        gt = cv2.imread(str(ev / f"{i}_gt.png"))
        r = dict(id=i)
        for tag, img in (("docres", cv2.imread(str(run / "images" / f"{i}_docres.png"))),
                         ("input", cv2.imread(str(next(ev.glob(f"{i}_in.*")))))):
            x, ref = prep_pair(img, gt)
            r[f"msssim_{tag}"] = msssim(x, ref)
            for meth in ("dis", "farneback"):
                ld, ad = ld_ad(x, ref, meth)
                r[f"ld_{meth}_{tag}"] = ld; r[f"ad_{meth}_{tag}"] = ad
        rows.append(r)
        print(i, {k: round(v, 4) for k, v in r.items() if k != "id"}, flush=True)
    with open(run / "py_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    mean = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k != "id"}
    improved = {f"{m}_improved_frac": float(np.mean([r[f"{m}_docres"] < r[f"{m}_input"] for r in rows]))
                for m in ("ld_dis", "ad_dis", "ld_farneback", "ad_farneback")}
    improved["msssim_improved_frac"] = float(np.mean([r["msssim_docres"] > r["msssim_input"] for r in rows]))
    summ = dict(label="approximate Python re-implementation; not directly comparable to the paper",
                flow="OpenCV DIS (preset MEDIUM) replaces SIFT flow; Farneback = sensitivity check",
                n=len(rows), mean=mean, improved=improved, paper=dict(msssim=0.6264, ld=6.83, ad=0.241),
                date=datetime.now().isoformat(timespec="seconds"),
                command="python tools/eval_dir300_py.py" + (f" --limit {a.limit}" if a.limit else ""))
    (run / ("py_metrics_summary.json" if not a.limit else f"py_metrics_summary_limit{a.limit}.json")).write_text(
        json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
