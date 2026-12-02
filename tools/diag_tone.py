"""Diagnostic: is the OSR PSNR gap a global tone (paper-white level / colour) mismatch?

Per pair, computed on the saved DocRes outputs (results/02_benchmark/<name>/images):
  * identity PSNR (input vs GT) - "do nothing" baseline
  * DocRes PSNR / SSIM (standard protocol)
  * DocRes after ONE gain per colour channel (least squares pred*g ~ gt)
  * DocRes after per-channel mean/std alignment to GT: pred' = (pred - mu_p) / sd_p * sd_g + mu_g  (clipped to 0..255)
Dataset level: mean of per-image PSNR (paper protocol) AND PSNR of the mean MSE, 10*log10(255^2 / mean_i MSE_i).
Diagnostics only: the aligned variants use the GT's statistics, so they are NOT valid restoration metrics.

Usage: python tools/diag_tone.py osr jung
Writes results/02_benchmark/diag_tone_<name>.csv and diag_tone_summary.json
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "02_benchmark"


def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def meanstd_align(pred, gt):
    p, g = pred.astype(np.float64), gt.astype(np.float64)
    mp, sp = p.mean((0, 1)), p.std((0, 1))
    mg, sg = g.mean((0, 1)), g.std((0, 1))
    return np.clip((p - mp) / np.maximum(sp, 1e-6) * sg + mg, 0, 255).round().astype(np.uint8)


summary_path = BENCH / "diag_tone_summary.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
for name in sys.argv[1:]:
    ev = ROOT / "datasets" / "eval" / name
    pr = BENCH / name / "images"
    rows = []
    for p in sorted(ev.glob("*_in.*")):
        pid = p.name[: -len("_in" + p.suffix)]
        gt = cv2.imread(str(next(ev.glob(pid + "_gt.*"))))
        im = cv2.imread(str(p))
        pred = cv2.imread(str(next(pr.glob(pid + "_docres.*"))))
        pf, gf = pred.astype(np.float64), gt.astype(np.float64)
        g = (pf * gf).sum((0, 1)) / np.maximum((pf * pf).sum((0, 1)), 1e-9)
        gain = np.clip(pf * g, 0, 255).astype(np.uint8)
        al = meanstd_align(pred, gt)
        rows.append(dict(
            id=pid,
            psnr_identity=psnr(gt, im, data_range=255),
            psnr_docres=psnr(gt, pred, data_range=255),
            ssim_docres=ssim(pred, gt, channel_axis=-1, data_range=255),
            psnr_gain=psnr(gt, gain, data_range=255),
            psnr_meanstd=psnr(gt, al, data_range=255),
            ssim_meanstd=ssim(al, gt, channel_axis=-1, data_range=255),
            mse_identity=mse(im, gt), mse_docres=mse(pred, gt), mse_meanstd=mse(al, gt),
            gain_mean=float(g.mean()), mean_pred=float(pred.mean()), mean_gt=float(gt.mean()), mean_in=float(im.mean())))
    with open(BENCH / f"diag_tone_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "id"}
    for v in ("identity", "docres", "meanstd"):
        m[f"psnr_of_mean_mse_{v}"] = float(10 * np.log10(255 ** 2 / m[f"mse_{v}"]))
    pd_ = np.array([r["psnr_docres"] for r in rows]); dd = np.abs([r["mean_pred"] - r["mean_gt"] for r in rows])
    m["corr_psnr_vs_abs_brightness_offset"] = float(np.corrcoef(pd_, dd)[0, 1])
    m["n"] = len(rows)
    summary[name] = m
    print(name, {k: round(v, 4) for k, v in m.items()})
summary_path.write_text(json.dumps(summary, indent=2))
