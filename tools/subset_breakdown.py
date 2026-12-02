"""Per-subset breakdown of a benchmark run whose ids are '<subset>__<name>' (RealDAE: bleed/color/shadow),
also split by inference path (native vs resize1600).

Usage: python tools/subset_breakdown.py [--run realdae]
Writes results/02_benchmark/<run>/subset_breakdown.csv and .md
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="realdae"); a = ap.parse_args()
run = ROOT / "results" / "02_benchmark" / a.run
rows = [r for r in csv.DictReader(open(run / "per_image.csv")) if r["status"] == "ok"]


def agg(name, rs):
    if not rs:
        return None
    f = lambda k: float(np.mean([float(r[k]) for r in rs]))
    return dict(group=name, n=len(rs), PSNR=round(f("PSNR"), 3), SSIM=round(f("SSIM"), 4),
                PSNR_lossless=round(f("PSNR_lossless"), 3), SSIM_lossless=round(f("SSIM_lossless"), 4),
                mean_seconds=round(f("seconds"), 2),
                mean_mp=round(float(np.mean([int(r["h"]) * int(r["w"]) / 1e6 for r in rs])), 2))


out = [agg("all", rows)]
subsets = sorted({r["id"].split("__")[0] for r in rows})
for s in subsets:
    out.append(agg(s, [r for r in rows if r["id"].startswith(s + "__")]))
for path in ("native", "resize1600"):
    out.append(agg(f"path={path}", [r for r in rows if r["path"] == path]))
    for s in subsets:
        out.append(agg(f"{s}, path={path}", [r for r in rows if r["path"] == path and r["id"].startswith(s + "__")]))
out = [o for o in out if o]
with open(run / "subset_breakdown.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
md = ["| Group | N | PSNR | SSIM | PSNR lossless | SSIM lossless | s/img | mean MP |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {o['group']} | {o['n']} | {o['PSNR']:.2f} | {o['SSIM']:.4f} | {o['PSNR_lossless']:.2f} | "
       f"{o['SSIM_lossless']:.4f} | {o['mean_seconds']} | {o['mean_mp']} |" for o in out]
(run / "subset_breakdown.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
