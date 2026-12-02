"""Evaluate official DocRes weights on a normalised dataset (datasets/eval/<name>/<id>_in.* / <id>_gt.*).

Protocol = upstream DocRes/eval.py:
  * restored image is written with the INPUT's file extension (JPEG for JPEG datasets) and re-read before scoring;
  * deshadowing/appearance/deblurring: skimage PSNR + SSIM(channel_axis=-1, data_range=255) on uint8 BGR, mean over images;
  * binarization: grey, threshold pred and GT at 155, utils.bin_metric -> FM, pFM (x100), PSNR;
  * dewarping: outputs only.
We additionally log "lossless" metrics computed on the in-memory output (no JPEG round-trip).

Usage (from the repository root):
  python tools/run_benchmark.py --dataset jung [--limit 3] [--fp32] [--out DIR]
"""
import argparse
import csv
import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docres_api  # noqa: E402

TASK = {"dir300": "dewarping", "kligler": "deshadowing", "jung": "deshadowing", "osr": "deshadowing",
        "docunet_docaligner": "appearance", "realdae": "appearance", "tdd": "deblurring",
        "dibco2018": "binarization"}
# Paper Table 1, DocRes row ("paper" numbers, not measured here)
PAPER = {"dir300": {"MS-SSIM": 0.6264, "AD": 0.241, "LD": 6.83},
         "kligler": {"SSIM": 0.9005, "PSNR": 27.14}, "jung": {"SSIM": 0.9089, "PSNR": 23.02},
         "osr": {"SSIM": 0.9370, "PSNR": 21.64}, "docunet_docaligner": {"SSIM": 0.7598, "PSNR": 17.60},
         "realdae": {"SSIM": 0.9219, "PSNR": 24.65}, "tdd": {"SSIM": 0.9723, "PSNR": 27.35},
         "dibco2018": {"FM": 89.82, "pFM": 94.33, "PSNR": 19.35}}
N_PROMPT_SAMPLES = 5


class FP32Model(torch.nn.Module):
    """Makes upstream `model.half()` / `in_im.half()` calls run in fp32 without editing upstream code."""

    def __init__(self, m):
        super().__init__()
        self.m = m.float()

    def half(self):
        return self

    def forward(self, x):
        return self.m(x.float())


def _ramp(n, overlap):
    w = np.ones(n, np.float32)
    if overlap > 0 and n > 2 * overlap:
        r = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        w[:overlap] = r; w[-overlap:] = r[::-1]
    return w


def _starts(n, tile, step):
    if n <= tile:
        return [0]
    s = list(range(0, n - tile, step)) + [n - tile]
    return sorted(set(s))


def binarization_tiled(inf, model, im_path, tile=1024, overlap=128):
    """OOM fallback (our code, not upstream): same as inference.binarization, but the network runs on overlapping
    tiles of the 6-channel input (prompt computed once on the full image); logits blended with linear ramps."""
    from data.preprocess.crop_merge_image import stride_integral
    im_org = cv2.imread(im_path)
    im, padding_h, padding_w = stride_integral(im_org, 8)
    prompt = inf.binarization_promptv2(im)
    h, w = im.shape[:2]
    x = torch.from_numpy((np.concatenate((im, prompt), -1) / 255.0).transpose(2, 0, 1)).unsqueeze(0)
    model = model.half()
    acc = torch.zeros((2, h, w), dtype=torch.float32)
    wsum = torch.zeros((1, h, w), dtype=torch.float32)
    th, tw = min(tile, h), min(tile, w)
    with torch.no_grad():
        for y0 in _starts(h, th, th - overlap):
            for x0 in _starts(w, tw, tw - overlap):
                xt = x[:, :, y0:y0 + th, x0:x0 + tw].half().to(inf.DEVICE)
                logit = model(xt)[0, :2].float().cpu()
                wt = torch.from_numpy(np.outer(_ramp(th, overlap if h > th else 0), _ramp(tw, overlap if w > tw else 0)))[None]
                acc[:, y0:y0 + th, x0:x0 + tw] += torch.softmax(logit, 0) * wt
                wsum[:, y0:y0 + th, x0:x0 + tw] += wt
    pred = torch.max(acc / wsum, 0)[1].numpy()
    pred = (pred * 255).astype(np.uint8)
    out_im = pred[padding_h:, padding_w:]
    return prompt[:, :, 0], prompt[:, :, 1], prompt[:, :, 2], out_im


def score(task, pred, gt):
    if task == "binarization":
        p = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY) if pred.ndim == 3 else pred.copy()
        g = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        p[p > 155] = 255; p[p <= 155] = 0
        g[g > 155] = 255; g[g <= 155] = 0
        fm, pfm, psnr, *_ = inf_utils.bin_metric(p, g)
        return {"FM": 100 * fm, "pFM": 100 * pfm, "PSNR": psnr}
    return {"PSNR": peak_signal_noise_ratio(gt, pred, data_range=255),
            "SSIM": structural_similarity(pred, gt, channel_axis=-1, data_range=255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(TASK))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force_tiled", action="store_true", help="binarization: always use the tiled path")
    a = ap.parse_args()

    proj = docres_api.PROJECT
    data_dir = proj / "datasets" / "eval" / a.dataset
    tag = (a.dataset + ("_fp32" if a.fp32 else "") + ("_tiled" if a.force_tiled else "")
           + (f"_limit{a.limit}" if a.limit else ""))
    out = Path(a.out) if a.out else proj / "results" / "02_benchmark" / tag
    out = out if out.is_absolute() else proj / out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(parents=True, exist_ok=True)

    global inf_utils
    inf = docres_api.setup()  # chdir into DocRes/
    import utils as inf_utils  # upstream DocRes/utils.py (root one, first on sys.path)
    model = docres_api.load_model(inf)
    if a.fp32:
        model = FP32Model(model).to(inf.DEVICE).eval()
    task = TASK[a.dataset]
    fn = {"dewarping": inf.dewarping, "deshadowing": inf.deshadowing, "appearance": inf.appearance,
          "deblurring": inf.deblurring, "binarization": inf.binarization}[task]

    ins = sorted(data_dir.glob("*_in.*"))
    if a.limit:
        ins = ins[: a.limit]
    print(f"{a.dataset} ({task}): {len(ins)} images, fp32={a.fp32}, out={out}", flush=True)
    fn(model, str(ins[0]))  # warm-up (not timed / not scored)

    rows = []
    for k, p in enumerate(ins):
        pid = p.name[: -len("_in" + p.suffix)]
        gt_p = next(iter(data_dir.glob(pid + "_gt.*")), None)
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        row = dict(id=pid, h=h, w=w, path=("resize1600" if task in ("deshadowing", "appearance") and max(h, w) >= 1600
                                           else "native"))
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        oom = False
        try:
            if a.force_tiled and task == "binarization":
                row["path"] = "tiled1024"
                p1, p2, p3, restored = binarization_tiled(inf, model, str(p))
            else:
                p1, p2, p3, restored = fn(model, str(p))
            torch.cuda.synchronize()
        except RuntimeError as e:
            if not docres_api.is_oom(e):
                raise
            oom = True
            row["oom_native"] = f"{h}x{w}: " + str(e)[:120].replace("\n", " ")
        if oom:  # outside the except block so the failed attempt's tensors (held by the traceback) are freed
            gc.collect(); torch.cuda.empty_cache()
            print(f"[{k+1}/{len(ins)}] {pid} {h}x{w} OOM on native path", flush=True)
            if task != "binarization":
                row.update(status="OOM"); rows.append(row)
                continue
            try:  # fallback: tiled inference (our code), logged in the CSV 'path' column
                torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
                p1, p2, p3, restored = binarization_tiled(inf, model, str(p))
                torch.cuda.synchronize()
                row["path"] = "tiled1024 (OOM fallback)"
            except RuntimeError as e2:
                if not docres_api.is_oom(e2):
                    raise
                torch.cuda.empty_cache()
                row.update(status="OOM"); rows.append(row)
                print(f"[{k+1}/{len(ins)}] {pid} tiled fallback also OOM", flush=True)
                continue
        row["seconds"] = round(time.perf_counter() - t0, 4)
        row["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        row["status"] = "ok"
        pred_path = out / "images" / f"{pid}_docres{p.suffix.lower()}"
        cv2.imwrite(str(pred_path), restored)
        if k < N_PROMPT_SAMPLES:
            for j, pr in enumerate((p1, p2, p3), 1):
                cv2.imwrite(str(out / "prompts" / f"{pid}_prompt{j}.png"), pr)
        if task != "dewarping" and gt_p is not None:
            gt = cv2.imread(str(gt_p))
            if gt.shape[:2] != restored.shape[:2]:
                row["note"] = f"gt size {gt.shape[:2]} != pred {restored.shape[:2]}"
            else:
                for kk, v in score(task, cv2.imread(str(pred_path)), gt).items():
                    row[kk] = round(float(v), 4)
                r_ll = restored if restored.ndim == 2 or task != "binarization" else restored
                for kk, v in score(task, r_ll, gt).items():
                    row[kk + "_lossless"] = round(float(v), 4)
        rows.append(row)
        msg = " ".join(f"{kk}={row[kk]}" for kk in ("PSNR", "SSIM", "FM", "pFM") if kk in row)
        print(f"[{k+1}/{len(ins)}] {pid} {h}x{w} {row['seconds']}s {row['peak_alloc_mib']}MiB {msg}", flush=True)

    keys = []
    for r in rows:
        keys += [kk for kk in r if kk not in keys]
    with open(out / "per_image.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=keys); wri.writeheader(); wri.writerows(rows)

    ok = [r for r in rows if r["status"] == "ok"]
    metrics = {}
    for kk in ("PSNR", "SSIM", "FM", "pFM", "PSNR_lossless", "SSIM_lossless", "FM_lossless", "pFM_lossless"):
        vals = [r[kk] for r in ok if kk in r]
        if vals:
            metrics[kk] = float(np.mean(vals))
    summ = dict(dataset=a.dataset, task=task, fp32=a.fp32, force_tiled=a.force_tiled,
                n_tiled_fallback=sum("OOM fallback" in str(r.get("path", "")) for r in rows),
                n_images=len(ins), n_ok=len(ok),
                n_oom=sum(r["status"] == "OOM" for r in rows), metrics=metrics, paper=PAPER.get(a.dataset, {}),
                mean_seconds=float(np.mean([r["seconds"] for r in ok])) if ok else None,
                max_peak_alloc_mib=max([r["peak_alloc_mib"] for r in ok], default=None),
                date=datetime.now().isoformat(timespec="seconds"),
                command="python tools/run_benchmark.py " + " ".join(sys.argv[1:]))
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    rebuild_table(proj / "results" / "02_benchmark")


def rebuild_table(bench_dir):
    lines = ["# Benchmark summary (auto-generated by tools/run_benchmark.py)", "",
             "Protocol = upstream eval.py (prediction saved in the input's format, re-read, then scored). "
             "'Lossless' = scored on the in-memory output. Paper = Table 1 DocRes row.", "",
             "| Run | Task | N ok/total | Metric | Paper | Ours | Δ (ours−paper) | Ours lossless | s/img | peak MiB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for sj in sorted(bench_dir.glob("*/summary.json")):
        s = json.loads(sj.read_text())
        if "_limit" in sj.parent.name:
            continue
        for m, pv in s["paper"].items():
            ov = s["metrics"].get(m)
            if ov is None:
                continue
            ll = s["metrics"].get(m + "_lossless")
            fmt = "{:.4f}" if m == "SSIM" else "{:.2f}"
            nt = s.get("n_tiled_fallback", 0)
            lines.append(f"| {sj.parent.name} | {s['task']} | {s['n_ok']}/{s['n_images']}"
                         f"{f' ({nt} tiled)' if nt else ''} | {m} | {fmt.format(pv)} | "
                         f"{fmt.format(ov)} | {ov - pv:+.4f} | {fmt.format(ll) if ll is not None else '-'} | "
                         f"{s['mean_seconds']:.3f} | {s['max_peak_alloc_mib']} |")
    (bench_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
