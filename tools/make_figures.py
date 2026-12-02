"""Figures from our own runs. PNG (300 dpi) + PDF into results/03_figures/.

Usage (from the repository root):
  python tools/make_figures.py            # all figures
  python tools/make_figures.py method qual # selected figures
Figures: method prompts qual failures hist runtime e2e
Datasets included automatically when results/02_benchmark/<name>/per_image.csv exists.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "02_benchmark"
OUT = ROOT / "results" / "03_figures"
OUT.mkdir(parents=True, exist_ok=True)
DOCRES = ROOT / "DocRes"

# Reference palette (dataviz skill, light mode). Datasets use the first categorical slots in fixed order.
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#008300"]  # blue, orange, aqua, violet, magenta, green
ACCENT = "#e34948"  # crop rectangles on images
DATASETS = [  # (name, label, task, paper PSNR)  - order fixes colour
    ("jung", "Jung", "deshadowing", 23.02),
    ("osr", "OSR", "deshadowing", 21.64),
    ("dibco2018", "DIBCO'18", "binarization", 19.35),
    ("realdae", "RealDAE", "appearance", 24.65),
    ("tdd", "TDD", "deblurring", 27.35),
    ("docunet_docaligner", "DocUNet*", "appearance", 17.60),
]
COLOR = {d[0]: SERIES[i] for i, d in enumerate(DATASETS)}
MARKER = {"jung": "o", "osr": "s", "dibco2018": "^", "realdae": "D", "tdd": "v", "docunet_docaligner": "P"}  # secondary encoding

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "figure.titlesize": 12,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def rgb(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def shrink(img, max_side=900):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def show(ax, img, title=None, cmap="gray"):
    ax.imshow(rgb(img), cmap=cmap if img.ndim == 2 else None, vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, color=INK)


def available():
    return [d for d in DATASETS if (BENCH / d[0] / "per_image.csv").exists()]


def load_rows(name):
    rows = list(csv.DictReader(open(BENCH / name / "per_image.csv")))
    return [r for r in rows if r.get("status") == "ok" and r.get("PSNR")]


def triplet(name, pid):
    ev = ROOT / "datasets" / "eval" / name
    i = cv2.imread(str(next(ev.glob(pid + "_in.*"))))
    g = cv2.imread(str(next(ev.glob(pid + "_gt.*"))))
    p = cv2.imread(str(next((BENCH / name / "images").glob(pid + "_docres.*"))))
    return i, p, g


def text_crop_box(gt, frac=0.22):
    """Window (y,x,h,w) with the highest local contrast in the GT = text-dense region."""
    g = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    ch, cw = max(32, int(H * frac)), max(32, int(W * frac))
    ch = cw = min(ch, cw, H, W)
    small = 4
    gs = cv2.resize(g, (W // small, H // small))
    var = cv2.blur(gs * gs, (cw // small, ch // small)) - cv2.blur(gs, (cw // small, ch // small)) ** 2
    m = np.zeros_like(var); hh, ww = ch // small // 2, cw // small // 2
    m[hh:var.shape[0] - hh, ww:var.shape[1] - ww] = 1
    y, x = np.unravel_index(np.argmax(var * m), var.shape)
    y0 = int(np.clip(y * small - ch // 2, 0, H - ch)); x0 = int(np.clip(x * small - cw // 2, 0, W - cw))
    return y0, x0, ch, cw


# ---------------------------------------------------------------- 1. method overview
def fig_method():
    fig, ax = plt.subplots(figsize=(11, 5.9))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.85); ax.axis("off")

    def box(x, y, w, h, text, fc="#f3f2ee", ec=INK2, fs=9, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x0, y0, x1, y1, color=INK2, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                                     color=color, lw=1.1, linestyle=ls, shrinkA=0, shrinkB=0))

    box(0.1, 2.15, 1.35, 0.9, "Input image I\nRGB, 3 ch", bold=True)
    branches = [
        ("Dewarping", "MBD document mask + x / y coordinate maps"),
        ("Deshadowing", "background: dilate 7×7 → median 21"),
        ("Appearance", "255 − |I − background(I)|"),
        ("Deblurring", "Sobel gradient magnitude (×3)"),
        ("Binarization", "Sauvola threshold + gradient + Sauvola binary"),
    ]
    ys = [4.25, 3.35, 2.45, 1.55, 0.65]
    ax.text(3.95, 5.05, "DTSPrompt extraction (classical image processing, no learning)", ha="center",
            fontsize=10, color=INK2)
    for (t, d), y in zip(branches, ys):
        box(2.0, y, 3.9, 0.7, f"{t}\n{d}", fs=8.5)
        arrow(1.45, 2.6, 2.0, y + 0.35)
        arrow(5.9, y + 0.35, 6.45, 2.6)
    ax.text(1.6, 0.25, "task t selects ONE branch", fontsize=8.5, color=INK2, style="italic")
    box(6.45, 2.2, 1.15, 0.8, "prompt P\n3 ch")
    box(7.95, 2.2, 1.0, 0.8, "concat\n[I, P]\n6 ch")
    arrow(7.6, 2.6, 7.95, 2.6)
    # skip connection I -> concat, routed above all branch boxes
    ax.plot([0.78, 0.78, 8.45], [3.05, 5.45, 5.45], color=SERIES[0], lw=1.2)
    arrow(8.45, 5.45, 8.45, 3.0, color=SERIES[0])
    ax.text(4.6, 5.52, "RGB input I (3 ch) passed through unchanged", fontsize=8.5, color=SERIES[0], ha="center")
    box(9.25, 2.05, 1.05, 1.1, "Restormer\n(shared,\n15.2 M)", fc="#e3eefb", ec=SERIES[0], bold=False)
    arrow(8.95, 2.6, 9.25, 2.6)
    box(9.25, 0.6, 1.05, 0.8, "restored\noutput", fc="#f3f2ee")
    arrow(9.78, 2.05, 9.78, 1.4)
    save(fig, "fig_method")


# ---------------------------------------------------------------- 2. DTSPrompt gallery
def fig_prompts():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import docres_api
    inf = docres_api.setup()
    rows = []
    im = cv2.imread("input/for_dewarping.png")
    _, pr = inf.dewarp_prompt(im.copy())
    pr = (pr * 255).astype(np.uint8)
    rows.append(("Dewarping", im, [pr[:, :, 0], pr[:, :, 1], pr[:, :, 2]],
                 ["x-coordinate map", "y-coordinate map", "MBD document mask"]))
    im = cv2.imread("input/for_deshadowing.jpg")
    p = inf.deshadow_prompt(im)
    rows.append(("Deshadowing", im, [p[:, :, 0], p[:, :, 1], p[:, :, 2]],
                 ["background est. (B)", "background est. (G)", "background est. (R)"]))
    im = cv2.imread("input/for_appearance.png")
    p = inf.appearance_prompt(im)
    rows.append(("Appearance", im, [p[:, :, 0], p[:, :, 1], p[:, :, 2]],
                 ["255−|I−bg| (B)", "255−|I−bg| (G)", "255−|I−bg| (R)"]))
    im = cv2.imread("input/for_debluring.png")
    p = inf.deblur_prompt(im)
    rows.append(("Deblurring", im, [p[:, :, 0], p[:, :, 1], p[:, :, 2]],
                 ["Sobel |∇I|", "Sobel |∇I| (copy)", "Sobel |∇I| (copy)"]))
    im = cv2.imread("input/for_binarization.png")
    p = inf.binarization_promptv2(im)
    rows.append(("Binarization", im, [p[:, :, 0], p[:, :, 1], p[:, :, 2]],
                 ["Sauvola threshold", "Sobel gradient", "Sauvola binary"]))
    fig, axes = plt.subplots(5, 4, figsize=(9.5, 12.5), gridspec_kw=dict(hspace=0.28, wspace=0.05))
    for r, (task, im, chans, names) in enumerate(rows):
        show(axes[r, 0], shrink(im), "input")
        for c in range(3):
            show(axes[r, c + 1], shrink(chans[c]), names[c])
    for r, (task, *_rest) in enumerate(rows):
        axes[r, 0].text(-0.08, 0.5, task, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=11, color=INK, fontweight="bold")
    save(fig, "fig_prompts")


# ---------------------------------------------------------------- 3. qualitative per dataset
def fig_qual():
    for name, label, task, _ in available():
        rows = sorted(load_rows(name), key=lambda r: float(r["PSNR"]))
        picks = [("best", rows[-1]), ("typical (median)", rows[len(rows) // 2]), ("worst", rows[0])]
        fig, axes = plt.subplots(3, 6, figsize=(15, 8.2), gridspec_kw=dict(hspace=0.25, wspace=0.04,
                                                                             width_ratios=[1, 1, 1, .8, .8, .8]))
        for r, (tag, row) in enumerate(picks):
            i, p, g = triplet(name, row["id"])
            y0, x0, ch, cw = text_crop_box(g)
            metric = f"PSNR {float(row['PSNR']):.2f} dB" + (f", FM {float(row['FM']):.1f}" if "FM" in row and row["FM"]
                                                            else f", SSIM {float(row['SSIM']):.3f}")
            for c, (img, t) in enumerate([(i, "input"), (p, "DocRes"), (g, "ground truth")]):
                s = 900 / max(img.shape[:2])
                show(axes[r, c], shrink(img), t if r == 0 else None)
                if s < 1:
                    pass
                sc = min(1.0, s)
                axes[r, c].add_patch(Rectangle((x0 * sc, y0 * sc), cw * sc, ch * sc, fill=False, ec=ACCENT, lw=1.2))
                crop = img[y0:y0 + ch, x0:x0 + cw]
                show(axes[r, c + 3], crop, (t + " (zoom)") if r == 0 else None)
            axes[r, 0].text(-0.05, 0.5, f"{tag}\n{row['id']}\n{metric}", transform=axes[r, 0].transAxes,
                            ha="right", va="center", fontsize=9, color=INK)
        fig.suptitle(f"{label} ({task}): best / median / worst image by per-image PSNR", y=0.95)
        save(fig, f"fig_qual_{name}")


def fig_qual_dir300():
    f = BENCH / "dir300" / "msssim.csv"
    if not f.exists():
        print("dir300: no msssim.csv, skipped"); return
    rows = sorted(csv.DictReader(open(f)), key=lambda r: float(r["msssim"]))
    picks = [("best", rows[-1]), ("typical (median)", rows[len(rows) // 2]), ("worst", rows[0])]
    fig, axes = plt.subplots(3, 3, figsize=(10, 10.5), gridspec_kw=dict(hspace=0.12, wspace=0.04))
    for r, (tag, row) in enumerate(picks):
        i, p, g = triplet("dir300", row["id"])
        for c, (img, t) in enumerate([(i, "input photo"), (p, "DocRes (dewarped)"), (g, "ground truth scan")]):
            show(axes[r, c], shrink(img, 700), t if r == 0 else None)
        axes[r, 0].text(-0.05, 0.5, f"{tag}\nid {row['id']}\nMS-SSIM {float(row['msssim']):.3f}\n"
                                    f"(input: {float(row['msssim_identity']):.3f})",
                        transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9, color=INK)
    fig.suptitle("DIR300 dewarping: best / median / worst by MS-SSIM\n"
                 "(Python re-implementation of MS-SSIM, not directly comparable to the paper's MATLAB numbers)",
                 y=0.95, fontsize=11)
    save(fig, "fig_qual_dir300")


# ---------------------------------------------------------------- 4. failure cases
FAIL_CAPTIONS = {  # written after viewing the images (see observations.md)
    "jung/rect_13": "large hard-edged shadow over a colour figure; the shadow is mostly removed, "
                    "but the page stays greyer than the brighter GT",
    "osr/012_025": "shadow removed and paper whitened, but OSR's GT is a dim grey photo, "
                   "so the score penalises tone, not shadow residue",
    "osr/009_025": "same page and failure mode as 012_025 (GT tone convention)",
    "dibco2018/5": "dark book edge at the top segmented as ink; faint low-contrast strokes broken up",
    "realdae/shadow__webnosource_25610899702_af6772136e_o": "strongest shadow (bottom) turned into a dark streaky "
                    "texture instead of white paper; 2048×1536 input squashed to 1600² first",
    "tdd/0000013_n_15": "strongest blur level (n_15): the output looks sharp, but some letters are invented "
                        "(e.g. 'livelocks' → 'livfocks', 'states' → 'statcs'), a risk for OCR",
    "docunet_docaligner/8_2": "inverted page (light text on dark paper): DocRes assumes light paper and "
                              "brightens the background to grey-blue; the GT stays black",
}


def fig_failures():
    picks = []
    for name, label, task, _ in available():
        rows = load_rows(name)
        key = (lambda r: float(r["FM"])) if task == "binarization" else (lambda r: float(r["PSNR"]))
        rows = sorted(rows, key=key)
        n = 2 if name == "osr" else 1
        picks += [(name, label, r) for r in rows[:n]]
    fig, axes = plt.subplots(len(picks), 3, figsize=(10, 2.7 * len(picks)), gridspec_kw=dict(hspace=0.42, wspace=0.04))
    fig.suptitle("Failure cases: worst images per dataset (2 for OSR), by PSNR (FM for DIBCO)", y=0.925)
    for r, (name, label, row) in enumerate(picks):
        i, p, g = triplet(name, row["id"])
        for c, (img, t) in enumerate([(i, "input"), (p, "DocRes"), (g, "ground truth")]):
            show(axes[r, c], shrink(img), t if r == 0 else None)
        m = f"PSNR {float(row['PSNR']):.2f} dB" + (f", FM {float(row['FM']):.1f}" if row.get("FM") else
                                                   f", SSIM {float(row['SSIM']):.3f}")
        cap = FAIL_CAPTIONS.get(f"{name}/{row['id']}", "")
        axes[r, 0].text(0, -0.06, f"{label} {row['id']} ({m})" + (f"\n{cap}" if cap else ""),
                        transform=axes[r, 0].transAxes, ha="left", va="top", fontsize=9, color=INK)
    save(fig, "fig_failures")
    return picks


# ---------------------------------------------------------------- 5. metric distribution
def fig_hist():
    ds = available()
    fig, ax = plt.subplots(figsize=(1.9 * len(ds) + 2.5, 4.4))
    rng = np.random.default_rng(0)
    for k, (name, label, task, paper) in enumerate(ds):
        v = np.array([float(r["PSNR"]) for r in load_rows(name)])
        bp = ax.boxplot(v, positions=[k], widths=0.45, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2, lw=0.9),
                        capprops=dict(color=INK2, lw=0.9), boxprops=dict(fc="none", ec=INK2, lw=0.9))
        ax.scatter(k + rng.uniform(-0.17, 0.17, len(v)), v, s=10, color=COLOR[name], alpha=0.55, lw=0, zorder=3)
        ax.plot([k - 0.32, k + 0.32], [paper, paper], color=INK, lw=2, ls=(0, (3, 1.5)), zorder=4)
        ax.scatter([k + 0.36], [v.mean()], marker="D", s=34, color=COLOR[name], ec=SURF, lw=1.2, zorder=5)
        ax.text(k + 0.42, paper, f"paper {paper:.2f}", va="center", fontsize=8.5, color=INK)
        ax.text(k + 0.42, v.mean() - 0.9 if abs(v.mean() - paper) < 1.2 else v.mean(), f"ours {v.mean():.2f}",
                va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(ds)))
    ax.set_xticklabels([f"{d[1]}\n({d[2]}, n={len(load_rows(d[0]))})" for d in ds])
    ax.set_xlim(-0.6, len(ds) - 0.1)
    ax.set_ylabel("per-image PSNR (dB)")
    ax.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, ms=4, label="one image"),
                       Line2D([], [], marker="D", ls="", color=MUTED, ms=5, label="our mean"),
                       Line2D([], [], color=INK, lw=2, ls=(0, (3, 1.5)), label="paper mean (Table 1)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    ax.set_title("Per-image PSNR distribution vs the paper's mean\n"
                 "(DIBCO PSNR is on the binary map; not comparable across tasks)", fontsize=10.5)
    save(fig, "fig_psnr_hist")


# ---------------------------------------------------------------- 6. runtime / VRAM vs resolution
def fig_runtime():
    from matplotlib.lines import Line2D
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(wspace=0.25))
    handles = []
    for name, label, task, _ in available():
        rows = [r for r in csv.DictReader(open(BENCH / name / "per_image.csv")) if r["status"] == "ok"]
        mp = np.array([int(r["h"]) * int(r["w"]) / 1e6 for r in rows])
        t = np.array([float(r["seconds"]) for r in rows]); m = np.array([float(r["peak_alloc_mib"]) / 1024 for r in rows])
        tiled = np.array(["tiled" in r.get("path", "") for r in rows])
        for ax, y in ((a1, t), (a2, m)):
            ax.scatter(mp[~tiled], y[~tiled], s=18, marker=MARKER[name], color=COLOR[name], alpha=0.8, lw=0, zorder=3)
            if tiled.any():
                ax.scatter(mp[tiled], y[tiled], s=34, marker=MARKER[name], facecolor="none", edgecolor=COLOR[name],
                           lw=1.3, zorder=3)
        handles.append(Line2D([], [], marker=MARKER[name], ls="", color=COLOR[name], ms=5, label=f"{label} ({task})"))
    sw = list(csv.DictReader(open(ROOT / "results" / "01_smoke" / "size_sweep_fine.csv")))
    sw += [r for r in csv.DictReader(open(ROOT / "results" / "01_smoke" / "size_sweep.csv"))
           if r["task"] == "deshadowing" and r["size"] == "1600"]
    s = np.array([int(r["size"]) ** 2 / 1e6 for r in sw]); o = np.argsort(s)
    ts = np.array([float(r["seconds"]) for r in sw])[o]; ms = np.array([float(r["peak_alloc_mib"]) / 1024 for r in sw])[o]
    a1.plot(s[o], ts, color=INK2, lw=2, marker="o", ms=4, zorder=2)
    a2.plot(s[o], ms, color=INK2, lw=2, marker="o", ms=4, zorder=2)
    handles.append(Line2D([], [], color=INK2, lw=2, marker="o", ms=4, label="square-input sweep (deshadowing, 800²–1600²)"))
    handles.append(Line2D([], [], marker="^", ls="", mfc="none", mec=MUTED, ms=6, label="tiled OOM fallback (DIBCO)"))
    a2.axhline(8.0, color=INK, lw=1, ls=(0, (4, 2)))
    a2.text(0.02, 8.15, "8 GiB physical VRAM", fontsize=8.5, color=INK, transform=a2.get_yaxis_transform())
    a1.axvline(1.25, color=MUTED, lw=1, ls=":"); a2.axvline(1.25, color=MUTED, lw=1, ls=":")
    a1.text(1.28, 0.96, "≈1120²: start of\nsystem-RAM spill", fontsize=8, color=INK2, va="top",
            transform=a1.get_xaxis_transform())
    a1.set_xlabel("input size (megapixels)"); a1.set_ylabel("time per image (s)")
    a2.set_xlabel("input size (megapixels)"); a2.set_ylabel("peak allocated GPU memory (GiB)")
    a1.set_title("Runtime vs resolution"); a2.set_title("Peak memory vs resolution")
    a1.set_ylim(bottom=0); a2.set_ylim(bottom=0)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.04, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a1.set_xlabel("input size (megapixels, log scale)"); a2.set_xlabel("input size (megapixels, log scale)")
    fig.text(0.5, -0.27, "Deshadowing/appearance inputs with a side ≥1600 px are resized to 1600² (2.56 MP) before the "
             "network, so their time and memory stay flat beyond that.", ha="center", fontsize=8.5, color=INK2)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)
    save(fig, "fig_runtime")


# ---------------------------------------------------------------- 7. end2end chain
def fig_e2e():
    d = OUT / "images" / "e2e"
    ids = ["151_in", "189_origin", "190_in", "208_in", "218_in"]
    fig, axes = plt.subplots(len(ids), 4, figsize=(10, 3.3 * len(ids)), gridspec_kw=dict(hspace=0.12, wspace=0.04))
    for r, pid in enumerate(ids):
        ims = [cv2.imread(str(next(d.glob(f"{pid}_{s}.*")))) for s in ("input", "step1", "step2", "final")]
        for c, (img, t) in enumerate(zip(ims, ["input", "step 1: dewarping", "step 2: + deshadowing",
                                                "final: + appearance"])):
            show(axes[r, c], shrink(img, 700), t if r == 0 else None)
        axes[r, 0].text(-0.05, 0.5, pid, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=10, color=INK)
    save(fig, "fig_e2e")


FIGS = dict(method=fig_method, prompts=fig_prompts, qual=fig_qual, qual_dir300=fig_qual_dir300,
            failures=fig_failures, hist=fig_hist,
            runtime=fig_runtime, e2e=fig_e2e)
if __name__ == "__main__":
    for k in (sys.argv[1:] or list(FIGS)):
        FIGS[k]()
