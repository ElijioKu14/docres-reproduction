"""Normalise raw datasets into datasets/eval/<name>/<id>_in.<ext> + <id>_gt.<ext>.

Files are copied byte-for-byte (no re-encoding), so JPEG inputs stay exactly as distributed.
Every pair is checked: both load, and input and GT have the same H x W. Mismatches are logged to
datasets/eval/<name>/_mismatches.txt and the pair is still kept (the benchmark decides how to handle it).

Usage (from the repository root): python tools/prepare_datasets.py [jung osr dibco2018 realdae dir300 kligler]
"""
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"
EVAL = ROOT / "datasets" / "eval"


def _write_pairs(name, pairs, check_size=True):
    """pairs: list of (id, in_path, gt_path). check_size=False for dewarping (input photo vs flat scan)."""
    out = EVAL / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    bad = []
    for pid, pin, pgt in sorted(pairs):
        din = out / f"{pid}_in{pin.suffix.lower()}"
        dgt = out / f"{pid}_gt{pgt.suffix.lower()}"
        shutil.copyfile(pin, din)
        shutil.copyfile(pgt, dgt)
        a, b = cv2.imread(str(din)), cv2.imread(str(dgt))
        if a is None or b is None:
            bad.append(f"{pid}: unreadable (in={a is not None}, gt={b is not None})")
        elif check_size and a.shape[:2] != b.shape[:2]:
            bad.append(f"{pid}: size mismatch in={a.shape[:2]} gt={b.shape[:2]}")
    (out / "_mismatches.txt").write_text("\n".join(bad) + ("\n" if bad else ""))
    print(f"{name}: {len(pairs)} pairs, {len(bad)} problems -> {out}")
    for b in bad:
        print("   ", b)


def jung():
    base = RAW / "jung" / "x" / "PSNR"
    pairs = []
    for p in (base / "Original").glob("*.jpg"):
        gt = base / "GroundTruth" / p.name
        pairs.append((p.stem, p, gt))
    _write_pairs("jung", pairs)


def osr():
    # Control set only (237 pairs with GT); the Natural set has no ground truth.
    base = RAW / "osr" / "x"
    pairs = []
    for part in ("01", "02"):
        for p in (base / f"Control_Original{part}").glob("*.jpg"):
            gt = base / f"Control_GT{part}" / p.name
            pairs.append((p.stem, p, gt))
    _write_pairs("osr", pairs)


def dibco2018():
    base = RAW / "dibco2018" / "x"
    pairs = [(p.stem, p, base / "gt" / f"{p.stem}_gt.bmp") for p in (base / "dataset").glob("*.bmp")]
    _write_pairs("dibco2018", pairs)


def realdae():
    # Manual download (OneDrive, see docs/datasets.md): datasets/raw/realdae/RealDAE/task_{bleed,color,shadow}_test/<name>_in.* / <name>_gt.*
    # (50 pairs each = 150 test pairs). Ids are prefixed with the subset so names can't collide: bleed__<name>.
    base = RAW / "realdae" / "RealDAE"
    if not base.exists():
        print("realdae: not downloaded (manual, see docs/datasets.md)"); return
    pairs, missing = [], []
    for sub in ("bleed", "color", "shadow"):
        d = base / f"task_{sub}_test"
        for p in d.glob("*_in.*"):
            stem = p.name[: -len("_in" + p.suffix)]
            gt = next(iter(d.glob(stem + "_gt.*")), None)
            if gt is None:
                missing.append(f"{sub}/{stem}")
            else:
                pairs.append((f"{sub}__{stem}", p, gt))
    if missing:
        print("realdae: inputs without GT:", missing)
    _write_pairs("realdae", pairs)


def dir300():
    # Google Drive layout: dir300/dist/<n>.png (camera photo) + dir300/gt/<n>.png (flat scan); sizes differ by design.
    base = RAW / "dir300"
    if not base.exists():
        print("dir300: not downloaded"); return
    pairs, missing = [], []
    for p in (base / "dist").glob("*.png"):
        gt = base / "gt" / p.name
        (pairs if gt.exists() else missing).append((p.stem, p, gt))
    if missing:
        print(f"dir300: {len(missing)} inputs without GT: {[m[0] for m in missing][:10]} ...")
    _write_pairs("dir300", pairs, check_size=False)


def tdd():
    # Official OneDrive TDD_20241119.zip (15.7 GB); only test/test/ was extracted via HTTP range requests
    # (tools/remote_zip.py): 1600 pairs <id>_n_<k>_blur.png (input) / <id>_n_<k>_orig.png (GT), 100 docs x 16 levels.
    base = RAW / "tdd" / "test" / "test"
    if not base.exists():
        print("tdd: not downloaded"); return
    pairs = []
    for p in base.glob("*_blur.png"):
        pid = p.name[: -len("_blur.png")]
        pairs.append((pid, p, base / f"{pid}_orig.png"))
    _write_pairs("tdd", pairs)


def docunet_docaligner():
    # Official DocAligner OneDrive folder, DocUNet_from_DocAligner.zip (1.66 GB): 130 pairs.
    # Roles verified pixel-exactly (MAE 0.0) against the authors' examples in Recommendations/Dataset_image/
    # docunet_docaligner: input = <k>_<m>_docaligner.png (photo aligned to the scan), GT = <k>_<m>_target.png (scan).
    base = RAW / "docunet_docaligner" / "DocUNet_from_DocAligner"
    if not base.exists():
        print("docunet_docaligner: not downloaded"); return
    pairs = []
    for p in base.glob("*_docaligner.png"):
        pid = p.name[: -len("_docaligner.png")]
        pairs.append((pid, p, base / f"{pid}_target.png"))
    _write_pairs("docunet_docaligner", pairs)


def kligler():
    base = RAW / "kligler"
    if not base.exists():
        print("kligler: not downloaded (Baidu Pan only, see docs/datasets.md)"); return
    raise NotImplementedError("Inspect the Kligler folder layout and fill in the pairing here.")


FUNCS = dict(jung=jung, osr=osr, dibco2018=dibco2018, realdae=realdae, dir300=dir300, kligler=kligler, tdd=tdd,
             docunet_docaligner=docunet_docaligner)

if __name__ == "__main__":
    for n in (sys.argv[1:] or ["jung", "osr", "dibco2018"]):
        FUNCS[n]()
