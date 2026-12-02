"""DocRes demo website. Local only: http://127.0.0.1:7860

Start (from the repository root):  python webapp/app.py
Reuses the upstream DocRes task functions via tools/docres_api.py (model loaded once) and the tiled OOM fallback
from tools/run_benchmark.py. No restoration logic is duplicated here.
"""
import gc
import secrets
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TMP = HERE / "tmp"
sys.path.insert(0, str(PROJECT / "tools"))
import docres_api  # noqa: E402  (sets cwd to DocRes/ and inference.DEVICE)
import run_benchmark  # noqa: E402  (binarization_tiled OOM fallback)

TASKS = [
    ("dewarping", "Flatten a curved page"),
    ("deshadowing", "Remove shadows"),
    ("appearance", "Clean up lighting/colour"),
    ("deblurring", "Sharpen blurry text"),
    ("binarization", "Black & white"),
    ("end2end", "Flatten + remove shadows + clean up"),
]
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
MAX_MB = 25

app = Flask(__name__, template_folder=str(HERE / "templates"))
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
GPU_LOCK = threading.Lock()
STATE = {"model": None, "inf": None, "error": None}


def cleanup_tmp(max_age_s=3600):
    TMP.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for f in TMP.iterdir():
        if f.is_file() and now - f.stat().st_mtime > max_age_s:
            f.unlink(missing_ok=True)


def load_model():
    try:
        inf = docres_api.setup()
        STATE["inf"] = inf
        STATE["model"] = docres_api.load_model(inf)
    except Exception as e:  # noqa: BLE001
        STATE["error"] = f"Model could not be loaded: {e}"


def restore(task, in_path, token):
    """Run one task with the upstream functions. Returns (prompts or None, result_bgr, note)."""
    inf, model = STATE["inf"], STATE["model"]
    fns = {"dewarping": inf.dewarping, "deshadowing": inf.deshadowing, "appearance": inf.appearance,
           "deblurring": inf.deblurring, "binarization": inf.binarization}
    if task == "end2end":
        # Same chain as upstream inference_one_im(..., 'end2end'), but the JPEG intermediates go to webapp/tmp/
        # instead of overwriting DocRes/restorted/step1.jpg and step2.jpg.
        s1, s2 = TMP / f"{token}_step1.jpg", TMP / f"{token}_step2.jpg"
        _, _, _, r = inf.dewarping(model, str(in_path)); cv2.imwrite(str(s1), r)
        _, _, _, r = inf.deshadowing(model, str(s1)); cv2.imwrite(str(s2), r)
        _, _, _, r = inf.appearance(model, str(s2))
        return None, r, ""
    oom = False
    try:
        p1, p2, p3, r = fns[task](model, str(in_path))
        return (p1, p2, p3), r, ""
    except RuntimeError as e:
        if not docres_api.is_oom(e):
            raise
        oom = True
    if oom:  # outside the except block so the failed attempt's GPU tensors are released
        gc.collect(); torch.cuda.empty_cache()
        if task != "binarization":
            raise RuntimeError("The GPU ran out of memory for this image. Try a smaller photo.")
        p1, p2, p3, r = run_benchmark.binarization_tiled(inf, model, str(in_path))
        return (p1, p2, p3), r, "GPU memory was too small for the whole page, so it was processed in 1024-px tiles."


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(ok=False, error=f"The file is larger than {MAX_MB} MB."), 413


@app.get("/")
def index():
    return render_template("index.html", tasks=TASKS, max_mb=MAX_MB)


@app.get("/health")
def health():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU"
    return jsonify(gpu=gpu, model_loaded=STATE["model"] is not None, error=STATE["error"])


@app.get("/files/<name>")
def files(name):
    return send_from_directory(TMP, name)


@app.post("/run")
def run():
    if STATE["model"] is None:
        return jsonify(ok=False, error=STATE["error"] or "The model is still loading. Please wait a moment."), 503
    task = request.form.get("task", "")
    if task not in dict(TASKS):
        return jsonify(ok=False, error="Please choose a task."), 400
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify(ok=False, error="Please choose an image file first."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify(ok=False, error="Only JPG or PNG images are supported."), 400
    data = f.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        return jsonify(ok=False, error="This file could not be read as an image. Please upload a JPG or PNG photo."), 400
    token = secrets.token_hex(8)
    ext = ".jpg" if ext == ".jpeg" else ext
    in_path = TMP / f"{token}_input{ext}"
    in_path.write_bytes(data)
    h, w = img.shape[:2]
    try:
        with GPU_LOCK:  # one request at a time on the GPU; others wait here
            t0 = time.perf_counter()
            prompts, result, note = restore(task, in_path, token)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            secs = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001  -> readable message, no stack trace
        msg = str(e) if isinstance(e, RuntimeError) and "GPU ran out" in str(e) else \
            f"Processing failed ({type(e).__name__}). Try another image or a different task."
        app.logger.exception("task %s failed for %s", task, in_path.name)
        return jsonify(ok=False, error=msg), 500
    out_name = f"{token}_{task}{ext}"  # same format as the input, like the upstream CLI
    cv2.imwrite(str(TMP / out_name), result)
    prompt_urls = []
    if prompts is not None:
        for k, p in enumerate(prompts, 1):
            pn = f"{token}_prompt{k}.png"
            cv2.imwrite(str(TMP / pn), p)
            prompt_urls.append(f"/files/{pn}")
    rh, rw = result.shape[:2]
    return jsonify(ok=True, task=task, seconds=round(secs, 2), input_size=f"{w}×{h}", output_size=f"{rw}×{rh}",
                   original_url=f"/files/{in_path.name}", result_url=f"/files/{out_name}",
                   download_name=f"docres_{task}{ext}", prompt_urls=prompt_urls, note=note)


if __name__ == "__main__":
    cleanup_tmp()
    load_model()
    print("DocRes demo:", "model loaded" if STATE["model"] is not None else STATE["error"])
    print("Open http://127.0.0.1:7860  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=7860, threaded=True, debug=False)
