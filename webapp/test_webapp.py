"""Test: drive the running demo server with urllib only (no extra tools).

Start the server first (python webapp/app.py), then: python webapp/test_webapp.py
Checks /health, the six tasks on the repo samples vs the smoke-test CLI outputs in results/01_smoke/images (PSNR >= 40 dB or identical),
one large RealDAE photo, a non-image file and an empty submit. Writes webapp/test_results.json.
"""
import json
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

BASE = "http://127.0.0.1:7860"
P = Path(__file__).resolve().parents[1]
SMOKE = P / "results" / "01_smoke" / "images"
CASES = [("dewarping", "for_dewarping.png", "for_dewarping_dewarping.png"),
         ("deshadowing", "for_deshadowing.jpg", "for_deshadowing_deshadowing.jpg"),
         ("appearance", "for_appearance.png", "for_appearance_appearance.png"),
         ("deblurring", "for_debluring.png", "for_debluring_deblurring.png"),
         ("binarization", "for_binarization.png", "for_binarization_binarization.png"),
         ("end2end", "for_end2end.png", "for_end2end_end2end.png")]


def post(task, filename, data):
    b = "----docres" + secrets.token_hex(8)
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"task\"\r\n\r\n{task}\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(BASE + "/run", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), time.perf_counter() - t0


def get_image(url):
    with urllib.request.urlopen(BASE + url, timeout=60) as r:
        ctype = r.headers.get("Content-Type", "")
        return ctype, cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_UNCHANGED)


res = {}
with urllib.request.urlopen(BASE + "/health", timeout=30) as r:
    res["health"] = json.loads(r.read())
print("health:", res["health"])
for task, src, ref in CASES:
    code, j, wall = post(task, src, (P / "DocRes" / "input" / src).read_bytes())
    row = dict(http=code, ok=j.get("ok"), server_s=j.get("seconds"), wall_s=round(wall, 2), error=j.get("error"))
    if j.get("ok"):
        ctype, out = get_image(j["result_url"])
        refimg = cv2.imread(str(SMOKE / ref), cv2.IMREAD_UNCHANGED)
        row["content_type"] = ctype
        row["is_image"] = out is not None
        row["n_prompts"] = len(j["prompt_urls"])
        if out is not None and refimg is not None and out.shape == refimg.shape:
            same = bool(np.array_equal(out, refimg))
            row["identical_to_cli"] = same
            row["psnr_vs_cli"] = float("inf") if same else round(peak_signal_noise_ratio(refimg, out, data_range=255), 2)
        else:
            row["shape_mismatch"] = [None if out is None else out.shape, None if refimg is None else refimg.shape]
        row["pass"] = bool(row.get("is_image") and (row.get("identical_to_cli") or (row.get("psnr_vs_cli") or 0) >= 40))
    res[task] = row
    print(task, row)

big = sorted((P / "datasets" / "eval" / "realdae").glob("color__*_in.*"))[0]
h, w = cv2.imread(str(big)).shape[:2]
code, j, wall = post("appearance", big.name, big.read_bytes())
res["large_realdae"] = dict(file=big.name, size=f"{w}x{h}", http=code, ok=j.get("ok"), server_s=j.get("seconds"),
                            wall_s=round(wall, 2), error=j.get("error"))
print("large:", res["large_realdae"])
code, j, _ = post("deshadowing", "notes.txt", b"this is not an image")
res["non_image"] = dict(http=code, ok=j.get("ok"), error=j.get("error"))
code, j, _ = post("deshadowing", "fake.png", b"not really a png")
res["fake_png"] = dict(http=code, ok=j.get("ok"), error=j.get("error"))
code, j, _ = post("deshadowing", "", b"")
res["empty_submit"] = dict(http=code, ok=j.get("ok"), error=j.get("error"))
print("non-image:", res["non_image"], "\nfake png:", res["fake_png"], "\nempty:", res["empty_submit"])
(Path(__file__).parent / "test_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
