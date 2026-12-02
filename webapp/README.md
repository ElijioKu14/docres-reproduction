# DocRes demo website (local)

A one-page local demo: upload a document photo, pick a task, click **Run**, and see the original and the result side
by side, with the processing time, the image size and a download link. It can also show the 3-channel task prompt
(DTSPrompt). It uses the official DocRes weights through [`tools/docres_api.py`](../tools/docres_api.py).

![Demo start page](../images/webapp-start.png)

## Start it

Finish the setup in the main [README](../README.md#how-to-run) first. Then, from the repository root:

```
python webapp/app.py
```

Open http://127.0.0.1:7860 and wait for the model to load (the console says when). Stop the server with Ctrl+C.

## Tasks

| Menu label | Task | What it does |
|---|---|---|
| Flatten a curved page | `dewarping` | Finds the page (MBD mask) and predicts a flattening grid; lighting is unchanged. |
| Remove shadows | `deshadowing` | Removes cast shadows, guided by a background estimate (dilation + median filter). |
| Clean up lighting/colour | `appearance` | Evens out lighting and makes the paper white, guided by a difference-from-background map. |
| Sharpen blurry text | `deblurring` | Deblurs text, guided by a Sobel gradient map. Works best on small text crops. |
| Black & white | `binarization` | Separates ink from paper, guided by a Sauvola threshold, a gradient map and the Sauvola result. |
| Flatten + remove shadows + clean up | `end2end` | Chains dewarping -> deshadowing -> appearance (no prompt view). |

## Known limits

- **Local only:** the server binds to 127.0.0.1, so other computers can't reach it. No accounts, no database.
- **One image at a time:** requests wait for the GPU in turn.
- **Large photos are slow.** For deshadowing and appearance, images of 1600 px or more are resized to 1600 x 1600.
  On an 8 GB GPU that needs about 11 GB, so the driver spills into system RAM and each run took about 13 s on the test
  machine (end2end about 30 s). Images under about 1.25 MP ran in under 1 s.
- Binarization of very large pages (above about 3 MP) falls back to tiled processing (1024 px tiles), and the page
  says so.
- Uploads and results are kept in `webapp/tmp/` under random names; files older than 1 hour are deleted on the next
  start.
- JPG and PNG only, up to 25 MB.

## Test

With the server running: `python webapp/test_webapp.py`. It checks `/health`, runs the six tasks on the repository
samples and compares them with the smoke-test outputs in `results/01_smoke/images/` (from
`tools/compare_reference.py`), sends one large RealDAE photo, a non-image file, a fake PNG and an empty form, and writes
`webapp/test_results.json`. The committed `test_results.json` is from the test machine: the five single tasks gave
outputs identical to the command-line runs, and end2end matched at 40.59 dB.
