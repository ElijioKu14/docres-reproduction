# Reproducing DocRes on an 8 GB GPU: document image restoration benchmarks and a local demo

An independent reproduction of **DocRes** (Zhang et al., CVPR 2024), a single Restormer model that handles five
document restoration tasks: dewarping, deshadowing, appearance enhancement, deblurring and binarization. The model
is told which task to do through a "dynamic task-specific prompt": a 3-channel map computed from the input with
classical image processing and stacked onto the RGB image. Using the authors' released weights on one RTX 3070
(8 GB), this project re-runs the paper's benchmark (Table 1) with our own evaluation scripts, matches **5 of the 8
entries within 0.1 dB / 0.1 FM point**, explains the one large gap, measures how memory and speed behave on a small
GPU, and wraps the model in a local web demo.

![DocRes method: classical prompt maps feed a shared Restormer](results/03_figures/fig_method.png)

## Key results

Paper = Table 1, DocRes row. "Ours" = official weights and upstream inference code (fp16), scored with
[`tools/run_benchmark.py`](tools/run_benchmark.py) following the upstream `eval.py` protocol.

| Task | Dataset (N) | Metric | Paper | Ours | Status |
|---|---|---|---|---|---|
| Deshadowing | Jung (87) | PSNR / SSIM | 23.02 / 0.9089 | 23.10 / 0.9110 | Matched |
| Deshadowing | OSR (237) | PSNR / SSIM | 21.64 / 0.9370 | 17.37 / 0.9234 | Gap explained, not closed |
| Appearance | RealDAE (150) | PSNR / SSIM | 24.65 / 0.9219 | 24.66 / 0.9220 | Matched |
| Appearance | DocUNet* (130) | PSNR / SSIM | 17.60 / 0.7598 | 17.60 / 0.7599 | Matched |
| Deblurring | TDD (1600) | PSNR / SSIM | 27.35 / 0.9723 | 27.36 / 0.9727 | Matched |
| Binarization | DIBCO'18 (10) | FM / pFM / PSNR | 89.82 / 94.33 / 19.35 | 89.76 / 94.25 / 19.28 | Matched (2 images via a tiled fallback) |
| Dewarping | DIR300 (300) | MS-SSIM / LD / AD | 0.6264 / 6.83 / 0.241 | 0.6256 / 4.57–12.10 / 0.251–0.403 | Approximate (Python re-implementation of the MATLAB metrics) |
| Deshadowing | Kligler (300) | SSIM / PSNR | 0.9005 / 27.14 | not evaluated | Dataset only on Baidu Pan |

Main findings (details in [docs/results.md](docs/results.md) and [docs/observations.md](docs/observations.md)):

- **The OSR gap is a ground-truth tone mismatch, not a restoration failure.** OSR's ground truth keeps the grey
  camera paper tone (mean intensity 171), while DocRes whitens the paper (mean 204). After aligning each output's
  per-channel mean and standard deviation to its ground truth (a diagnostic, not a valid metric), OSR rises from
  17.37 to 24.94 dB, while Jung only rises by 2.0 dB. Across OSR images, PSNR correlates at -0.95 with the
  brightness offset. Running in fp32 changes nothing (17.38 dB).
- **8 GB is enough, but only just.** Peak memory grows linearly with pixel count (about 4.4 KiB per input pixel in
  fp16). Dedicated VRAM holds inputs up to about 1120 x 1120. Above that the driver spills into system RAM and time
  per image rises 2–8x; at the model's 1600 x 1600 cap (11.1 GB) a deshadowing or appearance pass takes about 13 s
  instead of under 1 s.
- **Binarization has no size cap,** so two DIBCO'18 pages ran out of memory. A tiled fallback (1024 px tiles, 128 px
  overlap, prompt computed on the full page) fixes this and costs at most 0.32 FM/pFM points even when forced on
  all 10 images.
- **Failure cases are informative:** deblurring at the strongest blur level produces sharp but wrong letters
  ("states" -> "statcs"), appearance enhancement assumes light paper, and in the end-to-end chain dewarping errors
  persist because later steps can't fix geometry.

![Runtime and peak memory vs input size on the RTX 3070](results/03_figures/fig_runtime.png)

![OSR best, median and worst cases: DocRes whitens the paper, the ground truth stays grey](results/03_figures/fig_qual_osr.png)

![End-to-end chain on the repository samples: dewarping, deshadowing, appearance](results/03_figures/fig_e2e.png)

More figures (prompt maps, per-dataset best/median/worst cases, failure cases, PSNR histograms) are in
[`results/03_figures/`](results/03_figures/) as PNG and PDF.

## Limitations and what I'd improve

- **DIR300 dewarping scores are approximate.** The official metrics are MATLAB code built on SIFT flow. Without a
  MATLAB license I re-implemented them in Python with OpenCV optical flow. MS-SSIM lands within 0.001 of the paper,
  but LD and AD depend heavily on the flow method (the two methods I tried differ by 2.6x on LD), so they are not
  directly comparable. A MATLAB runner is included but has not been run.
- **Kligler was not evaluated,** because it is only distributed through Baidu Pan.
- **The OSR gap is explained but not closed.** I found no public note on how the paper's evaluation differs (ground
  truth version or preprocessing).
- **No training.** Everything uses the released checkpoint; the paper's training (8 x A6000, 100k steps) was out of
  scope, so the ablations in Table 2 were not reproduced.
- **The project stopped before an extension.** A natural next step, suggested by the RealDAE results, is an
  aspect-preserving or tiled alternative to the 1600 x 1600 square resize: within the same RealDAE subset, resized
  images score lower than native ones (shadow subset 23.81 vs 25.36 dB), though size and content are confounded.
- **Single machine, single run.** Timings are from one GPU whose driver spills into system RAM; other drivers would
  raise out-of-memory errors instead.

## Contents

```
.
├── README.md
├── docs/
│   ├── results.md              every measured number, with the command that produced it
│   ├── observations.md         15 observations from the figures and numbers
│   ├── datasets.md             where to get each dataset and the folder layout expected
│   └── upstream-patches.md     the 4 compatibility fixes made to the upstream code
├── patches/docres-compat.diff  the same fixes as a git patch
├── scripts/setup_docres.sh     clones upstream DocRes, applies the patch, downloads weights
├── tools/                      our scripts (upstream code is imported, never edited beyond the patch)
│   ├── docres_api.py           imports the upstream inference functions
│   ├── download_weights.py     fetches docres.pkl and mbd.pkl
│   ├── prepare_datasets.py     normalises raw datasets into <id>_in / <id>_gt pairs
│   ├── run_benchmark.py        Table 1 benchmark (+ fp32 mode, tiled binarization fallback)
│   ├── eval_dir300_py.py       DIR300 MS-SSIM / LD / AD in Python
│   ├── eval_msssim.py          first-pass DIR300 MS-SSIM
│   ├── diag_tone.py            OSR / Jung tone diagnostic
│   ├── subset_breakdown.py     RealDAE results by subset and inference path
│   ├── compare_reference.py    our sample outputs vs the authors'
│   ├── profile_tasks.py        time and peak memory per task, square-size sweep
│   ├── size_sweep_fine.py      finer sweep around the VRAM limit
│   ├── run_end2end_samples.py  end-to-end chain on the repository samples
│   ├── make_figures.py         all figures in results/03_figures
│   ├── remote_zip.py           extract part of a remote zip over HTTP range requests
│   └── matlab_eval/            runner for the official MATLAB DIR300 metrics (not run)
├── webapp/                     local Flask demo (app.py, templates/, test_webapp.py)
├── results/
│   ├── 01_smoke/               sample comparison, profiling and size sweeps (CSV)
│   ├── 02_benchmark/           per-image CSVs and summaries for every run, summary_table.md
│   └── 03_figures/             figures (PNG and PDF)
└── images/                     README images
```

## Tools used

Python · PyTorch · NumPy · OpenCV · scikit-image · SciPy · Matplotlib · Flask · Hugging Face Hub

## How to run

Tested with Python 3.11 and an NVIDIA GPU with 8 GB of memory. Run the commands from the repository root; on
Windows, run the setup script from Git Bash or follow its four steps by hand.

```
# 1. Environment: install PyTorch for your platform first (https://pytorch.org/get-started/locally/)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# 2. Upstream code + compatibility patch + weights (about 0.9 GB)
bash scripts/setup_docres.sh

# 3. Smoke test on the authors' samples
cd DocRes
python inference.py --im_path ./input/for_dewarping.png --task dewarping --save_dtsprompt 1
#    (repeat for deshadowing, appearance, deblurring, binarization and end2end; see docs/results.md section 1)
cd ..
python tools/compare_reference.py

# 4. Benchmarks: download the datasets first (docs/datasets.md)
python tools/prepare_datasets.py jung osr dibco2018 realdae dir300 tdd docunet_docaligner
python tools/run_benchmark.py --dataset jung        # also: osr, dibco2018, realdae, tdd, docunet_docaligner, dir300
python tools/eval_dir300_py.py                      # DIR300 metrics, after run_benchmark --dataset dir300

# 5. Figures and the demo
python tools/make_figures.py
python webapp/app.py                                # then open http://127.0.0.1:7860
```

**Not included:** the model weights (`docres.pkl` is 183 MB, over GitHub's file limit; `download_weights.py` fetches
both checkpoints from the `qubvel-hf/documents-restoration` Hugging Face Space, whose files have the same sizes as
the authors' OneDrive release), the datasets (see [docs/datasets.md](docs/datasets.md)), and the per-image output
images, which the scripts regenerate.

## Credits and about

- Paper: J. Zhang, D. Peng, C. Liu, P. Zhang and L. Jin, "DocRes: A Generalist Model Toward Unifying Document Image
  Restoration Tasks," CVPR 2024, pp. 15654–15664. [arXiv:2405.04408](https://arxiv.org/abs/2405.04408)
- Code and weights: [ZZZHANG-jx/DocRes](https://github.com/ZZZHANG-jx/DocRes) (MIT License). It is not copied
  into this repository; `scripts/setup_docres.sh` clones it.
- Datasets: Jung, OSR, DIBCO 2018, RealDAE, DIR300, TDD and DocUNet (DocAligner release), via the authors'
  [Recommendations-Document-Image-Processing](https://github.com/ZZZHANG-jx/Recommendations-Document-Image-Processing)
  list. The qualitative figures show crops from these datasets for illustration.
- DIR300 evaluation protocol: [DocGeoNet](https://github.com/fh2019ustc/DocGeoNet),
  [PaperEdge](https://github.com/cvlab-stonybrook/PaperEdge) and Ce Liu's SIFT flow.

The code in this repository (everything except the upstream project it clones) is under the MIT License.

Image processing course paper-study project, 2026.
