# Results

Every number below was measured on the test machine unless it is labelled "paper". Paper numbers are the DocRes row
of Table 1 in Zhang et al., CVPR 2024.

**Test machine:** NVIDIA RTX 3070 (8 GB, also driving the display), AMD Ryzen 5 7500F, 16 GB RAM, Python 3.11,
PyTorch 2.14.1 (CUDA 13.0), NumPy 1.26.4, OpenCV 4.11, scikit-image 0.26. Official DocRes weights, upstream inference
code in fp16 as released.

**Memory note.** The GPU driver on this machine lets allocations above the 8 GB of VRAM spill into shared system RAM
instead of raising an out-of-memory error (the driver default, left unchanged). DocRes at its 1600 x 1600 input cap
needs about 11.1 GB, so it runs, but about 7x slower per pixel (section 1.3).

## 1. Smoke test on the repository samples

### 1.1 Our outputs vs the authors' shipped outputs

Commands (inside `DocRes/`): `python inference.py --im_path ./input/<file> --task <task> --save_dtsprompt 1` for the
six sample images. Comparison: `python tools/compare_reference.py` -> `results/01_smoke/compare_author.csv`.
PSNR is ours vs the authors' (inf = bit-identical).

| Task | Sample (H x W) | Output PSNR (dB) | max abs diff | % pixels differing | Prompt ch. 1 / 2 / 3 |
|---|---|---|---|---|---|
| dewarping | 4032 x 3024 | 40.28 | 114 | 53.2 | inf / inf / 38.33 (mask: 0.17 % of pixels differ) |
| deshadowing | 2634 x 2093 (JPEG) | 54.64 | 5 | 15.7 | inf / inf / inf |
| appearance | 3136 x 2352 | 63.76 | 21 | 2.5 | inf / inf / inf |
| deblurring | 200 x 200 | 62.97 | 1 | 3.3 | 77.92 / 77.92 / 77.92 (+-1 on 0.1 % of pixels) |
| binarization | 811 x 1504 | 51.83 | 255 | 0.001 | inf / 89.94 / inf |
| end2end | 4032 x 3024 | 44.71 | 210 | 61.7 | (not saved) |

The classical prompts are effectively identical. The network outputs differ only at fp16 and library noise level
(40 dB or more). The largest differences are in dewarping. They come from a slightly different document mask from
the MBD segmentation network (fp32, different cuDNN), which moves edge pixels in the warped output and then carries
into end2end.

### 1.2 Time and peak GPU memory per task

Command: `python tools/profile_tasks.py` -> `results/01_smoke/profile.csv`. Model loaded once, one warm-up, three
repeats, timed with `torch.cuda.synchronize()`. Peak = `torch.cuda.max_memory_allocated()`. Times include prompt
computation and CPU pre- and post-processing.

| Task | Sample H x W | Network input | Time per image (s) | Peak alloc (MiB) | Peak reserved (MiB) |
|---|---|---|---|---|---|
| dewarping | 4032 x 3024 | 256 x 256 fp32 (+ MBD mask net at 448 x 448) | 1.43–1.47 (first call 2.07) | 1 049 | 1 710 |
| deshadowing | 2634 x 2093 | 1600 x 1600 fp16 (resized) | 13.0–13.2 | 11 113 | 13 772 |
| appearance | 3136 x 2352 | 1600 x 1600 fp16 (resized) | 13.2–13.5 | 11 113 | 13 772 |
| deblurring | 200 x 200 | 200 x 200 fp16 | 0.04 | 211 | 284 |
| binarization | 811 x 1504 | 816 x 1504 fp16 | 0.87–0.90 | 5 347 | 6 688 |

### 1.3 Largest input that fits in 8 GB (deshadowing and appearance)

Commands: `python tools/profile_tasks.py` and `python tools/size_sweep_fine.py` -> `results/01_smoke/size_sweep.csv`,
`size_sweep_fine.csv`. Square resizes of the deshadowing sample.

| Square size | Time (s) | ms per MP | Peak alloc (MiB) | Peak reserved (MiB) |
|---|---|---|---|---|
| 800 | 0.45 | 706 | 2 806 | 3 488 |
| 960 | 0.63 | 681 | 4 024 | 5 014 |
| 1040 | 0.71 | 658 | 4 719 | 5 864 |
| **1120** | **0.81** | **646** | **5 464** | **6 788** |
| 1200 | 1.50 | 1 044 | 6 267 | 7 776 |
| 1280 | 3.34 | 2 038 | 7 125 | 9 230 |
| 1360 | 5.25 | 2 836 | 8 044 | 9 974 |
| 1440 | 8.45 | 4 077 | 9 010 | 11 162 |
| 1520 | 10.58 | 4 579 | 10 035 | 12 428 |
| 1600 (cap) | 12.7–13.3 | about 5 100 | 11 113 | 13 772 |

Appearance gives the same memory figures (same network, same input size). There was no CUDA out-of-memory error at
any size, because upstream caps inputs at 1600 x 1600 and the driver spills into system RAM. Dedicated VRAM holds
inputs up to about 1120 x 1120 (1.25 MP); above that, throughput drops 2–8x. Peak memory grows linearly with pixel
count, about 4.4 KiB per pixel in fp16.

## 2. Benchmark reproduction

Script: [`tools/run_benchmark.py`](../tools/run_benchmark.py). It wraps the upstream task functions unchanged and
follows the upstream `eval.py` protocol: the prediction is saved in the input's file format, read back, and then
scored. It also logs "lossless" scores computed on the in-memory output. Per-image CSVs and summaries are in
`results/02_benchmark/<run>/`, and an auto-generated table is in
[`results/02_benchmark/summary_table.md`](../results/02_benchmark/summary_table.md).

### 2.1 Reproduction table

| Dataset (N) | Metric | Paper | Ours | Difference | Command | Note |
|---|---|---|---|---|---|---|
| Jung (87) | PSNR / SSIM | 23.02 / 0.9089 | **23.10 / 0.9110** | +0.08 / +0.0021 | `--dataset jung` | matches |
| OSR (237) | PSNR / SSIM | 21.64 / 0.9370 | **17.37 / 0.9234** | -4.27 / -0.0136 | `--dataset osr` | does not match, see 2.2 |
| OSR (237), fp32 | PSNR / SSIM | 21.64 / 0.9370 | 17.38 / 0.9235 | -4.26 / -0.0135 | `--dataset osr --fp32` | fp32 doesn't change it |
| DIBCO'18 (10) | FM / pFM / PSNR | 89.82 / 94.33 / 19.35 | **89.76 / 94.25 / 19.28** | -0.06 / -0.08 / -0.07 | `--dataset dibco2018` | matches; 2 of 10 images use the tiled fallback |
| DIBCO'18, all tiled | FM / pFM / PSNR | 89.82 / 94.33 / 19.35 | 89.68 / 94.01 / 19.19 | -0.14 / -0.32 / -0.16 | `--dataset dibco2018 --force_tiled` | tiling ablation |
| RealDAE (150) | PSNR / SSIM | 24.65 / 0.9219 | **24.66 / 0.9220** | +0.01 / +0.0001 | `--dataset realdae` | matches; 113 of 150 images take the 1600 x 1600 resize path |
| DocUNet* (130) | PSNR / SSIM | 17.60 / 0.7598 | **17.60 / 0.7599** | +0.00 / +0.0001 | `--dataset docunet_docaligner` | matches |
| TDD (1600) | PSNR / SSIM | 27.35 / 0.9723 | **27.36 / 0.9727** | +0.01 / +0.0004 | `--dataset tdd` | matches |
| DIR300 (300) | MS-SSIM | 0.6264 | **0.6256** | (-0.0008) | `eval_dir300_py.py` | approximate Python re-implementation, see 2.5 |
| DIR300 (300) | LD (DIS / Farneback flow) | 6.83 | **12.10 / 4.57** | (brackets the paper) | same | approximate, see 2.5 |
| DIR300 (300) | AD (DIS / Farneback flow) | 0.241 | **0.403 / 0.251** | (above the paper) | same | approximate, see 2.5 |
| Kligler (300) | SSIM / PSNR | 0.9005 / 27.14 | not evaluated | | | only available through Baidu Pan |

"Lossless" variant (no JPEG re-encode before scoring): Jung 23.11 / 0.9122, OSR 17.38 / 0.9265, DIBCO identical
(BMP is lossless). The JPEG round trip in the upstream protocol costs at most 0.01 dB PSNR and about 0.001–0.003 SSIM.

Mean time per image (including prompt and pre/post-processing) and peak allocation: Jung 0.73 s / 7 036 MiB,
OSR 0.38 s / 2 297 MiB, DIBCO'18 1.31 s / 6 583 MiB (native path; the tiled fallback images peak at about 4.2 GB).

### 2.2 The OSR gap

- **Pairing and data are correct.** The images are byte-identical to the authors' own OSR examples in their
  Recommendations repository, there are 237 Control pairs (the paper's count), and no size mismatches.
- **Not precision:** fp32 gives 17.38 dB (fp16: 17.37 dB).
- **Not the resize path:** all OSR images are 544 x 960 and take the native path.
- **Cause: the tone of the ground truth.** OSR's ground truth is a shadow-free camera photo with grey paper (mean
  intensity 171), while DocRes whitens the paper (mean 204).

Diagnostic: `python tools/diag_tone.py osr jung` -> `results/02_benchmark/diag_tone_*.csv`, `diag_tone_summary.json`.

| Dataset | Version | PSNR (dB) | SSIM | Paper PSNR / SSIM |
|---|---|---|---|---|
| OSR (237) | (1) standard: mean of per-image PSNR (paper protocol) | 17.37 | 0.9234 | 21.64 / 0.9370 |
| OSR | (2) after per-channel mean/std alignment of each output to its ground truth | 24.94 | 0.9423 | |
| OSR | (3) dataset-level PSNR from the mean MSE: standard / aligned | 16.18 / 23.73 | | |
| OSR | reference: input unchanged, per-image mean / dataset-level | 17.14 / 16.00 | | |
| Jung (87) | (1) standard | 23.10 | 0.9110 | 23.02 / 0.9089 |
| Jung | (2) mean/std aligned | 25.08 | 0.9199 | |
| Jung | (3) dataset-level from the mean MSE: standard / aligned | 22.58 / 24.67 | | |
| Jung | reference: input unchanged, per-image mean / dataset-level | 14.87 / 14.17 | | |

Variants (2) and aligned (3) use the ground truth's own statistics, so they are diagnostics, not restoration metrics.

- A single fitted gain per channel gives OSR 24.94 dB (gain 0.844) but Jung only 24.29 dB (gain 1.001), so Jung's
  ground truth already follows the whitened-paper convention.
- The correlation between per-image PSNR and the brightness offset |mean prediction - mean GT| is -0.95 on OSR
  (-0.75 on Jung). Per capture group, OSR PSNR ranges from 13.7 dB to 26.2 dB, following that offset.
- Removing only the global brightness and colour offset adds +7.6 dB on OSR but only +2.0 dB on Jung. DocRes removes
  the shadows well (aligned SSIM 0.942) but produces a different "clean paper" tone than OSR's ground truth.
- No public note explains how the paper reaches 21.64 dB. We checked the DocRes issues, the GCDRNet and DocAligner
  issues, and the authors' Recommendations deshadowing table. That table lists other learned methods on OSR at
  21.5–22.6 dB and the classical Kligler method at 17.84 dB, close to our do-nothing baseline (17.14 dB). So the
  paper's number is in line with the field and ours is the outlier, but we could not find the protocol difference.

### 2.3 RealDAE by subset and by inference path

Commands: `python tools/run_benchmark.py --dataset realdae`, `python tools/subset_breakdown.py --run realdae` ->
`results/02_benchmark/realdae/subset_breakdown.{csv,md}`.

| Group | N | PSNR | SSIM | s/img | mean MP |
|---|---|---|---|---|---|
| all | 150 | 24.66 | 0.9220 | 9.97 | 6.3 |
| bleed | 50 | 27.07 | 0.9608 | 7.74 | 2.96 |
| color | 50 | 22.60 | 0.8967 | 13.2 | 11.59 |
| shadow | 50 | 24.31 | 0.9086 | 8.96 | 4.36 |
| path = native | 37 | 26.44 | 0.9651 | 0.53 | 0.72 |
| path = resize to 1600 | 113 | 24.08 | 0.9079 | 13.06 | 8.13 |
| bleed, native / resize | 21 / 29 | 27.27 / 26.93 | 0.9670 / 0.9562 | | |
| shadow, native / resize | 16 / 34 | 25.36 / 23.81 | 0.9626 / 0.8832 | | |

Within the same subset, the 1600 x 1600 path scores lower than the native path. Image size and content are
confounded with the path, so this is suggestive, not causal. All four worst RealDAE images are on the resize path.

### 2.4 TDD deblurring

Only the test split was used: 1,600 pairs (100 documents x 16 blur levels), all 200 x 200. See
[datasets.md](datasets.md) for how to download just that split.

| | PSNR | SSIM | s/img | peak GPU |
|---|---|---|---|---|
| DocRes (ours, 1600/1600) | **27.36** | **0.9727** | 0.042 | 211 MiB |
| paper | 27.35 | 0.9723 | | |

### 2.5 DIR300 dewarping (approximate Python re-implementation)

**Not directly comparable to the paper.** The official evaluation is MATLAB code (MS-SSIM and LD from DocGeoNet, AD
from PaperEdge, both built on Ce Liu's SIFT flow). Without a MATLAB license, `tools/eval_dir300_py.py` mirrors that
code as closely as possible: rgb2gray weights, ground truth resized to an area of 598,400 px with antialiased bicubic
resizing, prediction resized to the ground-truth size, MATLAB-style SSIM and `impyramid`, the official MS-SSIM
weights, and PaperEdge's gradient mask, alignment and weighting for AD. The one thing it can't mirror is SIFT flow,
which is replaced by two OpenCV dense optical-flow methods: DIS (preset MEDIUM) and Farneback. LD and AD depend
strongly on the flow method.

Commands: `python tools/run_benchmark.py --dataset dir300` (outputs only), then
`python tools/eval_dir300_py.py` -> `results/02_benchmark/dir300/py_metrics.csv`, `py_metrics_summary.json`.

| Metric | Paper (MATLAB, SIFT flow) | DocRes, ours: DIS / Farneback | Unrestored photo: DIS / Farneback | DocRes better than the photo |
|---|---|---|---|---|
| MS-SSIM (higher is better) | 0.6264 | **0.6256** (flow-independent) | 0.3168 | 100 % of images |
| LD (lower is better) | 6.83 | **12.10 / 4.57** | 46.26 / 18.85 | 99.7 % / 99.7 % |
| AD (lower is better) | 0.241 | **0.403 / 0.251** | 2.087 / 1.181 | 100 % / 100 % |

MS-SSIM is within 0.001 of the paper. The two flow methods bracket the paper's LD, and AD comes out 0.01–0.16 above
it. As a sanity check, LD and AD are 3.8–5.2x lower for DocRes than for the unrestored photo. An earlier quick
version (`tools/eval_msssim.py`, area resizing and scikit-image SSIM) gave MS-SSIM 0.6012, which shows how much small
protocol details matter. A runner for the official MATLAB code is in
[`tools/matlab_eval/`](../tools/matlab_eval/README.md) but has not been run.

### 2.6 DocUNet* appearance enhancement

130 pairs from the DocAligner release of DocUNet. Input = `<k>_<m>_docaligner.png` (the photo aligned to the scan),
ground truth = `<k>_<m>_target.png` (the scan); the roles were checked pixel-exactly against the authors' examples.
All 130 inputs take the 1600 x 1600 path.

| | PSNR | SSIM | s/img | peak GPU |
|---|---|---|---|---|
| DocRes (ours, 130/130) | **17.60** | **0.7599** | 13.2 | 11.1 GB (RAM spill) |
| paper | 17.60 | 0.7598 | | |

## 3. End-to-end chain on the repository samples

Command: `python tools/run_end2end_samples.py` -> `results/03_figures/e2e_times.csv`. The chain is dewarping ->
deshadowing -> appearance. Time per image for the whole chain, including two passes through the 1600 x 1600 path:

| Image | H x W | Chain time (s) |
|---|---|---|
| 151_in | 4096 x 3072 | 32.72 |
| 189_origin | 4096 x 3072 | 29.93 |
| 190_in | 4096 x 3072 | 30.36 |
| 208_in | 3734 x 3446 | 30.13 |
| 218_in | 4624 x 3472 | 29.53 |
