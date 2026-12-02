# DIR300 evaluation with the official MATLAB protocol (optional)

The paper reports DIR300 dewarping scores (MS-SSIM, LD, AD) computed with MATLAB code from other projects.
We had no MATLAB license, so the numbers in this repository come from a Python re-implementation,
[`tools/eval_dir300_py.py`](../eval_dir300_py.py). It follows the MATLAB code closely but replaces SIFT flow with
OpenCV optical flow, so its LD and AD are approximate and not directly comparable to the paper.

[`run_dir300_docres.m`](run_dir300_docres.m) is a runner for anyone who has MATLAB. **We have not run it.**

## Get the protocol code

The third-party files are not included here. Put them in this folder:

| Folder | Source | Files used |
|---|---|---|
| `docgeonet/` | [fh2019ustc/DocGeoNet](https://github.com/fh2019ustc/DocGeoNet) @ `ead1d371b3c6eefdc054b4d6e633e561c83ef80e` | `ssim_ld_eval_DIR300.m`, `evalUnwarp.m` (MS-SSIM, LD) |
| `paperedge/` | [cvlab-stonybrook/PaperEdge](https://github.com/cvlab-stonybrook/PaperEdge) @ `3647958e9c93279bbd196d60148d0f63dab17643` | `evalAlignedUnwarp.m`, `alignLD.m`, `siftFlow.m` (AD) |
| `SIFTflow/` | [Ce Liu's SIFT flow](https://people.csail.mit.edu/celiu/SIFTflow/) (`SIFTflow.zip`) | `mexDenseSIFT`, `mexDiscreteFlow`, `SIFTflowc2f.m` |

Both repos ship an `evalUnwarp.m` with the same maths. The runner puts DocGeoNet's first on the path because it is
the official DIR300 interface.

## Requirements

- MATLAB with the Image Processing Toolbox. The DIR300 authors used R2019a and note that scores vary slightly
  between MATLAB versions.
- The SIFT flow MEX files. If the precompiled ones don't load on your system, compile them with a C++ compiler
  supported by MATLAB:
  ```
  cd tools/matlab_eval/SIFTflow/mexDenseSIFT;    mex mexDenseSIFT.cpp Matrix.cpp Vector.cpp
  cd ../mexDiscreteFlow;                         mex mexDiscreteFlow.cpp BPFlow.cpp Stochastic.cpp
  ```

## Run

First produce the DocRes outputs with `python tools/run_benchmark.py --dataset dir300`. Then, from the repository root:

```
matlab -batch "run('tools/matlab_eval/run_dir300_docres.m')"
```

SIFT flow is slow, so expect a long run for 300 images. The results go to `results/02_benchmark/dir300/matlab_metrics.csv`
and `matlab_summary.txt`.
