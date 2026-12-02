# Changes to the upstream DocRes code

Upstream: [ZZZHANG-jx/DocRes](https://github.com/ZZZHANG-jx/DocRes) at commit
`d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560`. The full diff is
[`patches/docres-compat.diff`](../patches/docres-compat.diff), and `scripts/setup_docres.sh` applies it.

No model or prompt logic was changed. Our own code lives in `tools/` and `webapp/` and calls the upstream functions
unchanged.

| # | File | Before -> After | Reason |
|---|---|---|---|
| 1 | `utils.py` (2 lookup tables) | `dtype=np.bool` -> `dtype=bool` | `np.bool` was removed in NumPy 1.24. Used by the binarization metric's skeleton lookup tables. |
| 2 | `utils.py` (2 places) | `.astype(np.bool)` -> `.astype(bool)` | Same reason. |
| 3 | `loaders/docres_loader.py` (3 places) | `.astype(np.float)` -> `.astype(float)` | `np.float` was removed in NumPy 1.24. Training code only. |
| 4 | `eval.py` | `structural_similarity(pred, gt, multichannel=True)` -> `structural_similarity(pred, gt, channel_axis=-1, data_range=255)` | `multichannel` was removed in scikit-image 0.19. `data_range=255` matches the uint8 inputs. |

PyTorch 2.14 loads both official checkpoints (`docres.pkl`, `mbd.pkl`) with its default `torch.load` settings, so no
change was needed there.

## Upstream logic reused in our tools (not patches)

- `tools/run_benchmark.py::binarization_tiled` is a copy of `inference.binarization` (same prompt computed on the
  full image, same softmax and argmax, same padding crop). Only the network call changes: it runs on 1024 x 1024 tiles
  with 128 px overlap, and the softmax outputs are blended with linear ramps. It is used only as the out-of-memory
  fallback (two DIBCO'18 images on an 8 GB GPU) or with `--force_tiled`.
- `tools/run_benchmark.py::FP32Model` wraps the model so that `.half()` does nothing and the forward pass casts the
  input to float32. `--fp32` uses it to run the upstream task functions in fp32 without editing them.
- `tools/docres_api.py` handles three upstream quirks: `inference.py` uses relative paths (so we change into
  `DocRes/`), there are two `utils.py` files (so `DocRes/` goes first on `sys.path`), and `inference.DEVICE` is only
  defined under `__main__` (so we set it after import).
