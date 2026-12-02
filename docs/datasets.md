# Evaluation datasets

The datasets are not included in this repository. They belong to their authors, and together they are several GB.
The DocRes authors list download links for all of them in their
[Recommendations-Document-Image-Processing](https://github.com/ZZZHANG-jx/Recommendations-Document-Image-Processing)
repository.

Put each download under `datasets/raw/<name>/` with the layout below, then run

```
python tools/prepare_datasets.py jung osr dibco2018 realdae dir300 tdd docunet_docaligner
```

This copies every input/ground-truth pair byte for byte into `datasets/eval/<name>/<id>_in.<ext>` and
`<id>_gt.<ext>`, checks that both images load and have the same size, and logs any problem to
`datasets/eval/<name>/_mismatches.txt`.

| Name | Task | Pairs used | Layout expected under `datasets/raw/` | Notes |
|---|---|---|---|---|
| `jung` | deshadowing | 87 | `jung/x/PSNR/Original/*.jpg`, `jung/x/PSNR/GroundTruth/*.jpg` | |
| `osr` | deshadowing | 237 | `osr/x/Control_Original01/`, `Control_Original02/`, `Control_GT01/`, `Control_GT02/` | Control set only; the Natural set has no ground truth. |
| `dibco2018` | binarization | 10 | `dibco2018/x/dataset/*.bmp`, `dibco2018/x/gt/<name>_gt.bmp` | |
| `realdae` | appearance | 150 | `realdae/RealDAE/task_{bleed,color,shadow}_test/<name>_in.*`, `<name>_gt.*` | Test split only (50 per subset). Ids get a subset prefix, e.g. `bleed__<name>`. |
| `dir300` | dewarping | 300 | `dir300/dist/<n>.png` (photo), `dir300/gt/<n>.png` (flat scan) | Photo and scan sizes differ by design. About 3.9 GB. |
| `tdd` | deblurring | 1,600 | `tdd/test/test/<id>_n_<k>_blur.png`, `<id>_n_<k>_orig.png` | Test split only (100 documents x 16 blur levels). See below. |
| `docunet_docaligner` | appearance | 130 | `docunet_docaligner/DocUNet_from_DocAligner/<k>_<m>_docaligner.png`, `<k>_<m>_target.png` | Input = `_docaligner` (photo aligned to the scan), ground truth = `_target` (the scan). |
| `kligler` | deshadowing | not used | | Only available through Baidu Pan, so it was not evaluated. |

## Downloading only the TDD test split

The official TDD archive is a single 15.7 GB zip, of which the test split is about 0.2 GB. If the server supports
HTTP range requests, [`tools/remote_zip.py`](../tools/remote_zip.py) can read the zip's index and extract only the
members you need:

```
python tools/remote_zip.py list    <zip-url> test/
python tools/remote_zip.py extract <zip-url> test/test/ datasets/raw/tdd
```

For a public OneDrive or SharePoint share, add `--prime <share-url>` so the share page is opened first.
