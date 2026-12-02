# Observations

Based on the figures in [`results/03_figures/`](../results/03_figures/) and the numbers in [results.md](results.md).
Every number was measured on the test machine (RTX 3070, 8 GB).

1. **The reproduction is faithful where the data allow it.** The classical DTSPrompt maps are bit-identical (or ±1)
   to the authors' shipped samples, and network outputs match theirs at 40–64 dB (results §1.1). Jung (23.10 vs
   23.02 dB), RealDAE (24.66 vs 24.65 dB), TDD (27.36 vs 27.35 dB), DocUNet* (17.60 vs 17.60 dB) and DIBCO'18
   (FM 89.76 vs 89.82) reproduce Table 1 within 0.1. fp32 vs fp16 (≤0.01 dB) and the JPEG
   round-trip of the protocol (≤0.01 dB) make no difference (`fig_psnr_hist`).
2. **OSR is a metric/target mismatch, not a restoration failure.** DocRes removes the shadows and whitens the paper,
   while OSR's GT is a grey camera photo (`fig_qual_osr`, `fig_failures` rows 2–3). The standard score is 17.37 dB
   (paper 21.64). After aligning each output's per-channel mean/std to its GT it is 24.94 dB, and
   corr(PSNR, |brightness offset|) = −0.95. Under the standard protocol DocRes barely beats "do nothing"
   (17.37 vs 17.14 dB), although it visibly removes the shadow.
3. **Capture conditions drive per-image variance more than content does.** OSR spans 10.8–30.6 dB. The median (012_021)
   and the worst image (012_025) are the *same page* under different lighting. Jung is tighter (16.5–27.5 dB,
   IQR ≈22–24.4 dB) because its GT follows the same whitened-paper convention as DocRes (fitted gain 1.00).
4. **Jung's worst case is a large, hard-edged shadow over a colour figure** (rect_13, 16.5 dB). The shadow is mostly
   removed, but the page stays greyer than the brighter GT. Jung's best cases are text-only pages with mild shading.
5. **Binarization fails on non-text dark structures and faint ink** (`fig_qual_dibco2018`, `fig_failures` row 4).
   In DIBCO'18 image 5 (FM 72.3) the dark book edge is segmented as ink and faint strokes break up. High-contrast
   iron-gall ink (image 6) reaches FM 97.5.
6. **The prompts really are cheap, interpretable classical maps** (`fig_prompts`). The deshadowing background estimate
   isolates the shadow shape almost cleanly, and the appearance map is essentially a text/line sketch on white.
   Two prompts carry less information than their 3 channels suggest: the deblurring prompt repeats one Sobel map 3×,
   and for dewarping the x/y coordinate maps are identical for every image, so only the MBD mask is image-dependent.
7. **Memory grows linearly with pixel count, at the same rate for every task** (`fig_runtime`, right). Jung, OSR, DIBCO and
   the square sweep all lie on one line (≈4.3 KiB per input pixel in fp16). The 8 GB card holds ≈1.25 MP (≈1120²)
   in dedicated VRAM. Beyond that the Windows driver spills into system RAM and time per pixel rises 2–8× (`fig_runtime`, left).
   15 of the 87 Jung images are already in this regime (≈2.5–3.6 s instead of ≈0.3 s).
8. **Binarization has no input-size cap**, so DIBCO pages above ≈3 MP OOM even with the RAM spill. Our tiled fallback
   (1024² tiles, 128 px overlap, prompt computed globally) costs ≤0.32 FM/pFM points when forced on all 10 images, so
   tiling is a viable memory fix for this task.
9. **The 1600² square-resize path matters on real phone photos.** No Jung or OSR image reaches 1600 px, but 113 of
   150 RealDAE images do. Within the same subset, those images score lower than the native-resolution ones (shadow
   23.81 vs 25.36 dB, SSIM 0.883 vs 0.963; bleed 26.93 vs 27.27 dB), and all four worst RealDAE images are on the
   resize path. Size and content are confounded with the path, so this motivates, but does not prove, an
   aspect-preserving or tiled alternative.
10. **End2end chaining (`fig_e2e`):** step 1 (dewarping) flattens all five pages well. Step 2 (deshadowing) removes
    only part of strong shadows (190_in, 208_in still show them). Step 3 (appearance) does most of the visible
    cleanup and also boosts saturation and contrast (yellow and red regions). Errors from step 1, such as the fold line
    in 151_in, persist to the final image because later steps can't fix geometry. We see errors *persisting* rather
    than clearly *amplifying*, but without GT this is a qualitative judgement. The chain costs ≈30 s per 12 MP photo
    on this GPU (two 1600² passes in the RAM-spill regime).
11. **Dewarping (DIR300) is robust, but MS-SSIM mixes geometry with illumination** (`fig_qual_dir300`). DocRes raises
    MS-SSIM on all 300 images (mean 0.601 vs 0.310 for the raw photo; Python re-implementation). The median case is
    geometrically flat but keeps the photo's diagonal shading, which the flat-scan GT doesn't have. In the worst case
    (id 230, 0.266) a strip of the orange background stays at the page edge, and on a dark text-dense page this small
    misregistration costs a lot of MS-SSIM. Dewarping only resamples pixels and never changes illumination, which is why
    the end2end chain needs the later steps.
12. **RealDAE by subset** (`fig_qual_realdae`, results §2.4): bleed-through 27.07 dB > shadow 24.31 dB > colour
    22.60 dB. The best case (a Chinese text page, 34.0 dB) is crisp and white. The worst case (13.6 dB,
    `fig_failures` last row) is a real restoration failure, unlike OSR's: the darkest part of a strong shadow becomes
    a dark streaky texture instead of white paper. Appearance enhancement is also the slowest benchmark here
    (≈13 s/image on the 1600² path vs ≈0.5 s native), because of the RAM spill measured in the smoke test.
13. **Deblurring can invent characters** (`fig_qual_tdd`, `fig_failures`). TDD matches the paper on average (27.36 dB), and
    light blur is almost perfectly undone (best 43.0 dB). At the strongest blur level (n_15) the output looks sharp,
    but some letters are wrong ('livelocks' → 'livfocks', 'states' → 'statcs'). PSNR (18.3 dB) understates how misleading
    that is for a reader or an OCR engine.
14. **Appearance enhancement assumes light paper** (`fig_qual_docunet_docaligner`). DocUNet* matches the paper exactly (17.60 dB),
    and receipts and magazine pages come out clean. The worst case (8_2, 10.6 dB) is light text on dark paper: DocRes
    brightens the background to grey-blue while the GT stays black.
15. **DIR300 with a closer-to-MATLAB protocol** (results §2.6, approximate Python re-implementation; not directly comparable to the paper): MS-SSIM 0.6256 (paper 0.6264). LD/AD
    with optical flow instead of SIFT flow bracket or slightly exceed the paper (LD 4.57–12.10 vs 6.83; AD 0.251–0.403 vs 0.241), and the sanity
    check holds: the raw photo is 3.8–5.2× worse. Small protocol details matter: area resizing plus skimage SSIM had given 0.6012.
