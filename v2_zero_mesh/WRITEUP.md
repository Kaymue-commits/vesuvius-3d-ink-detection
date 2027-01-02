# 3D Ink Detection: zero-mesh reader ensemble with in-crop surface-normal contrast subtraction

## Summary

The submitted model, track2_package_final, is the frozen package v2 (internal name f4_csub_b05_nms4). It detects ink directly in the 3D CT volume. It uses no segmentation or mesh at inference. All weights are frozen public pretrained checkpoints; we trained no weights.

## Method

For each crop of at most 256 x 256 x 256 voxels:

1. **Reader ensemble (ens65).** The frozen readers reader-v3 and reader-v4 are run on the crop with weighted-least-squares curved sampling (WLS mode, writeback sigma 1.5, truncation 3), polarity -1, and 4-fold rotation test-time augmentation (rot4 TTA). Their outputs are combined as 0.65 * reader-v3 + 0.35 * reader-v4, then passed through relu_gamma with threshold 0.25 and gamma 1.5. This gives ens65.
2. **In-crop surface prediction.** The surface_m7_nnunet model predicts a surface probability inside the same crop (patch 128, stride 96). The sheet normal is the principal direction of the structure tensor of the Gaussian-smoothed m7 prediction (sigma 1.5). If an umbilicus is supplied, the normal is oriented radially outward; the post-processing terms below are invariant to the normal sign.
3. **Contrast subtraction along the normal.** pred = clip(ens65 - 0.5 * mean(ens65 sampled at +18 and -18 voxels along the normal), 0). This suppresses ink-like responses that continue onto neighbouring sheets.
4. **NMS Gaussian.** The result is multiplied by exp(-0.5 * (d_peak / 4)^2), where d_peak is the signed distance along the normal to the nearest m7 ridge within +-8 voxels, with parabolic refinement. This concentrates the prediction on the sheet centre.
5. **Tiling.** Volumes are processed as 256^3 crops with stride 128. Overlapping predictions are combined with border50_ramp80 weights (weight 0 within 50 voxels of an interior crop border, rising linearly to 1 at 80 voxels) and divided by the sum of weights. Crops with less than 1% nonzero voxels are written as zero.

The output is a continuous float16 3D volume. No threshold is applied.

## Compliance

- Each crop prediction uses only the voxels of that crop and, optionally, the umbilicus file. The m7 surface prediction is computed from the current crop only.
- No mesh, segmentation, external surface or neighbouring-crop information is used. Overlap blending is the weighted tiling described above.
- Crop size is at most 256^3.
- The same weights and settings are used for every scroll.
- No weights were trained by us. Post-processing constants were selected on the 14 legal4 volumes from PHerc1667, PHerc0139, PHerc0009B and PHerc0814 (see training_regions/TRAINING_REGIONS.md).
- No Paris 4 data was used.

## Legal4 results

legal4 contains 14 volumes: eight 256^3 or 384^3 volumes from PHerc1667, PHerc0139 and PHerc0009B, and six 128^3 volumes from PHerc0814. Metrics are averaged within each scroll and then across scrolls. AUC is the area under the ROC (receiver operating characteristic) curve of the recto slab mean over offsets -2, 0, +2. recto_share is the recto slab mean divided by the sum of the recto mean and the four neighbour-slab means at offsets -36, -18, +18 and +36.

| Method | 4-scroll AUC | 3-scroll 256^3+ AUC | 3-scroll 256^3+ recto_share | Source |
|---|---:|---:|---:|---|
| baseline ens65 | 0.76921 | 0.77227 | 0.3832 | Batch 13c |
| v2 (submitted) | 0.76242 | 0.77263 | 0.5332 | Batch 13c |
| v3 (blend_sig3m7f_w07_f4) | 0.76646 | 0.77943 | 0.6240 | Batch 13c |
| 0.70 v2 + 0.30 v3 | 0.77380 | 0.78385 | 0.5475 | Batch 14 |
| 0.70 v2 + 0.30 v3, tangential smoothing sigma 0.75 | 0.77528 | 0.78553 | 0.5475 | Batch 14 |

Batch 14 re-ran v2 and measured 4-scroll AUC 0.76244, 3-scroll AUC 0.77263 and recto_share 0.5332.

Batch 14 acceptance rules, fixed before the runs: 4-scroll AUC >= 0.76042; 3-scroll 256^3+ recto_share >= 0.5532; fixed-patch stroke fragmentation <= 1.10 times v2. Both blends passed the AUC and fragmentation checks but failed the recto_share check (0.5475). Fragmentation relative to v2 was 0.9984 for the blend and 0.9981 for the tangential variant. The pre-registered fallback is v2, which is the submitted model. The fragmentation values of all methods were very close (0.1764 to 0.1773), which suggests this metric is dominated by the sparse annotation layout.

## PHerc0841 results

PHerc0841 was inspected repeatedly during development (Batches 9 to 14), so these numbers are not an independent held-out test. AUC values drop non-finite samples, the convention used for v2.

| Version | 10-box AUC | 10-box recto_share | w02 +18 neighbour / recto |
|---|---:|---:|---:|
| v1 (ens65 baseline package) | 0.83152 | 0.3534 | 1.14675 |
| v2 | 0.80361 | 0.4276 | 0.99042 |
| v3 | 0.77232 | 0.4675 | 0.76233 |
| final (frozen v2), Batch 14 gate | 0.80353 | 0.4276 | 0.99081 |

The Batch 14 gate ran once on the frozen final package, starting 2027-01-02 08:06:39 Beijing time. Stage-A results pending

Images:

- images/b14_0841_w00_v1_v2_v3_final.png, images/b14_0841_w01_v1_v2_v3_final.png, images/b14_0841_w02_v1_v2_v3_final.png
- images/PHerc0841_w00_final_vs_gt.png, images/PHerc0841_w01_final_vs_gt.png, images/PHerc0841_w02_final_vs_gt.png
- images/b13c_legal4_visual_check.png

## Limitations

- v2 improves sheet localisation over the ens65 baseline (3-scroll recto_share 0.3832 to 0.5332) but its 4-scroll AUC is lower than the baseline (0.76242 vs 0.76921).
- On 0841, the letters are only partly visible. w00 and w01 show some letter-like strokes; w02 is mostly a blurred patch, and the +18 neighbour response on w02 is almost as strong as the recto response.
- The method depends on the m7 surface prediction being reliable inside each crop.
- Runtime is about 45 seconds per 256^3 crop on one AMD Radeon PRO W7900D in the package test (repeat run 38.5 seconds).

## Runtime

See README.md for commands, environment, GPU memory and timing.
