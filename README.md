# ScrollPrize $150k 3D Ink Detection — Zero-Mesh Dense Inference Pipeline

A 100% compliant, zero-mesh, deterministic 3D ink detection pipeline operating strictly on `256³` CT crops (`<= 2.5 mm` per side) using frozen official `reader-v3` + `reader-v4` weights, local-normal WLS curved-sheet unrolling, and an optional pure-CT level-5 umbilicus fallback (`--umbilicus auto`).

## Repository Layout

- `infer_dense_3d_ink.py` — Main whole-volume / reserved-third / z-ROI dense 3D ink inference CLI (supports local Zarr v2/v3 and streaming HTTPS S3 Zarr v2, multi-GPU z-sharding, resumable checkpoints, and `--umbilicus auto`).
- `auto_umbilicus.py` — Deterministic pure-CT level-5 umbilicus estimator (frozen parameters, zero mesh/segmentation).
- `umbilicus_auto/` — Precomputed pure-CT umbilicus JSONs for the 6 evaluation scrolls without an official S3 umbilicus (`PHerc0191`, `PHerc0257`, `PHerc0268`, `PHerc1218`, `PHerc1447`, `PHerc1545`) plus 7-scroll holdout validation metrics (`validation_7scrolls.json`).
- `tests/test_phase3_pipeline.py` — Automated compliance & pipeline verification suite (AST zero-mesh guard, `<= 2.5 mm` crop bound, checkpoint SHA-256 guard, 13-scroll reserved-third z-ranges, `--umbilicus auto` & ROI tests).
- `WEIGHTS.md` — Frozen checkpoint filenames, sizes, SHA-256 hashes, and inference settings.
- `TRAINING_DATA.md` — Full training data disclosure and zero-contamination guarantee.
- `assets/` — Verified reserved-third ROI prediction panels (`PHerc0826`, `PHerc1545`, `PHerc0800`) and pure-CT umbilicus QC figures.
- `auto_umbilicus_v2.py`, `unwrap_radial_shells.py`, `benchmarks/`, `umbilicus_v2_auto/` — v1.1.0 additions (see the v1.1.0 section below).
- `LICENSE` — MIT license.
- `WRITEUP.md` — Technical write-up, Phase 2 benchmark results, 7-scroll umbilicus validation, and live reserved-third ROI verification results.

## Installation & Requirements

- Python 3.10+
- PyTorch (CUDA or ROCm; verified on AMD Radeon PRO W7900D 48 GB)
- `numpy`, `scipy`, `zarr`, `urllib3`
- `koine_machines` from `https://github.com/ScrollPrize/villa` (`ink-detection`)
- Frozen weights `reader-v3.pth` and `reader-v4.pth` (see `WEIGHTS.md` for exact SHA-256 hashes)

## Usage

### 1. Whole Reserved-Third Inference (Official Evaluation Mode)

With an official umbilicus JSON:
```bash
python infer_dense_3d_ink.py \
  --volume "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr" \
  --umbilicus /path/to/PHerc0826.json \
  --out-dir ./runs/PHerc0826_reserved \
  --cache-dir ./runs/PHerc0826_reserved/chunk_cache \
  --v3-ckpt /path/to/reader-v3.pth \
  --v4-ckpt /path/to/reader-v4.pth \
  --reserved-third --batch-size 32
```

With pure-CT automatic umbilicus (`--umbilicus auto`, computes level-5 umbilicus on the fly or loads `--umbilicus-cache`):
```bash
python infer_dense_3d_ink.py \
  --volume "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr" \
  --umbilicus auto \
  --umbilicus-cache ./umbilicus_auto/PHerc1545.json \
  --out-dir ./runs/PHerc1545_reserved \
  --v3-ckpt /path/to/reader-v3.pth \
  --v4-ckpt /path/to/reader-v4.pth \
  --reserved-third --batch-size 32
```

Multi-GPU z-sharding (non-overlapping z-shards with exact halo overlap for seamless Hann blending):
```bash
# Shard 0 of 2 on GPU 0, Shard 1 of 2 on GPU 1:
python infer_dense_3d_ink.py ... --shard-idx 0 --num-shards 2
python infer_dense_3d_ink.py ... --shard-idx 1 --num-shards 2
```

### 2. Core ROI Verification Mode (`--z-slices` + `--roi-around-umbilicus`)

```bash
python infer_dense_3d_ink.py \
  --volume "<local_or_https_zarr>" \
  --umbilicus auto \
  --out-dir ./runs/roi_check \
  --v3-ckpt /path/to/reader-v3.pth \
  --v4-ckpt /path/to/reader-v4.pth \
  --reserved-third --z-slices 256 --roi-around-umbilicus 512
```

### 3. Output Format

Under `<out-dir>/shard_<idx>_of_<num>/`:
- `ink3d_uint8.zarr` — Dense 3D `uint8` (`[0..255]`) ink probability volume matching the requested `(Z, Y, X)` ROI shape, chunked `(128, 128, 128)`.
- `checkpoint.json` — Per-z-row resumable state.
- `summary.json` — Final run metrics (`crops_evaluated`, `max_uint8`, `nonzero_voxels`, `elapsed_s`, `umbilicus`, `roi`).

### 4. Run Automated Verification Tests

```bash
python tests/test_phase3_pipeline.py
```

## v1.2.0 — 3D-Normal Auto-Orienting Pure-CT Single-Sheet Unwrapper + Root-Cause Diagnostic

This release adds `unwrap_local_sheet_3d.py`, a CPU-only, zero-external-mesh single-sheet unwrapper that chooses its projection from the local 3D sheet orientation, four visual proof figures from the `1024x1024x512` reserved-third ROIs, and a quantitative root-cause diagnostic (`benchmarks/diag_root_cause_and_outer_rois.json`).

### How the auto-orientation works

1. **Ink peaks.** The top-`k` ink peaks of the run's `shard_0_of_1/ink3d_uint8.zarr` are found on a 2x max-pooled, smoothed volume (non-maximum suppression, minimum XY separation 150 voxels, at least 40 voxels from the umbilicus).
2. **3D structure-tensor normal.** Around each peak a +-32 voxel CT neighbourhood is smoothed (sigma 2.0) and the gradients `(gz, gy, gx)` form the 3x3 structure tensor `J = mean(g g^T)`. The eigenvector of the largest eigenvalue is the sheet normal `n = (nz, ny, nx)` (sign fixed so `nz >= 0`).
3. **Mode dispatch** on `|nz|` with threshold `0.6`:
   - **Mode XY (`|nz| >= 0.6`)** — the sheet is close to horizontal, i.e. a flattened / face-on layer. A smooth height field `z*(y, x)` is integrated over the local patch with a Viterbi tracker seeded at the peak (CT ridge response + ink), and the ink is max-projected over +-3 voxels in z. Example: `PHerc0268`, peak #1 `n = (0.9518, 0.3062, -0.0179)`; the full top-6 run took **17.7 s on CPU**.
   - **Mode ZS (`|nz| < 0.6`)** — the sheet is close to vertical, i.e. an upright scroll wrap. The sheet curve is tangent-tracked in `(y, x)` on the peak slice (structure-tensor orientation, +-300 voxels of arc length), then followed slice by slice through z with a continuity-constrained Viterbi tracker, producing a local `(z, s)` image of that single sheet; the ink is max-projected over +-3 voxels along the in-plane sheet normal. Examples: `PHerc0800`, `PHerc0125`, `PHerc0813` (peak #1 `n = (0.0304, -0.9360, 0.3507)`); the full top-6 `PHerc0813` run took **47.7 s on CPU**.

Only the CT volume and the 3D ink prediction are used; no mesh, segmentation or surface volume is loaded. All inputs and outputs are command-line arguments (`--help`).

### Visual proof figures

Each panel shows, left to right: contrast-stretched ink MIP, denoised + sharpened ink MIP, and the tracked single-sheet CT slice (d = 0).

**Honest reading.** The tracked single-sheet CT panels recover the papyrus fibre / sheet texture of one sheet (orthogonal fibre weave on the vertical-wrap panels, sheet texture on the face-on `PHerc0268` panel). The ink panels of these current umbilicus-core ROIs show **diffuse bright blobs, and no readable Greek letters have been verified yet**. This motivates scanning mid-radius outer wraps (see the radius diagnostic below) instead of only the umbilicus core.

`PHerc0800`, peak #4, tangent-tracked single-sheet (Method A, the (z, s) tracker used by Mode ZS for vertical wraps):

![PHerc0800 peak 4 tangent-tracked single-sheet unwrap](assets/PHerc0800_peak4_methodA.png)

`PHerc0125`, peak #2, tangent-tracked single-sheet (Method A, the (z, s) tracker used by Mode ZS for vertical wraps):

![PHerc0125 peak 2 tangent-tracked single-sheet unwrap](assets/PHerc0125_peak2_methodA.png)

`PHerc0268`, peak #1, auto-oriented **Mode XY**, `n = (0.95, 0.31, -0.02)` (horizontal / face-on sheet):

![PHerc0268 Mode XY peak 1 face-on single-sheet unwrap](assets/PHerc0268_modeXY_peak1.png)

`PHerc0813`, peak #1, auto-oriented **Mode ZS**, `n = (0.03, -0.94, 0.35)` (vertical wrap):

![PHerc0813 Mode ZS peak 1 vertical-wrap single-sheet unwrap](assets/PHerc0813_modeZS_peak1.png)

### Root-cause diagnostic (`benchmarks/diag_root_cause_and_outer_rois.json`)

**CT intensity statistics** (uint8; `std_nz` = standard deviation over nonzero voxels):

| Volume | Voxel (µm) | Sampled shape | Nonzero fraction | p1 | p50 | p99 | Mean (nonzero) | Std (nonzero) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0841 (labelled reference, vol9) | 9.0 | 256x256x256 | 0.9991 | 14 | 71 | 182 | 82.36 | **44.20** |
| PHerc0800 reserved-third ROI | 8.64 | 128x512x512 | 1.0 | 39 | 110 | 166 | 107.16 | **28.01** |
| PHerc0125 reserved-third ROI | 9.362 | 128x512x512 | 1.0 | 34 | 107 | 176 | 103.94 | **34.29** |
| PHerc0268 reserved-third sample | 8.64 | 16,777,216 voxels | 1.0 | 48 | 116 | 163 | 110.40 | **29.42** |
| PHerc0813 reserved-third sample | 9.362 | 16,777,216 voxels | 1.0 | 25 | 57 | 176 | 78.00 | **40.64** |

The labelled reference `PHerc0841` has the widest CT intensity spread (std 44.20). `PHerc0800` (28.01) and `PHerc0268` (29.42) are markedly flatter, i.e. lower sheet-to-gap contrast in these ROIs.

**Full-scroll radius vs umbilicus-core ROI coverage:**

| Scroll | Full volume shape (ZxYxX) | r_p50 (vox) | r_p90 (vox) | r_p98 (vox) | r_max (vox) | Previous core-ROI half-width as % of r_p98 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PHerc0800 | 24298x9867x9867 | 2367.2 | 3542.9 | **3868.8** | 4301.8 | **13.2%** |
| PHerc0125 | 20840x8387x8387 | 1630.9 | 2745.6 | **3177.7** | 4031.7 | **16.1%** |
| PHerc0813 | 16993x7947x7947 | 1686.6 | 2663.0 | **2950.3** | 3333.5 | **17.4%** |

The earlier umbilicus-core ROIs therefore covered only about **13.2%–17.4%** of the scroll radius (r_p98). The same diagnostic proposes mid-radius outer-wrap ROIs (r_frac 0.45–0.64) for each of these scrolls; those outer-wrap scans are the next step and are not reported as results here.

### Reproduce (v1.2.0)

CPU synthetic self-test (no downloads, about 2 s): checks that synthetic vertical wraps are dispatched to Mode ZS and synthetic horizontal sheets to Mode XY, and that the PNG panels are written.

```bash
python unwrap_local_sheet_3d.py --smoke-test
python tests/test_phase3_pipeline.py
```

Single-sheet unwrap of one inference run (CPU). The CT ROI is read from `<run-dir>/ct_roi_uint8.npy` when cached; otherwise pass `--volume-url` with the public CT zarr URL.

```bash
python unwrap_local_sheet_3d.py \
  --run-dir ./runs/PHerc0268_roi1024x512 \
  --umbilicus ./umbilicus_auto/PHerc0268.json \
  --out-dir ./sheet_unwrapped_1024 \
  --file-prefix PHerc0268 --top-k 6
```

Outputs: `<prefix>_modeXY_peak<k>.png` / `<prefix>_modeZS_peak<k>.png`, `<prefix>_mode3d_overview.png`, `<prefix>_mode3d_xy_diagnostics.png`, and `<prefix>_mode3d_summary.json` (per-peak normal, mode and statistics).

### v1.2.0 Files

- `unwrap_local_sheet_3d.py` — 3D-normal auto-orienting single-sheet unwrapper (Mode XY / Mode ZS), CLI + `--smoke-test`.
- `benchmarks/diag_root_cause_and_outer_rois.json` — CT intensity statistics and full-scroll radius / outer-ROI diagnostic.
- `assets/PHerc0800_peak4_methodA.png`, `assets/PHerc0125_peak2_methodA.png`, `assets/PHerc0268_modeXY_peak1.png`, `assets/PHerc0813_modeZS_peak1.png`.

## Visual Evidence

Reserved-third core ROI predictions (left: z-direction maximum projection, right: middle z slice):

![PHerc0826 reserved-third ROI 512x512x256](assets/PHerc0826_roi512_panel.png)

![PHerc1545 reserved-third ROI 384x384x256, --umbilicus auto](assets/PHerc1545_roi384_panel.png)

![PHerc0800 reserved-third ROI 384x384x256](assets/PHerc0800_roi384_panel.png)

Pure-CT umbilicus fallback QC:

![7 official-umbilicus scrolls: official vs pure-CT auto umbilicus](assets/qc_7official_compare.png)

![6 scrolls without official umbilicus: pure-CT auto umbilicus](assets/qc_6missing_auto.png)

## v1.1.0 — Pure-CT Automatic Umbilicus v2 + 13/13 Reserved-Third 3D Ink Benchmark + Zero-Mesh Radial-Shell Unwrapper

### Pure-CT Automatic Umbilicus: v1 vs v2 (7 official-umbilicus holdout scrolls)

`auto_umbilicus_v2.py` estimates the umbilicus from the level-5 CT pyramid only (no mesh, no segmentation, no external annotation). It builds a coherence-weighted 2D nematic structure-tensor field, scores candidate centres by FFT radial-alignment correlation with an inner-weighted nematic kernel plus a gentle distance-transform interior prior, then links centres along z with a 3D Viterbi dynamic program and robust z smoothing. All parameters are frozen (see `frozen_v2_params` in `benchmarks/benchmark_v1_vs_v2_7scrolls.json`).

Metric: reserved-third normal-sign agreement (%) between the CT gradient's radial polarity measured from the official umbilicus and from the automatic umbilicus, plus the reserved-third median XY distance to the official umbilicus. Source: `benchmarks/benchmark_v1_vs_v2_7scrolls.json`.

| Scroll | v1 sign agreement (%) | v2 sign agreement (%) | Δ sign (pp) | v1 reserved median XY error (vox / mm) | v2 reserved median XY error (vox / mm) | v1 runtime (s) | v2 runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0125 | 97.02 | 96.98 | -0.04 | 326.4 / 3.056 | 210.5 / 1.971 | 1.95 | 4.45 |
| PHerc0211 | 90.88 | 91.19 | +0.31 | 711.5 / 6.661 | 770.3 / 7.212 | 1.89 | 3.73 |
| PHerc0358 | 86.03 | 89.02 | +2.99 | 971.5 / 9.095 | 1152.9 / 10.794 | 0.98 | 2.43 |
| PHerc0800 | 90.0 | 88.99 | -1.01 | 976.8 / 8.44 | 1031.6 / 8.913 | 2.71 | 6.06 |
| PHerc0813 | 93.93 | 97.21 | +3.28 | 538.8 / 5.044 | 193.7 / 1.813 | 1.16 | 2.6 |
| PHerc0826 | 96.25 | 95.3 | -0.95 | 193.7 / 1.814 | 419.5 / 3.927 | 1.34 | 3.66 |
| PHerc1203 | 90.17 | 93.78 | +3.61 | 649.1 / 6.077 | 229.9 / 2.152 | 1.03 | 2.48 |
| **Mean / Min** | **92.04 / 86.03** | **93.21 / 88.99** | **+1.17 / +2.96** | **624.0 / 5.741** (mean of per-scroll medians) | **572.6 / 5.255** (mean of per-scroll medians) | **1.58** | **3.63** |

Summary: v2 raises mean sign agreement from **92.04%** to **93.21%** and the worst scroll from **86.03%** to **88.99%**. v2 is not uniformly better: PHerc0125 (-0.04 pp), PHerc0800 (-1.01 pp) and PHerc0826 (-0.95 pp) score lower on sign agreement than v1, and the reserved-third median XY error is larger for v2 on PHerc0211, PHerc0358, PHerc0800 and PHerc0826. Mean CPU runtime is 1.58 s/scroll for v1 and 3.63 s/scroll for v2.

![v1 vs v2 pure-CT umbilicus on 7 official holdout scrolls](assets/qc_v1_vs_v2_7scrolls.png)

v2 umbilicus computed for the 6 evaluation scrolls without an official umbilicus (`umbilicus_v2_auto/`, manifest `umbilicus_v2_auto/manifest_6missing.json`):

| Scroll | v2 control points | v2 runtime (s, CPU) |
| --- | ---: | ---: |
| PHerc0191 | 297 | 3.61 |
| PHerc0257 | 295 | 3.65 |
| PHerc0268 | 232 | 5.96 |
| PHerc1218 | 364 | 3.99 |
| PHerc1447 | 380 | 4.97 |
| PHerc1545 | 328 | 3.14 |

![v2 pure-CT umbilicus on the 6 scrolls without an official umbilicus](assets/qc_v2_6missing.png)

### 13/13 Grand Prize Evaluation Scrolls — Reserved-Third Core-ROI 3D Ink Benchmark

Each row is one reserved-third core ROI prediction (`ink3d_uint8.zarr`, uint8 ink probability) produced by `infer_dense_3d_ink.py` with frozen `reader-v3` + `reader-v4`. Ranking is by p99.9 descending, then max uint8 descending. Source: `benchmarks/summary_13_scrolls_roi.json`; radial-shell columns from `benchmarks/unwrap_summary.json`. The 6 scrolls without an official umbilicus used the pure-CT **v1** auto umbilicus cache for these runs.

| Rank (p99.9, max) | Scroll | ROI shape (Z×Y×X) | Voxel (µm) | Umbilicus used | Crops | max uint8 | p99.5 | p99.9 | p99.99 | mean uint8 | nonzero voxels | nonzero fraction | Best radial shell r [start, end) vox | Best shell score | Rank by shell score |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | PHerc0800 | 256×384×384 | 8.64 | official | 4 | 104 | 62.0 | 80.0 | 94.0 | 4.631098773744371 | 27,708,479 | 0.7340240213606093 | [136, 144) | 256.37557490664585 | 2 |
| 2 | PHerc0125 | 256×512×512 | 9.362 | official | 9 | 104 | 66.0 | 79.0 | 93.0 | 5.50169563293457 | 50,778,208 | 0.7566542625427246 | [184, 192) | 257.13050896360073 | 1 |
| 3 | PHerc0813 | 256×512×512 | 9.362 | official | 9 | 116 | 40.0 | 67.0 | 104.0 | 3.0350524187088013 | 46,685,719 | 0.6956714242696762 | [196, 204) | 153.5945202812036 | 3 |
| 4 | PHerc0268 | 256×512×512 | 8.64 | pure-CT auto v1 cache | 9 | 76 | 48.0 | 60.0 | 68.0 | 3.201681539416313 | 47,625,005 | 0.7096678763628006 | [264, 272) | 136.05149626731873 | 4 |
| 5 | PHerc1218 | 256×512×512 | 8.64 | pure-CT auto v1 cache | 9 | 85 | 31.0 | 58.0 | 76.0 | 1.822974070906639 | 42,657,095 | 0.6356402486562729 | [236, 244) | 121.81729437431068 | 5 |
| 6 | PHerc0826 | 256×512×512 | 9.362 | official | 9 | 79 | 35.0 | 56.0 | 69.0 | 1.881679579615593 | 43,329,228 | 0.6456558108329773 | [232, 240) | 69.10421043469796 | 9 |
| 7 | PHerc0257 | 256×512×512 | 9.362 | pure-CT auto v1 cache | 9 | 112 | 27.0 | 46.0 | 88.0 | 2.3417294174432755 | 53,228,608 | 0.7931680679321289 | [240, 248) | 96.03538711017109 | 7 |
| 8 | PHerc0358 | 256×512×512 | 9.362 | official | 9 | 61 | 33.0 | 45.0 | 54.0 | 4.562594369053841 | 55,788,014 | 0.8313061892986298 | [228, 236) | 114.00957310162084 | 6 |
| 9 | PHerc0191 | 256×512×512 | 9.362 | pure-CT auto v1 cache | 9 | 69 | 23.0 | 42.0 | 57.0 | 1.5578797161579132 | 45,151,970 | 0.6728167831897736 | [20, 28) | 73.22772673895679 | 8 |
| 10 | PHerc1203 | 256×512×512 | 9.362 | official | 9 | 55 | 18.0 | 30.0 | 45.0 | 1.5076813995838165 | 38,615,612 | 0.5754174590110779 | [120, 128) | 49.51029421557678 | 10 |
| 11 | PHerc0211 | 256×512×512 | 9.362 | official | 9 | 50 | 19.0 | 27.0 | 39.0 | 2.7268914878368378 | 56,562,804 | 0.842851459980011 | [132, 140) | 30.915078709682803 | 11 |
| 12 | PHerc1447 | 256×512×512 | 8.64 | pure-CT auto v1 cache | 9 | 47 | 14.0 | 22.0 | 36.0 | 2.4069302082061768 | 54,516,715 | 0.8123623579740524 | [108, 116) | 18.740114063041347 | 12 |
| 13 | PHerc1545 | 256×384×384 | 9.362 | pure-CT auto v1 cache | 4 | 30 | 15.0 | 22.0 | 26.0 | 1.395372019873725 | 26,134,195 | 0.692319737540351 | [136, 144) | 11.050298676309467 | 13 |

All 13 evaluation scrolls have a completed reserved-third ROI prediction (13/13 `done_line_present = true`).

**Honest diagnostic on radial-shell unwrapping.** `unwrap_radial_shells.py` resamples each ROI into `(z, theta, r)` around the umbilicus and takes the maximum over r inside thin shells of constant radius (thickness 8, stride 4 voxels). A surface of constant radius `r = const` is a circular cylinder centred on the umbilicus; on eccentrically wound scrolls the real papyrus wraps are not circular about that axis, so a constant-r shell cuts obliquely across neighbouring wraps and mixes ink from different sheets. The master figure below shows elongated streaks and bands rather than readable letter forms, and **no readable Greek letters have been verified in these radial-shell strips**. Local single-sheet tracking and larger `1024x1024x512` slabs are in progress to address this.

![Master: best radial-shell strip of the top 8 scrolls by shell score](assets/master_top8_unwrapped.png)

### One-Command Reproducibility (v1.1.0)

Pure-CT automatic umbilicus v2 (CPU):
```bash
python auto_umbilicus_v2.py \
  --volume "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr" \
  --out ./umbilicus_v2_auto/PHerc1545_recomputed.json
```

Reserved-third core-ROI 3D ink inference:
```bash
python infer_dense_3d_ink.py \
  --volume "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr" \
  --umbilicus auto \
  --umbilicus-cache ./umbilicus_v2_auto/PHerc1545.json \
  --out-dir ./runs/PHerc1545_roi384 \
  --v3-ckpt /path/to/reader-v3.pth \
  --v4-ckpt /path/to/reader-v4.pth \
  --reserved-third --z-slices 256 --roi-around-umbilicus 384
```

Zero-mesh radial-shell unwrap of one prediction volume (CPU):
```bash
python unwrap_radial_shells.py \
  --ink-zarr ./runs/PHerc1545_roi384/shard_0_of_1/ink3d_uint8.zarr \
  --umbilicus ./umbilicus_v2_auto/PHerc1545.json \
  --scroll PHerc1545 \
  --out ./unwrapped
```

Batch mode over a runs directory (`<scroll>_roi*/shard_*/ink3d_uint8.zarr`), using official umbilicus JSONs when present and pure-CT auto JSONs otherwise:
```bash
python unwrap_radial_shells.py --runs-dir ./runs --umbilicus-dir ./umbilicus --auto-umbilicus-dir ./umbilicus_auto --out ./unwrapped_13scrolls
```

### v1.1.0 Files

- `auto_umbilicus_v2.py` — pure-CT umbilicus v2 (nematic structure-tensor radial-alignment FFT correlation + 3D Viterbi DP).
- `unwrap_radial_shells.py` — zero-mesh cylindrical radial-shell unwrapper (CPU), single-volume and batch CLI.
- `benchmarks/benchmark_v1_vs_v2_7scrolls.json`, `benchmarks/summary_13_scrolls_roi.json`, `benchmarks/unwrap_summary.json` — verified metric sources for the tables above.
- `umbilicus_v2_auto/` — v2 umbilicus JSONs for `PHerc0191`, `PHerc0257`, `PHerc0268`, `PHerc1218`, `PHerc1447`, `PHerc1545`.
- `assets/qc_v1_vs_v2_7scrolls.png`, `assets/qc_v2_6missing.png`, `assets/master_top8_unwrapped.png`.

## License

MIT. See `LICENSE`.
