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

## Visual Evidence

Reserved-third core ROI predictions (left: z-direction maximum projection, right: middle z slice):

![PHerc0826 reserved-third ROI 512x512x256](assets/PHerc0826_roi512_panel.png)

![PHerc1545 reserved-third ROI 384x384x256, --umbilicus auto](assets/PHerc1545_roi384_panel.png)

![PHerc0800 reserved-third ROI 384x384x256](assets/PHerc0800_roi384_panel.png)

Pure-CT umbilicus fallback QC:

![7 official-umbilicus scrolls: official vs pure-CT auto umbilicus](assets/qc_7official_compare.png)

![6 scrolls without official umbilicus: pure-CT auto umbilicus](assets/qc_6missing_auto.png)

## License

MIT. See `LICENSE`.
