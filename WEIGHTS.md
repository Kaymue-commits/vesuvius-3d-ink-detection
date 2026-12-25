# Frozen Model Weights — ScrollPrize $150k 3D Ink Detection

This submission uses a single frozen two-model ensemble across all evaluation scrolls, with zero per-scroll tuning and zero training or fine-tuning on any of the 13 Grand Prize evaluation scrolls.

## Checkpoints

| Model | Ensemble Weight | Architecture | Input Patch | Checkpoint File | Size (bytes) | SHA-256 |
| --- | ---: | --- | --- | --- | ---: | --- |
| `reader-v3` | `0.65` | `vesuvius_unet_3d_stem_2d` (6-stage ResEncUNet, 3D stem + 2D Conv/InstanceNorm) | `(17, 384, 384)` | `reader-v3.pth` | `138,379,659` | `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` |
| `reader-v4` | `0.35` | `vesuvius_unet_3d_stem_2d` (6-stage ResEncUNet, 3D stem + 2D Conv/InstanceNorm) | `(17, 384, 384)` | `reader-v4.pth` | `138,383,307` | `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb` |

## Provenance & Integrity Verification

- Both `reader-v3.pth` (step `19999`) and `reader-v4.pth` (step `3999`) are official public checkpoints from the Vesuvius Challenge `ScrollPrize/villa` (`ink-detection` / `koine_machines`) model family.
- `infer_dense_3d_ink.py` enforces hard SHA-256 verification before loading weights (`verify_frozen_checkpoints(..., verify_hash=True)`) and explicitly rejects any fine-tuned or tampered checkpoint path.

## Frozen Inference Settings

- **Physical Crop Size**: `256 × 256 × 256` voxels (`2396.67 µm` at `9.362 µm`, `2211.84 µm` at `8.640 µm` — strictly `<= 2.5 mm` on all 13 scrolls).
- **Sliding Stride & Blending**: `step = 160` voxels (`96`-voxel overlap), 3D Hann window blending.
- **Local-Normal Curved-Sheet Unrolling**: `32³` block structure tensor (float64 deterministic eigendecomposition), canonical scroll-z tangent frame, WLS height solver (`smooth_sigma = 1.0`, `lam_smooth = 0.5`), umbilicus radial polarity `s = -1` (`q_thresh = 0.2`).
- **Test-Time Augmentation (TTA)**: `rot4` (`0° / 90° / 180° / 270°` in-plane rotations).
- **Write-back & Sharpening**: Sheet-confined Gaussian write-back (`σ = 1.5`, truncated `±3` voxels) followed by crop-internal sharpening `ReLU(p - 0.25)^1.5`.
