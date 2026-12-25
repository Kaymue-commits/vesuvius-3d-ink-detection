# Training Data Disclosure — ScrollPrize $150k 3D Ink Detection

## Zero Contamination Guarantee

Neither `reader-v3.pth` nor `reader-v4.pth` was trained, fine-tuned, or calibrated on **any** of the 13 Grand Prize 3D Ink evaluation scrolls (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`) or their reserved top-z thirds.

No new model training was performed for this submission. All inference uses the frozen official `reader-v3` and `reader-v4` weights unchanged.

## Exact Training Scroll Composition (Recorded in Checkpoint Configs)

Both `reader-v3.pth` and `reader-v4.pth` record identical stratified scroll sampling priors (`config.fixed_scroll_prior.target_batch_counts`, batch size `10`, seed `42`):

| Training Scroll ID | Target Batch Count | Overlap with 13 Evaluation Scrolls? |
| --- | ---: | --- |
| `0139` (`PHerc0139`, e.g. `w016, w035, w039, w040, w041, w043`) | 3 | None |
| `1667` (`PHerc1667`) | 1 | None |
| Scroll 1 (`PHerc. Paris 4`) | 1 | None |
| `0814` (`PHerc0814`) | 1 | None |
| `0009B` | 1 | None |
| `0343P` | 1 | None |
| `0500P2` | 1 | None |
| `0172` (`PHerc0172`) | 1 | None |

## Training Objectives (From Checkpoint Configs)

- **`reader-v3`**: Continued from `reader-v2` on `256 × 256` tiles (30k iterations) then `384 × 384` tiles (20k iterations, `SGD`, `lr=0.003`, `fp16`, `bce_label_smoothing=0.5`, `dice_label_smoothing=0.0`, `17`-slice robust MAD normalization).
- **`reader-v4`**: `S2eqD-faint` (5k iterations from `S2eqC_3000`, `AdamW`, `lr=1e-4`, `bf16`, `BrierNNPULoss` on ink spines + `0.25 × BCE` on full masks + shift/fold consistency).

## Local Validation Benchmark (Non-Evaluation Scroll)

All pipeline ablations (inverse-rotation fix, umbilicus radial polarity `s = -1`, `32³` curved-sheet unrolling, `rot4` TTA, `65/35` ensemble) were validated exclusively on public non-evaluation scroll `PHerc0841` (3 annotated segments: `20260220213127-w00`, `20260220214732-auto_grown_20260220144552896`, `20260221022814-auto_grown_20260220174252405`).

## Pure-CT Umbilicus Fallback (`auto_umbilicus.py`)

For the 6 evaluation scrolls that lack an official umbilicus JSON on S3 (`PHerc0191`, `PHerc0257`, `PHerc0268`, `PHerc1218`, `PHerc1447`, `PHerc1545`), `auto_umbilicus.py` computes a deterministic umbilicus directly from the scroll's public level-5 (32× downsampled) CT pyramid (`dt²`-weighted centroid + Gaussian z-smoothing `σ=4.0`), using zero external meshes, zero segmentation masks, and zero learned weights.
