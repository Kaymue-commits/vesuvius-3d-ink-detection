# Training, selection and validation regions

## Weights

No weights were trained or fine-tuned by us for this submission. The model uses three frozen, publicly released pretrained checkpoints:

- reader-v3 (MIT), https://huggingface.co/domenicor046/reader-v3
- reader-v4 (MIT), https://huggingface.co/domenicor046/reader-v4
- surface_m7_nnunet fold_0 (Apache-2.0 as declared by the uploader), https://huggingface.co/scrollprize/surface_m7_nnunet

Their training data belongs to their authors and is described on those model pages. Earlier internal experiments fine-tuned reader variants (LoRA and similar); none of those fine-tuned weights are used in the submitted model (config flag reader_v3_ft0800_used = false).

## Data used to choose the post-processing

Only the post-processing constants were chosen by us: the contrast-subtraction strength 0.5 at offsets +-18 voxels, the NMS Gaussian sigma 4, the tiling (256^3 crops, stride 128, border50_ramp80 weights), and the choice among candidate post-processing variants. These were selected on the 14 legal4 volumes below, from the legal scrolls PHerc1667, PHerc0139, PHerc0009B and PHerc0814, using pre-registered rules in Batches 10, 11, 12, 13, 13c and 14. The final choice (v2 = f4_csub_b05_nms4) was fixed in Batch 12 on legal4 and re-confirmed in Batch 14, where the 70/30 v2/v3 blend and the tangential-smoothing variant both failed the pre-registered recto_share gate on legal4.

Coordinates are voxel coordinates (z, y, x) of the source volume at its native resolution. End coordinates are exclusive.

| Region | Scroll | Shape | Start z,y,x | End z,y,x | Voxel size (um) |
|---|---|---|---|---|---|
| PHerc1667_256_c25_12_6 | PHerc1667 | 256x256x256 | [3200, 1536, 768] | [3456, 1792, 1024] | 7.91 |
| PHerc0139_256_c35_21_32 | PHerc0139 | 256x256x256 | [4480, 2688, 4096] | [4736, 2944, 4352] | 9.362 |
| PHerc0009B_256_c54_34_34 | PHerc0009B | 256x256x256 | [6912, 4352, 4352] | [7168, 4608, 4608] | 8.64 |
| PHerc1667_384_c51_18_5 | PHerc1667 | 384x384x384 | [6528, 2304, 640] | [6912, 2688, 1024] | 7.91 |
| PHerc1667_256_c35_20_14 | PHerc1667 | 256x256x256 | [4480, 2560, 1792] | [4736, 2816, 2048] | 7.91 |
| PHerc0139_256_c35_30_29 | PHerc0139 | 256x256x256 | [4480, 3840, 3712] | [4736, 4096, 3968] | 9.362 |
| PHerc0139_256_c36_27_33 | PHerc0139 | 256x256x256 | [4608, 3456, 4224] | [4864, 3712, 4480] | 9.362 |
| PHerc0009B_256_c52_32_28 | PHerc0009B | 256x256x256 | [6656, 4096, 3584] | [6912, 4352, 3840] | 8.64 |
| PHerc0814_128_c32_29_17 | PHerc0814 | 128x128x128 | [4096, 3712, 2176] | [4224, 3840, 2304] | 9.362 |
| PHerc0814_128_c30_30_16 | PHerc0814 | 128x128x128 | [3840, 3840, 2048] | [3968, 3968, 2176] | 9.362 |
| PHerc0814_128_c28_24_12 | PHerc0814 | 128x128x128 | [3584, 3072, 1536] | [3712, 3200, 1664] | 9.362 |
| PHerc0814_128_c33_29_17 | PHerc0814 | 128x128x128 | [4224, 3712, 2176] | [4352, 3840, 2304] | 9.362 |
| PHerc0814_128_c29_26_13 | PHerc0814 | 128x128x128 | [3712, 3328, 1664] | [3840, 3456, 1792] | 9.362 |
| PHerc0814_128_c30_28_14 | PHerc0814 | 128x128x128 | [3840, 3584, 1792] | [3968, 3712, 1920] | 9.362 |

Source volumes (as recorded by the harvesting script that created the legal cubes):

- PHerc0139: https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr
- PHerc0814: https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr
- PHerc0009B: https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr
- PHerc1667: https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr

Per-cube origins are in legal4_regions.json. The 128^3 cubes of PHerc1667_256_c25_12_6, for example, are the 8 cubes starting at chunk indices (25..26, 12..13, 6..7).

The Batch 10-14 legal4 selection reports list only these 14 volumes. The legal-scroll cube pool on disk also contains PHerc0500P2 cubes; whether PHerc0500P2 was used in earlier exploratory work before Batch 10 has not been re-checked for this bundle.

## PHerc0841 inspection history

PHerc0841 was not used to train weights. It was used repeatedly for inspection: Batch 9 (fallback baseline renders against GT surfaces), Batches 10, 11 and 12 (inspection of candidate packages), Batch 13c (inspection of v3), and Batch 14 (the one-shot gate on the frozen final package). Because it was viewed many times, 0841 results are not an independent held-out test. No parameter of the final package was changed after the Batch 14 gate started (2027-01-02 08:06:39 Beijing time).

No Paris 4 data was used.
