# Technical Write-Up — Zero-Mesh Curved-Sheet 3D Ink Detection ($150k Track)

## 1. Method & Compliance Overview

Our pipeline performs dense 3D ink detection directly on raw CT Zarr volumes without any external surface mesh, segmentation mask, or per-scroll tuning:

1. **Strict `<= 2.5 mm` Physical Crop Compliance**: Every inference call operates on a `256 × 256 × 256` voxel crop (`2396.67 µm` at `9.362 µm` on 9 scrolls; `2211.84 µm` at `8.640 µm` on 4 scrolls), hard-asserted by `assert_physical_crop_bound()`.
2. **Deterministic Local-Normal Curved-Sheet Unrolling**:
   - Inside each `256³` crop, a `32³`-block structure tensor (exact float64 eigendecomposition on CPU, `<1 ms/crop`) estimates local sheet normals, oriented consistently via the scroll umbilicus with radial polarity `s = -1` (`q_thresh = 0.2`).
   - A canonical scroll-z tangent frame plus a WLS height solver (`smooth_sigma = 1.0`, `lam_smooth = 0.5`) unrolls curved papyrus sheets into local `17`-slice flat slabs without requiring any external surface mesh.
3. **Single Frozen Ensemble & Write-Back**:
   - Frozen official `reader-v3.pth` (`0.65`) + `reader-v4.pth` (`0.35`) with `rot4` TTA (`0°/90°/180°/270°`), SHA-256 verified at startup.
   - Sheet-confined Gaussian write-back (`σ = 1.5`, truncated `±3` voxels), crop-internal sharpening `ReLU(p - 0.25)^1.5`, and fixed `step = 160` 3D Hann overlap blending (bit-exact deterministic, overlap seam jump `< 0.36 / 255`).
4. **Pure-CT Level-5 Umbilicus Fallback (`--umbilicus auto`)**:
   - Six of the 13 evaluation scrolls lack an official umbilicus JSON on S3 (`PHerc0191`, `PHerc0257`, `PHerc0268`, `PHerc1218`, `PHerc1447`, `PHerc1545`).
   - `auto_umbilicus.py` computes a deterministic umbilicus directly from the public level-5 (32× downsampled) CT pyramid (`dt²`-weighted foreground centroid + Gaussian z-smoothing `σ = 4.0`, zero mesh/segmentation).

---

## 2. Non-Evaluation Benchmark Results (`PHerc0841`, 3 Annotated Segments)

All pipeline ablations were evaluated on public non-evaluation scroll `PHerc0841` (segments `20260220213127-w00`, `20260220214732-auto_grown_20260220144552896`, `20260221022814-auto_grown_20260220174252405`):

| Configuration | TTA | Mean Point AUC | Mean Band-Max AUC | Mean Dice | DoG `σ=1` Corr | clDice |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exp-C `rev` (flat baseline) | d4 (8×) | 0.78497 | 0.79227 | 0.6147 | 0.1243 | 0.6370 |
| Phase 1 Curved+Gauss (`reader-v3`) | none (1×) | 0.78987 | 0.78818 | 0.6126 | 0.1496 | 0.6264 |
| Phase 2 `reader-v3` Curved+Gauss | rot4 (4×) | 0.80415 | 0.80299 | 0.6192 | 0.1557 | 0.6318 |
| Phase 2 `reader-v4` Curved+Gauss | rot4 (4×) | 0.79821 | 0.79367 | 0.6221 | 0.1335 | 0.6457 |
| Phase 2 Ensemble `50/50` | rot4 (4×) | **0.80668** | 0.80550 | **0.6265** | 0.1498 | 0.6454 |
| **Frozen Production Ensemble `65/35`** | **rot4 (4×)** | **0.80655** | **0.80569** | 0.6248 | 0.1527 | **0.6483** |

---

## 3. Pure-CT Umbilicus Holdout Validation (7 Official-Umbilicus Scrolls)

Evaluated with a single frozen parameter set (`dt²`-weighted centroid, `σ = 4.0`) on the reserved top-z third `[floor(2Z/3), Z)` of all 7 evaluation scrolls that publish an official S3 umbilicus:

| Scroll | Reserved-Third Median Error | Reserved-Third P90 Error | Reserved-Third Normal Sign Agreement |
| --- | ---: | ---: | ---: |
| `PHerc0125` | 326.4 vox (3.06 mm) | 618.6 vox (5.79 mm) | **97.02%** |
| `PHerc0826` | 193.7 vox (1.81 mm) | 496.7 vox (4.65 mm) | **96.25%** |
| `PHerc0813` | 538.8 vox (5.04 mm) | 940.7 vox (8.81 mm) | **93.93%** |
| `PHerc0211` | 711.5 vox (6.66 mm) | 1076.2 vox (10.08 mm) | **90.88%** |
| `PHerc1203` | 649.1 vox (6.08 mm) | 1135.0 vox (10.63 mm) | **90.17%** |
| `PHerc0800` | 976.8 vox (8.44 mm) | 1775.5 vox (15.34 mm) | **90.00%** |
| `PHerc0358` | 971.5 vox (9.10 mm) | 1336.1 vox (12.51 mm) | **86.03%** |
| **7-Scroll Mean** | — | — | **92.04%** |

---

## 4. Live Reserved-Third Core ROI End-to-End Verification (AMD Radeon PRO W7900D)

All three reserved-third core ROI runs executed end-to-end against live public S3 Zarr volumes using the frozen pipeline:

| Scroll | Voxel (µm) | Umbilicus Mode | ROI Bounds `(z, y, x)` | Crops | Per-Crop `pred_max` | Blended `max_u8` / `p99.9` | Nonzero Voxels | Elapsed |
| --- | ---: | --- | --- | ---: | --- | --- | ---: | ---: |
| `PHerc0826` | 9.362 | Official JSON (49 pts) | `z=[11280,11536), y=[4980,5492), x=[3556,4068)` (`512×512×256`) | 9 / 9 | `0.1884 – 0.3717` | `79` / `56.0` | `43,329,228` | `1579.86s` |
| `PHerc1545` | 9.362 | `--umbilicus auto` (`auto_cache`, 328 pts) | `z=[13974,14230), y=[4035,4419), x=[3794,4178)` (`384×384×256`) | 4 / 4 | `0.0799 – 0.1812` | `30` / `22.0` | `26,134,195` | `611.40s` |
| `PHerc0800` | 8.640 | Official JSON (151 pts) | `z=[16198,16454), y=[5611,5995), x=[3076,3460)` (`384×384×256`) | 4 / 4 | `0.3748 – 0.4296` | `104` / `80.0` | `27,708,479` | `442.96s` |

GPU compute throughput on an uncontended AMD Radeon PRO W7900D is `14.7–16.0 s/crop` for the full `reader-v3 + reader-v4` `rot4` TTA ensemble.

---

## 5. Visual Evidence

### 5.1 Reserved-Third Core ROI Predictions

Each panel shows the z-direction maximum projection (left) and the middle z slice (right) of the blended `uint8` ink probability volume.

`PHerc0826` (`512×512×256`, official umbilicus):

![PHerc0826 ROI panel](assets/PHerc0826_roi512_panel.png)

`PHerc1545` (`384×384×256`, `--umbilicus auto`):

![PHerc1545 ROI panel](assets/PHerc1545_roi384_panel.png)

`PHerc0800` (`384×384×256`, official umbilicus):

![PHerc0800 ROI panel](assets/PHerc0800_roi384_panel.png)

### 5.2 Pure-CT Umbilicus Fallback QC

Official (green) vs pure-CT auto (red) umbilicus on the 7 evaluation scrolls that publish an official umbilicus:

![7 official scrolls compare](assets/qc_7official_compare.png)

Pure-CT auto umbilicus (red) on the 6 evaluation scrolls without an official umbilicus, at three reserved-third z levels:

![6 missing scrolls auto umbilicus](assets/qc_6missing_auto.png)
