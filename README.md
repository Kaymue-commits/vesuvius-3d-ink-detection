# Vesuvius 3D Ink Detection

## Current submission: v2.0.0 — frozen zero-mesh 3D ink detection

The current submission is in **[v2_zero_mesh/](v2_zero_mesh/)**. It uses the frozen v2 package: the ens65 ensemble (65% reader-v3, 35% reader-v4), followed by contrast subtraction along the surface normal predicted inside each crop by m7 and Gaussian non-maximum suppression (NMS). It predicts continuous ink probabilities directly from 3D CT volumes in crops of at most 256³ voxels, without an external segmentation or mesh.

### Quick start

```bash
git clone https://github.com/Kaymue-commits/vesuvius-3d-ink-detection.git
cd vesuvius-3d-ink-detection/v2_zero_mesh

python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/ScrollPrize/villa.git ../villa
git -C ../villa checkout 47a9c37f6f8e99afdab47bb46ad425aa726f5dc0
pip install -e ../villa/ink-detection

hf download domenicor046/reader-v3 reader-v3.pth --local-dir weights/reader-v3
hf download domenicor046/reader-v4 reader-v4.pth --local-dir weights/reader-v4
hf download scrollprize/surface_m7_nnunet --local-dir weights/surface_m7_nnunet

python inference/infer_submission.py --verify
python inference/infer_submission.py --volume /path/volume.zarr --out /path/pred.zarr
```

For a z-range, add `--z-start 1000 --z-end 2000`. An umbilicus file can optionally be supplied with `--umbilicus /path/umbilicus.json --origin Z Y X`. The output is a continuous float16 probability volume with no threshold applied. See the [v2 README](v2_zero_mesh/README.md) for details.

### Documentation

- [Write-up, compliance and results](v2_zero_mesh/WRITEUP.md) — **Stage-A results pending**
- [Frozen v2 package](v2_zero_mesh/inference/frozen_package/)
- [Weights and checksums](v2_zero_mesh/weights/weights_manifest.json) — checkpoints are downloaded separately
- [Training, selection and validation regions](v2_zero_mesh/training_regions/TRAINING_REGIONS.md)
- [Third-party notices and the m7 license caveat](v2_zero_mesh/THIRD_PARTY_NOTICES.md)

### Licenses

Our code in `v2_zero_mesh/` is licensed under [Apache-2.0](v2_zero_mesh/LICENSE). Pretrained weights retain their own licenses; see [THIRD_PARTY_NOTICES.md](v2_zero_mesh/THIRD_PARTY_NOTICES.md). The previous pipeline, whose files remain at the repository root, is licensed under [MIT](LICENSE).

### Previous version

The previous v1 pipeline remains in this repository for reference. Its other files are unchanged. See the [v1.2.0 documentation](README_v1.md), an unchanged copy of the previous README.
