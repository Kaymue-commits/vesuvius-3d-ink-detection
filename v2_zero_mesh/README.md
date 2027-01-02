# vesuvius-3d-ink-zero-mesh

3D ink detection for the Vesuvius Challenge 3D Ink Detection Prize. The model predicts ink directly in CT volumes, without a segmentation or mesh.

Status: released as v2.0.0.

## Layout

- inference/infer_submission.py: command-line inference for a whole volume or a z-range
- inference/frozen_package/: the frozen track2_package_final (v2) code and config, unchanged
- inference/vendor/: pretrained_common.py and run_step3_curved.py used by the frozen code
- inference/verification_cpu.json, inference/verification_gpu.json: bundle smoke-test results
- weights/weights_manifest.json: checkpoint sources, sha256 and licenses
- weights/surface_m7_nnunet/{plans.json,dataset.json}: m7 model metadata (checkpoints are downloaded separately)
- training_regions/: every region used for selection or validation, with coordinates
- WRITEUP.md: method, compliance, results, limitations
- images/: result images
- reports/: Batch 14 reports and pre-registration
- LICENSE: Apache-2.0 for our code
- THIRD_PARTY_NOTICES.md: licenses of bundled third-party code and weights

## Install

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    git clone https://github.com/ScrollPrize/villa.git && cd villa && git checkout 47a9c37f6f8e99afdab47bb46ad425aa726f5dc0 && pip install -e ink-detection && cd ..

    hf download domenicor046/reader-v3 reader-v3.pth --local-dir weights/reader-v3
    hf download domenicor046/reader-v4 reader-v4.pth --local-dir weights/reader-v4
    hf download scrollprize/surface_m7_nnunet --local-dir weights/surface_m7_nnunet

    python inference/infer_submission.py --verify

## Run

Whole volume, zarr output:

    python inference/infer_submission.py --volume /path/volume.zarr --umbilicus /path/umbilicus.json --origin Z Y X --out /path/pred.zarr

z-range (local z indices, end exclusive):

    python inference/infer_submission.py --volume /path/volume.zarr --umbilicus /path/umbilicus.json --origin Z Y X --z-start 1000 --z-end 2000 --out /path/pred_z.zarr

The umbilicus is optional; omit --umbilicus to run without it. Inputs may be .npy, .npz (key ct or ct_u8, optional origin_zyx) or zarr. If --out ends in .npz, an npz file is written instead. --origin gives the global position of the input volume's first voxel, which is needed only to look up the umbilicus. --ckpt-dir stores per-crop results so an interrupted run can resume.

On AMD ROCm systems the tested setting was: env -u HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=1.

## Output

A zarr array of continuous float16 ink probabilities in [0, 1], same shape as the input (or the requested z-range). Attributes record origin, z-range and whether an umbilicus was used. No threshold is applied. Preferred rendering slab: mean over offsets -2..+2 voxels around the recto.

## Hardware and timing

- Tested on gpu8: AMD Radeon PRO W7900D, 48 GiB VRAM, ROCm 7.0, torch 2.10.0+rocm7.0, Python 3.12.3.
- Package test on GPU1: 45.04 s per 256^3 crop, repeat 38.5 s; peak VRAM allocated 8.221 GiB, reserved 14.453 GiB.
- A CUDA GPU should also work but was not tested. CPU works but is not recommended for full volumes.

- Bundle CLI on GPU1, legal PHerc1667 256^3 zarr input, running alongside other GPU1 jobs: whole volume 63.3 s inference (70 s including startup and I/O); z-range 64:192 66.6 s inference (73 s including startup and I/O). Peak VRAM allocated 8.219 GiB in both runs.

## License

Our code: Apache-2.0. Third-party components keep their own licenses; see THIRD_PARTY_NOTICES.md.
