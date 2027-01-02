# Track 2 final package: v2

clip(ens65 - 0.5 * mean(ens65 sampled at +-18 vox along in-crop m7 normal), 0) * exp(-0.5*(d_peak/4)^2)

Every prediction is computed from the raw input crop. Output pred is a continuous float16 3D volume.

Verify:

    cd /disk/ssd1/scrollprize-bot/gpu01_queue/outputs/batch14_0102/track2_package_final && sha256sum -c checksums.sha256

Whole volume:

    /disk/ssd1/scrollprize-bot/gpu01_queue/outputs/batch14_0102/track2_package_final/run_infer.sh --volume /path/vol.npz --umbilicus /path/umbilicus.json --out /path/pred.npz

z-range (end exclusive):

    /disk/ssd1/scrollprize-bot/gpu01_queue/outputs/batch14_0102/track2_package_final/run_infer.sh --volume /path/vol.npz --umbilicus /path/umbilicus.json --z-start 128 --z-end 256 --out /path/pred_z.npz

Weights are referenced by absolute path in config.json and verified by checksums.sha256.
