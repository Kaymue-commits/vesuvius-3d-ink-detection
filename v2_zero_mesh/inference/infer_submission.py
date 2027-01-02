#!/usr/bin/env python3
"""Submission CLI for the frozen track2_package_final (v2) 3D ink model.

Wraps the frozen inference code without modifying it. Adds:
  * input from .npy, .npz (keys ct / ct_u8) or zarr (directory, optional --zarr-array)
  * optional umbilicus (the frozen code accepts umb=None; polarity -1 is then applied directly)
  * continuous float output written as a zarr array (default) or .npz
  * relocatable weight paths (--weights-dir or environment variables)

Every crop prediction uses only the voxels of that crop (<=256^3) plus, optionally, the umbilicus.
Overlapping crops are combined by the frozen weighted tiling (border50_ramp80).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
sys.path.insert(0, str(HERE / "frozen_package"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_weights(weights_dir: Path | None) -> dict[str, Path]:
    base = weights_dir or (HERE.parent / "weights")
    paths = {
        "v3": Path(os.environ.get("READER_V3_PATH", base / "reader-v3" / "reader-v3.pth")),
        "v4": Path(os.environ.get("READER_V4_PATH", base / "reader-v4" / "reader-v4.pth")),
        "m7_dir": Path(os.environ.get("M7_DIR", base / "surface_m7_nnunet")),
    }
    missing = [str(p) for p in (paths["v3"], paths["v4"], paths["m7_dir"] / "fold_0" / "checkpoint_best.pth",
                                paths["m7_dir"] / "plans.json") if not p.exists()]
    if missing:
        raise SystemExit("Missing weight files (see weights/weights_manifest.json):\n  " + "\n  ".join(missing))
    return paths


def load_volume(path: Path, zarr_array: str | None):
    if path.suffix == ".npy":
        return np.load(path), None
    if path.suffix == ".npz":
        d = np.load(path)
        key = "ct" if "ct" in d.files else "ct_u8"
        vol = d[key]
        origin = tuple(int(v) for v in d["origin_zyx"]) if "origin_zyx" in d.files else None
        return vol, origin
    import zarr
    z = zarr.open(str(path), mode="r")
    if hasattr(z, "shape"):
        arr = z
    else:
        name = zarr_array
        if name is None:
            for cand in ("0", "ct", "volume"):
                if cand in z:
                    name = cand
                    break
        if name is None:
            raise SystemExit(f"Cannot choose an array inside zarr group {path}; pass --zarr-array")
        arr = z[name]
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise SystemExit(f"Expected a 3D array, got shape {arr.shape}")
    return np.asarray(arr[:]), None


class NoUmbilicus:
    """Used when no umbilicus is supplied.

    radial_unit_zyx returns the zero vector with norm 0. In the reader, the branch
    requiring r_norm >= 1e-6 is then false, which takes the same polarity < 0 path as umb=None.
    In the post-processing, r_hat.norm() > 0.5 is false, so the m7 normal keeps the
    structure-tensor sign; the +-18 contrast subtraction is symmetric and the NMS term uses
    d_peak squared, so both are invariant to the normal sign.
    """
    def radial_unit_zyx(self, z, y, x):
        return np.array([0.0, 0.0, 0.0], dtype=np.float32), 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", type=Path, required=False, help="Input .npy, .npz or zarr volume (z, y, x)")
    ap.add_argument("--zarr-array", default=None, help="Array name inside a zarr group (default: 0, ct or volume)")
    ap.add_argument("--out", type=Path, help="Output path: zarr directory (default) or .npz if it ends with .npz")
    ap.add_argument("--umbilicus", type=Path, default=None, help="Optional umbilicus JSON")
    ap.add_argument("--umbilicus-key", default=None, help="Optional key inside the umbilicus JSON")
    ap.add_argument("--origin", type=int, nargs=3, default=None, help="Global origin z y x of the input (for the umbilicus)")
    ap.add_argument("--z-start", type=int, default=None, help="z-range start (inclusive, local index)")
    ap.add_argument("--z-end", type=int, default=None, help="z-range end (exclusive, local index)")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Directory containing reader-v3/, reader-v4/, surface_m7_nnunet/")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Optional directory for per-crop checkpoints (resume)")
    ap.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    ap.add_argument("--output-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--verify", action="store_true", help="Verify bundled code and weight checksums, then exit")
    args = ap.parse_args()

    if args.verify:
        manifest = json.loads((HERE.parent / "weights" / "weights_manifest.json").read_text())
        w = resolve_weights(args.weights_dir)
        ok = True
        checks = [("reader-v3", w["v3"]), ("reader-v4", w["v4"]),
                  ("surface_m7_nnunet", w["m7_dir"] / "fold_0" / "checkpoint_best.pth")]
        for name, p in checks:
            got = sha256_file(p)
            exp = manifest["checkpoints"][name]["sha256"]
            ok &= got == exp
            print(f"{name}: {'OK' if got == exp else 'MISMATCH'} {got}")
        for line in (HERE / "frozen_package" / "checksums.sha256").read_text().splitlines():
            exp, name = line.split(None, 1)
            p = Path(name) if Path(name).is_absolute() else HERE / "frozen_package" / name
            if Path(name).is_absolute():
                continue  # weights checked above; pretrained_common checked below
            got = sha256_file(p)
            ok &= got == exp
            print(f"{name}: {'OK' if got == exp else 'MISMATCH'}")
        pc_line = [l for l in (HERE / "frozen_package" / "checksums.sha256").read_text().splitlines() if l.endswith("pretrained_common.py")][0]
        got = sha256_file(HERE / "vendor" / "pretrained_common.py")
        ok &= got == pc_line.split()[0]
        print(f"vendor/pretrained_common.py: {'OK' if got == pc_line.split()[0] else 'MISMATCH'}")
        sys.exit(0 if ok else 1)

    if args.volume is None or args.out is None:
        ap.error("--volume and --out are required")
    if (args.z_start is None) != (args.z_end is None):
        ap.error("--z-start and --z-end must be given together")

    w = resolve_weights(args.weights_dir)
    import pretrained_common as pc
    pc.MODEL_PATHS["v3"] = w["v3"]
    pc.MODEL_PATHS["v4"] = w["v4"]
    pc.M7_DIR = w["m7_dir"]

    import torch
    import infer_track2_final as P

    cfg = json.loads((HERE / "frozen_package" / "config.json").read_text())
    if cfg["frozen_variant"] != "v2":
        raise SystemExit(f"Unexpected frozen_variant {cfg['frozen_variant']}")

    vol, origin_in = load_volume(args.volume, args.zarr_array)
    origin = tuple(args.origin) if args.origin is not None else (origin_in or (0, 0, 0))

    if args.umbilicus is not None:
        ud = json.loads(args.umbilicus.read_text())
        if args.umbilicus_key:
            ud = ud[args.umbilicus_key]
        umb = P.SimpleUmbilicus(ud)
    else:
        umb = NoUmbilicus()

    device = torch.device(args.device)
    readers = {k: pc.load_frozen_reader(k, device) for k in ("v3", "v4")}
    m7 = pc.load_frozen_m7(device)
    z_range = (args.z_start, args.z_end) if args.z_start is not None else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    out, wsum = P.infer_volume(
        vol, origin, umb, readers, device,
        crop_size=int(cfg["tiling"]["crop_size"]),
        stride=int(cfg["tiling"]["stride"]),
        weight_mode=str(cfg["tiling"]["weight_mode"]),
        z_range=z_range,
        ckpt_dir=args.ckpt_dir,
        batch_size=int(cfg["runtime"]["batch_size"]),
        m7_bundle=m7,
    )
    elapsed = time.time() - t0
    pred = out.astype(np.float16 if args.output_dtype == "float16" else np.float32)
    zr = z_range if z_range is not None else (0, vol.shape[0])
    attrs = {
        "model": "track2_package_final (v2, f4_csub_b05_nms4)",
        "continuous": True, "thresholded": False,
        "origin_zyx": list(origin), "z_range": [int(zr[0]), int(zr[1])],
        "umbilicus_used": args.umbilicus is not None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".npz":
        np.savez_compressed(args.out, pred=pred, origin_zyx=np.array(origin, np.int32),
                            z_range=np.array(zr, np.int32))
    else:
        import zarr
        chunks = tuple(min(128, s) for s in pred.shape)
        z = zarr.open(str(args.out), mode="w", shape=pred.shape, chunks=chunks, dtype=pred.dtype)
        z[:] = pred
        z.attrs.update(attrs)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    print(json.dumps({"saved": str(args.out), "shape": list(pred.shape), "dtype": str(pred.dtype),
                      "min": float(pred.min()), "max": float(pred.max()), "elapsed_sec": round(elapsed, 1),
                      "peak_vram_allocated_gib": None if peak is None else round(peak, 3), **attrs}), flush=True)


if __name__ == "__main__":
    main()
