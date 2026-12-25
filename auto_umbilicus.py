#!/usr/bin/env python3
"""Deterministic pure-CT umbilicus estimator (frozen parameters).

Input: public CT Zarr only (HTTPS S3 URL or local .zarr directory), level-5 pyramid
(32x downsampled). No mesh, segmentation, or external annotation.

Frozen method (selected as the best of the evaluated single-parameter baselines on the
7 scrolls that have an official umbilicus):
  - level 5 slice k averaged with its neighbours k-1..k+1, sampled every 2 slices
  - foreground mask = binary_fill_holes(mean > 0)
  - centre = centre of mass of (distance transform of mask) ** 2
  - NaN slices linearly interpolated; Gaussian smoothing along z, sigma = 4 samples
  - level index i -> full-res coordinate (i + 0.5) * 32 - 0.5

Output: official umbilicus JSON {"control_points": [{"x","y","z","score"}...], "metadata": {...}}
in full-resolution level-0 voxels, (x, y, z) order.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy import ndimage

FROZEN = {
    "level": 5,
    "scale": 32.0,
    "z_step_level": 2,
    "slab_half": 1,
    "mask_threshold": 0,
    "min_mask_pixels": 30,
    "dt_power": 2,
    "smooth_sigma_samples": 4.0,
    "method": "dt2_weighted_centroid_z_gaussian",
}


def _get(url: str, retries: int = 6):
    for a in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
        time.sleep(1 + a)
    raise RuntimeError(f"failed to fetch {url}")


def _read_local(path: Path):
    return path.read_bytes() if path.exists() else None


def load_level(volume: str, level: int = 5, workers: int = 32):
    """Return (volume_level_zyx uint8, full_shape_zyx, level_meta)."""
    remote = volume.startswith("http://") or volume.startswith("https://")
    base = volume.rstrip("/")
    if base.endswith("/0"):
        base = base[:-2]

    def rd(rel):
        if remote:
            return _get(base + "/" + rel)
        return _read_local(Path(base) / rel)

    raw0 = rd("0/.zarray")
    if raw0 is None:
        raise FileNotFoundError(f"missing 0/.zarray under {base}")
    full_shape = list(json.loads(raw0)["shape"])
    rawl = rd(f"{level}/.zarray")
    if rawl is None:
        raise FileNotFoundError(f"missing {level}/.zarray under {base}")
    meta = json.loads(rawl)
    if meta.get("compressor") is not None or meta.get("dtype") != "|u1":
        raise ValueError(f"unsupported zarr encoding: compressor={meta.get('compressor')} dtype={meta.get('dtype')}")
    Z, Y, X = meta["shape"]
    cz, cy, cx = meta["chunks"]
    keys = [(a, b, c) for a in range(-(-Z // cz)) for b in range(-(-Y // cy)) for c in range(-(-X // cx))]
    vol = np.zeros((Z, Y, X), np.uint8)

    def fetch(k):
        return k, rd(f"{level}/{k[0]}/{k[1]}/{k[2]}")

    present = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, raw in ex.map(fetch, keys):
            if raw is None:
                continue
            present += 1
            a = np.frombuffer(raw, np.uint8).reshape(cz, cy, cx)
            z0, y0, x0 = k[0] * cz, k[1] * cy, k[2] * cx
            vol[z0:z0 + cz, y0:y0 + cy, x0:x0 + cx] = a[: Z - z0, : Y - y0, : X - x0]
    meta["_chunks_present"] = present
    meta["_chunks_total"] = len(keys)
    return vol, full_shape, meta


def l2f(i, s=FROZEN["scale"]):
    return (np.asarray(i, dtype=np.float64) + 0.5) * s - 0.5


def estimate_track(vol: np.ndarray):
    """Frozen estimator. Returns (k_level, x_level, y_level) arrays in level-5 index units."""
    step = FROZEN["z_step_level"]
    h = FROZEN["slab_half"]
    ks = np.arange(0, vol.shape[0], step)
    cs = np.full((len(ks), 2), np.nan)
    for i, k in enumerate(ks):
        img = vol[max(0, k - h): k + h + 1].mean(0)
        m = ndimage.binary_fill_holes(img > FROZEN["mask_threshold"])
        if m.sum() < FROZEN["min_mask_pixels"]:
            continue
        dt = ndimage.distance_transform_edt(m)
        cy, cx = ndimage.center_of_mass(dt ** FROZEN["dt_power"])
        cs[i] = (cx, cy)
    if not np.isfinite(cs[:, 0]).any():
        raise RuntimeError("no foreground found in level volume")
    for c in range(2):
        ok = np.isfinite(cs[:, c])
        cs[:, c] = np.interp(ks, ks[ok], cs[ok, c])
        cs[:, c] = ndimage.gaussian_filter1d(cs[:, c], FROZEN["smooth_sigma_samples"])
    return ks, cs[:, 0], cs[:, 1]


def track_to_json(ks, xs, ys, volume: str, full_shape, meta) -> dict:
    s = FROZEN["scale"]
    pts = [
        {"x": round(float(l2f(x, s)), 1), "y": round(float(l2f(y, s)), 1), "z": round(float(l2f(k, s)), 1), "score": 100}
        for k, x, y in zip(ks, xs, ys)
    ]
    return {
        "control_points": pts,
        "metadata": {
            "total_points": len(pts),
            "source": "auto_umbilicus.py (pure CT, level-5 pyramid)",
            "volume": volume,
            "volume_slices": int(full_shape[0]),
            "volume_height": int(full_shape[1]),
            "volume_width": int(full_shape[2]),
            "level": FROZEN["level"],
            "level_shape_zyx": list(meta["shape"]),
            "frozen_parameters": FROZEN,
            "coordinate_order": "x, y, z in full-resolution level-0 voxels",
        },
    }


def estimate_umbilicus(volume: str) -> dict:
    vol, full_shape, meta = load_level(volume, FROZEN["level"])
    ks, xs, ys = estimate_track(vol)
    return track_to_json(ks, xs, ys, volume, full_shape, meta)


def main():
    p = argparse.ArgumentParser(description="Pure-CT automatic umbilicus (frozen parameters)")
    p.add_argument("--volume", required=True, help="HTTPS S3 Zarr URL or local .zarr directory")
    p.add_argument("--out", required=True, type=Path, help="output umbilicus JSON path")
    p.add_argument("--from-npy", type=Path, default=None, help="optional pre-downloaded level-5 .npy (skips download; needs --full-shape)")
    p.add_argument("--full-shape", type=str, default=None, help="Z,Y,X full-res shape, only with --from-npy")
    a = p.parse_args()
    t = time.time()
    if a.from_npy is not None:
        vol = np.load(a.from_npy)
        full_shape = [int(v) for v in a.full_shape.split(",")]
        meta = {"shape": list(vol.shape)}
        ks, xs, ys = estimate_track(vol)
        d = track_to_json(ks, xs, ys, a.volume, full_shape, meta)
    else:
        d = estimate_umbilicus(a.volume)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(d, indent=1))
    print(f"wrote {a.out} points={len(d['control_points'])} seconds={time.time() - t:.1f}", flush=True)


if __name__ == "__main__":
    main()
