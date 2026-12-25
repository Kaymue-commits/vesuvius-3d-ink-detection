#!/usr/bin/env python3
"""Phase 3: 100% Compliant Zero-Mesh Dense Sliding-Window 3D Ink Detection Pipeline.

Official ScrollPrize 3D Ink Detection Rules Compliance:
  - Physical crop bound: crop_size * voxel_um <= 2500.0 um (256^3 at 9.362 um = 2396.67 um; at 8.640 um = 2211.84 um).
  - ZERO external mesh, segmentation, or tifxyz anywhere in the inference code path.
  - Only inputs: CT volume (local zarr or HTTPS S3 zarr) + umbilicus JSON file.
  - Single frozen weights & settings across all 13 evaluation scrolls:
      * Frozen official reader-v3.pth (weight 0.65) + frozen official reader-v4.pth (weight 0.35)
      * 32^3 local-normal WLS curved-sheet unrolling (block=32, smooth_sigma=1.0, lam_smooth=0.5)
      * Umbilicus radial polarity s = -1 (q_thresh = 0.2)
      * rot4 TTA (0/90/180/270 deg)
      * Sheet-confined Gaussian write-back (sigma=1.5, trunc=+-3 voxels)
      * Crop-internal post-write-back sharpening: ReLU(p - 0.25)^1.5
      * Fixed 3D raised-cosine (Hann) overlapping crop blending (stride=160, overlap=96)
  - Evaluation region: highest-z third of each scroll = [floor(2*Z/3), Z).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import urllib3
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import zarr

# ---------------------------------------------------------------------------
# Frozen Official Configuration (NEVER per-scroll tuned)
# ---------------------------------------------------------------------------
MAX_PHYSICAL_CROP_UM = 2500.0

OFFICIAL_CHECKPOINTS: dict[str, dict[str, Any]] = {
    "reader-v3": {
        "default_path": "/disk/ssd1/scrollprize-bot/models/reader-v3/reader-v3.pth",
        "sha256": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
        "weight": 0.65,
    },
    "reader-v4": {
        "default_path": "/disk/ssd1/scrollprize-bot/models/reader-v4/reader-v4.pth",
        "sha256": "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
        "weight": 0.35,
    },
}

FORBIDDEN_CHECKPOINT_TOKENS = (
    "ft0800",
    "finetune",
    "holdout",
    "reserved",
    "pseudo",
)

FROZEN_SETTINGS: dict[str, Any] = {
    "crop_size": 256,
    "step": 160,
    "stride_w": 2,
    "polarity": -1,
    "q_thresh": 0.2,
    "tta_mode": "rot4",
    "block": 32,
    "smooth_sigma": 1.0,
    "lam_smooth": 0.5,
    "wb_sigma": 1.5,
    "wb_trunc": 3,
    "relu_thresh": 0.25,
    "relu_power": 1.5,
    "w_v3": 0.65,
    "w_v4": 0.35,
    "preferred_slab_thickness_vox": 7,
    "empty_intensity_thresh": 5.0,
    "empty_nonzero_frac": 0.005,
}

TTA_ROT4: tuple[tuple[int, bool], ...] = (
    (0, False),
    (1, False),
    (2, False),
    (3, False),
)


# ---------------------------------------------------------------------------
# Compliance Guards
# ---------------------------------------------------------------------------
def assert_physical_crop_bound(crop_size: int, voxel_um: float) -> float:
    """Assert crop_size * voxel_um <= 2500.0 um (2.5 mm official hard limit)."""
    if crop_size <= 0 or voxel_um <= 0:
        raise ValueError(f"Invalid crop_size={crop_size} or voxel_um={voxel_um}")
    phys_um = float(crop_size) * float(voxel_um)
    if phys_um > MAX_PHYSICAL_CROP_UM:
        raise ValueError(
            f"Physical crop size {phys_um:.2f} um ({crop_size} vox * {voxel_um} um) "
            f"exceeds official 3D Ink limit of {MAX_PHYSICAL_CROP_UM:.1f} um (2.5 mm)."
        )
    return phys_um


def compute_reserved_z_range(z_total: int) -> tuple[int, int]:
    """Official reserved evaluation region: highest-z third = [floor(2*Z/3), Z)."""
    if z_total <= 0:
        raise ValueError(f"z_total must be positive, got {z_total}")
    z_min = int((2 * int(z_total)) // 3)
    z_max = int(z_total)
    return z_min, z_max


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_checkpoints(
    v3_path: Path,
    v4_path: Path,
    *,
    verify_hash: bool = True,
) -> dict[str, str]:
    """Verify ONLY frozen official reader-v3.pth and reader-v4.pth are loaded."""
    hashes: dict[str, str] = {}
    for key, p in (("reader-v3", Path(v3_path)), ("reader-v4", Path(v4_path))):
        low = str(p).lower()
        for tok in FORBIDDEN_CHECKPOINT_TOKENS:
            if tok in low:
                raise ValueError(
                    f"COMPLIANCE VIOLATION: forbidden checkpoint token '{tok}' in path '{p}'."
                )
        if not p.is_file():
            raise FileNotFoundError(f"Official checkpoint not found: {p}")
        if verify_hash:
            actual = sha256_file(p)
            expected = OFFICIAL_CHECKPOINTS[key]["sha256"]
            if actual != expected:
                raise ValueError(
                    f"COMPLIANCE VIOLATION: {key} SHA256 mismatch for '{p}'. "
                    f"Expected {expected}, got {actual}."
                )
            hashes[key] = actual
    return hashes


def parse_voxel_um_from_str(s: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)um", s)
    return float(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Umbilicus & Volume Readers (Local Zarr or Streaming HTTPS S3 Zarr)
# ---------------------------------------------------------------------------
class Umbilicus:
    def __init__(self, source: str | Path):
        s = str(source)
        if s.startswith("http://") or s.startswith("https://"):
            with urllib.request.urlopen(s, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        else:
            data = json.loads(Path(s).read_text())
        cpts = data["control_points"]
        cpts = sorted(cpts, key=lambda p: float(p["z"]))
        self.zs = np.array([float(p["z"]) for p in cpts], dtype=np.float64)
        self.us = np.array([float(p["x"]) for p in cpts], dtype=np.float64)
        self.vs = np.array([float(p["y"]) for p in cpts], dtype=np.float64)

    def radial_unit_zyx(self, z_c: float, y_c: float, x_c: float) -> tuple[np.ndarray, float]:
        u = float(np.interp(z_c, self.zs, self.us))
        v = float(np.interp(z_c, self.zs, self.vs))
        rx = x_c - u
        ry = y_c - v
        norm = float(np.hypot(rx, ry))
        if norm < 1e-6:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64), 0.0
        return np.array([0.0, ry / norm, rx / norm], dtype=np.float64), norm

    def xy_at_z(self, z: float) -> tuple[float, float]:
        return float(np.interp(z, self.zs, self.us)), float(np.interp(z, self.zs, self.vs))


def resolve_umbilicus(
    umbilicus_arg: str,
    volume_src: str,
    out_dir: Path,
    *,
    umbilicus_cache: Path | None = None,
) -> tuple[Umbilicus, dict[str, Any]]:
    """Load an official umbilicus JSON or compute/load pure-CT fallback when --umbilicus auto."""
    if str(umbilicus_arg).strip().lower() == "auto":
        if umbilicus_cache is not None and Path(umbilicus_cache).is_file():
            cache_path = Path(umbilicus_cache)
            umb = Umbilicus(cache_path)
            info = {
                "mode": "auto_cache",
                "source": str(cache_path),
                "n_points": int(len(umb.zs)),
            }
            print(
                f"[umbilicus] --umbilicus auto: loaded precomputed pure-CT cache {cache_path} "
                f"(n_points={info['n_points']})",
                flush=True,
            )
            return umb, info

        # Fresh deterministic pure-CT level-5 estimation via auto_umbilicus.py
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from auto_umbilicus import estimate_umbilicus

        out_dir.mkdir(parents=True, exist_ok=True)
        auto_path = out_dir / "auto_umbilicus.json"
        t0 = time.time()
        data = estimate_umbilicus(volume_src)
        auto_path.write_text(json.dumps(data, indent=1))
        umb = Umbilicus(auto_path)
        info = {
            "mode": "auto_computed",
            "source": str(auto_path),
            "n_points": int(len(umb.zs)),
            "elapsed_s": round(time.time() - t0, 2),
        }
        print(
            f"[umbilicus] --umbilicus auto: computed pure-CT level-5 umbilicus -> {auto_path} "
            f"(n_points={info['n_points']}, dt={info['elapsed_s']}s)",
            flush=True,
        )
        return umb, info

    umb = Umbilicus(umbilicus_arg)
    info = {
        "mode": "explicit",
        "source": str(umbilicus_arg),
        "n_points": int(len(umb.zs)),
    }
    print(f"[umbilicus] loaded {umbilicus_arg} (n_points={info['n_points']})", flush=True)
    return umb, info


def resolve_roi_bounds(
    vol_shape: tuple[int, int, int],
    umb: Umbilicus,
    *,
    reserved_third: bool = False,
    z_min: int | None = None,
    z_max: int | None = None,
    z_start: int | None = None,
    z_slices: int | None = None,
    y_min: int = 0,
    y_max: int | None = None,
    x_min: int = 0,
    x_max: int | None = None,
    roi_around_umbilicus: int | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Resolve (z_min, z_max, y_min, y_max, x_min, x_max) clipped to vol_shape."""
    D, H, W = vol_shape
    if reserved_third:
        z0, z1 = compute_reserved_z_range(D)
    elif z_min is not None and z_max is not None:
        z0, z1 = int(z_min), int(z_max)
    elif z_start is not None and z_slices is not None:
        z0, z1 = int(z_start), min(D, int(z_start) + int(z_slices))
    else:
        raise ValueError("Specify --reserved-third, both --z-min and --z-max, or both --z-start and --z-slices.")

    if z_slices is not None:
        if z_slices <= 0:
            raise ValueError(f"--z-slices must be > 0, got {z_slices}")
        zs = int(z_start) if z_start is not None else z0
        z0 = max(0, min(D, zs))
        z1 = min(D, z0 + int(z_slices))
    else:
        z0 = max(0, min(D, z0))
        z1 = max(z0, min(D, z1))

    if roi_around_umbilicus is not None:
        if roi_around_umbilicus <= 0:
            raise ValueError(f"--roi-around-umbilicus must be > 0, got {roi_around_umbilicus}")
        side = int(roi_around_umbilicus)
        z_mid = 0.5 * (z0 + z1)
        ux, uy = umb.xy_at_z(z_mid)
        half = side // 2
        y0 = max(0, int(round(uy)) - half)
        y1 = min(H, y0 + side)
        y0 = max(0, y1 - side)
        x0 = max(0, int(round(ux)) - half)
        x1 = min(W, x0 + side)
        x0 = max(0, x1 - side)
    else:
        y0 = max(0, int(y_min))
        y1 = H if y_max is None else min(H, int(y_max))
        x0 = max(0, int(x_min))
        x1 = W if x_max is None else min(W, int(x_max))

    return z0, z1, y0, y1, x0, x1


class VolumeReader:
    """Unified reader for local Zarr v2/v3 or remote HTTPS S3 Zarr v2 (uint8 128^3 chunks)."""

    def __init__(self, volume_src: str, *, cache_dir: Path | None = None, http_workers: int = 16):
        self.volume_src = volume_src.rstrip("/")
        self.is_remote = self.volume_src.startswith("http://") or self.volume_src.startswith("https://")
        self.cache_dir = cache_dir
        self.http_workers = http_workers
        self._mem_cache: OrderedDict[tuple[int, int, int], np.ndarray | None] = OrderedDict()
        self._mem_limit = 768  # chunks (~1.6 GB) LRU bound; disk cache backs re-reads
        self._lock = threading.RLock()
        self._inflight: dict[tuple[int, int, int], threading.Event] = {}
        self._existing_chunks_by_cz: dict[int, set[tuple[int, int]]] = {}
        self._http = urllib3.PoolManager(
            num_pools=4,
            maxsize=64,
            block=False,
            timeout=urllib3.Timeout(connect=15.0, read=120.0),
            retries=False,
        )
        self.bytes_downloaded = 0

        if self.is_remote:
            # Normalize base URL (strip trailing /0 if passed)
            base = self.volume_src[:-2] if self.volume_src.endswith("/0") else self.volume_src
            self.base_url = base
            _st, _body = self._http_get(f"{self.base_url}/0/.zarray")
            meta = json.loads(_body.decode("utf-8"))
            self.shape: tuple[int, int, int] = tuple(int(v) for v in meta["shape"])
            self.chunks: tuple[int, int, int] = tuple(int(v) for v in meta["chunks"])
            self.dtype = np.dtype(meta["dtype"])
            if self.cache_dir is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            # Parse S3 bucket + key prefix for fast ListObjectsV2 non-empty chunk discovery
            parsed = urllib.parse.urlparse(self.base_url)
            self._s3_origin = f"{parsed.scheme}://{parsed.netloc}"
            self._s3_prefix = parsed.path.lstrip("/")
            self.arr = None
        else:
            p = Path(self.volume_src)
            z0 = p / "0" if (p / "0").is_dir() else p
            self.arr = zarr.open(str(z0), mode="r")
            self.shape = tuple(int(v) for v in self.arr.shape)
            self.chunks = tuple(int(v) for v in self.arr.chunks)
            self.dtype = self.arr.dtype

    def _http_get(self, url: str, attempts: int = 8) -> tuple[int, bytes]:
        """Keep-alive GET with (connect=15s, read=45s) timeouts and exponential backoff.
        Returns (status, body). Raises after `attempts` failed tries. 404 is returned, not raised."""
        last: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = self._http.request("GET", url, preload_content=True)
                if resp.status == 404:
                    return 404, b""
                if resp.status == 200:
                    return 200, resp.data
                last = RuntimeError(f"HTTP {resp.status} for {url}")
            except Exception as e:  # timeouts, connection resets, TLS errors
                last = e
            time.sleep(min(20.0, 1.0 * (2 ** attempt)))
        raise RuntimeError(f"GET failed after {attempts} attempts: {url}: {last}")

    def list_nonempty_chunks_for_cz(self, cz: int) -> set[tuple[int, int]] | None:
        """For remote S3 zarr, list all existing (cy, cx) chunks under 0/{cz}/ via ListObjectsV2."""
        if not self.is_remote:
            return None
        if cz in self._existing_chunks_by_cz:
            return self._existing_chunks_by_cz[cz]
        found: set[tuple[int, int]] = set()
        prefix = f"{self._s3_prefix}/0/{cz}/"
        token = None
        ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
        try:
            while True:
                qs = f"list-type=2&prefix={urllib.parse.quote(prefix, safe='/')}"
                if token:
                    qs += f"&continuation-token={urllib.parse.quote(token, safe='')}"
                url = f"{self._s3_origin}/?{qs}"
                _st, _body = self._http_get(url)
                root = ET.fromstring(_body)
                for elem in root.findall(f".//{ns}Key"):
                    key = elem.text or ""
                    rel = key[len(prefix):]
                    parts = rel.split("/")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        found.add((int(parts[0]), int(parts[1])))
                trunc = root.find(f"{ns}IsTruncated")
                if trunc is not None and trunc.text == "true":
                    nt = root.find(f"{ns}NextContinuationToken")
                    token = nt.text if nt is not None else None
                    if not token:
                        break
                else:
                    break
            self._existing_chunks_by_cz[cz] = found
            return found
        except Exception:
            return None

    def crop_has_any_remote_chunk(self, oz: int, oy: int, ox: int, side: int) -> bool:
        """Fast check whether any 128^3 chunk overlapping [oz,oz+side)x[oy,oy+side)x[ox,ox+side) exists on S3."""
        if not self.is_remote:
            return True
        cz_s, cy_s, cx_s = self.chunks
        cz0, cz1 = max(0, oz) // cz_s, min(self.shape[0] - 1, oz + side - 1) // cz_s
        cy0, cy1 = max(0, oy) // cy_s, min(self.shape[1] - 1, oy + side - 1) // cy_s
        cx0, cx1 = max(0, ox) // cx_s, min(self.shape[2] - 1, ox + side - 1) // cx_s
        for cz in range(cz0, cz1 + 1):
            s = self.list_nonempty_chunks_for_cz(cz)
            if s is None:
                return True
            for cy in range(cy0, cy1 + 1):
                for cx in range(cx0, cx1 + 1):
                    if (cy, cx) in s:
                        return True
        return False

    def _mem_put(self, key: tuple[int, int, int], arr: np.ndarray | None) -> None:
        with self._lock:
            self._mem_cache[key] = arr
            self._mem_cache.move_to_end(key)
            while len(self._mem_cache) > self._mem_limit:
                self._mem_cache.popitem(last=False)

    def _cache_path(self, key: tuple[int, int, int]) -> Path | None:
        if self.cache_dir is None:
            return None
        cz, cy, cx = key
        return self.cache_dir / str(cz) / str(cy) / str(cx)

    def _fetch_one_chunk(self, key: tuple[int, int, int]) -> np.ndarray | None:
        with self._lock:
            if key in self._mem_cache:
                self._mem_cache.move_to_end(key)
                return self._mem_cache[key]
            ev = self._inflight.get(key)
            if ev is None:
                ev = threading.Event()
                self._inflight[key] = ev
                owner = True
            else:
                owner = False
        if not owner:
            ev.wait(timeout=600)
            with self._lock:
                if key in self._mem_cache:
                    return self._mem_cache[key]
            # fall through and fetch ourselves if the owner failed
        try:
            return self._fetch_one_chunk_owned(key)
        finally:
            if owner:
                with self._lock:
                    self._inflight.pop(key, None)
                ev.set()

    def _fetch_one_chunk_owned(self, key: tuple[int, int, int]) -> np.ndarray | None:
        cz, cy, cx = key
        # Fast negative check via S3 listing
        known = self._existing_chunks_by_cz.get(cz)
        if known is not None and (cy, cx) not in known:
            return None
        expected_bytes = int(np.prod(self.chunks)) * self.dtype.itemsize
        cpath = self._cache_path(key)
        if cpath is not None and cpath.is_file() and cpath.stat().st_size == expected_bytes:
            arr = np.frombuffer(cpath.read_bytes(), dtype=self.dtype).reshape(self.chunks)
            self._mem_put(key, arr)
            return arr
        url = f"{self.base_url}/0/{cz}/{cy}/{cx}"
        try:
            status, raw = self._http_get(url)
        except Exception as e:
            # Never silently substitute zeros for a chunk that exists: abort loudly instead.
            raise RuntimeError(f"chunk download failed permanently: {key}: {e}")
        if status == 404:
            self._mem_put(key, None)
            return None
        if len(raw) != expected_bytes:
            raise RuntimeError(f"chunk size mismatch {key}: {len(raw)} != {expected_bytes}")
        with self._lock:
            self.bytes_downloaded += len(raw)
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_name(cpath.name + f".{threading.get_ident()}.part")
            tmp.write_bytes(raw)
            tmp.replace(cpath)
        arr = np.frombuffer(raw, dtype=self.dtype).reshape(self.chunks)
        self._mem_put(key, arr)
        return arr

    def chunk_keys_for_crop(self, oz: int, oy: int, ox: int, side: int) -> list[tuple[int, int, int]]:
        """Existing (non-empty) chunk keys overlapping the crop."""
        D, H, W = self.shape
        z0, y0, x0 = max(0, oz), max(0, oy), max(0, ox)
        z1, y1, x1 = min(D, oz + side), min(H, oy + side), min(W, ox + side)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return []
        cz_s, cy_s, cx_s = self.chunks
        keys = []
        for cz in range(z0 // cz_s, (z1 - 1) // cz_s + 1):
            known = self._existing_chunks_by_cz.get(cz) if self.is_remote else None
            for cy in range(y0 // cy_s, (y1 - 1) // cy_s + 1):
                for cx in range(x0 // cx_s, (x1 - 1) // cx_s + 1):
                    if known is None or (cy, cx) in known:
                        keys.append((cz, cy, cx))
        return keys

    def prepare_z_row(self, oz: int, side: int) -> int:
        """List non-empty chunks for the cz planes touched by this z-row (seconds), evict old RAM entries.
        Does NOT download chunk data (replaces the old blocking full-z-row prefetch)."""
        if not self.is_remote:
            return -1
        cz_s = self.chunks[0]
        cz0 = max(0, oz) // cz_s
        cz1 = min(self.shape[0] - 1, oz + side - 1) // cz_s
        with self._lock:
            for k in list(self._mem_cache.keys()):
                if k[0] < cz0:
                    del self._mem_cache[k]
        n = 0
        for cz in range(cz0, cz1 + 1):
            known = self.list_nonempty_chunks_for_cz(cz)
            n += len(known) if known is not None else -1
        return n

    def drop_disk_cache_below(self, cz_keep: int) -> int:
        """Delete cached chunk files for cz planes < cz_keep (bounded disk usage)."""
        if self.cache_dir is None or not self.cache_dir.is_dir():
            return 0
        import shutil
        removed = 0
        for d in self.cache_dir.iterdir():
            if d.is_dir() and d.name.isdigit() and int(d.name) < cz_keep:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        return removed

    def read_crop_padded(self, oz: int, oy: int, ox: int, side: int) -> np.ndarray:
        D, H, W = self.shape
        z0, y0, x0 = max(0, oz), max(0, oy), max(0, ox)
        z1, y1, x1 = min(D, oz + side), min(H, oy + side), min(W, ox + side)
        out = np.zeros((side, side, side), dtype=np.float32)
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return out
        if not self.is_remote:
            out[z0 - oz : z1 - oz, y0 - oy : y1 - oy, x0 - ox : x1 - ox] = np.asarray(
                self.arr[z0:z1, y0:y1, x0:x1], dtype=np.float32
            )
            return out

        cz_s, cy_s, cx_s = self.chunks
        for cz in range(z0 // cz_s, (z1 - 1) // cz_s + 1):
            gz0, gz1 = max(z0, cz * cz_s), min(z1, (cz + 1) * cz_s)
            for cy in range(y0 // cy_s, (y1 - 1) // cy_s + 1):
                gy0, gy1 = max(y0, cy * cy_s), min(y1, (cy + 1) * cy_s)
                for cx in range(x0 // cx_s, (x1 - 1) // cx_s + 1):
                    gx0, gx1 = max(x0, cx * cx_s), min(x1, (cx + 1) * cx_s)
                    ch = self._fetch_one_chunk((cz, cy, cx))
                    if ch is None:
                        continue
                    out[
                        gz0 - oz : gz1 - oz,
                        gy0 - oy : gy1 - oy,
                        gx0 - ox : gx1 - ox,
                    ] = ch[
                        gz0 - cz * cz_s : gz1 - cz * cz_s,
                        gy0 - cy * cy_s : gy1 - cy * cy_s,
                        gx0 - cx * cx_s : gx1 - cx * cx_s,
                    ]
        return out


# ---------------------------------------------------------------------------
# Pure Crop-Internal 3D Curved-Sheet Unrolling & Dual-Model Ensemble Math
# ---------------------------------------------------------------------------
def tta_forward(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    if k % 4 != 0:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x


def tta_inverse(y: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if k % 4 != 0:
        y = torch.rot90(y, -k, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


def normalize_robust_gpu(slabs: torch.Tensor) -> torch.Tensor:
    B = slabs.shape[0]
    flat = slabs.reshape(B, -1)
    sub = flat[:, ::16]
    lo = torch.quantile(sub, 0.01, dim=1, keepdim=True)
    hi = torch.quantile(sub, 0.99, dim=1, keepdim=True)
    clipped = torch.clamp(flat, lo, hi)
    sub_c = clipped[:, ::16]
    med = torch.median(sub_c, dim=1, keepdim=True).values
    mad = torch.median((sub_c - med).abs(), dim=1, keepdim=True).values
    scale = 1.4826 * mad
    std_pre = sub.std(dim=1, keepdim=True).clamp(min=1e-6)
    scale = torch.where(scale < 1e-6, std_pre, scale)
    out = (clipped - med) / scale
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape_as(slabs)


def gaussian_smooth_3d(x: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    r = max(1, int(round(2.0 * sigma)))
    coords = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    C = x.shape[1]
    kw = k1.view(1, 1, -1, 1, 1).expand(C, 1, -1, 1, 1)
    ku = k1.view(1, 1, 1, -1, 1).expand(C, 1, 1, -1, 1)
    kv = k1.view(1, 1, 1, 1, -1).expand(C, 1, 1, 1, -1)
    x = F.pad(x, (0, 0, 0, 0, r, r), mode="replicate")
    x = F.conv3d(x, kw, groups=C)
    x = F.pad(x, (0, 0, r, r, 0, 0), mode="replicate")
    x = F.conv3d(x, ku, groups=C)
    x = F.pad(x, (r, r, 0, 0, 0, 0), mode="replicate")
    x = F.conv3d(x, kv, groups=C)
    return x


def build_height_solver_cache(B: int, delta: float, lam_smooth: float, device: torch.device) -> dict:
    N = B * B
    L = torch.zeros((N, N), dtype=torch.float32, device=device)
    for i in range(1, B - 1):
        for j in range(B):
            row = torch.zeros(N, dtype=torch.float32, device=device)
            row[(i - 1) * B + j] = 1.0
            row[i * B + j] = -2.0
            row[(i + 1) * B + j] = 1.0
            L += torch.outer(row, row)
    for i in range(B):
        for j in range(1, B - 1):
            row = torch.zeros(N, dtype=torch.float32, device=device)
            row[i * B + (j - 1)] = 1.0
            row[i * B + j] = -2.0
            row[i * B + (j + 1)] = 1.0
            L += torch.outer(row, row)
    c_row = torch.zeros(N, dtype=torch.float32, device=device)
    c0, c1 = B // 2 - 1, B // 2
    for ii in (c0, c1):
        for jj in (c0, c1):
            c_row[ii * B + jj] = 0.25
    A_base = lam_smooth * L + 100.0 * torch.outer(c_row, c_row) + 0.02 * torch.eye(N, device=device)
    return {"A_base": A_base, "B": B, "delta": delta}


def compute_local_normals_and_height(
    crop_rot: torch.Tensor,
    block: int = 32,
    smooth_sigma: float = 1.0,
    lam_smooth: float = 0.5,
    solver_cache: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    S = crop_rot.shape[0]
    B = S // block
    dev = crop_rot.device

    sm = F.avg_pool3d(crop_rot[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    smp = F.pad(sm[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    gw = 0.5 * (smp[2:, 1:-1, 1:-1] - smp[:-2, 1:-1, 1:-1])
    gu = 0.5 * (smp[1:-1, 2:, 1:-1] - smp[1:-1, :-2, 1:-1])
    gv = 0.5 * (smp[1:-1, 1:-1, 2:] - smp[1:-1, 1:-1, :-2])

    def blk(t: torch.Tensor) -> torch.Tensor:
        return (
            t.view(B, block, B, block, B, block)
            .permute(0, 2, 4, 1, 3, 5)[:, :, :, 2:-2, 2:-2, 2:-2]
            .reshape(B * B * B, -1)
        )

    g = torch.stack([blk(gw), blk(gu), blk(gv)], dim=-1).to(torch.float64)
    # Deterministic float64 3x3 structure tensor & eigendecomposition (512 blocks, <1 ms)
    J_cpu = torch.einsum("mki,mkj->mij", g, g).cpu() / max(g.shape[1], 1)
    eigvals_c, eigvecs_c = torch.linalg.eigh(J_cpu)
    eigvals = eigvals_c.to(device=dev, dtype=torch.float32)
    eigvecs = eigvecs_c.to(device=dev, dtype=torch.float32)
    n_loc = eigvecs[:, :, 2]
    lam2 = eigvals[:, 2].clamp(min=0.0)
    lam1 = eigvals[:, 1].clamp(min=0.0)
    conf = ((lam2 - lam1) / (lam2 + 1e-6)).clamp(0.0, 1.0)

    sign = torch.where(n_loc[:, 0:1] < 0.0, -1.0, 1.0)
    n_loc = n_loc * sign

    n_grid = n_loc.view(B, B, B, 3).permute(3, 0, 1, 2)[None]
    c_grid = conf.view(1, 1, B, B, B)

    prior = torch.tensor([1.0, 0.0, 0.0], device=dev).view(1, 3, 1, 1, 1) * 1e-2
    n_num = gaussian_smooth_3d(n_grid * c_grid, sigma=smooth_sigma) + prior
    n_sm = n_num / n_num.norm(dim=1, keepdim=True).clamp(min=1e-6)
    c_sm = gaussian_smooth_3d(c_grid, sigma=smooth_sigma)
    n_sm = torch.where(n_sm[:, 0:1] < 0.0, -n_sm, n_sm)

    if solver_cache is None or solver_cache.get("B") != B:
        solver_cache = build_height_solver_cache(B, float(block), lam_smooth, dev)
    A_base = solver_cache["A_base"]
    delta = float(block)
    N = B * B

    h_blocks = torch.zeros((B, B, B), dtype=torch.float32, device=dev)
    nw_all, nu_all, nv_all, cw_all = n_sm[0, 0], n_sm[0, 1], n_sm[0, 2], c_sm[0, 0]

    for bw_i in range(B):
        nw, nu, nv = nw_all[bw_i], nu_all[bw_i], nv_all[bw_i]
        valid = (nw >= 0.45) & (cw_all[bw_i] >= 0.10)
        w_node = torch.where(valid, cw_all[bw_i], torch.zeros_like(nw))
        p = (-nu / nw.clamp(min=0.45)).clamp(-1.0, 1.0)
        q = (-nv / nw.clamp(min=0.45)).clamp(-1.0, 1.0)

        A = A_base.clone()
        rhs = torch.zeros(N, dtype=torch.float32, device=dev)
        for i in range(B - 1):
            for j in range(B):
                we = float(torch.sqrt(w_node[i, j] * w_node[i + 1, j]).item())
                if we > 1e-5:
                    target = delta * 0.5 * float((p[i, j] + p[i + 1, j]).item())
                    a_idx, b_idx = i * B + j, (i + 1) * B + j
                    A[a_idx, a_idx] += we
                    A[b_idx, b_idx] += we
                    A[a_idx, b_idx] -= we
                    A[b_idx, a_idx] -= we
                    rhs[a_idx] -= we * target
                    rhs[b_idx] += we * target
        for i in range(B):
            for j in range(B - 1):
                we = float(torch.sqrt(w_node[i, j] * w_node[i, j + 1]).item())
                if we > 1e-5:
                    target = delta * 0.5 * float((q[i, j] + q[i, j + 1]).item())
                    a_idx, b_idx = i * B + j, i * B + (j + 1)
                    A[a_idx, a_idx] += we
                    A[b_idx, b_idx] += we
                    A[a_idx, b_idx] -= we
                    A[b_idx, a_idx] -= we
                    rhs[a_idx] -= we * target
                    rhs[b_idx] += we * target

        h_sol = torch.linalg.solve(A, rhs).view(B, B)
        h_blocks[bw_i] = h_sol.clamp(-28.0, 28.0)

    h_full = F.interpolate(h_blocks[None, None], size=(S, S, S), mode="trilinear", align_corners=False)[0, 0]
    n_full = F.interpolate(n_sm, size=(S, S, S), mode="trilinear", align_corners=False)[0]
    n_full = n_full / n_full.norm(dim=0, keepdim=True).clamp(min=1e-6)
    return h_full, n_full, solver_cache


def sheet_confined_gaussian_writeback(
    probs_w: torch.Tensor,
    h_ws: torch.Tensor,
    ws: list[int],
    S: int,
    *,
    sigma: float = 1.5,
    trunc: int = 3,
) -> torch.Tensor:
    dev = probs_w.device
    num = torch.zeros((S, S, S), dtype=torch.float32, device=dev)
    den = torch.zeros((S, S, S), dtype=torch.float32, device=dev)
    for i, w0 in enumerate(ws):
        p_slice = probs_w[i]
        w_surf = float(w0) + h_ws[i]
        w_round = torch.round(w_surf).long()
        for off in range(-trunc, trunc + 1):
            w_idx = w_round + off
            inb = (w_idx >= 0) & (w_idx < S)
            w_clamped = w_idx.clamp(0, S - 1)
            dw = w_clamped.float() - w_surf
            g = torch.where(
                inb & (dw.abs() <= float(trunc)),
                torch.exp(-0.5 * (dw / sigma) ** 2),
                torch.zeros_like(dw),
            )
            idx3 = w_clamped[None]
            num.scatter_add_(0, idx3, (g * p_slice)[None])
            den.scatter_add_(0, idx3, g[None])
    return torch.where(den > 1e-6, num / den.clamp(min=1e-6), torch.zeros_like(num))


def make_hann_window_3d(side: int, floor: float = 1e-3) -> np.ndarray:
    """Fixed separable 3D raised-cosine (Hann) overlap blending window."""
    idx = np.arange(side, dtype=np.float32) + 0.5
    w1 = 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / float(side)))
    w1 = np.maximum(w1, floor).astype(np.float32)
    return (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32)


def predict_crop_ensemble(
    crop_zyx: np.ndarray,
    oz: int,
    oy: int,
    ox: int,
    umb: Umbilicus,
    reader_v3: torch.nn.Module,
    reader_v4: torch.nn.Module | None,
    device: torch.device,
    *,
    batch_size: int = 32,
    g1_cache: dict,
    solver_cache: dict | None,
) -> tuple[np.ndarray, dict, bool]:
    """Run 100% crop-internal curved-sheet unrolling + frozen v3(0.65)+v4(0.35) rot4 TTA
    + Gaussian write-back + ReLU(p - 0.25)^1.5 sharpening.
    Returns (pred_zyx_float32, solver_cache, was_skipped_empty).
    """
    S = crop_zyx.shape[0]
    if (
        float(crop_zyx.max()) < FROZEN_SETTINGS["empty_intensity_thresh"]
        or float((crop_zyx > FROZEN_SETTINGS["empty_intensity_thresh"]).mean())
        < FROZEN_SETTINGS["empty_nonzero_frac"]
    ):
        return np.zeros((S, S, S), dtype=np.float32), solver_cache, True

    crop_t = torch.from_numpy(crop_zyx)[None, None].to(device, non_blocking=True)

    # 1. Global crop structure-tensor normal + umbilicus radial polarity s = -1
    ds = F.avg_pool3d(crop_t, kernel_size=3, stride=2, padding=1)
    ds = F.avg_pool3d(ds, kernel_size=3, stride=1, padding=1)[0, 0]
    sl = slice(8, -8) if ds.shape[0] > 24 else slice(2, -2)
    gz = 0.5 * (ds[2:, 1:-1, 1:-1] - ds[:-2, 1:-1, 1:-1])[sl, sl, sl]
    gy = 0.5 * (ds[1:-1, 2:, 1:-1] - ds[1:-1, :-2, 1:-1])[sl, sl, sl]
    gx = 0.5 * (ds[1:-1, 1:-1, 2:] - ds[1:-1, 1:-1, :-2])[sl, sl, sl]
    g = torch.stack([gz.reshape(-1), gy.reshape(-1), gx.reshape(-1)], dim=1).to(torch.float64)
    J_cpu = torch.einsum("ki,kj->ij", g, g).cpu() / max(g.shape[0], 1)
    _, eigvecs_c = torch.linalg.eigh(J_cpu)
    eigvecs = eigvecs_c.to(device=device, dtype=torch.float32)
    e_w = eigvecs[:, 2]
    if (
        (e_w[0] < 0)
        or (e_w[0] == 0 and e_w[1] < 0)
        or (e_w[0] == 0 and e_w[1] == 0 and e_w[2] < 0)
    ):
        e_w = -e_w

    half = (S - 1) / 2.0
    polarity = int(FROZEN_SETTINGS["polarity"])
    q_thresh = float(FROZEN_SETTINGS["q_thresh"])
    r_hat_np, r_norm = umb.radial_unit_zyx(oz + half, oy + half, ox + half)
    r_hat = torch.tensor(r_hat_np, dtype=torch.float32, device=device)
    q = float((e_w * r_hat).sum().item())
    if r_norm >= 1e-6 and abs(q) >= q_thresh:
        sign_q = 1.0 if q >= 0.0 else -1.0
        if polarity * sign_q < 0.0:
            e_w = -e_w
    elif polarity < 0:
        e_w = -e_w

    # Canonical deterministic tangent frame aligned to scroll z-axis (eliminates lam0~=lam1 degeneracy)
    ref_axis = (
        torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        if abs(float(e_w[0].item())) < 0.9
        else torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    )
    e_u = ref_axis - (ref_axis * e_w).sum() * e_w
    e_u = e_u / e_u.norm().clamp(min=1e-8)
    e_v = torch.linalg.cross(e_w, e_u)
    e_v = e_v / e_v.norm().clamp(min=1e-8)

    if S not in g1_cache:
        g1 = torch.arange(S, dtype=torch.float32, device=device) - half
        gw, gu, gv = torch.meshgrid(g1, g1, g1, indexing="ij")
        u2, v2 = torch.meshgrid(
            torch.arange(S, dtype=torch.float32, device=device),
            torch.arange(S, dtype=torch.float32, device=device),
            indexing="ij",
        )
        k_offs = torch.arange(-8, 9, dtype=torch.float32, device=device).view(17, 1, 1)
        g1_cache[S] = (half, 2.0 / (S - 1), gw, gu, gv, u2, v2, k_offs)
    half, norm_scale, gw, gu, gv, u2, v2, k_offs = g1_cache[S]

    cz = half + gw * e_w[0] + gu * e_u[0] + gv * e_v[0]
    cy = half + gw * e_w[1] + gu * e_u[1] + gv * e_v[1]
    cx = half + gw * e_w[2] + gu * e_u[2] + gv * e_v[2]
    grid_fwd = torch.stack(
        [cx * norm_scale - 1.0, cy * norm_scale - 1.0, cz * norm_scale - 1.0], dim=-1
    )[None]
    crop_rot = F.grid_sample(
        crop_t, grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True
    )[0, 0]

    # 2. Local 32^3 normal field + WLS curved height map
    h_full, n_full, solver_cache = compute_local_normals_and_height(
        crop_rot,
        block=int(FROZEN_SETTINGS["block"]),
        smooth_sigma=float(FROZEN_SETTINGS["smooth_sigma"]),
        lam_smooth=float(FROZEN_SETTINGS["lam_smooth"]),
        solver_cache=solver_cache,
    )

    # 3. Curved 17-slice slab sampling + dual frozen reader-v3(0.65) & reader-v4(0.35) rot4 TTA
    stride_w = int(FROZEN_SETTINGS["stride_w"])
    ws = list(range(8, S - 8, stride_w))
    if not ws:
        ws = [S // 2]
    elif ws[-1] != S - 9:
        ws.append(S - 9)
    n_w = len(ws)
    n_tta = float(len(TTA_ROT4))
    w_v3 = float(FROZEN_SETTINGS["w_v3"])
    w_v4 = float(FROZEN_SETTINGS["w_v4"])

    probs_w = torch.zeros((n_w, S, S), dtype=torch.float32, device=device)
    h_ws = torch.stack([h_full[w0] for w0 in ws], dim=0)
    crop_rot_5d = crop_rot[None, None]
    use_autocast = device.type == "cuda"

    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast
    ):
        for bi in range(0, n_w, batch_size):
            b_ws = ws[bi : bi + batch_size]
            slabs_list = []
            for w0 in b_ws:
                w_surf = float(w0) + h_full[w0]
                nw, nu, nv = n_full[0, w0], n_full[1, w0], n_full[2, w0]
                wk = w_surf[None] + k_offs * nw[None]
                uk = u2[None] + k_offs * nu[None]
                vk = v2[None] + k_offs * nv[None]
                g_slab = torch.stack(
                    [vk * norm_scale - 1.0, uk * norm_scale - 1.0, wk * norm_scale - 1.0],
                    dim=-1,
                )[None]
                slab = F.grid_sample(
                    crop_rot_5d, g_slab, mode="bilinear", padding_mode="zeros", align_corners=True
                )[0, 0]
                slabs_list.append(slab)
            slabs = torch.stack(slabs_list, dim=0)
            slabs_n = normalize_robust_gpu(slabs)

            logit_v3 = torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
            logit_v4 = (
                torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
                if reader_v4 is not None
                else None
            )
            for k, flp in TTA_ROT4:
                x = tta_forward(slabs_n, k, flp)
                y3 = reader_v3(x[:, None]).float()[:, 0]
                logit_v3 += tta_inverse(y3, k, flp)
                if reader_v4 is not None and logit_v4 is not None:
                    y4 = reader_v4(x[:, None]).float()[:, 0]
                    logit_v4 += tta_inverse(y4, k, flp)

            p3 = torch.sigmoid(logit_v3 / n_tta)
            if reader_v4 is not None and logit_v4 is not None:
                p4 = torch.sigmoid(logit_v4 / n_tta)
                probs_w[bi : bi + len(b_ws)] = w_v3 * p3 + w_v4 * p4
            else:
                probs_w[bi : bi + len(b_ws)] = p3

    # 4. Sheet-confined Gaussian write-back (sigma=1.5, trunc=+-3)
    rot_direct = sheet_confined_gaussian_writeback(
        probs_w,
        h_ws,
        ws,
        S,
        sigma=float(FROZEN_SETTINGS["wb_sigma"]),
        trunc=int(FROZEN_SETTINGS["wb_trunc"]),
    )

    # 5. Inverse rotation R^T back to (z, y, x)
    pw = half + gw * e_w[0] + gu * e_w[1] + gv * e_w[2]
    pu = half + gw * e_u[0] + gu * e_u[1] + gv * e_u[2]
    pv = half + gw * e_v[0] + gu * e_v[1] + gv * e_v[2]
    grid_inv = torch.stack(
        [pv * norm_scale - 1.0, pu * norm_scale - 1.0, pw * norm_scale - 1.0], dim=-1
    )[None]
    out_direct = F.grid_sample(
        rot_direct[None, None], grid_inv, mode="bilinear", padding_mode="zeros", align_corners=True
    )[0, 0]

    # 6. Crop-internal post-write-back sharpening: ReLU(p - 0.25)^1.5
    out_sharp = torch.clamp(out_direct - float(FROZEN_SETTINGS["relu_thresh"]), min=0.0).pow(
        float(FROZEN_SETTINGS["relu_power"])
    )
    out_sharp = torch.nan_to_num(out_sharp, nan=0.0, posinf=0.0, neginf=0.0)
    return out_sharp.cpu().numpy().astype(np.float32), solver_cache, False


# ---------------------------------------------------------------------------
# Dense Sliding-Window Z-Slab Runner with Hann Blending & Checkpointing
# ---------------------------------------------------------------------------
def build_axis_origins(a_min: int, a_max: int, side: int, step: int) -> list[int]:
    if a_max <= a_min:
        return []
    if a_max - a_min <= side:
        return [a_min]
    origins = list(range(a_min, a_max - side + 1, step))
    if origins[-1] + side < a_max:
        origins.append(a_max - side)
    return origins


def run_dense_inference(
    vol_reader: VolumeReader,
    umb: Umbilicus,
    reader_v3: torch.nn.Module,
    reader_v4: torch.nn.Module | None,
    device: torch.device,
    *,
    z_min: int,
    z_max: int,
    y_min: int,
    y_max: int,
    x_min: int,
    x_max: int,
    out_dir: Path,
    shard_idx: int = 0,
    num_shards: int = 1,
    batch_size: int = 32,
    voxel_um: float = 9.362,
    crop_size: int = 256,
    step: int = 160,
) -> dict[str, Any]:
    phys_um = assert_physical_crop_bound(crop_size, voxel_um)
    D, H, W = vol_reader.shape
    z_min, z_max = max(0, z_min), min(D, z_max)
    y_min, y_max = max(0, y_min), min(H, y_max)
    x_min, x_max = max(0, x_min), min(W, x_max)

    all_z_origins = build_axis_origins(z_min, z_max, crop_size, step)
    y_origins = build_axis_origins(y_min, y_max, crop_size, step)
    x_origins = build_axis_origins(x_min, x_max, crop_size, step)

    # Partition z_origins contiguously across shards
    n_z = len(all_z_origins)
    s_start = (n_z * shard_idx) // num_shards
    s_end = (n_z * (shard_idx + 1)) // num_shards
    shard_z_indices = list(range(s_start, s_end))
    if not shard_z_indices:
        return {"shard_idx": shard_idx, "z_rows": 0, "status": "empty_shard"}

    # Exact z-range owned by this shard (non-overlapping across shards)
    own_z0 = all_z_origins[s_start]
    own_z1 = all_z_origins[s_end] if s_end < n_z else z_max
    # If shard > 0, compute 1 halo z-row (s_start - 1) so Hann overlap at own_z0 is 100% exact
    compute_z_indices = ([s_start - 1] if s_start > 0 else []) + shard_z_indices

    shard_dir = out_dir / f"shard_{shard_idx}_of_{num_shards}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = shard_dir / "ink3d_uint8.zarr"
    ckpt_path = shard_dir / "checkpoint.json"
    carry_num_path = shard_dir / "carry_num.npy"
    carry_den_path = shard_dir / "carry_den.npy"

    roi_z = own_z1 - own_z0
    roi_y = y_max - y_min
    roi_x = x_max - x_min

    # Open or create output uint8 Zarr
    out_store = zarr.open(
        str(zarr_path),
        mode="a",
        shape=(roi_z, roi_y, roi_x),
        chunks=(min(128, roi_z), min(128, roi_y), min(128, roi_x)),
        dtype=np.uint8,
        fill_value=0,
    )
    out_store.attrs.update(
        {
            "z_min": own_z0,
            "z_max": own_z1,
            "y_min": y_min,
            "y_max": y_max,
            "x_min": x_min,
            "x_max": x_max,
            "voxel_um": voxel_um,
            "crop_size": crop_size,
            "physical_crop_um": round(phys_um, 3),
            "step": step,
            "encoding": "uint8 = round(255 * clip(ReLU(p_ens - 0.25)^1.5, 0, 1))",
            "preferred_slab_thickness_vox": FROZEN_SETTINGS["preferred_slab_thickness_vox"],
            "frozen_settings": FROZEN_SETTINGS,
        }
    )

    # Resume state if checkpoint exists
    done_z_indices: set[int] = set()
    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text())
        done_z_indices = set(int(i) for i in ck.get("done_z_indices", []))

    hann_3d = make_hann_window_3d(crop_size)
    g1_cache: dict = {}
    solver_cache: dict | None = None

    # Carry-over buffer for z-overlap between consecutive z-rows (max overlap = crop_size)
    prev_oz: int | None = None
    carry_num: np.ndarray | None = None
    carry_den: np.ndarray | None = None
    if done_z_indices and carry_num_path.is_file() and carry_den_path.is_file():
        ck = json.loads(ckpt_path.read_text())
        prev_oz = ck.get("carry_oz")
        carry_num = np.load(carry_num_path)
        carry_den = np.load(carry_den_path)

    stats = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "own_z": [own_z0, own_z1],
        "y_range": [y_min, y_max],
        "x_range": [x_min, x_max],
        "crops_evaluated": 0,
        "crops_skipped_empty": 0,
        "z_rows_done": len(done_z_indices),
        "z_rows_total": len(compute_z_indices),
        "max_uint8": 0,
        "nonzero_voxels": 0,
    }
    t_start = time.time()
    prefetch_pool = (
        ThreadPoolExecutor(max_workers=max(2, vol_reader.http_workers), thread_name_prefix="prefetch")
        if vol_reader.is_remote
        else None
    )

    for pos, zi in enumerate(compute_z_indices):
        if zi in done_z_indices:
            continue
        oz = all_z_origins[zi]
        t_row = time.time()
        t_list = time.time()
        n_listed = vol_reader.prepare_z_row(oz, crop_size)
        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [shard {shard_idx}/{num_shards}] z_row {pos+1}/{len(compute_z_indices)} "
            f"start oz={oz} nonempty_chunks_listed={n_listed} list_dt={time.time()-t_list:.1f}s",
            flush=True,
        )
        # Ordered list of non-empty crops in this z-row, for streaming background prefetch
        uc_x = float(np.interp(oz + 0.5 * crop_size, umb.zs, umb.us))
        uc_y = float(np.interp(oz + 0.5 * crop_size, umb.zs, umb.vs))
        todo: list[tuple[int, int]] = [
            (oy_, ox_) for oy_ in y_origins for ox_ in x_origins
            if vol_reader.crop_has_any_remote_chunk(oz, oy_, ox_, crop_size)
        ]
        todo.sort(key=lambda c: (c[0] + 0.5 * crop_size - uc_y) ** 2 + (c[1] + 0.5 * crop_size - uc_x) ** 2)
        todo_pos = {c: i for i, c in enumerate(todo)}
        lookahead = 2
        submitted: set[tuple[int, int, int]] = set()
        io_wait_acc = 0.0
        gpu_acc = 0.0
        crops_done = 0

        # Allocate z-row accumulation buffers for [oz, oz + crop_size) x [y_min, y_max) x [x_min, x_max)
        row_num = np.zeros((crop_size, roi_y, roi_x), dtype=np.float32)
        row_den = np.zeros((crop_size, roi_y, roi_x), dtype=np.float32)

        # Inject carry-over from previous z-row if overlapping
        if carry_num is not None and carry_den is not None and prev_oz is not None:
            ov_start = max(oz, prev_oz)
            ov_end = min(oz + crop_size, prev_oz + carry_num.shape[0])
            if ov_end > ov_start:
                row_num[ov_start - oz : ov_end - oz] = carry_num[ov_start - prev_oz : ov_end - prev_oz]
                row_den[ov_start - oz : ov_end - oz] = carry_den[ov_start - prev_oz : ov_end - prev_oz]

        row_eval = 0
        row_skip = 0
        # Pre-accumulate Hann denominator for guaranteed-empty remote crops
        todo_set = set(todo)
        for oy in y_origins:
            ly0 = oy - y_min
            ly1 = min(roi_y, ly0 + crop_size)
            cy_len = ly1 - ly0
            for ox in x_origins:
                if (oy, ox) not in todo_set:
                    lx0 = ox - x_min
                    lx1 = min(roi_x, lx0 + crop_size)
                    cx_len = lx1 - lx0
                    row_skip += 1
                    row_den[:, ly0:ly1, lx0:lx1] += hann_3d[:, :cy_len, :cx_len]

        # Evaluate non-empty crops inside-out from umbilicus (commutative Hann sum)
        for i_todo, (oy, ox) in enumerate(todo):
            ly0 = oy - y_min
            ly1 = min(roi_y, ly0 + crop_size)
            cy_len = ly1 - ly0
            lx0 = ox - x_min
            lx1 = min(roi_x, lx0 + crop_size)
            cx_len = lx1 - lx0
            t_io = time.time()
            # Prioritize current crop chunks FIRST before lookahead so slow S3 links never starve current crop
            if vol_reader.is_remote and prefetch_pool is not None:
                for k in vol_reader.chunk_keys_for_crop(oz, oy, ox, crop_size):
                    if k not in submitted:
                        submitted.add(k)
                        prefetch_pool.submit(vol_reader._fetch_one_chunk, k)
            crop = vol_reader.read_crop_padded(oz, oy, ox, crop_size)
            dt_io = time.time() - t_io
            io_wait_acc += dt_io
            # Submit small lookahead right before GPU compute so network overlaps with 16s GPU pass
            if vol_reader.is_remote and prefetch_pool is not None:
                for oy_n, ox_n in todo[i_todo + 1 : i_todo + 1 + lookahead]:
                    for k in vol_reader.chunk_keys_for_crop(oz, oy_n, ox_n, crop_size):
                        if k not in submitted:
                            submitted.add(k)
                            prefetch_pool.submit(vol_reader._fetch_one_chunk, k)
            t_gpu = time.time()
            pred, solver_cache, skipped = predict_crop_ensemble(
                crop,
                oz,
                oy,
                ox,
                umb,
                reader_v3,
                reader_v4,
                device,
                batch_size=batch_size,
                g1_cache=g1_cache,
                solver_cache=solver_cache,
            )
            dt_gpu = time.time() - t_gpu
            gpu_acc += dt_gpu
            crops_done += 1
            if skipped:
                row_skip += 1
            else:
                row_eval += 1
                row_num[:, ly0:ly1, lx0:lx1] += pred[:, :cy_len, :cx_len] * hann_3d[:, :cy_len, :cx_len]
            row_den[:, ly0:ly1, lx0:lx1] += hann_3d[:, :cy_len, :cx_len]
            if crops_done <= 20 or crops_done % 5 == 0:
                print(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [shard {shard_idx}/{num_shards}] oz={oz} "
                    f"crop {crops_done}/{len(todo)} (oy={oy}, ox={ox}) eval={row_eval} skip_empty_pred={row_skip} "
                    f"io_wait={dt_io:.2f}s gpu={dt_gpu:.2f}s avg_io={io_wait_acc/crops_done:.2f}s avg_gpu={gpu_acc/crops_done:.2f}s "
                    f"pred_max={float(pred.max()):.4f} downloaded_MB={vol_reader.bytes_downloaded/1e6:.1f}",
                    flush=True,
                )

        # Finalize z-slab owned by this z-row: [oz, next_oz) clipped to [own_z0, own_z1)
        next_oz = all_z_origins[zi + 1] if (zi + 1) < n_z else z_max
        fin_z0 = max(oz, own_z0)
        fin_z1 = min(next_oz, own_z1)
        if fin_z1 > fin_z0:
            s0 = fin_z0 - oz
            s1 = fin_z1 - oz
            prob = np.where(row_den[s0:s1] > 1e-8, row_num[s0:s1] / np.maximum(row_den[s0:s1], 1e-8), 0.0)
            u8 = np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)
            out_store[fin_z0 - own_z0 : fin_z1 - own_z0, :, :] = u8
            stats["max_uint8"] = max(stats["max_uint8"], int(u8.max()))
            stats["nonzero_voxels"] += int((u8 > 0).sum())

        # Save trailing overlap carry-over for next z-row
        if pos + 1 < len(compute_z_indices):
            nxt = all_z_origins[compute_z_indices[pos + 1]]
            keep_s0 = max(0, nxt - oz)
            carry_num = row_num[keep_s0:].copy()
            carry_den = row_den[keep_s0:].copy()
            prev_oz = oz + keep_s0
            np.save(carry_num_path, carry_num)
            np.save(carry_den_path, carry_den)
        else:
            carry_num = None
            carry_den = None
            prev_oz = None

        stats["crops_evaluated"] += row_eval
        stats["crops_skipped_empty"] += row_skip
        done_z_indices.add(zi)
        stats["z_rows_done"] = len(done_z_indices)
        dt_row = time.time() - t_row
        ckpt_path.write_text(
            json.dumps(
                {
                    "done_z_indices": sorted(done_z_indices),
                    "carry_oz": prev_oz,
                    "stats": stats,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
        )
        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [shard {shard_idx}/{num_shards}] z_row {pos+1}/{len(compute_z_indices)} done "
            f"(oz={oz}, fin=[{fin_z0},{fin_z1})) eval={row_eval} skip={row_skip} "
            f"dt={dt_row:.1f}s ({dt_row/max(row_eval,1):.2f}s/eval_crop) max_u8={stats['max_uint8']} "
            f"nonzero={stats['nonzero_voxels']}",
            flush=True,
        )
        if vol_reader.is_remote and pos + 1 < len(compute_z_indices):
            nxt_oz = all_z_origins[compute_z_indices[pos + 1]]
            vol_reader.drop_disk_cache_below(max(0, nxt_oz) // vol_reader.chunks[0])
        elif vol_reader.is_remote:
            vol_reader.drop_disk_cache_below(10**9)

    if prefetch_pool is not None:
        prefetch_pool.shutdown(wait=False, cancel_futures=True)
    stats["elapsed_s"] = round(time.time() - t_start, 2)
    (shard_dir / "summary.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_official_models(v3_path: Path, v4_path: Path, device: torch.device) -> tuple[torch.nn.Module, torch.nn.Module]:
    verify_frozen_checkpoints(v3_path, v4_path, verify_hash=True)
    from koine_machines.inference.infer import build_repo_training_model_bundle, load_checkpoint_payload

    p3 = load_checkpoint_payload(v3_path)
    m3 = build_repo_training_model_bundle(p3, v3_path).model.to(device).eval()
    p4 = load_checkpoint_payload(v4_path)
    m4 = build_repo_training_model_bundle(p4, v4_path).model.to(device).eval()
    return m3, m4


def main() -> None:
    p = argparse.ArgumentParser(description="100% Compliant Zero-Mesh Dense 3D Ink Detection")
    p.add_argument("--volume", type=str, required=True, help="Local Zarr path or HTTPS S3 Zarr URL")
    p.add_argument("--umbilicus", type=str, required=True, help="Local path, HTTPS URL, or 'auto' for pure-CT level-5 umbilicus")
    p.add_argument("--umbilicus-cache", type=Path, default=None, help="Optional precomputed pure-CT umbilicus JSON used with --umbilicus auto")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for uint8 Zarr & checkpoints")
    p.add_argument("--voxel-um", type=float, default=None, help="Voxel resolution in um (auto-parsed if omitted)")
    p.add_argument("--reserved-third", action="store_true", help="Automatically infer on highest-z third [floor(2*Z/3), Z)")
    p.add_argument("--z-min", type=int, default=None)
    p.add_argument("--z-max", type=int, default=None)
    p.add_argument("--z-start", type=int, default=None, help="Optional starting z slice (with --z-slices)")
    p.add_argument("--z-slices", type=int, default=None, help="Optional number of z slices to infer (e.g. 256 for single-slab ROI)")
    p.add_argument("--roi-around-umbilicus", type=int, default=None, help="Optional square XY ROI size (voxels) centered on umbilicus at midpoint z")
    p.add_argument("--y-min", type=int, default=0)
    p.add_argument("--y-max", type=int, default=None)
    p.add_argument("--x-min", type=int, default=0)
    p.add_argument("--x-max", type=int, default=None)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--http-workers", type=int, default=16)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--v3-ckpt", type=Path, default=Path(OFFICIAL_CHECKPOINTS["reader-v3"]["default_path"]))
    p.add_argument("--v4-ckpt", type=Path, default=Path(OFFICIAL_CHECKPOINTS["reader-v4"]["default_path"]))
    args = p.parse_args()

    voxel_um = args.voxel_um if args.voxel_um is not None else parse_voxel_um_from_str(args.volume)
    if voxel_um is None:
        raise ValueError("Could not parse voxel_um from --volume; please pass --voxel-um explicitly.")
    crop_size = int(FROZEN_SETTINGS["crop_size"])
    step = int(FROZEN_SETTINGS["step"])
    phys_um = assert_physical_crop_bound(crop_size, voxel_um)

    cache_dir = args.cache_dir
    if cache_dir is not None:
        cache_dir = cache_dir / f"shard_{args.shard_idx}_of_{args.num_shards}"
    vol_reader = VolumeReader(args.volume, cache_dir=cache_dir, http_workers=args.http_workers)
    D, H, W = vol_reader.shape

    umb, umb_info = resolve_umbilicus(
        args.umbilicus,
        args.volume,
        args.out_dir,
        umbilicus_cache=args.umbilicus_cache,
    )
    z_min, z_max, y_min, y_max, x_min, x_max = resolve_roi_bounds(
        vol_reader.shape,
        umb,
        reserved_third=args.reserved_third,
        z_min=args.z_min,
        z_max=args.z_max,
        z_start=args.z_start,
        z_slices=args.z_slices,
        y_min=args.y_min,
        y_max=args.y_max,
        x_min=args.x_min,
        x_max=args.x_max,
        roi_around_umbilicus=args.roi_around_umbilicus,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    print(
        f"Phase3 Dense 3D Ink start: device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) "
        f"vol_shape={vol_reader.shape} voxel_um={voxel_um} phys_crop={phys_um:.2f}um "
        f"z=[{z_min},{z_max}) y=[{y_min},{y_max}) x=[{x_min},{x_max}) "
        f"umb_mode={umb_info['mode']} shard={args.shard_idx}/{args.num_shards}",
        flush=True,
    )

    m3, m4 = load_official_models(args.v3_ckpt, args.v4_ckpt, device)
    stats = run_dense_inference(
        vol_reader,
        umb,
        m3,
        m4,
        device,
        z_min=z_min,
        z_max=z_max,
        y_min=y_min,
        y_max=y_max,
        x_min=x_min,
        x_max=x_max,
        out_dir=args.out_dir,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        batch_size=args.batch_size,
        voxel_um=voxel_um,
        crop_size=crop_size,
        step=step,
    )
    stats["umbilicus"] = umb_info
    stats["roi"] = {"z": [z_min, z_max], "y": [y_min, y_max], "x": [x_min, x_max]}
    summary_path = args.out_dir / f"shard_{args.shard_idx}_of_{args.num_shards}" / "summary.json"
    if summary_path.parent.is_dir():
        summary_path.write_text(json.dumps(stats, indent=2))
    print("DONE:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
