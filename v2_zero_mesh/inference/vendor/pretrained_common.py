#!/usr/bin/env python3
"""Shared utilities for frozen-pretrained ScrollPrize 3D Ink jobs (GPU 0 & GPU 1).
COMPLIANCE:
  - Uses ONLY frozen pretrained weights: reader-v3, reader-v4, ink_9um, surface_m7_nnunet.
  - NEVER uses reader-v3-ft0800-r*.
  - NEVER touches PHercParis4.
  - NEVER trains/fine-tunes/distills/pseudo-labels on reserved evaluation regions.
  - Strictly crop-internal (<= 2.5 mm physical crop, zero GT mesh).
"""
from __future__ import annotations

import os
import threading
import time

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, "/disk/ssd1/scrollprize-bot/ink3d_sprint_1225")
sys.path.insert(0, "/disk/ssd1/scrollprize-bot/ink3d_sprint_1225/phase2")
sys.path.insert(0, "/disk/ssd1/scrollprize-bot/ink3d_sprint_1225/phase3")

from koine_machines.inference.infer import build_repo_training_model_bundle, load_checkpoint_payload
from run_step3_curved import (
    TTA_MODES,
    tta_forward,
    tta_inverse,
    normalize_robust_gpu,
    gaussian_smooth_3d,
    build_height_solver_cache,
    compute_local_normals_and_height,
    sheet_confined_gaussian_writeback,
)

MODELS_DIR = Path("/disk/ssd1/scrollprize-bot/models")
MODEL_PATHS = {
    "v3": MODELS_DIR / "reader-v3/reader-v3.pth",
    "v4": MODELS_DIR / "reader-v4/reader-v4.pth",
    "ink_9um": MODELS_DIR / "ink_9um/step-075000.pth",
}
M7_DIR = MODELS_DIR / "surface_m7_nnunet"
PHASE3_DIR = Path("/disk/ssd1/scrollprize-bot/ink3d_sprint_1225/phase3")
S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
LOCKED_RECIPE_DEFAULT = Path("/disk/ssd1/scrollprize-bot/gpu01_queue/outputs/g0_p1_zero_mesh_ablation_0841/locked_recipe.json")
TOP_CROPS_DEFAULT = Path("/disk/ssd1/scrollprize-bot/gpu01_queue/outputs/g1_p1_legal5_prescan/top_crops_midradius.json")

DEFAULT_ENS65_RECIPE = {
    "name": "ens65_relu025_p15_wls_baseline",
    "mode": "wls",
    "weights": {"v3": 0.65, "v4": 0.35, "ink_9um": 0.0},
    "m7_gate_alpha": 0.0,
    "relu_thr": 0.25,
    "gamma": 1.5,
    "tta_mode": "rot4",
    "polarity": -1,
    "stride_w": 2,
    "source": "fallback_baseline",
}


def require_device(smoke_cpu: bool = False) -> torch.device:
    if smoke_cpu:
        torch.set_num_threads(8)
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU required but torch.cuda.is_available() is False")
    dev = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    return dev


def load_frozen_reader(name: str, device: torch.device) -> torch.nn.Module:
    if name not in MODEL_PATHS:
        raise ValueError(f"Disallowed or unknown reader '{name}'. Allowed: {list(MODEL_PATHS)}")
    p = MODEL_PATHS[name]
    payload = load_checkpoint_payload(p)
    cm = build_repo_training_model_bundle(payload, p)
    m = cm.model.to(device).eval()
    for param in m.parameters():
        param.requires_grad_(False)
    return m


def load_frozen_m7(device: torch.device) -> tuple[torch.nn.Module, dict[str, float]]:
    plans = json.loads((M7_DIR / "plans.json").read_text())
    cfg = plans["configurations"]["3d_fullres"]
    arch = cfg["architecture"]
    fip = plans["foreground_intensity_properties_per_channel"]["0"]
    mod_name, cls_name = arch["network_class_name"].rsplit(".", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    kw = dict(arch["arch_kwargs"])
    for k in arch.get("_kw_requires_import", []):
        v = kw[k]
        if isinstance(v, str):
            m_n, c_n = v.rsplit(".", 1)
            kw[k] = getattr(importlib.import_module(m_n), c_n)
    m7 = cls(input_channels=1, num_classes=2, **kw)
    ck = torch.load(M7_DIR / "fold_0/checkpoint_best.pth", map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["network_weights"].items()}
    miss, unexp = m7.load_state_dict(sd, strict=False)
    if miss or unexp:
        raise RuntimeError(f"m7 load mismatch: miss={len(miss)} unexp={len(unexp)}")
    m7 = m7.to(device).eval()
    for param in m7.parameters():
        param.requires_grad_(False)
    norm_stats = {
        "lo": float(fip["percentile_00_5"]),
        "hi": float(fip["percentile_99_5"]),
        "mean": float(fip["mean"]),
        "std": max(float(fip["std"]), 1e-8),
    }
    return m7, norm_stats


_HANN_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _hann3d(ps: int, device: torch.device) -> torch.Tensor:
    key = (ps, str(device))
    if key not in _HANN_CACHE:
        h1 = torch.hann_window(ps, periodic=False, dtype=torch.float32, device=device).clamp(min=0.05)
        _HANN_CACHE[key] = h1[:, None, None] * h1[None, :, None] * h1[None, None, :]
    return _HANN_CACHE[key]


@torch.inference_mode()
def predict_m7_surface_prob(
    m7: torch.nn.Module,
    norm_stats: dict[str, float],
    crop_zyx: np.ndarray,
    device: torch.device,
    *,
    patch: int = 128,
    stride: int = 64,
    use_hann: bool = True,
) -> torch.Tensor:
    """Sliding-window 3D surface probability for arbitrary crop (e.g. 256^3 or 128^3) using m7's native 192^3 patch."""
    Z, Y, X = crop_zyx.shape
    ps = min(patch, Z, Y, X)
    # Round ps down to multiple of 32 for 6-stage nnUNet
    ps = max(64, (ps // 32) * 32)
    x_norm = (np.clip(crop_zyx.astype(np.float32), norm_stats["lo"], norm_stats["hi"]) - norm_stats["mean"]) / norm_stats["std"]
    x_t = torch.from_numpy(x_norm).to(device)
    acc = torch.zeros((Z, Y, X), dtype=torch.float32, device=device)
    wsum = torch.zeros((Z, Y, X), dtype=torch.float32, device=device)
    win = _hann3d(ps, device) if use_hann else torch.ones((ps, ps, ps), dtype=torch.float32, device=device)

    def _starts(L: int) -> list[int]:
        if L <= ps:
            return [0]
        s = list(range(0, L - ps + 1, stride))
        if s[-1] != L - ps:
            s.append(L - ps)
        return s

    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        for zo in _starts(Z):
            for yo in _starts(Y):
                for xo in _starts(X):
                    sub = x_t[zo : zo + ps, yo : yo + ps, xo : xo + ps][None, None]
                    out = m7(sub)
                    logits = out[0] if isinstance(out, (list, tuple)) else out
                    prob = torch.softmax(logits.float(), dim=1)[0, 1]
                    acc[zo : zo + ps, yo : yo + ps, xo : xo + ps] += prob * win
                    wsum[zo : zo + ps, yo : yo + ps, xo : xo + ps] += win
    return acc / wsum.clamp(min=1e-6)


def compute_m7_guided_normals_and_height(
    m7_rot: torch.Tensor,
    *,
    block: int = 32,
    smooth_sigma: float = 1.0,
    lam_smooth: float = 0.5,
    solver_cache: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute 32^3 local normals & WLS curved height map from rotated m7 surface probability field."""
    # Reuse exact same WLS solver as compute_local_normals_and_height, driven by m7_rot instead of raw CT
    return compute_local_normals_and_height(
        m7_rot * 255.0,
        block=block,
        smooth_sigma=smooth_sigma,
        lam_smooth=lam_smooth,
        solver_cache=solver_cache,
    )


@torch.inference_mode()
def predict_crop_multi_reader(
    crop_zyx: np.ndarray,
    oz: int,
    oy: int,
    ox: int,
    umb: Any,
    polarity: int,
    readers: dict[str, torch.nn.Module],
    device: torch.device,
    *,
    mode: str = "wls",
    m7_prob: torch.Tensor | None = None,
    stride_w: int = 2,
    batch_size: int = 32,
    tta_mode: str = "rot4",
    q_thresh: float = 0.2,
    wb_sigma: float = 1.5,
    wb_trunc: int = 3,
    g1_cache: dict | None = None,
    solver_cache: dict | None = None,
) -> tuple[dict[str, torch.Tensor], dict, float]:
    """Crop-internal zero-mesh curved unrolling running 1..N frozen readers in ONE shared geometric pass.
    mode:
      - 'wls': original step3_curved CT structure-tensor WLS height map
      - 'm7_guided': m7_prob structure-tensor WLS height map + soft m7 sheet modulation
    """
    if g1_cache is None:
        g1_cache = {}
    S = crop_zyx.shape[0]
    crop_t = torch.from_numpy(crop_zyx.astype(np.float32))[None, None].to(device, non_blocking=True)

    # 1. Global crop normal + umbilicus radial polarity
    src_for_global = m7_prob[None, None] * 255.0 if (mode == "m7_guided" and m7_prob is not None) else crop_t
    ds = F.avg_pool3d(src_for_global, kernel_size=3, stride=2, padding=1)
    ds = F.avg_pool3d(ds, kernel_size=3, stride=1, padding=1)[0, 0]
    sl = slice(min(8, ds.shape[0] // 4), max(ds.shape[0] - 8, ds.shape[0] // 4 + 2))
    gz = 0.5 * (ds[2:, 1:-1, 1:-1] - ds[:-2, 1:-1, 1:-1])[sl, sl, sl]
    gy = 0.5 * (ds[1:-1, 2:, 1:-1] - ds[1:-1, :-2, 1:-1])[sl, sl, sl]
    gx = 0.5 * (ds[1:-1, 1:-1, 2:] - ds[1:-1, 1:-1, :-2])[sl, sl, sl]
    g = torch.stack([gz.reshape(-1), gy.reshape(-1), gx.reshape(-1)], dim=1)
    J = (g.T @ g) / max(g.shape[0], 1)
    _, eigvecs = torch.linalg.eigh(J)
    e_w = eigvecs[:, 2]
    if (e_w[0] < 0) or (e_w[0] == 0 and e_w[1] < 0) or (e_w[0] == 0 and e_w[1] == 0 and e_w[2] < 0):
        e_w = -e_w

    half = (S - 1) / 2.0
    if umb is not None:
        r_hat_np, r_norm = umb.radial_unit_zyx(oz + half, oy + half, ox + half)
        r_hat = torch.tensor(r_hat_np, dtype=torch.float32, device=device)
        q = float((e_w * r_hat).sum().item())
        if r_norm >= 1e-6 and abs(q) >= q_thresh:
            sign_q = 1.0 if q >= 0.0 else -1.0
            if polarity * sign_q < 0.0:
                e_w = -e_w
        elif polarity < 0:
            e_w = -e_w
    elif polarity < 0:
        e_w = -e_w

    e_u = eigvecs[:, 1]
    e_v = torch.linalg.cross(e_w, e_u)
    e_v = e_v / e_v.norm().clamp(min=1e-8)
    e_u = torch.linalg.cross(e_v, e_w)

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
    grid_fwd = torch.stack([cx * norm_scale - 1.0, cy * norm_scale - 1.0, cz * norm_scale - 1.0], dim=-1)[None]
    crop_rot = F.grid_sample(crop_t, grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

    blk = 32 if S >= 128 else 16
    if mode == "m7_guided" and m7_prob is not None:
        m7_rot = F.grid_sample(m7_prob[None, None], grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        h_full, n_full, solver_cache = compute_m7_guided_normals_and_height(
            m7_rot, block=blk, smooth_sigma=1.0, lam_smooth=0.5, solver_cache=solver_cache
        )
    else:
        m7_rot = None
        h_full, n_full, solver_cache = compute_local_normals_and_height(
            crop_rot, block=blk, smooth_sigma=1.0, lam_smooth=0.5, solver_cache=solver_cache
        )
    h_std = float(h_full.std().item())

    ws = list(range(8, S - 8, stride_w))
    if not ws:
        ws = [S // 2]
    elif ws[-1] != S - 9:
        ws.append(S - 9)
    n_w = len(ws)
    tta_ops = TTA_MODES[tta_mode]
    n_tta = float(len(tta_ops))
    probs_by_reader = {k: torch.zeros((n_w, S, S), dtype=torch.float32, device=device) for k in readers}
    h_ws = torch.stack([h_full[w0] for w0 in ws], dim=0)

    crop_rot_5d = crop_rot[None, None]
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        for bi in range(0, n_w, batch_size):
            b_ws = ws[bi : bi + batch_size]
            slabs_list = []
            for w0 in b_ws:
                w_surf = float(w0) + h_full[w0]
                nw, nu, nv = n_full[0, w0], n_full[1, w0], n_full[2, w0]
                wk = w_surf[None] + k_offs * nw[None]
                uk = u2[None] + k_offs * nu[None]
                vk = v2[None] + k_offs * nv[None]
                g_slab = torch.stack([vk * norm_scale - 1.0, uk * norm_scale - 1.0, wk * norm_scale - 1.0], dim=-1)[None]
                slab = F.grid_sample(crop_rot_5d, g_slab, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
                slabs_list.append(slab)
            slabs = torch.stack(slabs_list, dim=0)
            slabs_n = normalize_robust_gpu(slabs)
            for rname, rmod in readers.items():
                logit = torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
                for k_rot, flp in tta_ops:
                    x = tta_forward(slabs_n, k_rot, flp)
                    y = rmod(x[:, None]).float()[:, 0]
                    logit += tta_inverse(y, k_rot, flp)
                probs_by_reader[rname][bi : bi + len(b_ws)] = torch.sigmoid(logit / n_tta)

    pw = half + gw * e_w[0] + gu * e_w[1] + gv * e_w[2]
    pu = half + gw * e_u[0] + gu * e_u[1] + gv * e_u[2]
    pv = half + gw * e_v[0] + gu * e_v[1] + gv * e_v[2]
    grid_inv = torch.stack([pv * norm_scale - 1.0, pu * norm_scale - 1.0, pw * norm_scale - 1.0], dim=-1)[None]

    outs: dict[str, torch.Tensor] = {}
    for rname, pw_t in probs_by_reader.items():
        rot_dir = sheet_confined_gaussian_writeback(pw_t, h_ws, ws, S, sigma=wb_sigma, trunc=wb_trunc, peak_only=False)
        if m7_rot is not None:
            rot_dir = rot_dir * (0.25 + 0.75 * m7_rot)
        outs[rname] = F.grid_sample(rot_dir[None, None], grid_inv, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
    return outs, solver_cache, h_std


def apply_relu_gamma_np(arr: np.ndarray, thr: float = 0.25, gamma: float = 1.5) -> np.ndarray:
    if thr <= 0.0 and abs(gamma - 1.0) < 1e-6:
        return arr.astype(np.float32)
    x = np.clip((arr - thr) / max(1.0 - thr, 1e-6), 0.0, 1.0)
    return np.power(x, gamma).astype(np.float32)


def load_locked_recipe(path: Path = LOCKED_RECIPE_DEFAULT) -> dict[str, Any]:
    if path.is_file():
        try:
            d = json.loads(path.read_text())
            if isinstance(d, dict) and "weights" in d:
                return d
        except Exception:
            pass
    return dict(DEFAULT_ENS65_RECIPE)


def load_inventory_and_umbilicus(scroll_id: str) -> tuple[dict[str, Any], Any]:
    from infer_dense_3d_ink import Umbilicus
    inv = {it["id"]: it for it in json.loads((PHASE3_DIR / "inventory_13_scrolls.json").read_text())}
    sc = inv[scroll_id]
    umb_p = PHASE3_DIR / "umbilicus" / f"{scroll_id}.json"
    if not umb_p.is_file():
        umb_p = PHASE3_DIR / "umbilicus_auto" / f"{scroll_id}.json"
    return sc, Umbilicus(umb_p)


def generate_midradius_candidates(
    scroll_id: str,
    *,
    crop_size: int = 256,
    z_fracs_res: tuple[float, ...] = (0.12, 0.30, 0.50, 0.70, 0.86),
    r_norms: tuple[float, ...] = (0.55, 0.67, 0.78),
    n_angles: int = 4,
    z_shift: float = 0.0,
) -> list[dict[str, Any]]:
    """Deterministic mid-radius (r_norm 0.50-0.80) candidate 256^3 crops spanning the reserved upper third."""
    sc, umb = load_inventory_and_umbilicus(scroll_id)
    Z, Y, X = sc["shape"]
    zMin, zMax = int(sc["zMin"]), int(sc["zMax"])
    fill = float(sc["fill_frac"])
    r_est = math.sqrt(fill * Y * X / math.pi)
    cands = []
    half = crop_size // 2
    for zi, zf in enumerate(z_fracs_res):
        zf_eff = min(0.92, max(0.05, zf + z_shift))
        zc = int(round(zMin + zf_eff * (zMax - zMin)))
        oz = int(np.clip(zc - half, zMin, zMax - crop_size))
        ux, uy = umb.xy_at_z(oz + half)
        for rn in r_norms:
            r_vox = rn * r_est
            for ai in range(n_angles):
                ang = (2.0 * math.pi * ai / n_angles) + 0.35 * zi
                yc = uy + r_vox * math.sin(ang)
                xc = ux + r_vox * math.cos(ang)
                oy = int(np.clip(round(yc) - half, 0, Y - crop_size))
                ox = int(np.clip(round(xc) - half, 0, X - crop_size))
                cands.append({
                    "scroll": scroll_id,
                    "origin_zyx": [oz, oy, ox],
                    "z_frac_res": round((oz + half - zMin) / max(zMax - zMin, 1), 3),
                    "z_frac_full": round((oz + half) / max(Z, 1), 3),
                    "r_norm": round(rn, 3),
                    "angle_deg": round(math.degrees(ang) % 360.0, 1),
                })
    return cands


def save_2d_candidate_panel(
    ct_crop: np.ndarray,
    ink_m1: np.ndarray,
    out_png: Path,
    title: str,
    *,
    ink_p1: np.ndarray | None = None,
    m7_prob: np.ndarray | None = None,
):
    """Save a crisp 2D inspection panel: CT mid-slice + Ink MIP (s=-1) + optional s=+1 / diff / m7."""
    def to_u8(a: np.ndarray, p_hi: float = 99.5) -> np.ndarray:
        a = np.nan_to_num(a.astype(np.float32), nan=0.0)
        lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, p_hi))
        if hi <= lo + 1e-6:
            return np.zeros(a.shape, dtype=np.uint8)
        return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)

    # Pick z-slice with highest ink energy for slice view, plus Z-MIP and Y-MIP
    z_best = int(np.argmax(ink_m1.max(axis=(1, 2))))
    panels = [
        ("CT z-best", to_u8(ct_crop[z_best])),
        ("Ink(s=-1) Z-MIP", np.clip(ink_m1.max(axis=0) * 255.0, 0, 255).astype(np.uint8)),
        ("Ink(s=-1) Y-MIP", np.clip(ink_m1.max(axis=1) * 255.0, 0, 255).astype(np.uint8)),
    ]
    if ink_p1 is not None:
        diff = np.clip(ink_m1 - ink_p1, 0.0, 1.0)
        panels.append(("Ink(s=+1) Z-MIP", np.clip(ink_p1.max(axis=0) * 255.0, 0, 255).astype(np.uint8)))
        panels.append(("Diff(m1-p1) Z-MIP", np.clip(diff.max(axis=0) * 255.0, 0, 255).astype(np.uint8)))
    elif m7_prob is not None:
        panels.append(("m7 Sheet z-best", np.clip(m7_prob[z_best] * 255.0, 0, 255).astype(np.uint8)))

    h, w = panels[0][1].shape
    pad = 8
    hdr = 28
    canvas = Image.new("RGB", (len(panels) * (w + pad) + pad, h + hdr + pad), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title[:140], fill=(240, 240, 240))
    for i, (lbl, arr) in enumerate(panels):
        x0 = pad + i * (w + pad)
        canvas.paste(Image.fromarray(arr).convert("RGB"), (x0, hdr))
        draw.text((x0 + 4, hdr + 4), lbl, fill=(255, 220, 80))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


SHARED_S3_CACHE_DIR = Path(
    os.environ.get("SCROLLPRIZE_S3_CACHE", "/disk/ssd1/scrollprize-bot/gpu01_queue/s3_chunk_cache")
)


def make_fast_volume_reader(volume_src: str, scroll_id: str, cache_root: Path | None = None, http_workers: int = 8):
    """Persistent-cache VolumeReader using parallel 128 KB HTTP Range requests on cache miss.
    Never deletes cached chunks (drop_disk_cache_below is a no-op)."""
    import concurrent.futures
    import urllib3
    from infer_dense_3d_ink import VolumeReader

    root = Path(cache_root) if cache_root is not None else SHARED_S3_CACHE_DIR
    sc_cache = root / scroll_id
    sc_cache.mkdir(parents=True, exist_ok=True)

    class FastVolumeReader(VolumeReader):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._range_http = urllib3.PoolManager(
                num_pools=4,
                maxsize=64,
                block=False,
                timeout=urllib3.Timeout(connect=10.0, read=25.0),
                retries=False,
            )
            self._range_ex = concurrent.futures.ThreadPoolExecutor(max_workers=32)

        def drop_disk_cache_below(self, cz_keep: int) -> int:
            return 0

        def prepare_z_row(self, oz: int, side: int) -> int:
            # Skip slow ListObjectsV2 XML listing; 404s are fast and disk cache is pre-populated.
            cz0 = max(0, oz) // self.chunks[0]
            with self._lock:
                for k in list(self._mem_cache.keys()):
                    if k[0] < cz0:
                        del self._mem_cache[k]
            return 0

        def _fetch_one_chunk_owned(self, key: tuple[int, int, int]):
            cz, cy, cx = key
            known = self._existing_chunks_by_cz.get(cz)
            if known is not None and (cy, cx) not in known:
                return None
            expected_bytes = int(np.prod(self.chunks)) * self.dtype.itemsize
            cpath = self._cache_path(key)
            if cpath is not None and cpath.is_file() and cpath.stat().st_size == expected_bytes:
                arr = np.frombuffer(cpath.read_bytes(), dtype=self.dtype).reshape(self.chunks)
                self._mem_put(key, arr)
                return arr

            part_bytes = 131072
            url = f"{self.base_url}/0/{cz}/{cy}/{cx}"
            offsets = [(pi, off, min(expected_bytes - 1, off + part_bytes - 1))
                       for pi, off in enumerate(range(0, expected_bytes, part_bytes))]

            def _get_part(item):
                pi, a, b = item
                for attempt in range(6):
                    try:
                        r = self._range_http.request("GET", url, headers={"Range": f"bytes={a}-{b}"}, preload_content=True)
                        if r.status == 404:
                            return pi, 404, b""
                        if r.status in (200, 206) and len(r.data) == (b - a + 1):
                            return pi, 206, r.data
                    except Exception:
                        pass
                    time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                return pi, 0, b""

            res = list(self._range_ex.map(_get_part, offsets))
            if any(st == 404 for _, st, _ in res):
                self._mem_put(key, None)
                return None
            res.sort(key=lambda x: x[0])
            if not all(st == 206 for _, st, _ in res):
                raise RuntimeError(f"Range chunk download failed: {key}")
            raw = b"".join(d for _, _, d in res)
            if len(raw) != expected_bytes:
                raise RuntimeError(f"chunk size mismatch {key}: {len(raw)} != {expected_bytes}")
            with self._lock:
                self.bytes_downloaded += len(raw)
            if cpath is not None:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = cpath.with_name(f"{cpath.name}.{os.getpid()}.{threading.get_ident()}.part")
                tmp.write_bytes(raw)
                tmp.replace(cpath)
            arr = np.frombuffer(raw, dtype=self.dtype).reshape(self.chunks)
            self._mem_put(key, arr)
            return arr

    return FastVolumeReader(volume_src, cache_dir=sc_cache, http_workers=http_workers)
