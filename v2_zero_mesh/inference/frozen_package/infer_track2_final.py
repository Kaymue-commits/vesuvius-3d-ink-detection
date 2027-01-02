#!/usr/bin/env python3
"""Track 2 final packaged candidate.
The frozen variant is read from config.json beside this file.
Computes continuous 3D predictions from a raw crop of at most 256^3 and the permitted umbilicus.
No labels, mesh, external surface, or neighbouring crop are used by a crop prediction.
Overlap blending: stride 128, border50_ramp80 weights, divided by the sum of weights.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/disk/ssd1/scrollprize-bot/gpu01_queue/jobs")
from pretrained_common import (
    MODEL_PATHS, load_frozen_reader, predict_crop_multi_reader, apply_relu_gamma_np,
    load_frozen_m7, predict_m7_surface_prob,
)


def check_gpu_env() -> None:
    if os.environ.get("ROCR_VISIBLE_DEVICES") not in ("0", "1"):
        raise RuntimeError("ROCR_VISIBLE_DEVICES must be explicitly set to 0 or 1")
    if "HIP_VISIBLE_DEVICES" in os.environ:
        raise RuntimeError("HIP_VISIBLE_DEVICES must be unset")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(checksum_file: Path) -> dict:
    results = {}
    ok_all = True
    for line in checksum_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, fpath = line.split(None, 1)
        p = Path(fpath.strip())
        if not p.is_absolute():
            p = checksum_file.parent / p
        actual = sha256_file(p)
        ok = (actual == expected)
        results[str(p)] = {"expected": expected, "actual": actual, "ok": ok}
        if not ok:
            ok_all = False
    return {"passed": ok_all, "files": results}


def tile_starts(length: int, crop_size: int, stride: int) -> list[int]:
    if length <= crop_size:
        return [0]
    xs = list(range(0, length - crop_size + 1, stride))
    if xs[-1] != length - crop_size:
        xs.append(length - crop_size)
    return xs


def make_crop_weight(
    shape: tuple[int, int, int],
    mode: str = "border50_ramp80",
    is_outer_lo: tuple[bool, bool, bool] = (False, False, False),
    is_outer_hi: tuple[bool, bool, bool] = (False, False, False),
) -> np.ndarray:
    Z, Y, X = shape
    dz = np.minimum(np.arange(Z, dtype=np.float32), (Z - 1) - np.arange(Z, dtype=np.float32))
    dy = np.minimum(np.arange(Y, dtype=np.float32), (Y - 1) - np.arange(Y, dtype=np.float32))
    dx = np.minimum(np.arange(X, dtype=np.float32), (X - 1) - np.arange(X, dtype=np.float32))
    d_all = np.minimum(np.minimum(dz[:, None, None], dy[None, :, None]), dx[None, None, :])

    if mode == "uniform":
        return np.ones(shape, dtype=np.float32)
    if mode == "linear":
        return (d_all + 1.0).astype(np.float32)
    if mode == "pow4":
        w = (d_all + 1.0) / (max(shape) * 0.5)
        return (w ** 4 + 1e-6).astype(np.float32)
    if mode in ("border32_ramp64", "border50_ramp80"):
        b0, b1 = (32.0, 64.0) if mode == "border32_ramp64" else (50.0, 80.0)
        w = np.clip((d_all - b0) / max(b1 - b0, 1.0), 0.0, 1.0).astype(np.float32)
        dz_in = np.minimum(
            np.full(Z, 1e6, dtype=np.float32) if is_outer_lo[0] else np.arange(Z, dtype=np.float32),
            np.full(Z, 1e6, dtype=np.float32) if is_outer_hi[0] else (Z - 1) - np.arange(Z, dtype=np.float32),
        )
        dy_in = np.minimum(
            np.full(Y, 1e6, dtype=np.float32) if is_outer_lo[1] else np.arange(Y, dtype=np.float32),
            np.full(Y, 1e6, dtype=np.float32) if is_outer_hi[1] else (Y - 1) - np.arange(Y, dtype=np.float32),
        )
        dx_in = np.minimum(
            np.full(X, 1e6, dtype=np.float32) if is_outer_lo[2] else np.arange(X, dtype=np.float32),
            np.full(X, 1e6, dtype=np.float32) if is_outer_hi[2] else (X - 1) - np.arange(X, dtype=np.float32),
        )
        d_in = np.minimum(np.minimum(dz_in[:, None, None], dy_in[None, :, None]), dx_in[None, None, :])
        w_outer = np.clip((d_in - b0) / max(b1 - b0, 1.0), 0.0, 1.0).astype(np.float32) * 0.01
        w = np.maximum(w, w_outer)
        w = np.maximum(w, 1e-4)
        return w
    raise ValueError(f"Unknown weight mode: {mode}")



@torch.inference_mode()
def smooth3d_gpu(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian smoothing (same implementation as the Batch 10-12 selection code)."""
    if sigma <= 0:
        return vol
    rad = int(max(1, round(3.0 * sigma)))
    x = torch.arange(-rad, rad + 1, dtype=torch.float32, device=vol.device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    v = vol[None, None]
    v = F.conv3d(F.pad(v, (0, 0, 0, 0, rad, rad), mode="replicate"), k.view(1, 1, -1, 1, 1))
    v = F.conv3d(F.pad(v, (0, 0, rad, rad, 0, 0), mode="replicate"), k.view(1, 1, 1, -1, 1))
    v = F.conv3d(F.pad(v, (rad, rad, 0, 0, 0, 0), mode="replicate"), k.view(1, 1, 1, 1, -1))
    return v[0, 0]


@torch.inference_mode()
def compute_incrop_features(
    ens65_np: np.ndarray, m7_np: np.ndarray, oz: int, oy: int, ox: int, umb: SimpleUmbilicus, dev: torch.device,
    need_nms: bool = True, need_csub: bool = True, need_morph: bool = True,
    need_normals: bool = False,
) -> dict[str, np.ndarray]:
    """Compute strictly in-crop m7 normal, ridge distance d_peak, morphologically dilated/closed m7,
    and ±18 vox normal-direction ens65 neighbour average."""
    Z, Y, X = m7_np.shape
    m7_t = torch.from_numpy(m7_np.astype(np.float32)).to(dev)
    res = {}

    if need_morph:
        # 3D morphological dilation (kernel 5 -> radius 2) and closing (dilate k=7 then erode k=7)
        m5 = m7_t[None, None]
        dil5 = F.max_pool3d(m5, kernel_size=5, stride=1, padding=2)[0, 0]
        dil7 = F.max_pool3d(m5, kernel_size=7, stride=1, padding=3)
        close7 = (-F.max_pool3d(-dil7, kernel_size=7, stride=1, padding=3))[0, 0]
        res["m7_dil5"] = dil5.cpu().numpy().astype(np.float32)
        res["m7_close7"] = close7.cpu().numpy().astype(np.float32)

    if need_nms or need_csub:
        m7_s = smooth3d_gpu(m7_t, sigma=1.5)
        gz = torch.zeros_like(m7_s); gy = torch.zeros_like(m7_s); gx = torch.zeros_like(m7_s)
        gz[1:-1] = 0.5 * (m7_s[2:] - m7_s[:-2])
        gy[:, 1:-1] = 0.5 * (m7_s[:, 2:] - m7_s[:, :-2])
        gx[:, :, 1:-1] = 0.5 * (m7_s[:, :, 2:] - m7_s[:, :, :-2])

        ds = 2
        g_ds = torch.stack([gz[::ds, ::ds, ::ds], gy[::ds, ::ds, ::ds], gx[::ds, ::ds, ::ds]], dim=0)
        J = torch.empty((3, 3) + g_ds.shape[1:], dtype=torch.float32, device=dev)
        for i in range(3):
            for j in range(i, 3):
                sij = smooth3d_gpu(g_ds[i] * g_ds[j], sigma=2.0)
                J[i, j] = sij
                J[j, i] = sij
        J_flat = J.permute(2, 3, 4, 0, 1).reshape(-1, 3, 3)
        _, vecs = torch.linalg.eigh(J_flat)
        n_ds = vecs[:, :, -1].reshape(g_ds.shape[1:] + (3,)).permute(3, 0, 1, 2)
        n_full = F.interpolate(n_ds[None], size=(Z, Y, X), mode="trilinear", align_corners=True)[0]
        n_full = n_full / n_full.norm(dim=0, keepdim=True).clamp(min=1e-6)

        r_hat_np, _ = umb.radial_unit_zyx(oz + Z * 0.5, oy + Y * 0.5, ox + X * 0.5)
        r_hat = torch.from_numpy(r_hat_np.astype(np.float32)).to(dev)
        if float(r_hat.norm()) > 0.5:
            dot = (n_full * r_hat.view(3, 1, 1, 1)).sum(dim=0, keepdim=True)
            n_full = torch.where(dot >= 0, n_full, -n_full)

        zz = torch.arange(Z, dtype=torch.float32, device=dev).view(Z, 1, 1).expand(Z, Y, X)
        yy = torch.arange(Y, dtype=torch.float32, device=dev).view(1, Y, 1).expand(Z, Y, X)
        xx = torch.arange(X, dtype=torch.float32, device=dev).view(1, 1, X).expand(Z, Y, X)

        if need_nms:
            ds_taps = list(range(-8, 9))
            prof = torch.empty((len(ds_taps), Z, Y, X), dtype=torch.float32, device=dev)
            vol5 = m7_s[None, None]
            for ti, d in enumerate(ds_taps):
                qz = (zz + d * n_full[0]) / max(Z - 1, 1) * 2.0 - 1.0
                qy = (yy + d * n_full[1]) / max(Y - 1, 1) * 2.0 - 1.0
                qx = (xx + d * n_full[2]) / max(X - 1, 1) * 2.0 - 1.0
                grid = torch.stack([qx, qy, qz], dim=-1)[None]
                prof[ti] = F.grid_sample(vol5, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            idx = prof.argmax(dim=0)
            d_peak = idx.to(torch.float32) - 8.0
            idx_c = idx.clamp(1, 15)
            y_m = prof.gather(0, (idx_c - 1)[None])[0]
            y_0 = prof.gather(0, idx_c[None])[0]
            y_p = prof.gather(0, (idx_c + 1)[None])[0]
            denom = (y_m - 2.0 * y_0 + y_p)
            delta = torch.where((idx >= 1) & (idx <= 15) & (denom.abs() > 1e-6),
                                0.5 * (y_m - y_p) / denom.clamp(min=-1e9), torch.zeros_like(y_0)).clamp(-0.5, 0.5)
            res["d_peak"] = (d_peak + delta).cpu().numpy().astype(np.float32)

        if need_csub:
            ens_t = torch.from_numpy(ens65_np.astype(np.float32)).to(dev)[None, None]
            acc_n = torch.zeros((Z, Y, X), dtype=torch.float32, device=dev)
            for d in (-18.0, 18.0):
                qz = (zz + d * n_full[0]) / max(Z - 1, 1) * 2.0 - 1.0
                qy = (yy + d * n_full[1]) / max(Y - 1, 1) * 2.0 - 1.0
                qx = (xx + d * n_full[2]) / max(X - 1, 1) * 2.0 - 1.0
                grid = torch.stack([qx, qy, qz], dim=-1)[None]
                acc_n += 0.5 * F.grid_sample(ens_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
            res["ens_pm18"] = acc_n.cpu().numpy().astype(np.float32)

    if need_normals:
        res["normals"] = n_full.detach().cpu().numpy().astype(np.float32)
    return res



def apply_frozen_postproc(ens65: np.ndarray, feats: dict) -> np.ndarray:
    """Frozen v2 postprocessing (f4_csub_b05_nms4)."""
    csub = np.clip(ens65 - 0.5 * feats["ens_pm18"], 0.0, None)
    return (csub * np.exp(-0.5 * (feats["d_peak"] / 4.0) ** 2)).astype(np.float32)


@torch.inference_mode()
def tangential_smooth(vol: np.ndarray, normals: np.ndarray, device: torch.device, sigma: float = 0.75) -> np.ndarray:
    """Sequential in-plane Gaussian filters; no displacement along the sheet normal."""
    x = torch.from_numpy(vol.astype(np.float32)).to(device)[None, None]
    n = torch.from_numpy(normals).to(device)
    Z, Y, X = vol.shape
    axis = torch.argmin(n.abs(), dim=0)
    basis = F.one_hot(axis, num_classes=3).permute(3, 0, 1, 2).float()
    t1 = torch.linalg.cross(n, basis, dim=0)
    t1 = t1 / t1.norm(dim=0, keepdim=True).clamp(min=1e-6)
    t2 = torch.linalg.cross(n, t1, dim=0)
    del basis, n, axis
    offs = torch.arange(-2, 3, dtype=torch.float32, device=device)
    weights = torch.exp(-0.5 * (offs / sigma) ** 2)
    weights = weights / weights.sum()
    zz, yy, xx = torch.meshgrid(
        torch.arange(Z, dtype=torch.float32, device=device),
        torch.arange(Y, dtype=torch.float32, device=device),
        torch.arange(X, dtype=torch.float32, device=device), indexing="ij")
    for t in (t1, t2):
        acc = torch.zeros_like(x[0, 0])
        for k in range(5):
            d = float(offs[k])
            grid = torch.stack([
                (xx + d * t[2]) * (2.0 / max(X - 1, 1)) - 1.0,
                (yy + d * t[1]) * (2.0 / max(Y - 1, 1)) - 1.0,
                (zz + d * t[0]) * (2.0 / max(Z - 1, 1)) - 1.0,
            ], dim=-1)[None]
            acc += weights[k] * F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            del grid
        x = acc[None, None]
    return x[0, 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)


def frozen_mode() -> str:
    cfg_path = Path(__file__).parent / "config.json"
    return str(json.loads(cfg_path.read_text())["frozen_variant"])


@torch.inference_mode()
def predict_components(
    crop_zyx: np.ndarray, oz: int, oy: int, ox: int, umb,
    readers: dict[str, torch.nn.Module], device: torch.device,
    *, batch_size: int = 32, m7_bundle=None, variant: str = "blend70v2_30v3",
    return_all: bool = False,
) -> dict[str, np.ndarray]:
    """Compute frozen components once from the current raw crop and the permitted umbilicus."""
    assert m7_bundle is not None, "m7_bundle is required"
    orig_shape = tuple(crop_zyx.shape)
    if len(orig_shape) != 3 or max(orig_shape) > 256:
        raise ValueError(f"Crop shape {orig_shape} exceeds 256^3 limit")
    if variant not in ("v2", "blend70v2_30v3", "blend70v2_30v3_tangential075"):
        raise ValueError(f"Unknown variant {variant}")
    empty = float((crop_zyx > 0).mean()) < 0.01
    if empty:
        z = np.zeros(orig_shape, dtype=np.float32)
        return {"v2": z, "v3": z.copy(), "blend70v2_30v3": z.copy(), "blend70v2_30v3_tangential075": z.copy()}

    S = max(orig_shape)
    if orig_shape != (S, S, S):
        work = np.pad(crop_zyx, tuple((0, S - d) for d in orig_shape), mode="constant", constant_values=0)
    else:
        work = crop_zyx

    m7_model, m7_stats = m7_bundle
    bs = batch_size
    while True:
        try:
            base, _, _ = predict_crop_multi_reader(
                work.astype(np.float32), oz, oy, ox, umb, -1, readers, device,
                mode="wls", stride_w=2, batch_size=bs, tta_mode="rot4", wb_sigma=1.5, wb_trunc=3)
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs > 4:
                bs = max(4, bs // 2)
                torch.cuda.empty_cache()
                continue
            raise
    ens65 = apply_relu_gamma_np(
        0.65 * base["v3"].detach().cpu().numpy() + 0.35 * base["v4"].detach().cpu().numpy(), 0.25, 1.5
    ).astype(np.float32)
    del base
    m7_t = predict_m7_surface_prob(m7_model, m7_stats, work, device, patch=128, stride=96)
    m7 = m7_t.detach().cpu().numpy().astype(np.float32)
    smooth = variant == "blend70v2_30v3_tangential075"
    feats_e = compute_incrop_features(ens65, m7, oz, oy, ox, umb, device,
                                      need_nms=True, need_csub=True, need_morph=False, need_normals=smooth)
    p2 = apply_frozen_postproc(ens65, feats_e)
    crop = tuple(slice(0, d) for d in orig_shape)
    if variant == "v2":
        return {"v2": p2[crop].copy()}
    del ens65

    while True:
        try:
            m7g, _, _ = predict_crop_multi_reader(
                work.astype(np.float32), oz, oy, ox, umb, -1, readers, device,
                mode="m7_guided", m7_prob=m7_t, stride_w=2, batch_size=bs, tta_mode="rot4", wb_sigma=3.0, wb_trunc=6)
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs > 4:
                bs = max(4, bs // 2)
                torch.cuda.empty_cache()
                continue
            raise
    reader = apply_relu_gamma_np(
        0.65 * m7g["v3"].detach().cpu().numpy() + 0.35 * m7g["v4"].detach().cpu().numpy(), 0.25, 1.5
    ).astype(np.float32)
    del m7g, m7_t
    nms4 = np.exp(-0.5 * (feats_e["d_peak"] / 4.0) ** 2).astype(np.float32)

    def finish(r):
        bl = (0.7 * r + 0.3 * p2).astype(np.float32)
        fb = compute_incrop_features(bl, m7, oz, oy, ox, umb, device,
                                     need_nms=False, need_csub=True, need_morph=False)
        return (np.clip(bl - 0.5 * fb["ens_pm18"], 0.0, None) * nms4).astype(np.float32)

    out = {"v2": p2[crop].copy()}
    if smooth:
        rs = tangential_smooth(reader, feats_e["normals"], device, sigma=0.75)
        p3s = finish(rs)
        out["blend70v2_30v3_tangential075"] = (0.70 * p2 + 0.30 * p3s).astype(np.float32)[crop].copy()
    else:
        p3 = finish(reader)
        out["v3"] = p3[crop].copy()
        out["blend70v2_30v3"] = (0.70 * p2 + 0.30 * p3).astype(np.float32)[crop].copy()
    return out


@torch.inference_mode()
def predict_single_crop_ens65(
    crop_zyx: np.ndarray, oz: int, oy: int, ox: int, umb,
    readers: dict[str, torch.nn.Module], device: torch.device,
    *, batch_size: int = 32, m7_bundle=None,
) -> np.ndarray:
    mode = frozen_mode()
    pred = predict_components(crop_zyx, oz, oy, ox, umb, readers, device,
                              batch_size=batch_size, m7_bundle=m7_bundle, variant=mode)[mode]
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite prediction")
    return np.ascontiguousarray(pred, dtype=np.float32)


def infer_volume(
    vol_zyx: np.ndarray,
    origin_zyx: tuple[int, int, int],
    umb: Any,
    readers: dict[str, torch.nn.Module],
    device: torch.device,
    *,
    crop_size: int = 256,
    stride: int = 128,
    weight_mode: str = "border50_ramp80",
    z_range: tuple[int, int] | None = None,
    ckpt_dir: Path | None = None,
    batch_size: int = 32,
    m7_bundle=None,
):
    assert 1 <= crop_size <= 256, f"crop_size {crop_size} must be <= 256"
    Z, Y, X = vol_zyx.shape
    oz0, oy0, ox0 = [int(v) for v in origin_zyx]
    zs = tile_starts(Z, crop_size, stride)
    ys = tile_starts(Y, crop_size, stride)
    xs = tile_starts(X, crop_size, stride)

    zr0, zr1 = (int(z_range[0]), int(z_range[1])) if z_range is not None else (0, Z)
    assert 0 <= zr0 < zr1 <= Z, f"Invalid z_range ({zr0}, {zr1}) for Z={Z}"

    acc = np.zeros((zr1 - zr0, Y, X), dtype=np.float64)
    wsum = np.zeros((zr1 - zr0, Y, X), dtype=np.float64)
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for a in zs:
        a_end = min(a + crop_size, Z)
        if a_end <= zr0 or a >= zr1:
            continue
        for b in ys:
            b_end = min(b + crop_size, Y)
            for c in xs:
                c_end = min(c + crop_size, X)
                ckpt_p = (ckpt_dir / f"c{a}_{b}_{c}.npy") if ckpt_dir is not None else None
                if ckpt_p is not None and ckpt_p.is_file():
                    pred = np.load(ckpt_p).astype(np.float32)
                else:
                    sub = vol_zyx[a:a_end, b:b_end, c:c_end]
                    pred = predict_single_crop_ens65(
                        sub, oz0 + a, oy0 + b, ox0 + c, umb, readers, device, batch_size=batch_size,
                        m7_bundle=m7_bundle,
                    )
                    if ckpt_p is not None:
                        tmp = ckpt_p.with_name(ckpt_p.name + f".{os.getpid()}.tmp.npy")
                        np.save(tmp, pred.astype(np.float16))
                        os.replace(tmp, ckpt_p)

                w = make_crop_weight(
                    pred.shape, weight_mode,
                    is_outer_lo=(a == 0, b == 0, c == 0),
                    is_outer_hi=(a_end == Z, b_end == Y, c_end == X),
                )
                iz0, iz1 = max(a, zr0), min(a_end, zr1)
                acc[iz0 - zr0:iz1 - zr0, b:b_end, c:c_end] += pred[iz0 - a:iz1 - a] * w[iz0 - a:iz1 - a]
                wsum[iz0 - zr0:iz1 - zr0, b:b_end, c:c_end] += w[iz0 - a:iz1 - a]

    if not (wsum > 0).all():
        raise RuntimeError(f"Coverage failed: {int((wsum <= 0).sum())} zero-weight voxels")
    out = (acc / wsum).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite values in blended output")
    return out, wsum.astype(np.float32)


class SimpleUmbilicus:
    """Minimal umbilicus loader supporting polyline_zyx, fixed cy/cx, or control_points JSON."""
    def __init__(self, spec: dict):
        if "control_points" in spec:
            pts = np.array([[q["z"], q["y"], q["x"]] for q in spec["control_points"]], dtype=np.float64)
            self.kind = "polyline_zyx"
            self.pts = pts[np.argsort(pts[:, 0])]
        elif spec.get("type") == "polyline_zyx":
            pts = np.asarray(spec["points_zyx"], dtype=np.float64)
            self.kind = "polyline_zyx"
            self.pts = pts[np.argsort(pts[:, 0])]
        else:
            self.kind = "fixed"
            self.cy = float(spec["cy"])
            self.cx = float(spec["cx"])

    def radial_unit_zyx(self, z: float, y: float, x: float) -> tuple[np.ndarray, float]:
        if self.kind == "polyline_zyx":
            cy = float(np.interp(z, self.pts[:, 0], self.pts[:, 1]))
            cx = float(np.interp(z, self.pts[:, 0], self.pts[:, 2]))
        else:
            cy, cx = self.cy, self.cx
        v = np.array([0.0, float(y) - cy, float(x) - cx], dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32), 0.0
        return v / n, n


def main():
    ap = argparse.ArgumentParser(description="Frozen zero-mesh edge-aware ens65 fallback inference")
    ap.add_argument("--config", type=Path, default=Path(__file__).parent / "config.json")
    ap.add_argument("--verify-checksums", type=Path, default=None)
    ap.add_argument("--volume", type=Path, help="Input .npz (with key 'ct' or 'ct_u8') or .npy 3D volume")
    ap.add_argument("--umbilicus", type=Path, help="Umbilicus JSON file")
    ap.add_argument("--umbilicus-key", type=str, default=None, help="Optional key inside umbilicus JSON")
    ap.add_argument("--origin", type=int, nargs=3, default=None, help="Global origin z y x (overrides npz origin_zyx)")
    ap.add_argument("--z-start", type=int, default=None)
    ap.add_argument("--z-end", type=int, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, help="Output .npz path")
    args = ap.parse_args()

    if args.verify_checksums is not None:
        res = verify_checksums(args.verify_checksums)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["passed"] else 1)

    check_gpu_env()
    cfg = json.loads(args.config.read_text())
    if args.volume is None or args.umbilicus is None or args.out is None:
        ap.error("--volume, --umbilicus, and --out are required for inference")

    if args.volume.suffix == ".npz":
        d = np.load(args.volume)
        vol = d["ct"] if "ct" in d.files else d["ct_u8"]
        origin = tuple(int(v) for v in (args.origin if args.origin is not None else d["origin_zyx"]))
    else:
        vol = np.load(args.volume)
        origin = tuple(int(v) for v in (args.origin if args.origin is not None else (0, 0, 0)))

    umb_data = json.loads(args.umbilicus.read_text())
    if args.umbilicus_key:
        umb_data = umb_data[args.umbilicus_key]
    umb = SimpleUmbilicus(umb_data)

    device = torch.device("cuda")
    readers = {k: load_frozen_reader(k, device) for k in ("v3", "v4")}
    m7_bundle = load_frozen_m7(device)
    z_range = (args.z_start, args.z_end) if (args.z_start is not None and args.z_end is not None) else None

    t0 = time.time()
    out, wsum = infer_volume(
        vol, origin, umb, readers, device,
        crop_size=int(cfg["tiling"]["crop_size"]),
        stride=int(cfg["tiling"]["stride"]),
        weight_mode=str(cfg["tiling"]["weight_mode"]),
        z_range=z_range,
        ckpt_dir=args.ckpt_dir,
        batch_size=int(cfg["runtime"]["batch_size"]),
        m7_bundle=m7_bundle,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        pred=out.astype(np.float16),
        ens65=out.astype(np.float16),
        origin_zyx=np.array(origin, dtype=np.int32),
        z_range=np.array(z_range if z_range is not None else (0, vol.shape[0]), dtype=np.int32),
    )
    print(f"[DONE] saved {args.out} shape={out.shape} min={out.min():.4f} max={out.max():.4f} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
