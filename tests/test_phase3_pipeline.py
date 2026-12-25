#!/usr/bin/env python3
"""Self-contained CPU compliance & pipeline verification suite for the $150k 3D Ink submission."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import infer_dense_3d_ink as mod


def test_1_static_ast_zero_mesh_guard() -> dict:
    """Verify infer_dense_3d_ink.py and auto_umbilicus.py import zero mesh/segmentation modules."""
    forbidden_modules = {
        "trimesh", "open3d", "pymeshlab", "vtk", "pyvista", "tifxyz",
        "vesuvius_mesh", "surface_volume", "nnunet", "nnunetv2",
    }
    checked = 0
    found = []
    for fname in ("infer_dense_3d_ink.py", "auto_umbilicus.py"):
        tree = ast.parse((PKG_DIR / fname).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    checked += 1
                    root = alias.name.split(".")[0].lower()
                    if root in forbidden_modules:
                        found.append(f"{fname}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                checked += 1
                root = node.module.split(".")[0].lower()
                if root in forbidden_modules:
                    found.append(f"{fname}:{node.module}")
    assert not found, f"Forbidden imports found: {found}"
    return {"status": "PASS", "checked_imports": checked, "forbidden_found": len(found)}


def test_2_physical_crop_bound() -> dict:
    """Verify 256^3 crop <= 2.5 mm across both 9.362 um and 8.640 um scrolls, and rejects > 2.5 mm."""
    um_9362 = mod.assert_physical_crop_bound(256, 9.362)
    um_8640 = mod.assert_physical_crop_bound(256, 8.640)
    assert um_9362 <= 2500.0 and um_8640 <= 2500.0
    rejected = 0
    for crop, um in [(288, 9.362), (320, 8.640), (256, 10.0), (0, 9.362), (256, -1.0)]:
        try:
            mod.assert_physical_crop_bound(crop, um)
        except ValueError:
            rejected += 1
    assert rejected == 5
    return {"status": "PASS", "um_9362": round(um_9362, 3), "um_8640": round(um_8640, 3), "bad_cases_rejected": rejected}


def test_3_checkpoint_guards() -> dict:
    """Verify forbidden fine-tuned names and tampered SHA256 hashes are rejected."""
    with tempfile.TemporaryDirectory() as td:
        fake_ft = Path(td) / "reader-v3-ft0800.pth"
        fake_v4 = Path(td) / "reader-v4.pth"
        fake_ft.write_bytes(b"x")
        fake_v4.write_bytes(b"y")
        ft_rejected = False
        try:
            mod.verify_frozen_checkpoints(fake_ft, fake_v4, verify_hash=False)
        except ValueError:
            ft_rejected = True
        assert ft_rejected, "Failed to reject fine-tuned checkpoint path"

        tampered_v3 = Path(td) / "reader-v3.pth"
        tampered_v3.write_bytes(b"tampered")
        hash_rejected = False
        try:
            mod.verify_frozen_checkpoints(tampered_v3, fake_v4, verify_hash=True)
        except ValueError:
            hash_rejected = True
        assert hash_rejected, "Failed to reject tampered SHA256"
    return {"status": "PASS", "ft_rejected": ft_rejected, "tampered_hash_rejected": hash_rejected}


def test_4_reserved_third_z_ranges() -> dict:
    """Verify [floor(2*Z/3), Z) calculation across all 13 official evaluation scroll depths."""
    scroll_depths = {
        "PHerc0125": 20840, "PHerc0191": 18977, "PHerc0211": 19416,
        "PHerc0257": 18873, "PHerc0268": 15293, "PHerc0358": 14744,
        "PHerc0800": 24298, "PHerc0813": 16993, "PHerc0826": 16920,
        "PHerc1203": 18977, "PHerc1218": 23247, "PHerc1447": 24297,
        "PHerc1545": 20961,
    }
    for sid, Z in scroll_depths.items():
        z0, z1 = mod.compute_reserved_z_range(Z)
        assert z0 == (2 * Z) // 3 and z1 == Z, (sid, z0, z1)
    return {"status": "PASS", "scrolls_verified": len(scroll_depths)}


def _write_raw_zarr_array(arr_dir: Path, data: np.ndarray, chunks: tuple[int, int, int]) -> None:
    arr_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "chunks": list(chunks),
        "compressor": None,
        "dtype": "|u1",
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": list(data.shape),
        "zarr_format": 2,
    }
    (arr_dir / ".zarray").write_text(json.dumps(meta))
    Z, Y, X = data.shape
    cz, cy, cx = chunks
    for a in range(-(-Z // cz)):
        for b in range(-(-Y // cy)):
            for c in range(-(-X // cx)):
                blk = np.zeros((cz, cy, cx), dtype=np.uint8)
                sub = data[a * cz:(a + 1) * cz, b * cy:(b + 1) * cy, c * cx:(c + 1) * cx]
                blk[:sub.shape[0], :sub.shape[1], :sub.shape[2]] = sub
                p = arr_dir / str(a) / str(b) / str(c)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(blk.tobytes())


def test_5_umbilicus_auto_and_roi() -> dict:
    """Verify --umbilicus auto (fresh pure-CT + cached) and --roi-around-umbilicus / --z-slices."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        zarr_dir = root / "synth.zarr"
        full_shape = (1024, 4096, 4096)
        (zarr_dir / "0").mkdir(parents=True)
        (zarr_dir / "0" / ".zarray").write_text(json.dumps({
            "chunks": [128, 128, 128], "compressor": None, "dtype": "|u1",
            "fill_value": 0, "filters": None, "order": "C",
            "shape": list(full_shape), "zarr_format": 2,
        }))
        l5 = np.zeros((32, 128, 128), dtype=np.uint8)
        yy, xx = np.ogrid[:128, :128]
        l5[:, (xx - 70) ** 2 + (yy - 50) ** 2 <= 25 ** 2] = 180
        _write_raw_zarr_array(zarr_dir / "5", l5, (32, 64, 64))

        out_fresh = root / "out_fresh"
        umb_fresh, info_fresh = mod.resolve_umbilicus("auto", str(zarr_dir), out_fresh)
        assert info_fresh["mode"] == "auto_computed"
        assert (out_fresh / "auto_umbilicus.json").is_file()
        ux, uy = umb_fresh.xy_at_z(512.0)
        assert abs(ux - 2255.5) < 40.0 and abs(uy - 1615.5) < 40.0

        out_cached = root / "out_cached"
        umb_cached, info_cached = mod.resolve_umbilicus(
            "auto", str(zarr_dir), out_cached, umbilicus_cache=out_fresh / "auto_umbilicus.json"
        )
        assert info_cached["mode"] == "auto_cache"
        ux2, uy2 = umb_cached.xy_at_z(512.0)
        assert abs(ux2 - ux) < 1e-6 and abs(uy2 - uy) < 1e-6

        z0, z1, y0, y1, x0, x1 = mod.resolve_roi_bounds(
            full_shape, umb_fresh, reserved_third=True, z_slices=256, roi_around_umbilicus=512
        )
        assert (z0, z1) == (682, 938) and (y1 - y0, x1 - x0) == (512, 512)

        # Verify all 6 shipped precomputed pure-CT umbilicus JSONs parse cleanly
        umb_dir = PKG_DIR / "umbilicus_auto"
        shipped = sorted(p.name for p in umb_dir.glob("PHerc*.json"))
        assert len(shipped) == 6, f"Expected 6 precomputed umbilicus JSONs, got {shipped}"
        for name in shipped:
            u = mod.Umbilicus(umb_dir / name)
            assert len(u.zs) >= 200, (name, len(u.zs))

        return {
            "status": "PASS",
            "auto_computed_xy": [round(ux, 1), round(uy, 1)],
            "auto_cache_verified": True,
            "shipped_umbilicus_auto": shipped,
        }


def test_6_sheet3d_autorient_unwrapper() -> dict:
    """v1.2.0: synthetic CPU smoke test of the 3D-normal auto-orienting unwrapper, figures, diagnostic numbers."""
    root = PKG_DIR
    script_rel, fig_dir, diag_rel = "unwrap_local_sheet_3d.py", "assets", "benchmarks/diag_root_cause_and_outer_rois.json"
    import ast, os
    script = root / script_rel
    forbidden = {"trimesh", "open3d", "pymeshlab", "vtk", "pyvista", "tifxyz"}
    for node in ast.walk(ast.parse(script.read_text())):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
        for nm in names:
            assert nm.split(".")[0].lower() not in forbidden, f"mesh dependency imported: {nm}"
    assert "/disk/" not in script.read_text(), "machine-local absolute path left in unwrapper"
    r = subprocess.run([sys.executable, str(script), "--smoke-test"], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and "SMOKE_TEST_PASS" in r.stdout, f"smoke test failed:\n{r.stdout}\n{r.stderr}"
    smoke = [ln for ln in r.stdout.splitlines() if ln.startswith("[SMOKE OK]")]
    h = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert h.returncode == 0 and "--umbilicus" in h.stdout and "--out-dir" in h.stdout
    readme = (root / "README.md").read_text()
    figs = ("PHerc0800_peak4_methodA.png", "PHerc0125_peak2_methodA.png",
            "PHerc0268_modeXY_peak1.png", "PHerc0813_modeZS_peak1.png")
    for f in figs:
        raw = (root / fig_dir / f).read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 50_000, f"Invalid PNG {f}"
        assert f"{fig_dir}/{f}" in readme, f"README.md does not embed {fig_dir}/{f}"
    d = json.loads((root / diag_rel).read_text())
    stds = {c["name"].split()[0].split("_")[0]: c["std_nz"] for c in d["ct_stats"]}
    for k, v in {"PHerc0841": 44.2, "PHerc0800": 28.01, "PHerc0125": 34.29, "PHerc0268": 29.42, "PHerc0813": 40.64}.items():
        assert abs(stds[k] - v) < 1e-6, f"{k} std_nz {stds[k]} != {v}"
        assert f"{v:.2f}" in readme, f"README.md missing std {v:.2f} for {k}"
    for sid, rp98, pct in (("PHerc0800", 3868.8, 13.2), ("PHerc0125", 3177.7, 16.1), ("PHerc0813", 2950.3, 17.4)):
        o = d["outer_rois"][sid]
        assert abs(o["r_p98"] - rp98) < 1e-6 and abs(o["prev_roi_halfwidth_pct_of_rp98"] - pct) < 1e-6
        assert f"{rp98:.1f}" in readme and f"{pct:.1f}%" in readme, f"README.md missing radius numbers for {sid}"
    return {"status": "PASS", "smoke": smoke, "figures_checked": len(figs), "diagnostic": diag_rel}


def main() -> None:
    tests = [
        test_1_static_ast_zero_mesh_guard,
        test_2_physical_crop_bound,
        test_3_checkpoint_guards,
        test_4_reserved_third_z_ranges,
        test_5_umbilicus_auto_and_roi,
        test_6_sheet3d_autorient_unwrapper,
    ]
    results = {}
    all_pass = True
    for fn in tests:
        t0 = time.time()
        try:
            r = fn()
            r["dt_s"] = round(time.time() - t0, 3)
            results[fn.__name__] = r
            print(f"[PASS] {fn.__name__}: {json.dumps(r)}")
        except Exception as e:
            all_pass = False
            results[fn.__name__] = {"status": "FAIL", "error": repr(e)}
            print(f"[FAIL] {fn.__name__}: {e!r}")
    if not all_pass:
        sys.exit(1)
    print("ALL_PASS=True")


if __name__ == "__main__":
    main()
