#!/usr/bin/env python3
"""
scripts/w11_s1_v4_capture.py — W11 (T59) S1 fixture v4 capture harness.

Prepares assets/w11_s1_v4/TurbineRoom.usdz for the W11 synthetic-recovery audit:
adds the REAL ten-camera layout (poses + intrinsics + physical per-camera timestamps
from data/multipleview/lego_turbine_base) and a fundamental-only rigid translation of
/World/MovingHousing at f0 = 5.690745121784875 Hz, with projected amplitudes spanning
~0.1-0.7 px and a 10 ms mid-exposure observation model (K=5 sub-sample averaging).

Modes (run with the workspace venv python for inspect/dry-run/qa; capture mode must
run under Isaac Sim's bundled python, which launches its own SimulationApp):

    python scripts/w11_s1_v4_capture.py --inspect
    python scripts/w11_s1_v4_capture.py --dry-run
    python scripts/w11_s1_v4_capture.py --mode smoke     # Isaac python
    python scripts/w11_s1_v4_capture.py --mode full      # Isaac python, post-ACCEPT only
    python scripts/w11_s1_v4_capture.py --qa             # workspace venv

Conventions copied from omniverse-pipeline/omniverse_pipeline/omni_capture.py (camera
basis conversion, stdlib PNG writer, status.json) and scripts/gen_synthetic_wobble_scene.py
(offsets.json / gt_motion_info.json schemas). Scene-only scope: this script touches
nothing outside assets/w11_s1_v4/.

Coordinate handling: the real COLMAP rig is a near-level wall/array rig whose SfM world
frame is NOT gravity-aligned. World-up is derived from the mean camera image-down axis
(the rig is level: mean |cam_y| ~ 1), and the conversion rotation maps (up, mean view
direction) onto the USD (z, y) axes. Camera positions are then uniformly scaled about
the model anchor so the rig fits inside the room and translated onto the housing center;
orientations are never altered. Verified by reprojecting points3D_multipleview.ply into
the real frames (imageN <-> camNN confirmed for cams 1, 2, 5, 8).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
USDZ_PATH = REPO_ROOT / "assets" / "w11_s1_v4" / "TurbineRoom.usdz"
# The usdz's GeomSubsets crash RTX on Isaac 6.0.1; --prepare splits them into
# directly-bound meshes. All capture work uses the repaired stage.
STAGE_PATH = REPO_ROOT / "assets" / "w11_s1_v4" / "TurbineRoom_unpacked" / "TurbineRoom_fixed.usdc"
OUT_DIR = REPO_ROOT / "assets" / "w11_s1_v4"
REAL_SCENE = REPO_ROOT / "data" / "multipleview" / "lego_turbine_base"
MOVING_PRIM = "/World/MovingHousing"

# W11 contract constants
F0_HZ = 5.690745121784875          # core/scene/imposed_motion.py F0_HZ
EXPOSURE_S = 0.010                 # real 1/100 s shutter (offsets.json exposure_s)
MID_EXPOSURE_S = EXPOSURE_S / 2.0
SUBSAMPLE_OFFSETS_S = [-0.004, -0.002, 0.0, 0.002, 0.004]   # K=5 across the shutter
TARGET_MAX_PX = 0.7                # projected amplitude span target: 0.1-0.7 px
TARGET_MIN_PX = 0.1
SANITY_LO_PX, SANITY_HI_PX = 0.05, 1.0
EXAGGERATED_FACTOR = 30.0
W, H = 3200, 1800                  # real Dahua frames (lego_turbine_base/cam01)
FOCAL_PX = 1846.104795723082       # poses_bounds_multipleview.npy HWF focal
RT_SUBFRAMES = 16


# ---------------------------------------------------------------------------
# Real rig (COLMAP images.bin) + timing (offsets.json)
# ---------------------------------------------------------------------------

def _read_images_bin(path: Path) -> list[dict]:
    imgs = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            (iid,) = struct.unpack("<i", f.read(4))
            q = np.array(struct.unpack("<dddd", f.read(32)))
            t = np.array(struct.unpack("<ddd", f.read(24)))
            struct.unpack("<i", f.read(4))  # camera_id
            name = b""
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name += ch
            (npts,) = struct.unpack("<Q", f.read(8))
            f.read(24 * npts)
            imgs.append({"id": iid, "qvec": q, "tvec": t, "name": name.decode()})
    return imgs


def _qvec_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# Real rig frame: the SfM world is NOT axis-aligned with gravity. The rig is level
# (mean camera image-down axis has norm ~1), so world-up is derived from the mean
# camera y-axis, and the conversion rotation maps (up, mean view direction) onto the
# USD (z, y) axes. Empirically verified by reprojecting points3D_multipleview.ply into
# the real frames (see W11 v4 working notes).
def load_real_rig() -> tuple[list[dict], dict, np.ndarray]:
    """Return (cameras, timing, anchor). cameras: name camNN, R_wc/C in the USD Z-up
    frame. anchor: estimated model center in the USD frame (transverse coords from the
    optical-axis least squares — well conditioned; depth from the model SfM cluster,
    ~10 units, only weakly affecting placement)."""
    imgs = _read_images_bin(REAL_SCENE / "sparse_" / "images.bin")
    imgs.sort(key=lambda im: int(re.search(r"(\d+)", im["name"]).group(1)))  # image2 < image10
    timing = json.loads((REAL_SCENE / "offsets.json").read_text())

    raw = []
    for i, im in enumerate(imgs, start=1):
        R_wc = _qvec_to_R(im["qvec"])          # world-to-cam
        C = -R_wc.T @ im["tvec"]
        raw.append({"name": f"cam{i:02d}", "R_wc": R_wc, "C": C})

    # world-up: image-down is +cam_y; the floor lies in the +cam_y direction, so
    # up = -(mean cam_y). Mean view direction defines the horizontal forward.
    mean_down = np.mean([c["R_wc"][1, :] for c in raw], axis=0)
    up = -mean_down / np.linalg.norm(mean_down)
    mean_fwd = np.mean([c["R_wc"][2, :] for c in raw], axis=0)
    y_axis = mean_fwd - float(np.dot(mean_fwd, up)) * up
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    R_conv = np.stack([x_axis, y_axis, up])   # rows: USD axes expressed in real coords

    for c in raw:
        c["R_wc"] = c["R_wc"] @ R_conv.T      # world-basis change; camera frame untouched
        c["C"] = R_conv @ c["C"]

    # anchor: transverse coords (horizontal x, height z) from the optical-axis least
    # squares — well conditioned even for a near-parallel wall rig. Depth along the
    # mean view axis (y) is ill-conditioned; use the model point-cluster depth (~10).
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c in raw:
        fwd = c["R_wc"][2, :]
        P = np.eye(3) - np.outer(fwd, fwd)
        A += P
        b += P @ c["C"]
    anchor = np.linalg.solve(A, b)
    anchor[1] = 10.0
    return raw, timing, anchor


def place_rig(raw: list[dict], conv: np.ndarray, housing_center: np.ndarray,
              room_half_extent: float, margin: float,
              target_mean_distance: float = 0.94) -> tuple[list[dict], float, float]:
    """Scale camera positions about the anchor so the mean camera-housing distance
    matches `target_mean_distance` (0.94 m makes the 0.7 m housing subtend ~41 deg,
    the same ~50%-of-frame-width span the real lego model has in the real footage —
    only rig ANGLES are scale-invariant, the subject's angular size is not).
    Then translate the anchor onto the housing center and lift the rig so the
    lowest camera sits just above the floor (the real lower tier is up to 1.8 m
    below the turbine — impossible for a floor-standing 0.2 m housing; the small
    remaining lift costs ~2 deg of off-center framing). Orientations are never
    altered. Returns (c2w list, scale, lift_z)."""
    mean_dist = float(np.mean([np.linalg.norm(c["C"] - conv) for c in raw]))
    scale = target_mean_distance / mean_dist
    cams = []
    for c in raw:
        C = conv + scale * (c["C"] - conv)
        C = C + (housing_center - conv)
        cams.append({"name": c["name"], "C": C})
    # sanity: cameras must fit inside the room
    max_xy = float(np.abs(np.concatenate([c["C"][:2] - housing_center[:2] for c in cams])).max())
    if max_xy > room_half_extent - margin:
        raise SystemExit(f"[rig] camera extent {max_xy:.2f} m exceeds room fit "
                         f"({room_half_extent - margin:.2f} m) — aborting")
    min_z = min(c["C"][2] for c in cams)
    lift = max(0.0, 0.05 - min_z)
    out = []
    for c in cams:
        C = c["C"] + np.array([0.0, 0.0, lift])
        c2w = np.eye(4)
        c2w[:3, :3] = next(r["R_wc"].T for r in raw if r["name"] == c["name"])
        c2w[:3, 3] = C
        out.append({"name": c["name"], "c2w": c2w})
    return out, scale, lift


# ---------------------------------------------------------------------------
# Amplitude / axis calibration
# ---------------------------------------------------------------------------

def projected_amplitudes_px(cams: list[dict], center: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    vals = []
    for c in cams:
        fwd = c["c2w"][:3, 2]
        v = center - c["c2w"][:3, 3]
        depth = float(np.linalg.norm(v))
        perp = axis - float(np.dot(axis, fwd)) * fwd
        vals.append(FOCAL_PX * float(np.linalg.norm(perp)) / depth)
    return np.array(vals)  # px per meter of 3D amplitude


def calibrate(cams: list[dict], housing_center: np.ndarray) -> dict:
    """Pick the horizontal axis azimuth whose projected-amplitude span best matches
    TARGET_MIN..TARGET_MAX px, then set the 3D amplitude so max = TARGET_MAX px."""
    best = None
    for az_deg in range(0, 180):
        az = math.radians(az_deg)
        axis = np.array([math.cos(az), math.sin(az), 0.0])  # USD horizontal plane
        unit = projected_amplitudes_px(cams, housing_center, axis)
        A = TARGET_MAX_PX / unit.max()
        span = unit * A
        # score: widest span that still bottoms out near TARGET_MIN_PX (prefer min close to 0.1)
        score = -abs(float(span.min()) - TARGET_MIN_PX)
        if best is None or score > best["score"]:
            best = {"score": score, "az_deg": az_deg, "axis": axis, "A_m": A, "span": span}
    span = best["span"]
    if not (SANITY_LO_PX <= span.min() and span.max() <= SANITY_HI_PX):
        raise SystemExit(
            f"[calibration] projected span {span.min():.3f}..{span.max():.3f} px outside sanity band "
            f"{SANITY_LO_PX}..{SANITY_HI_PX} px — aborting (do not weaken thresholds)")
    return best


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------

def frame_instants(timing: dict, frame_indices: list[int]) -> dict[str, list[float]]:
    """Per camera, mid-exposure instants for the given frame indices:
    t_k(i) = i/fps + offset_k + exposure/2."""
    fps = float(timing["fps"])
    out = {}
    for cam in sorted(timing["offsets_s"]):
        off = float(timing["offsets_s"][cam])
        out[cam] = [i / fps + off + MID_EXPOSURE_S for i in frame_indices]
    return out


# ---------------------------------------------------------------------------
# PNG writer (stdlib only, copied from omni_capture.py)
# ---------------------------------------------------------------------------

def write_png(path, img):
    Hh, Ww, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(Hh))

    def chunk(typ, data):
        return (struct.pack(">I", len(data)) + typ + data
                + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", Ww, Hh, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def write_status(capture_dir: Path, data: dict) -> None:
    try:
        capture_dir.mkdir(parents=True, exist_ok=True)
        (capture_dir / "status.json").write_text(json.dumps(data, indent=2))
    except Exception as exc:
        print(f"[warning] failed to write status.json: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Stage repair (plain venv python + usd-core)
# ---------------------------------------------------------------------------

def cmd_prepare(_args) -> None:
    """Repair the TurbineRoom stage for Isaac Sim 6.0.1 RTX:
    1. Remove ALL scene lights (key/fill/sun DiskLights + the env_light DomeLight).
       Scene lights + any programmatically added prim = black color pass on this
       install (bisected 2026-11-10: lights alone render, additions alone render,
       both together render black). The capture harness adds its own lights
       (dome with grid texture + distant key, mirroring omni_capture.py).
    2. The housing's GeomSubsets crash rtx.hydra — split the mesh into one mesh
       per subset, each bound directly to its material.
    Writes TurbineRoom_fixed.usdc next to the unpacked textures."""
    from pxr import Usd, UsdGeom, UsdShade, Vt
    src = OUT_DIR / "TurbineRoom_unpacked" / "TurbineRoom.usdc"
    dst = OUT_DIR / "TurbineRoom_unpacked" / "TurbineRoom_fixed.usdc"
    stage = Usd.Stage.Open(str(src))
    removed = []
    for p in list(stage.Traverse()):
        if p.GetTypeName() in ("DomeLight", "DistantLight", "DiskLight", "SphereLight", "RectLight"):
            removed.append(p.GetPath().pathString)
            stage.RemovePrim(p.GetPath())
    print(f"  removed scene lights: {removed}")
    mesh_prim = stage.GetPrimAtPath("/World/MovingHousing/MovingHousing_ClosedSolids")
    mesh = UsdGeom.Mesh(mesh_prim)
    points = mesh.GetPointsAttr().Get()
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    corners = list(mesh.GetFaceVertexIndicesAttr().Get())
    normals = list(mesh.GetNormalsAttr().Get())
    pv_api = UsdGeom.PrimvarsAPI(mesh_prim)
    st_pv = pv_api.GetPrimvar("st")
    st = list(st_pv.Get()) if st_pv and st_pv.Get() else []

    # corner offset of each face
    face_start = np.cumsum([0] + counts[:-1])

    subsets = []
    for p in mesh_prim.GetChildren():
        if p.GetTypeName() == "GeomSubset":
            s = UsdGeom.Subset(p)
            binding = s.GetPrim().GetRelationship("material:binding").GetTargets()
            subsets.append((p.GetName(), list(s.GetIndicesAttr().Get()), binding[0] if binding else None))

    for name, faces, material in subsets:
        new_counts = [counts[f] for f in faces]
        new_corners, new_normals, new_st = [], [], []
        for f in faces:
            c0 = face_start[f]
            nc = counts[f]
            new_corners.extend(corners[c0:c0 + nc])
            new_normals.extend(normals[c0:c0 + nc] if normals else [])
            if st:
                # st is faceVarying; tolerate a short array (malformed source)
                new_st.extend(st[c0:c0 + nc] if c0 + nc <= len(st) else [(0.0, 0.0)] * nc)
        np_path = f"/World/MovingHousing/mesh_{name}"
        np_mesh = UsdGeom.Mesh.Define(stage, np_path)
        np_mesh.GetPointsAttr().Set(points)
        np_mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(new_counts))
        np_mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(new_corners))
        if new_normals:
            np_mesh.GetNormalsAttr().Set(Vt.Vec3fArray(new_normals))
        if new_st:
            from pxr import Sdf
            pv = UsdGeom.PrimvarsAPI(np_mesh.GetPrim()).CreatePrimvar(
                "st", st_pv.GetTypeName(), UsdGeom.Tokens.faceVarying)
            pv.Set(Vt.Vec2fArray(new_st))
        if material:
            UsdShade.MaterialBindingAPI(np_mesh.GetPrim()).Bind(
                UsdShade.Material(stage.GetPrimAtPath(material)))
        print(f"  mesh_{name}: {len(new_counts)} faces, material={material}")

    stage.RemovePrim("/World/MovingHousing/MovingHousing_ClosedSolids")
    stage.GetRootLayer().Export(str(dst))
    print(f"[prepare] wrote {dst}")


# ---------------------------------------------------------------------------
# Init point-cloud sampling (plain venv python + usd-core)
# ---------------------------------------------------------------------------

def cmd_sample_points(args) -> None:
    """Area-weighted mesh sampling -> capture/points3D_gt.ply + points3D_labels.npy
    (label 1 = the moving housing meshes, 0 = static scene). Feeds convert.default."""
    from pxr import Usd, UsdGeom
    n_target = int(args.sample_points)
    stage = Usd.Stage.Open(str(STAGE_PATH))
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rng = np.random.default_rng(42)
    # pass 1: world-space triangles + areas for every mesh
    tris = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        corners = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        M = np.array(cache.GetLocalToWorldTransform(prim)).T
        pts = (M[:3, :3] @ pts.T).T + M[:3, 3]
        faces, off = [], 0
        for c in counts:
            idx = corners[off:off + c]
            for k in range(1, c - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
            off += c
        if not faces:
            continue
        faces = np.array(faces)
        v0, v1, v2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        lab = 1 if "/MovingHousing/mesh_" in prim.GetPath().pathString else 0
        tris.append((v0, v1, v2, areas, lab))
    total_area = float(sum(t[3].sum() for t in tris))
    housing_area = sum(t[3].sum() for t in tris if t[4])
    static_area = total_area - housing_area
    housing_reserve = min(30000, n_target // 5)   # the moving object gets a dense init
    n_static = n_target - housing_reserve
    # pass 2: area-weighted sampling, ~n_target total
    all_xyz, all_rgb, all_lab = [], [], []
    for v0, v1, v2, areas, lab in tris:
        if lab:
            n_here = int(round(housing_reserve * areas.sum() / housing_area))
        else:
            n_here = int(round(n_static * areas.sum() / static_area))
        if n_here == 0:
            continue
        pick = rng.choice(len(areas), size=n_here, p=areas / areas.sum())
        r1, r2 = rng.random(n_here), rng.random(n_here)
        s, t = 1 - np.sqrt(r1), np.sqrt(r1) * (1 - r2)
        u = 1 - s - t
        samples = u[:, None] * v0[pick] + s[:, None] * v1[pick] + t[:, None] * v2[pick]
        all_xyz.append(samples)
        all_rgb.append(np.full((n_here, 3), 180.0))
        all_lab.append(np.full(n_here, lab, dtype=np.int64))
    xyz = np.concatenate(all_xyz)
    lab = np.concatenate(all_lab)
    rgb = np.concatenate(all_rgb)
    if len(xyz) > n_target:                 # renormalize to ~n_target
        sel = rng.choice(len(xyz), n_target, replace=False)
        xyz, rgb, lab = xyz[sel], rgb[sel], lab[sel]
    cap = OUT_DIR / "capture"
    _write_ply(cap / "points3D_gt.ply", xyz, rgb)
    np.save(cap / "points3D_labels.npy", lab.astype(np.int64))
    print(f"[points] sampled {len(xyz)} pts (housing={int(lab.sum())}, static={int((lab==0).sum())})")


def _write_ply(path, xyz, rgb):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    n = len(xyz)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              "property float red\nproperty float green\nproperty float blue\n"
              "end_header\n")
    data = np.concatenate([xyz, np.zeros_like(xyz), rgb], axis=1).astype("<f4")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


# ---------------------------------------------------------------------------
# Stage inspection (plain venv python + usd-core)
# ---------------------------------------------------------------------------

def cmd_inspect(_args) -> None:
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(USDZ_PATH))
    print("metersPerUnit:", UsdGeom.GetStageMetersPerUnit(stage))
    print("upAxis:", UsdGeom.GetStageUpAxis(stage))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    housing = stage.GetPrimAtPath(MOVING_PRIM)
    r = cache.ComputeWorldBound(housing).ComputeAlignedRange()
    print("housing bbox min:", r.GetMin(), "max:", r.GetMax())
    total_min, total_max = np.full(3, np.inf), np.full(3, -np.inf)
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            rr = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            total_min = np.minimum(total_min, rr.GetMin())
            total_max = np.maximum(total_max, rr.GetMax())
    print("stage bbox min:", total_min, "max:", total_max)
    lights = [p.GetName() for p in stage.Traverse()
              if p.GetTypeName() in ("DomeLight", "DistantLight", "DiskLight", "SphereLight", "RectLight")]
    print("lights in scene:", lights)
    print("meshes:", sum(1 for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)))


# ---------------------------------------------------------------------------
# Dry run (plain venv python)
# ---------------------------------------------------------------------------

def resolve_setup():
    """Everything the capture needs that does not require Isaac: rig placement,
    calibration, timeline. Returns a dict (also written to capture GT)."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(STAGE_PATH))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = cache.ComputeWorldBound(stage.GetPrimAtPath(MOVING_PRIM)).ComputeAlignedRange()
    housing_center = (np.array(r.GetMin()) + np.array(r.GetMax())) / 2
    room_min, room_max = np.full(3, np.inf), np.full(3, -np.inf)
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            rr = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            room_min = np.minimum(room_min, rr.GetMin())
            room_max = np.maximum(room_max, rr.GetMax())
    room_half = float(min(room_max[0], room_max[1]))  # walls at +/-6.28

    raw, timing, conv = load_real_rig()
    cams, scale, lift = place_rig(raw, conv, housing_center, room_half, margin=0.5)
    cal = calibrate(cams, housing_center)
    return {
        "housing_center": housing_center,
        "housing_bbox": [list(map(float, r.GetMin())), list(map(float, r.GetMax()))],
        "room_bbox": [room_min.tolist(), room_max.tolist()],
        "rig_scale": scale,
        "rig_lift_z": lift,
        "rig_convergence_real": conv.tolist(),
        "cameras": cams,
        "timing": timing,
        "calibration": cal,
    }


def cmd_dry_run(_args) -> None:
    s = resolve_setup()
    cal = s["calibration"]
    print(f"rig scale: {s['rig_scale']:.3f}, lift: {s['rig_lift_z']:.3f} m "
          f"(real convergence {np.round(s['rig_convergence_real'], 2)})")
    print(f"housing center: {np.round(s['housing_center'], 3)}")
    print(f"axis azimuth: {cal['az_deg']} deg -> {np.round(cal['axis'], 3)}")
    print(f"3D amplitude: {cal['A_m'] * 1000:.4f} mm")
    print(f"projected span: {cal['span'].min():.3f}..{cal['span'].max():.3f} px")
    for c, v in zip(s["cameras"], cal["span"]):
        c2w = c["c2w"]
        w2c = np.linalg.inv(c2w)
        pc = w2c[:3, :3] @ s["housing_center"] + w2c[:3, 3]
        u = FOCAL_PX * pc[0] / pc[2] + W / 2
        vv = FOCAL_PX * pc[1] / pc[2] + H / 2
        print(f"  {c['name']}: {v:.3f} px  C={np.round(c2w[:3, 3], 2)}  "
              f"housing_uv=({u:.0f},{vv:.0f}) depth={pc[2]:.2f} m")
    timing = s["timing"]
    n = int(timing["frame_count"])
    inst = frame_instants(timing, [0, n // 2, n - 1])
    print(f"frames: {n} @ {timing['fps']:.6f} fps; smoke instants (mid-exposure):")
    for cam, ts in inst.items():
        print(f"  {cam}: " + ", ".join(f"{t:.5f}" for t in ts))


def _make_bg_texture(path, np, H=1024, W=2048, base=(6, 7, 11), line=(28, 32, 44),
                     dot=(48, 54, 70), step=64, line_w=2):
    """Dark equirectangular grid backdrop (copied from omni_capture.py): dark for
    contrast, patterned to give the background stable features for 4DGS."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = base
    for i in range(line_w):
        img[i::step, :] = line
        img[:, i::step] = line
    ys = np.arange(0, H, step)
    xs = np.arange(0, W, step)
    for y in ys:
        for x in xs:
            img[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = dot
    write_png(path, img)


def _setup_lighting(stage, center, capture_dir, UsdLux, UsdGeom, Gf, np):
    """Dome light with generated grid texture + distant key light (the repaired
    stage ships without lights — scene lights + added prims break RTX here)."""
    scope = "/World/W11Lights"
    UsdGeom.Scope.Define(stage, scope)
    tex = str(capture_dir / "bg_dome.png")
    _make_bg_texture(tex, np)
    dome = UsdLux.DomeLight.Define(stage, f"{scope}/dome")
    dome.CreateIntensityAttr(1000.0)
    dome.CreateTextureFileAttr(tex)
    dome.CreateTextureFormatAttr("latlong")
    dist = UsdLux.DistantLight.Define(stage, f"{scope}/key")
    dist.CreateIntensityAttr(4000.0)
    dist.CreateAngleAttr(0.53)
    rx = UsdGeom.XformCommonAPI(dist.GetPrim())
    rx.SetRotate(Gf.Vec3f(-45.0, -45.0, 0.0))
    print(f"[lighting] dome grid texture + distant key (stage lights removed in --prepare)")


# ---------------------------------------------------------------------------
# Capture (Isaac Sim python)
# ---------------------------------------------------------------------------

def cmd_capture(args) -> None:
    from isaacsim import SimulationApp
    simulation_app = SimulationApp(launch_config={"headless": True})
    try:
        setup = resolve_setup()   # needs pxr — only available after SimulationApp starts
        cal = setup["calibration"]
        timing = setup["timing"]
        n_frames = int(timing["frame_count"])
        amp_m = cal["A_m"] * (EXAGGERATED_FACTOR if args.mode == "exaggerated" else 1.0)
        axis = cal["axis"]

        if args.mode == "smoke":
            frame_indices = [0, n_frames // 2, n_frames - 1]
            capture_dir = OUT_DIR / "smoke_capture"
        elif args.mode == "exaggerated":
            frame_indices = []  # handled specially: sin peak & trough
            capture_dir = OUT_DIR / "exaggerated_raw"
        else:  # full
            frame_indices = list(range(n_frames))
            capture_dir = OUT_DIR / "capture"

        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from omni.replicator.core import AnnotatorRegistry
        from pxr import Usd, UsdGeom, Gf

        print(f"[capture] opening {STAGE_PATH}")
        omni.usd.get_context().open_stage(str(STAGE_PATH))
        stage = omni.usd.get_context().get_stage()
        for _ in range(60):
            simulation_app.update()

        # TimecodesPerSecond = 1 makes timeline timecodes == seconds, so the motion
        # samples, the timeline interface, and the GT instants all agree regardless
        # of whether set_current_time() takes seconds or timecodes on this build.
        stage.SetTimeCodesPerSecond(1.0)

        # --- motion authoring: time-sampled translate on the housing prim ---
        housing = stage.GetPrimAtPath(MOVING_PRIM)
        if not housing or not housing.IsValid():
            raise RuntimeError(f"moving prim not found: {MOVING_PRIM}")
        xf = UsdGeom.Xformable(housing)
        # Keep the existing op stack (translate, rotateXYZ=0, scale=1) and author the
        # translate op with time samples. NOTE: a Matrix4d transform op's time samples
        # do NOT compose through Xformable on this usd-core/Isaac build (verified
        # 2026-11-10) — translate ops evaluate correctly.
        trans_op = None
        for o in xf.GetOrderedXformOps():
            if o.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                trans_op = o
                break
        if trans_op is None:
            trans_op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        base_t = np.array(trans_op.Get() or (0.0, 0.0, 0.0), dtype=np.float64)

        def displacement(t):
            return amp_m * math.sin(2.0 * math.pi * F0_HZ * t) * axis

        def author(t):
            d = base_t + displacement(t)
            trans_op.Set(Gf.Vec3d(float(d[0]), float(d[1]), float(d[2])), t)

        # collect every instant we will render at
        jobs = []  # (cam_name, out_frame_index, [sub-sample times])
        if args.mode == "exaggerated":
            t_peak = 1.0 / (4.0 * F0_HZ)     # sin = +1
            t_trough = 3.0 / (4.0 * F0_HZ)   # sin = -1
            for c in setup["cameras"]:
                jobs.append((c["name"], 1, [t_peak]))
                jobs.append((c["name"], 2, [t_trough]))
        else:
            inst = frame_instants(timing, frame_indices)
            for c in setup["cameras"]:
                for fi, t_mid in zip(frame_indices, inst[c["name"]]):
                    subs = [t_mid + dt for dt in SUBSAMPLE_OFFSETS_S]
                    jobs.append((c["name"], fi + 1, subs))

        all_times = sorted({t for _, _, subs in jobs for t in subs})
        stage.SetStartTimeCode(min(all_times) - 1)
        stage.SetEndTimeCode(max(all_times) + 1)
        for t in all_times:
            author(t)
        print(f"[capture] authored {len(all_times)} motion samples "
              f"({amp_m * 1000:.3f} mm @ {F0_HZ:.6f} Hz, axis {np.round(axis, 3)})")

        # --- cameras ---
        cam_scope = "/World/W11Cameras"
        UsdGeom.Scope.Define(stage, cam_scope)
        v_ap = 20.955
        vfov = 2.0 * math.degrees(math.atan((H / 2.0) / FOCAL_PX))
        focal_mm = (v_ap / 2.0) / math.tan(math.radians(vfov) / 2.0)
        h_ap = v_ap * (W / H)
        cam_paths, cam_records = {}, []
        for c in setup["cameras"]:
            path = f"{cam_scope}/{c['name']}"
            cam = UsdGeom.Camera.Define(stage, path)
            cam.CreateFocalLengthAttr(float(focal_mm))
            cam.CreateVerticalApertureAttr(float(v_ap))
            cam.CreateHorizontalApertureAttr(float(h_ap))
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
            R = c["c2w"][:3, :3]
            right, up, back = R[:, 0], -R[:, 1], -R[:, 2]
            M = Gf.Matrix4d(
                float(right[0]), float(right[1]), float(right[2]), 0.0,
                float(up[0]), float(up[1]), float(up[2]), 0.0,
                float(back[0]), float(back[1]), float(back[2]), 0.0,
                float(c["c2w"][0, 3]), float(c["c2w"][1, 3]), float(c["c2w"][2, 3]), 1.0)
            cxf = UsdGeom.Xformable(cam.GetPrim())
            cxf.ClearXformOpOrder()
            cxf.AddTransformOp().Set(M)
            cam_paths[c["name"]] = path
            cam_records.append({"folder": c["name"], "c2w": [float(v) for v in c["c2w"].flatten()]})

        # --- semantics: tag every mesh with its prim name so instance segmentation
        # yields per-prim ids (housing GT membership = the 5 mesh_* prims) ---
        import importlib

        def _tag(prim, label):
            for modname in ("isaacsim.core.utils.semantics", "omni.isaac.core.utils.semantics"):
                try:
                    m = importlib.import_module(modname)
                    m.add_update_semantics(prim, semantic_label=label, type_label="class")
                    return
                except Exception:
                    pass
            from pxr import UsdSemantics, Vt
            UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr(Vt.TokenArray([label]))

        n_tagged = 0
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                _tag(prim, prim.GetName())
                n_tagged += 1
        print(f"[semantics] tagged {n_tagged} meshes")

        # --- lighting (repaired stage has no lights; RTX here blackens frames when
        # scene lights coexist with added prims — see cmd_prepare) ---
        from pxr import UsdLux
        capture_dir.mkdir(parents=True, exist_ok=True)
        _setup_lighting(stage, setup["housing_center"], capture_dir, UsdLux, UsdGeom, Gf, np)

        # --- GT sidecars ---
        with open(capture_dir / "cameras_gt.json", "w", encoding="utf-8") as f:
            json.dump({"intrinsics": {"width": W, "height": H, "focal_px": FOCAL_PX,
                                      "cx": W / 2, "cy": H / 2},
                       "up_axis": "Z", "meters_per_unit": 1.0,
                       "rig_scale": setup["rig_scale"],
                       "cameras": cam_records}, f, indent=2)
        gt = {
            "scene": "w11_s1_v4",
            "generator": "scripts/w11_s1_v4_capture.py",
            "moving_prim": MOVING_PRIM,
            "housing_bbox": setup["housing_bbox"],
            "housing_center": setup["housing_center"].tolist(),
            "frequency_hz": F0_HZ,
            "amplitude_3d_m": float(cal["A_m"]),
            "amplitude_3d_mm": float(cal["A_m"] * 1000),
            "axis": [float(v) for v in axis],
            "axis_azimuth_deg": cal["az_deg"],
            "phase_deg": 0.0,
            "rig_scale": setup["rig_scale"],
            "rig_lift_z": setup["rig_lift_z"],
            "per_camera_projected_amplitudes_px": {
                c["name"]: float(v) for c, v in zip(setup["cameras"], cal["span"])},
            "exposure_s": EXPOSURE_S,
            "subsample_offsets_s": SUBSAMPLE_OFFSETS_S,
            "timing_source": "data/multipleview/lego_turbine_base/offsets.json",
            "fps": timing["fps"],
            "frame_count": n_frames,
            "injected_offsets_s": timing["offsets_s"],
        }
        with open(capture_dir / "gt_motion_info.json", "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=2)
        # offsets.json: real table + synthetic provenance (T32 schema preserved)
        off = json.loads(json.dumps(timing))
        off["scene"] = "w11_s1_v4"
        off["provenance"] = {"method": "synthetic_ground_truth_injection",
                             "source": "scripts/w11_s1_v4_capture.py",
                             "timing_copied_from": "data/multipleview/lego_turbine_base/offsets.json"}
        with open(capture_dir / "offsets.json", "w", encoding="utf-8") as f:
            json.dump(off, f, indent=2)

        # --- render ---
        rep.orchestrator.set_capture_on_play(False)
        timeline = omni.timeline.get_timeline_interface()
        rt_subframes = int(args.rt_subframes or (128 if args.mode == "exaggerated" else RT_SUBFRAMES))
        by_cam = {}
        for name, fi, subs in jobs:
            by_cam.setdefault(name, []).append((fi, subs))
        total = sum(len(subs) for entries in by_cam.values() for _, subs in entries)
        done = 0
        write_status(capture_dir, {"scene_name": "w11_s1_v4", "status": "rendering",
                                   "mode": args.mode, "updated_at": time.time()})

        for name in sorted(by_cam):
            rp = rep.create.render_product(cam_paths[name], (W, H), name=name)
            # NOTE: rep.Annotator.get(name, rp) hard-kills the Kit process on Isaac
            # Sim 6.0 (no traceback); the registry + explicit attach works.
            rgb_anno = AnnotatorRegistry.get_annotator("rgb")
            rgb_anno.attach([rp])
            seg_anno = AnnotatorRegistry.get_annotator("instance_segmentation")
            seg_anno.attach([rp])
            cam_dir = capture_dir / name
            cam_dir.mkdir(parents=True, exist_ok=True)
            for fi, subs in sorted(by_cam[name]):
                acc = None
                for t in subs:
                    timeline.set_current_time(float(t))
                    rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0,
                                          pause_timeline=True)
                    img = rgb_anno.get_data()[:, :, :3].astype(np.float32)
                    acc = img if acc is None else acc + img
                    done += 1
                    if done % 25 == 0 or done == total:
                        print(f"[capture] {name} frame {fi}: {done}/{total} sub-samples",
                              flush=True)
                        write_status(capture_dir, {
                            "scene_name": "w11_s1_v4", "status": "rendering", "mode": args.mode,
                            "camera": name, "frame": fi,
                            "progress_pct": round(100.0 * done / total, 1),
                            "updated_at": time.time()})
                avg = np.clip(acc / len(subs), 0, 255).astype(np.uint8)
                write_png(cam_dir / f"frame_{fi:05d}.png", avg)
                seg = seg_anno.get_data()
                seg_data = seg["data"] if isinstance(seg, dict) else seg
                np.save(cam_dir / f"frame_{fi:05d}_instseg.npy", np.asarray(seg_data))
                if isinstance(seg, dict) and "info" in seg:
                    with open(cam_dir / f"frame_{fi:05d}_instseg_info.json", "w", encoding="utf-8") as f:
                        json.dump({str(k): v for k, v in seg["info"].items()}, f, indent=2,
                                  default=str)
            try:
                rp.destroy()
            except Exception:
                pass
            simulation_app.update()

        write_status(capture_dir, {"scene_name": "w11_s1_v4", "status": "completed",
                                   "mode": args.mode, "updated_at": time.time()})
        print(f"[capture] done -> {capture_dir}", flush=True)
    finally:
        simulation_app.close()


# ---------------------------------------------------------------------------
# QA bundle (plain venv python, needs cv2)
# ---------------------------------------------------------------------------

def cmd_qa(_args) -> None:
    import cv2
    smoke = OUT_DIR / "smoke_capture"
    exag = OUT_DIR / "exaggerated_raw"
    if not smoke.exists():
        raise SystemExit("smoke_capture/ not found — run --mode smoke first")

    gt = json.loads((smoke / "gt_motion_info.json").read_text())
    cams = sorted(json.loads((smoke / "cameras_gt.json").read_text())["cameras"],
                  key=lambda c: c["folder"])
    timing = gt
    n = int(gt["frame_count"])
    mid = n // 2 + 1
    phases = [1, mid, n]  # 1-based frame numbers written by the smoke pass

    # housing pixel coverage from instance seg: the 5 split meshes (mesh_* under
    # MovingHousing) carry the GT membership; the info json maps id -> label
    def housing_mask(cam, frame):
        seg = np.load(smoke / cam / f"frame_{frame:05d}_instseg.npy")
        info_p = smoke / cam / f"frame_{frame:05d}_instseg_info.json"
        ids = []
        if info_p.exists():
            info = json.loads(info_p.read_text(encoding="utf-8"))
            labels = info.get("idToLabels", info)
            for k, v in labels.items():
                name = v.get("class") if isinstance(v, dict) else v
                if "/MovingHousing/mesh_" in str(name):
                    ids.append(int(k))
        if not ids:
            ids, counts = np.unique(seg[seg > 0], return_counts=True)
            ids = [int(ids[np.argmax(counts)])] if len(ids) else []
        mask = np.isin(seg, ids)
        return mask, int(mask.sum())

    # --- contact sheet: 10 cams x 3 phases ---
    tiles = []
    for c in cams:
        row = []
        for ph in phases:
            img = cv2.imread(str(smoke / c["folder"] / f"frame_{ph:05d}.png"))
            row.append(cv2.resize(img, (640, 360)))
            cv2.putText(row[-1], f'{c["folder"]} f{ph}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(np.hstack(row))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_DIR / "contact_sheet.png"), np.vstack(tiles))

    # --- closeups: crop around projected housing bbox ---
    (OUT_DIR / "closeups").mkdir(exist_ok=True)
    hcen = np.array(gt["housing_center"])
    hb = gt["housing_bbox"]
    K = np.array([[FOCAL_PX, 0, W / 2], [0, FOCAL_PX, H / 2], [0, 0, 1]])
    coverage = {}
    for c in cams:
        c2w = np.array(c["c2w"]).reshape(4, 4)
        w2c = np.linalg.inv(c2w)
        corners = np.array([[x, y, z] for x in (hb[0][0], hb[1][0])
                            for y in (hb[0][1], hb[1][1]) for z in (hb[0][2], hb[1][2])])
        pts = (w2c[:3, :3] @ corners.T).T + w2c[:3, 3]
        pts = pts[pts[:, 2] > 0.1]
        hom = np.stack([pts[:, 0] / pts[:, 2], pts[:, 1] / pts[:, 2],
                        np.ones(len(pts))], axis=0)
        uv = (K @ hom).T[:, :2]
        x0, y0 = np.maximum(uv.min(0) - 60, 0).astype(int)
        x1, y1 = np.minimum(uv.max(0) + 60, [W, H]).astype(int)
        img = cv2.imread(str(smoke / c["folder"] / f"frame_{mid:05d}.png"))
        crop = img[y0:y1, x0:x1]
        scale = 480 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        cv2.imwrite(str(OUT_DIR / "closeups" / f'{c["folder"]}.png'), crop)
        _, cov = housing_mask(c["folder"], mid)
        coverage[c["folder"]] = cov

    # --- exaggerated diffs ---
    (OUT_DIR / "exaggerated").mkdir(exist_ok=True)
    if exag.exists():
        for c in cams:
            a = cv2.imread(str(exag / c["folder"] / "frame_00001.png"))
            b = cv2.imread(str(exag / c["folder"] / "frame_00002.png"))
            diff = cv2.absdiff(a, b)
            vis = cv2.applyColorMap(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_TURBO)
            combo = np.hstack([cv2.resize(a, (960, 540)), cv2.resize(vis, (960, 540))])
            cv2.imwrite(str(OUT_DIR / "exaggerated" /
                            f'{c["folder"]}_diff_phase0_vs_130_amp{int(EXAGGERATED_FACTOR)}.png'),
                        combo)

    # --- real vs synth ---
    (OUT_DIR / "real_vs_synth").mkdir(exist_ok=True)
    for c in cams:
        synth = cv2.imread(str(smoke / c["folder"] / f"frame_{mid:05d}.png"))
        real = cv2.imread(str(REAL_SCENE / c["folder"] / f"frame_{mid:05d}.jpg"))
        if real is None:
            real = cv2.imread(str(REAL_SCENE / c["folder"] / "frame_00001.jpg"))
        real = cv2.resize(real, (synth.shape[1], synth.shape[0]))
        combo = np.hstack([synth, real])
        cv2.putText(combo, "synth", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
        cv2.putText(combo, "real", (synth.shape[1] + 20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2,
                    (0, 255, 255), 3)
        cv2.imwrite(str(OUT_DIR / "real_vs_synth" / f"{c['folder']}_phase{mid}.png"), combo)

    # --- technical QA report ---
    span = gt["per_camera_projected_amplitudes_px"]
    lines = [
        "# w11_s1_v4 technical QA (smoke)",
        "",
        "Technical QA only — NOT visual acceptance. `visual_acceptance: PENDING_USER`.",
        "",
        "## Geometry",
        f"- moving prim: `{gt['moving_prim']}`, housing bbox: {gt['housing_bbox']}",
        f"- rig scale vs real lego_turbine_base layout: {gt['rig_scale']:.3f}",
        f"- intrinsics: {W}x{H}, focal {FOCAL_PX:.1f} px (real Dahua)",
        "",
        "## Motion (ground truth)",
        f"- f0 = {gt['frequency_hz']:.9f} Hz, translation only, phase 0",
        f"- 3D amplitude {gt['amplitude_3d_mm']:.4f} mm along axis {np.round(gt['axis'], 3)}",
        f"- projected per-camera amplitudes (px): "
        + ", ".join(f"{k}={v:.3f}" for k, v in sorted(span.items())),
        f"- span {min(span.values()):.3f}..{max(span.values()):.3f} px (target ~0.1-0.7)",
        "",
        "## Timing",
        f"- {gt['frame_count']} frames @ {gt['fps']:.6f} fps, offsets copied from lego_turbine_base",
        f"- exposure {EXPOSURE_S * 1000:.0f} ms mid-exposure, K={len(SUBSAMPLE_OFFSETS_S)} sub-sample averaging",
        "",
        "## Visibility (smoke mid-frame housing instance-seg pixels)",
    ]
    for k in sorted(coverage):
        lines.append(f"- {k}: {coverage[k]} px")
    (OUT_DIR / "technical_qa.md").write_text("\n".join(lines) + "\n")

    acceptance = {
        "scene_version": "w11_s1_v4",
        "visual_acceptance": "PENDING_USER",
        "full_capture": "BLOCKED",
        "conversion_training_evaluation": "BLOCKED",
        "next_gate": "Explicit ACCEPT w11_s1_v4 command from the user required before full capture or downstream training/eval",
    }
    (OUT_DIR / "acceptance.json").write_text(json.dumps(acceptance, indent=2) + "\n")
    print(f"[qa] bundle written to {OUT_DIR}")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", action="store_true", help="print USDZ stage facts (venv python)")
    ap.add_argument("--prepare", action="store_true",
                    help="repair the stage (split GeomSubsets) for RTX (venv python)")
    ap.add_argument("--sample-points", type=int, metavar="N", default=None,
                    help="sample an N-point init cloud + labels into capture/ (venv python)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print resolved rig/calibration/timeline without rendering (venv python)")
    ap.add_argument("--mode", choices=["smoke", "exaggerated", "full"],
                    help="capture mode (Isaac Sim python only)")
    ap.add_argument("--rt-subframes", type=int, default=None,
                    help="path-tracing samples per render (default: 16 smoke/full, 128 exaggerated)")
    ap.add_argument("--qa", action="store_true",
                    help="build review bundle from smoke_capture/ (venv python)")
    args = ap.parse_args()
    if args.inspect:
        cmd_inspect(args)
    elif args.prepare:
        cmd_prepare(args)
    elif args.sample_points:
        cmd_sample_points(args)
    elif args.dry_run:
        cmd_dry_run(args)
    elif args.qa:
        cmd_qa(args)
    elif args.mode:
        cmd_capture(args)
    else:
        ap.print_help()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
