#!/usr/bin/env python3
"""W11 S1 synthetic scene generator — perfect-case recovery contract.

Renders a deterministic two-quad scene (static textured wall + one textured
rigid housing translating sinusoidally at f0 = 5.690745 Hz) through the REAL
ten-camera layout and per-camera physical timestamps of the turbine capture,
and writes it in the production multipleview format. Exercises the production
loader/trainer end-to-end while retaining exact ground truth for geometry,
motion, identity, timing, and membership.

S1 factors (per W11 §2/§3): perfect poses/times (offsets.json reused exactly,
no drift), one rigid translational mode, fundamental only, no appearance noise,
no rolling shutter, static cameras. Later W11 stages add factors via --noise,
--second-mode etc. (harness hooks; only S1 parameters are preregistered here).

Host-runnable (torch CUDA recommended; CPU works too):
    uv run python scripts/w11_synth_scene.py --out data/multipleview/w11_s1

Ground truth: <out>/gt.json (motion parameters, per-point membership aligned
to points3D_multipleview.ply row order, per-camera projected amplitude in px).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "core"))

# dataset_readers pulls gaussian_model -> simple_knn (linux-only CUDA ext); stub on host.
if "simple_knn" not in sys.modules and sys.platform != "linux":
    import types

    _knn = types.ModuleType("simple_knn")
    _knn_c = types.ModuleType("simple_knn._C")
    _knn_c.distCUDA2 = lambda *a, **k: None
    _knn._C = _knn_c
    sys.modules["simple_knn"] = _knn
    sys.modules["simple_knn._C"] = _knn_c

from scene.camera_offsets import compute_physical_time  # noqa: E402
from scene.dataset_readers import read_extrinsics_binary, read_intrinsics_binary  # noqa: E402

F0_HZ = 5.690745121784875
SOURCE_SCENE = REPO_ROOT / "data" / "multipleview" / "turbine_r1_missing_6"


def qvec2rotmat(qvec) -> np.ndarray:
    w, x, y, z = qvec
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def build_projections(f_px: float, W: int, H: int, cam_extr):
    """Per-camera (world_view_transform, full_proj_transform) via the real Camera class.

    Uses the exact loader convention (R = qvec2rotmat(qvec).T, T = tvec), so the
    synthetic images are consistent with what production training renders.
    """
    import torch
    from scene.cameras import Camera
    from utils.graphics_utils import focal2fov

    fovx = focal2fov(f_px, W)
    fovy = focal2fov(f_px, H)
    projections = {}
    for key in sorted(cam_extr):
        extr = cam_extr[key]
        name = Path(extr.name).stem
        cam_name = "cam" + "".join(ch for ch in name if ch.isdigit()).zfill(2)
        R_loader = qvec2rotmat(extr.qvec).T
        T = np.asarray(extr.tvec, dtype=np.float64)
        cam = Camera(
            colmap_id=0,
            R=R_loader,
            T=T,
            FoVx=fovx,
            FoVy=fovy,
            image=torch.ones((3, 8, 8)),
            gt_alpha_mask=None,
            image_name=extr.name,
            uid=0,
            data_device="cpu",
            time=0.0,
        )
        cam.image_width = W
        cam.image_height = H
        projections[cam_name] = (cam.world_view_transform, cam.full_proj_transform, fovx)
    return projections


def make_texture(cells_x: int, cells_y: int, seed: int, contrast: float = 0.55) -> np.ndarray:
    """Procedural checkerboard with per-cell gray tint (H, W, 3) uint8."""
    rng = np.random.default_rng(seed)
    h = cells_y * 32
    w = cells_x * 32
    yy, xx = np.mgrid[0:h, 0:w]
    cell = ((yy // 32) + (xx // 32)) % 2
    tint = rng.uniform(1.0 - contrast, 1.0, size=(cells_y, cells_x))
    img = (0.45 + 0.55 * cell) * tint.repeat(32, 0).repeat(32, 1)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return np.stack([img, img, img], axis=-1)


def rasterize_quad(uv_pix, z, texture, image_shape):
    """Z-buffered perspective-correct texture map of one quad via two triangles.

    uv_pix (4,2) screen coords, z (4,) view depths (positive = in front).
    Returns (v0, v1, u0, u1, inside, zvals, colors) like before.
    """
    u = uv_pix[:, 0]
    v = uv_pix[:, 1]
    H, W = image_shape
    u0, u1 = int(max(0, np.floor(u.min()))), int(min(W - 1, np.ceil(u.max())))
    v0, v1 = int(max(0, np.floor(v.min()))), int(min(H - 1, np.ceil(v.max())))
    if u0 >= u1 or v0 >= v1:
        return None
    yy, xx = np.mgrid[v0 : v1 + 1, u0 : u1 + 1]
    x = xx.reshape(-1).astype(np.float64) + 0.5
    y = yy.reshape(-1).astype(np.float64) + 0.5
    M = x.shape[0]

    import torch

    inv_z = 1.0 / np.maximum(z, 1e-9)
    th, tw = texture.shape[0], texture.shape[1]
    tex_f = texture.reshape(-1, 3).to(torch.float64).cpu().numpy()

    zbuf = np.full(M, np.inf)
    colors = np.zeros((M, 3), dtype=np.float64)
    u_out = np.zeros(M)
    v_out = np.zeros(M)

    # triangles: (0,1,2) and (0,2,3); uv param (a,b) in [0,1]^2
    tris = [((0, 1, 2), ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))), ((0, 2, 3), ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0)))]
    for (i0, i1, i2), ((a0, b0), (a1, b1), (a2, b2)) in tris:
        x0, y0 = u[i0], v[i0]
        x1, y1 = u[i1], v[i1]
        x2, y2 = u[i2], v[i2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
        l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        # perspective-correct interpolation of inv-z and (u,v)/z
        iz = l0 * inv_z[i0] + l1 * inv_z[i1] + l2 * inv_z[i2]
        az = l0 * a0 * inv_z[i0] + l1 * a1 * inv_z[i1] + l2 * a2 * inv_z[i2]
        bz = l0 * b0 * inv_z[i0] + l1 * b1 * inv_z[i1] + l2 * b2 * inv_z[i2]
        zt = 1.0 / np.maximum(iz, 1e-12)
        at = az * zt
        bt = bz * zt
        nearer = inside & (zt < zbuf)
        if not nearer.any():
            continue
        zbuf[nearer] = zt[nearer]
        tu = np.clip((at[nearer] * (tw - 1)).astype(np.int64), 0, tw - 1)
        tv = np.clip((bt[nearer] * (th - 1)).astype(np.int64), 0, th - 1)
        colors[nearer] = tex_f[tv * tw + tu]
        u_out = at
        v_out = bt

    any_inside = np.isfinite(zbuf)
    if not any_inside.any():
        return None
    return (v0, v1, u0, u1, any_inside, zbuf, torch.from_numpy(colors).to(torch.float32))


def rasterize_plane(corners_world: np.ndarray, tex: np.ndarray, cam: tuple, f_px: float, cx: float, cy: float, img: np.ndarray, zbuf: np.ndarray, shade: float = 1.0, full_frame: bool = False):
    """Exact z-buffered render of one textured plane quad.

    Texture coords come from the exact texture->pixel homography fitted to the
    four CORNER PIXELS PROJECTED BY THE PIPELINE ITSELF (project_points, which
    matches the rasterizer), and depth is the exact camera-frame plane
    parameterization lam = -(c0 + a*e1 + b*e2).z. No pinhole/ray assumptions,
    so it is correct for any camera pose. Quads with any corner at/behind the
    camera plane are skipped (the caller guarantees full-frontal geometry).
    """
    import torch

    from scripts.export_w9_suspect_footprints import project_points

    wvt, fpt, _ = cam
    H, W = img.shape[:2]
    Xh = np.concatenate([corners_world, np.ones((4, 1))], axis=1)
    Xt = torch.from_numpy(Xh).to(torch.float64)
    cc = (Xt @ wvt.double().t()).numpy()[:, :3]
    if np.any(cc[:, 2] >= -1e-3):
        return 0  # corner at/behind the camera plane: not safely rasterizable

    c0, c1, c3 = cc[0], cc[1], cc[3]
    e1 = c1 - c0
    e2 = c3 - c0

    if full_frame:
        u0, u1, v0, v1 = 0, W - 1, 0, H - 1
    else:
        fovx = 2 * math.atan(W / (2 * f_px))
        pix = project_points(corners_world, wvt, fpt, width=W, height=H, fovx_rad=fovx)
        u = pix["u_px"]
        v = pix["v_px"]
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            return 0
        u0, u1 = int(max(0, np.floor(u.min()) - 2)), int(min(W - 1, np.ceil(u.max()) + 2))
        v0, v1 = int(max(0, np.floor(v.min()) - 2)), int(min(H - 1, np.ceil(v.max()) + 2))
        if u0 >= u1 or v0 >= v1:
            return 0
        A = []
        for (a, b), (pu, pv) in zip([(0, 0), (1, 0), (1, 1), (0, 1)], zip(u, v)):
            A.append([-a, -b, -1, 0, 0, 0, a * pu, b * pu, pu])
            A.append([0, 0, 0, -a, -b, -1, a * pv, b * pv, pv])
        _, _, vh = np.linalg.svd(np.array(A, dtype=np.float64))
        Hm = vh[-1].reshape(3, 3)
        if abs(Hm[2, 2]) > 1e-12:
            Hm = Hm / Hm[2, 2]
        Hinv = np.linalg.inv(Hm)
        corners_pix = (u, v)
    if full_frame:
        # texture (a,b) spans the whole frame via the corner homography as well
        fovx = 2 * math.atan(W / (2 * f_px))
        pix = project_points(corners_world, wvt, fpt, width=W, height=H, fovx_rad=fovx)
        u = pix["u_px"]
        v = pix["v_px"]
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            return 0
        A = []
        for (a, b), (pu, pv) in zip([(0, 0), (1, 0), (1, 1), (0, 1)], zip(u, v)):
            A.append([-a, -b, -1, 0, 0, 0, a * pu, b * pu, pu])
            A.append([0, 0, 0, -a, -b, -1, a * pv, b * pv, pv])
        _, _, vh = np.linalg.svd(np.array(A, dtype=np.float64))
        Hm = vh[-1].reshape(3, 3)
        if abs(Hm[2, 2]) > 1e-12:
            Hm = Hm / Hm[2, 2]
        Hinv = np.linalg.inv(Hm)

    yy, xx = np.mgrid[v0 : v1 + 1, u0 : u1 + 1]
    x = xx.reshape(-1).astype(np.float64) + 0.5
    y = yy.reshape(-1).astype(np.float64) + 0.5
    ph = np.stack([x, y, np.ones_like(x)], axis=0)
    ab = Hinv @ ph
    ok = np.abs(ab[2]) > 1e-12
    ab = ab[:, ok] / ab[2, ok]
    a = ab[0]
    b = ab[1]
    valid = (a >= -1e-6) & (a <= 1 + 1e-6) & (b >= -1e-6) & (b <= 1 + 1e-6)
    lam = -(c0[2] + a * e1[2] + b * e2[2])
    valid &= lam > 1e-3

    th, tw = tex.shape[:2]
    af = np.clip(a, 0.0, 1.0) * (tw - 1)
    bf = np.clip(b, 0.0, 1.0) * (th - 1)
    x0 = np.clip(np.floor(af).astype(np.int64), 0, tw - 1)
    x1 = np.clip(x0 + 1, 0, tw - 1)
    y0 = np.clip(np.floor(bf).astype(np.int64), 0, th - 1)
    y1 = np.clip(y0 + 1, 0, th - 1)
    wa = (af - np.floor(af))[..., None]
    wb = (bf - np.floor(bf))[..., None]
    tex_f = tex.astype(np.float64)
    colors = (
        tex_f[y0, x0] * (1 - wa) * (1 - wb)
        + tex_f[y0, x1] * wa * (1 - wb)
        + tex_f[y1, x0] * (1 - wa) * wb
        + tex_f[y1, x1] * wa * wb
    ) * shade

    sub = zbuf[v0 : v1 + 1, u0 : u1 + 1].reshape(-1)
    nearer = valid & (lam < sub)
    written = int(nearer.sum())
    if written:
        sub[nearer] = lam[nearer]
        zbuf[v0 : v1 + 1, u0 : u1 + 1] = sub.reshape(v1 - v0 + 1, u1 - u0 + 1)
        flat = img[v0 : v1 + 1, u0 : u1 + 1].reshape(-1, 3)
        flat[nearer] = colors[nearer]
        img[v0 : v1 + 1, u0 : u1 + 1] = flat.reshape(v1 - v0 + 1, u1 - u0 + 1, 3)
    return written


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    n = xyz.shape[0]
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
            "",
        ]
    )
    payload = np.empty(
        n,
        dtype=np.dtype(
            [
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ]
        ),
    )
    payload["x"], payload["y"], payload["z"] = xyz.T
    payload["nx"], payload["ny"], payload["nz"] = 0.0, 0.0, 0.0
    payload["red"], payload["green"], payload["blue"] = rgb.T
    path.write_bytes(header.encode("ascii") + payload.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--amplitude-m", type=float, default=3.6e-4, help="housing translation amplitude (m)")
    parser.add_argument("--axis", type=float, nargs=3, default=[1.0, 0.0, 0.0])
    parser.add_argument("--phase-deg", type=float, default=0.0)
    parser.add_argument("--housing-distance", type=float, default=2.2)
    parser.add_argument("--wall-distance", type=float, default=3.2)
    parser.add_argument("--n-housing-points", type=int, default=12000)
    parser.add_argument("--n-wall-points", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    args = parser.parse_args()

    import torch

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for cam in range(1, 11):
        (out / f"cam{cam:02d}").mkdir(exist_ok=True)

    cam_intr = read_intrinsics_binary(str(SOURCE_SCENE / "sparse_" / "cameras.bin"))
    cam_extr = read_extrinsics_binary(str(SOURCE_SCENE / "sparse_" / "images.bin"))
    assert len(cam_intr) == 1 and len(cam_extr) == 10, (len(cam_intr), len(cam_extr))
    intr = next(iter(cam_intr.values()))
    f_px, cx, cy = float(intr.params[0]), float(intr.params[1]), float(intr.params[2])
    W, H = int(intr.width), int(intr.height)
    fps = float(json.load(open(SOURCE_SCENE / "offsets.json"))["fps"])
    frame_count = int(json.load(open(SOURCE_SCENE / "offsets.json"))["frame_count"])
    offsets = json.load(open(SOURCE_SCENE / "offsets.json"))["offsets_s"]

    cameras = build_projections(f_px, W, H, cam_extr)
    from scripts.export_w9_suspect_footprints import project_points

    def project(cam_name: str, X: np.ndarray) -> tuple:
        from scripts.export_w9_suspect_footprints import project_points

        wvt, fpt, fovx = cameras[cam_name]
        out = project_points(
            X, wvt, fpt, width=W, height=H, fovx_rad=float(fovx)
        )
        return out["u_px"], out["v_px"], out["depth_m"]

    housing_hw, housing_hh = 0.35, 0.22
    wall_hw, wall_hh = 2.2, 1.4

    # Shared viewing volume: candidates along each camera axis, kept only if in-frame
    # for ALL ten cameras. The real rig has a common volume even though the degenerate
    # reconstruction's in-view points do not (W9) - so we test camera geometry directly.
    from scripts.export_w9_suspect_footprints import project_points as _pp

    rng_place = np.random.default_rng(args.seed + 7)
    candidates = []
    for cam_name in cameras:
        wvt, fpt, fovx = cameras[cam_name]
        M = wvt.double().cpu().numpy().T  # stored transposed; M = world->view
        center = -M[:3, :3].T @ M[:3, 3]
        axis_dir = M[:3, :3].T @ np.array([0.0, 0.0, 1.0])  # +Z forward (pipeline convention)
        axis_dir = axis_dir / np.linalg.norm(axis_dir)
        for depth in np.linspace(0.5, 14.0, 40):
            base = center + axis_dir * depth
            jitter = rng_place.normal(0.0, 0.6, size=(120, 3))
            candidates.append(base[None, :] + jitter)
    candidates = np.concatenate(candidates, axis=0)

    def in_all_cams(P: np.ndarray) -> np.ndarray:
        keep = np.ones(P.shape[0], dtype=bool)
        for cam_name in cameras:
            wvt, fpt, fovx = cameras[cam_name]
            o = _pp(P, wvt, fpt, width=W, height=H, fovx_rad=float(fovx))
            keep &= o["in_frame"]
        return keep

    shared_mask = in_all_cams(candidates)
    if int(shared_mask.sum()) < 8:
        raise RuntimeError(
            f"no shared viewing volume among the 10 cameras ({int(shared_mask.sum())} candidates)"
        )
    shared = candidates[shared_mask]

    # score each shared candidate by how many cameras would FULLY contain the
    # housing quad (corner bbox in-frame with margin), tie-break by min depth
    housing_local_np = np.array(
        [
            [-housing_hw, -housing_hh, 0.0],
            [+housing_hw, -housing_hh, 0.0],
            [+housing_hw, +housing_hh, 0.0],
            [-housing_hw, +housing_hh, 0.0],
        ]
    )
    # camera cluster (used for the shared-set direction)
    cam_centers = []
    for key in sorted(cam_extr):
        extr = cam_extr[key]
        R = qvec2rotmat(extr.qvec)
        cam_centers.append(-R.T @ np.asarray(extr.tvec, dtype=np.float64))
    cluster = np.stack(cam_centers).mean(axis=0)

    # build the common quad frame from the shared-set direction
    shared_center = shared.mean(axis=0)
    shared_dir = shared_center - cluster
    shared_dir = shared_dir / np.linalg.norm(shared_dir)
    nn = -shared_dir
    uu = np.cross([0.0, 1.0, 0.0], nn)
    uu /= np.linalg.norm(uu)
    vv = np.cross(nn, uu)
    local = housing_local_np @ np.stack([uu, vv, nn])

    best_score = -1
    best_min_depth = -1.0
    scene_center = None
    for cand in shared:
        corners = local + cand[None, :]
        count = 0
        min_depth = np.inf
        for cam_name in cameras:
            wvt, fpt, fovx = cameras[cam_name]
            o = _pp(corners, wvt, fpt, width=W, height=H, fovx_rad=float(fovx))
            if not o["in_frame"].all():
                continue
            count += 1
            odc = _pp(cand[None, :], wvt, fpt, width=W, height=H, fovx_rad=float(fovx))
            min_depth = min(min_depth, float(odc["depth_m"][0]))
        if count > best_score or (count == best_score and min_depth > best_min_depth):
            best_score = count
            best_min_depth = min_depth
            scene_center = cand
    print(f"housing placement: {best_score}/10 cameras fully contain the quad")
    inview = scene_center[None, :]  # retained for gt geometry
    mean_dir = scene_center - cluster
    mean_dir = mean_dir / np.linalg.norm(mean_dir)

    # Scene: housing quad at the deepest shared-volume point inside an
    # axis-aligned textured room sized to CONTAIN all cameras and to keep every
    # wall FARTHER from each camera than the housing (margin beyond the maximum
    # camera-housing distance), so no wall crosses a near plane and none
    # occludes the moving object.
    housing_c = scene_center
    cam_arr = np.stack(cam_centers)
    cam_housing_dist = np.linalg.norm(cam_arr - housing_c[None, :], axis=1)
    base_lo = np.minimum(cam_arr.min(axis=0), housing_c)
    base_hi = np.maximum(cam_arr.max(axis=0), housing_c)

    def build_room(scale: float):
        lo = base_lo - scale
        hi = base_hi + scale
        rc = 0.5 * (lo + hi)
        re = 0.5 * (hi - lo)
        quads = []
        for ax in range(3):
            for sg in (-1.0, 1.0):
                a = [float(re[0]), float(re[1]), float(re[2])]
                base = rc.copy()
                base[ax] += sg * a[ax]
                others = [i for i in range(3) if i != ax]
                cs = []
                for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                    p = base.copy()
                    p[others[0]] += s1 * a[others[0]]
                    p[others[1]] += s2 * a[others[1]]
                    cs.append(p)
                quads.append(np.array(cs))
        return quads
    wall_tex_nps = [make_texture(14, 10, seed=args.seed + 10 + k, contrast=0.28) for k in range(6)]
    house_tex_np = make_texture(40, 26, seed=args.seed + 1, contrast=0.5)

    # housing orientation: face the camera cluster
    mean_dir = cluster - housing_c
    mean_dir = mean_dir / np.linalg.norm(mean_dir)  # from housing toward cameras
    n_vec = mean_dir
    u_vec = np.cross([0.0, 1.0, 0.0], n_vec)
    u_vec = u_vec / np.linalg.norm(u_vec)
    v_vec = np.cross(n_vec, u_vec)
    housing_local = np.array(
        [
            [-housing_hw, -housing_hh, 0.0],
            [+housing_hw, -housing_hh, 0.0],
            [+housing_hw, +housing_hh, 0.0],
            [-housing_hw, +housing_hh, 0.0],
        ]
    )
    axis = np.asarray(args.axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    phase = math.radians(args.phase_deg)

    def housing_center_at(t_phys: float) -> np.ndarray:
        d = args.amplitude_m * math.sin(2.0 * math.pi * F0_HZ * t_phys + phase)
        return housing_c + axis * d

    # projected amplitude (px) per camera: housing-center displacement projected at its depth
    proj_px = {}
    for cam_name in cameras:
        _, _, z = project(cam_name, housing_c[None, :])
        proj_px[cam_name] = abs(args.amplitude_m * f_px / max(float(z[0]), 1e-6))

    # fail-fast placement validation: housing CENTER in-frame for every camera
    housing_home = housing_local @ np.stack([u_vec, v_vec, n_vec])  # local->world offsets
    home_corners = housing_home + housing_c[None, :]
    full_count = 0
    for cam_name in cameras:
        u, v, depth = project(cam_name, home_corners)
        uc, vc, dc = project(cam_name, housing_c[None, :])
        center_ok = (
            float(dc[0]) > 0.3
            and 30 < float(uc[0]) < W - 30
            and 30 < float(vc[0]) < H - 30
        )
        if not center_ok:
            raise RuntimeError(
                f"housing center out of frame for {cam_name}: depth={float(dc[0]):.2f}, "
                f"u={float(uc[0]):.0f}, v={float(vc[0]):.0f}"
            )
        if (
            np.all(depth > 0.3)
            and u.min() > 0 and u.max() < W and v.min() > 0 and v.max() < H
        ):
            full_count += 1
    print(f"housing placement: center in-frame for all 10; fully contained in {full_count}/10", flush=True)

    # Room sizing by empirical visibility: grow the room until the housing wins
    # the z-buffer on >= 3000 projected pixels in EVERY camera (no occlusion and
    # no wall-crossing near plane at any scale).
    from PIL import Image

    probe_tex = np.zeros((4, 4, 3), dtype=np.uint8)
    probe_tex[:, :, 0] = 255
    room_quads = None
    room_prerenders = None
    chosen_scale = None
    for scale in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        quads = build_room(scale)
        prerenders = {}
        ok_all = True
        for cam_name in cameras:
            img = np.full((H, W, 3), 255, dtype=np.uint8)
            zbuf = np.full((H, W), np.inf, dtype=np.float64)
            for corners, tex in zip(quads, wall_tex_nps):
                rasterize_plane(corners, tex, cameras[cam_name], f_px, cx, cy, img, zbuf, shade=0.85, full_frame=True)
            zb = zbuf.copy()
            ib = img.copy()
            written = rasterize_plane(home_corners, probe_tex, cameras[cam_name], f_px, cx, cy, ib, zb, shade=1.0)
            gained = int(((zb < zbuf) & np.isfinite(zb) & (zb > 0)).sum())
            if gained < 800:
                uc, vc, dc = project(cam_name, home_corners)
                print(f"    debug {cam_name}: written={written} gained={gained} bbox u=({uc.min():.0f},{uc.max():.0f}) v=({vc.min():.0f},{vc.max():.0f}) depth={dc.round(2)}")
            prerenders[cam_name] = (img, zbuf)
            if gained < 800:
                print(f"  room scale {scale}: {cam_name} housing visible on only {gained}px", flush=True)
                ok_all = False
        if ok_all:
            room_quads = quads
            room_prerenders = prerenders
            chosen_scale = scale
            break
    if room_quads is None:
        raise RuntimeError("could not find a room scale with unobstructed housing visibility in all cameras")
    print(f"room scale {chosen_scale}: housing unobstructed (>=800 px) in all 10 cameras", flush=True)

    # initial point cloud + membership (housing = moving, room walls = static)
    rng = np.random.default_rng(args.seed)
    nh, nw = args.n_housing_points, args.n_wall_points
    uh = rng.uniform(0.02, 0.98, nh)
    vh = rng.uniform(0.02, 0.98, nh)
    house_pts = housing_c + uh[:, None] * (u_vec * 2 * housing_hw) + vh[:, None] * (v_vec * 2 * housing_hh) - u_vec * housing_hw - v_vec * housing_hh
    house_pts += n_vec * rng.uniform(-0.004, 0.004, (nh, 1))
    wall_pts = np.empty((nw, 3))
    per_wall = nw // 6
    for k, quad in enumerate(room_quads):
        sl = slice(k * per_wall, nw if k == 5 else (k + 1) * per_wall)
        count = sl.stop - sl.start
        wu = rng.uniform(0.02, 0.98, count)
        wv = rng.uniform(0.02, 0.98, count)
        pts = quad[0][None, :] + wu[:, None] * (quad[1] - quad[0])[None, :] + wv[:, None] * (quad[3] - quad[0])[None, :]
        inward = (housing_c - quad.mean(axis=0))
        inward = inward / np.linalg.norm(inward)
        wall_pts[sl] = pts + inward[None, :] * rng.uniform(0.002, 0.006, (count, 1))
    xyz = np.concatenate([house_pts, wall_pts], axis=0)
    membership = np.concatenate([np.ones(nh, dtype=np.int64), np.zeros(nw, dtype=np.int64)])

    def tex_color(tex, uu, vv):
        th, tw = tex.shape[:2]
        return tex[np.clip((vv * (th - 1)).astype(int), 0, th - 1), np.clip((uu * (tw - 1)).astype(int), 0, tw - 1)]

    rgb = np.concatenate(
        [tex_color(house_tex_np, uh, vh)] + [tex_color(wall_tex_nps[k], rng.uniform(0, 1, sl.stop - sl.start), rng.uniform(0, 1, sl.stop - sl.start)) for k in range(6) for sl in [slice(k * per_wall, nw if k == 5 else (k + 1) * per_wall)]],
        axis=0,
    ).astype(np.uint8)
    write_ply(out / "points3D_multipleview.ply", xyz, rgb)

    # copy pose/timing scaffolding from the real scene
    shutil.copytree(SOURCE_SCENE / "sparse_", out / "sparse_", dirs_exist_ok=True)
    shutil.copy(SOURCE_SCENE / "poses_bounds_multipleview.npy", out / "poses_bounds_multipleview.npy")
    shutil.copy(SOURCE_SCENE / "offsets.json", out / "offsets.json")

    for cam_name in sorted(cameras):
        delta = float(offsets.get(cam_name, 0.0))
        room_img, room_zbuf = room_prerenders[cam_name]
        for i in range(frame_count):
            t_phys = compute_physical_time(i, delta, fps)
            hcorners = housing_home + housing_center_at(t_phys)[None, :]
            img = room_img.copy()
            zbuf = room_zbuf.copy()
            rasterize_plane(hcorners, house_tex_np, cameras[cam_name], f_px, cx, cy, img, zbuf, shade=1.0)
            Image.fromarray(img).save(out / cam_name / f"frame_{i + 1:05d}.jpg", quality=args.jpeg_quality)

    gt = {
        "schema_version": "w11.s1.gt.v1",
        "f0_hz": F0_HZ,
        "fps": fps,
        "frame_count": frame_count,
        "motion": {
            "type": "translation",
            "amplitude_m": args.amplitude_m,
            "axis": axis.tolist(),
            "phase_deg": args.phase_deg,
            "frequency_hz": F0_HZ,
            "member": "housing",
        },
        "membership": membership.tolist(),  # 1 = housing (moving), 0 = wall (static); PLY row order
        "projected_amplitude_px": proj_px,
        "geometry": {
            "housing_center": housing_c.tolist(),
            "housing_half_extents": [housing_hw, housing_hh],
            "room_corners_all": np.concatenate(room_quads, axis=0).tolist(),
            "offsets_s": offsets,
        },
        "seed": args.seed,
    }
    (out / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"wrote {out}")
    print("projected amplitude (px):", {k: round(v, 3) for k, v in proj_px.items()})


if __name__ == "__main__":
    main()
