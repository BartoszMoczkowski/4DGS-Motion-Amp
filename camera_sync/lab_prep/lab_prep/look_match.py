"""Multi-camera 3D look matching anchored to reference cameras (cam08-cam10).

Provides two established cinema/vision color-transfer methods, both baking into a
fast 33x33x33 3D LUT (trilinear lookup + standard Adobe .cube export):

1. `mkl_tone`: Monotonic PCHIP luminance tone-curve matching (lifts crushed shadows
   without clipping highlights) + Monge-Kantorovich Linear (MKL) 3x3 optimal-transport
   color alignment in LAB space (neutralizes blue tint and matches saturation).
2. `idt_3dlut`: Pitié Iterative Distribution Transfer (3D Sliced Optimal Transport),
   iteratively matching 1D CDFs along orthogonal 3D projections to align full
   nonlinear tone, saturation, and white balance in one smooth 3D LUT.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import sqrtm
from scipy.ndimage import gaussian_filter


@dataclass
class Lut3D:
    """3D RGB color lookup table (indexed in [R, G, B] order, values in [0, 1])."""

    size: int
    table: np.ndarray  # shape (size, size, size, 3), float32 in [0, 1]
    _pil_filter: object | None = None
    _is_identity: bool | None = None

    @classmethod
    def identity(cls, size: int = 33) -> "Lut3D":
        axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
        r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
        table = np.stack([r, g, b], axis=-1)
        return cls(size=size, table=table, _is_identity=True)

    def blend_with_identity(self, strength: float) -> "Lut3D":
        s = float(np.clip(strength, 0.0, 1.0))
        if s >= 0.999:
            return self
        ident = self.identity(self.size).table
        return Lut3D(size=self.size, table=(s * self.table + (1.0 - s) * ident).astype(np.float32))

    def apply_bgr(self, img_bgr: np.ndarray) -> np.ndarray:
        """Fast C-accelerated trilinear 3D LUT lookup on uint8 BGR image via Pillow Color3DLUT."""
        if self._is_identity is None:
            self._is_identity = bool(np.allclose(self.table, self.identity(self.size).table, atol=1e-4))
        if self._is_identity:
            return img_bgr.copy()

        from PIL import Image, ImageFilter

        if self._pil_filter is None:
            # Pillow Color3DLUT expects R varying fastest, then G, then B -> transpose (2, 1, 0, 3)
            pil_table = np.transpose(self.table, (2, 1, 0, 3)).reshape(-1, 3)
            self._pil_filter = ImageFilter.Color3DLUT(self.size, pil_table.tolist())

        out_rgb = np.asarray(Image.fromarray(img_bgr[:, :, ::-1]).filter(self._pil_filter))
        return out_rgb[:, :, ::-1].copy()

    def save_cube(self, path: str | Path, title: str = "lab_prep") -> None:
        """Save in standard Adobe .cube 3D LUT format (B fastest, then G, then R)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f'TITLE "{title}"',
            f"LUT_3D_SIZE {self.size}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
        ]
        # Standard .cube order: R varies fastest, then G, then B
        for bi in range(self.size):
            for gi in range(self.size):
                for ri in range(self.size):
                    r, g, b = self.table[ri, gi, bi]
                    lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    @classmethod
    def load_cube(cls, path: str | Path) -> "Lut3D":
        size = None
        vals: list[list[float]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("LUT_3D_SIZE"):
                    size = int(s.split()[1])
                elif s.startswith(("TITLE", "DOMAIN_")):
                    continue
                else:
                    parts = s.split()
                    if len(parts) == 3:
                        vals.append([float(parts[0]), float(parts[1]), float(parts[2])])
        if size is None or len(vals) != size ** 3:
            raise ValueError(f"Invalid .cube LUT file: {path}")
        arr = np.array(vals, dtype=np.float32).reshape(size, size, size, 3)
        # Convert from (B, G, R, 3) file order to internal (R, G, B, 3)
        table = np.transpose(arr, (2, 1, 0, 3)).copy()
        return cls(size=size, table=table)


def apply_chroma_denoise(img_bgr: np.ndarray, sigma_color: float = 18.0, sigma_space: float = 9.0) -> np.ndarray:
    """Light chroma-only bilateral filter in LAB (preserves 100% of luminance edge sharpness)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    a_f = cv2.bilateralFilter(a_ch, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    b_f = cv2.bilateralFilter(b_ch, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return cv2.cvtColor(cv2.merge([l_ch, a_f, b_f]), cv2.COLOR_LAB2BGR)


def _sample_rgb_pixels(images_bgr: list[np.ndarray], n_samples: int = 40000, seed: int = 42) -> np.ndarray:
    """Uniformly sample float32 RGB pixels in [0, 1] from one or more BGR images."""
    rng = np.random.default_rng(seed)
    per_img = max(1000, n_samples // len(images_bgr))
    chunks = []
    for im in images_bgr:
        h, w = im.shape[:2]
        if w > 640:
            nh = int(round(h * 640 / w))
            im = cv2.resize(im, (640, nh), interpolation=cv2.INTER_AREA)
        flat = im[:, :, ::-1].reshape(-1, 3)
        idx = rng.choice(len(flat), size=min(per_img, len(flat)), replace=False)
        chunks.append(flat[idx].astype(np.float32) / 255.0)
    return np.concatenate(chunks, axis=0)


def _mkl_matrix(cov_src: np.ndarray, cov_tgt: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Compute Monge-Kantorovich Linear optimal transport matrix T:
        T = A^{-1/2} (A^{1/2} B A^{1/2})^{1/2} A^{-1/2}
    """
    eps = np.eye(cov_src.shape[0], dtype=np.float64) * reg
    A = cov_src.astype(np.float64) + eps
    B = cov_tgt.astype(np.float64) + eps
    A_sqrt = np.real(sqrtm(A))
    A_inv_sqrt = np.linalg.inv(A_sqrt)
    M = A_sqrt @ B @ A_sqrt
    M_sqrt = np.real(sqrtm(M))
    return (A_inv_sqrt @ M_sqrt @ A_inv_sqrt).astype(np.float64)


def fit_mkl_tone_lut(
    src_bgr: np.ndarray,
    target_bgrs: list[np.ndarray],
    lut_size: int = 33,
    strength: float = 1.0,
    seed: int = 42,
) -> Lut3D:
    """Fit monotonic PCHIP luminance tone curve + MKL 3x3 LAB covariance alignment as a 3D LUT."""
    src_rgb = _sample_rgb_pixels([src_bgr], n_samples=45000, seed=seed)
    tgt_rgb = _sample_rgb_pixels(target_bgrs, n_samples=45000, seed=seed + 1)

    # Convert sampled pixels to OpenCV float LAB: L in [0, 100], a,b in [-127, 127]
    src_lab = cv2.cvtColor(src_rgb[None, ...], cv2.COLOR_RGB2LAB)[0].astype(np.float64)
    tgt_lab = cv2.cvtColor(tgt_rgb[None, ...], cv2.COLOR_RGB2LAB)[0].astype(np.float64)

    # 1. Monotonic smooth L* tone curve via PCHIP on quantile knots
    qs = np.array([0.0, 2.0, 5.0, 15.0, 30.0, 50.0, 70.0, 85.0, 95.0, 99.0, 100.0])
    s_knots = np.percentile(src_lab[:, 0], qs)
    t_knots = np.percentile(tgt_lab[:, 0], qs)
    # Pin endpoints (0 -> 0, 100 -> 100) and enforce strictly increasing x knots
    s_knots[0], t_knots[0] = 0.0, 0.0
    s_knots[-1], t_knots[-1] = 100.0, 100.0
    for i in range(1, len(s_knots)):
        if s_knots[i] <= s_knots[i - 1] + 0.25:
            s_knots[i] = min(100.0, s_knots[i - 1] + 0.25)
    # Deduplicate any saturated tail knots
    uniq_x, uniq_idx = np.unique(s_knots, return_index=True)
    uniq_y = np.maximum.accumulate(t_knots[uniq_idx])
    tone_fn = PchipInterpolator(uniq_x, uniq_y, extrapolate=True)

    # Apply tone curve to src_lab L* first, then fit MKL 2x2 chroma (a, b) transport
    # (separating L tone curve from a/b MKL prevents luminance shifts from twisting hue!)
    src_ab = src_lab[:, 1:3]
    tgt_ab = tgt_lab[:, 1:3]
    mu_s = src_ab.mean(axis=0)
    mu_t = tgt_ab.mean(axis=0)
    cov_s = np.cov(src_ab, rowvar=False)
    cov_t = np.cov(tgt_ab, rowvar=False)
    T_ab = _mkl_matrix(cov_s, cov_t, reg=1.0)

    # Evaluate on the 33x33x33 RGB lattice
    ident = Lut3D.identity(lut_size)
    grid_rgb = ident.table.reshape(-1, 3)
    grid_lab = cv2.cvtColor(grid_rgb[None, ...], cv2.COLOR_RGB2LAB)[0].astype(np.float64)

    out_lab = np.empty_like(grid_lab)
    out_lab[:, 0] = np.clip(tone_fn(grid_lab[:, 0]), 0.0, 100.0)
    out_lab[:, 1:3] = (grid_lab[:, 1:3] - mu_s) @ T_ab.T + mu_t
    out_lab[:, 1:3] = np.clip(out_lab[:, 1:3], -127.0, 127.0)

    out_rgb = cv2.cvtColor(out_lab[None, ...].astype(np.float32), cv2.COLOR_LAB2RGB)[0]
    table = np.clip(out_rgb, 0.0, 1.0).reshape(lut_size, lut_size, lut_size, 3)
    return Lut3D(size=lut_size, table=table).blend_with_identity(strength)


def fit_idt_3dlut(
    src_bgr: np.ndarray,
    target_bgrs: list[np.ndarray],
    lut_size: int = 33,
    n_iters: int = 15,
    strength: float = 1.0,
    smooth_sigma: float = 0.6,
    seed: int = 42,
) -> Lut3D:
    """Pitié Iterative Distribution Transfer (3D Sliced Optimal Transport) -> 33x33x33 3D LUT."""
    rng = np.random.default_rng(seed)
    src = _sample_rgb_pixels([src_bgr], n_samples=40000, seed=seed).astype(np.float64)
    tgt = _sample_rgb_pixels(target_bgrs, n_samples=40000, seed=seed + 1).astype(np.float64)

    ident = Lut3D.identity(lut_size)
    grid = ident.table.reshape(-1, 3).astype(np.float64)

    cur_src = src.copy()
    cur_grid = grid.copy()

    q_grid = np.linspace(0.0, 100.0, 256)
    for it in range(n_iters):
        if it == 0:
            # First iteration aligns canonical R, G, B axes directly
            R = np.eye(3, dtype=np.float64)
        else:
            # Random 3x3 orthogonal rotation via QR decomposition
            Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
            R = Q

        s_proj = cur_src @ R
        t_proj = tgt @ R
        g_proj = cur_grid @ R

        s_matched = np.empty_like(s_proj)
        g_matched = np.empty_like(g_proj)
        for ax in range(3):
            sq = np.percentile(s_proj[:, ax], q_grid)
            tq = np.percentile(t_proj[:, ax], q_grid)
            # Ensure monotonic x for np.interp
            sq = np.maximum.accumulate(sq)
            s_matched[:, ax] = np.interp(s_proj[:, ax], sq, tq)
            g_matched[:, ax] = np.interp(g_proj[:, ax], sq, tq)

        # Relaxed step (0.8) improves smoothness and convergence
        step = 0.85 if it < n_iters - 1 else 1.0
        cur_src = cur_src + step * ((s_matched - s_proj) @ R.T)
        cur_grid = cur_grid + step * ((g_matched - g_proj) @ R.T)

    table = np.clip(cur_grid, 0.0, 1.0).reshape(lut_size, lut_size, lut_size, 3).astype(np.float32)
    if smooth_sigma > 0:
        for ch in range(3):
            table[..., ch] = gaussian_filter(table[..., ch], sigma=smooth_sigma, mode="nearest")
        table = np.clip(table, 0.0, 1.0)

    return Lut3D(size=lut_size, table=table).blend_with_identity(strength)


def fit_look_luts(
    ref_images: dict[str, np.ndarray],
    neutral_cams: list[str],
    method: str = "idt_3dlut",
    lut_size: int = 33,
    strength: float = 1.0,
) -> dict[str, Lut3D]:
    """Fit per-camera 3D LUTs keeping `neutral_cams` untouched and matching others to them."""
    cams = sorted(ref_images.keys())
    anchors = [c for c in neutral_cams if c in ref_images]
    if not anchors:
        anchors = [max(cams, key=lambda c: float(ref_images[c].mean()))]

    target_bgrs = [ref_images[c] for c in anchors]
    luts: dict[str, Lut3D] = {}

    for c in cams:
        if c in anchors:
            luts[c] = Lut3D.identity(lut_size)
        elif method == "mkl_tone":
            luts[c] = fit_mkl_tone_lut(ref_images[c], target_bgrs, lut_size=lut_size, strength=strength)
        elif method == "idt_3dlut":
            luts[c] = fit_idt_3dlut(ref_images[c], target_bgrs, lut_size=lut_size, strength=strength)
        else:
            raise ValueError(f"Unknown 3D look method: {method}")

    return luts
