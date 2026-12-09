"""Post-segmentation part joining and per-part amplification helpers.

Allows an over-segmented foreground (e.g. 19 multicut turbine sub-parts) to be
agglomeratively joined into a configurable ``target_n_parts`` before per-part
Eulerian motion amplification, while keeping static background (``-2``) and
floaters (``-1``) untouched.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _normalize_trajectories(
    traj_or_points: np.ndarray,
    n_gaussians: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(centroids_xyz [N, 3], disp [N, T, 3] | None)``."""
    arr = np.asarray(traj_or_points, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape != (n_gaussians, 3):
            raise ValueError(f"Expected points of shape ({n_gaussians}, 3), got {arr.shape}")
        return arr, None
    if arr.ndim == 3:
        if arr.shape[0] == n_gaussians and arr.shape[2] == 3:
            traj = arr  # [N, T, 3]
        elif arr.shape[1] == n_gaussians and arr.shape[2] == 3:
            traj = np.transpose(arr, (1, 0, 2))  # [T, N, 3] -> [N, T, 3]
        elif arr.shape[0] == n_gaussians and arr.shape[1] == 3:
            traj = np.transpose(arr, (0, 2, 1))  # [N, 3, T] -> [N, T, 3]
        else:
            raise ValueError(
                f"Cannot interpret trajectory array of shape {arr.shape} for N={n_gaussians}"
            )
        mean_pos = traj.mean(axis=1)  # [N, 3]
        disp = traj - mean_pos[:, None, :]  # [N, T, 3]
        return mean_pos, disp
    raise ValueError(f"Expected 2D points or 3D trajectories, got shape {arr.shape}")


def merge_segmentation_parts(
    labels: np.ndarray,
    traj_or_points: np.ndarray,
    target_n_parts: int | None,
    *,
    motion_weight: float = 1.0,
    spatial_weight: float = 0.25,
    linkage_method: str = "average",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Join foreground segmentation clusters (``label >= 0``) into ``target_n_parts``.

    Negative labels (``-2`` static background, ``-1`` floaters) are preserved verbatim.
    When ``target_n_parts`` is ``None``, ``<= 0``, or ``>=`` the current foreground part
    count, returns a copy of ``labels`` unchanged.

    Args:
        labels: 1D integer array of shape ``[N]``.
        traj_or_points: Gaussian trajectories ``[N, T, 3]`` (or ``[T, N, 3]`` / ``[N, 3, T]``)
            or static canonical positions ``[N, 3]``.
        target_n_parts: Desired number of foreground parts (``>= 1``), or ``None`` / ``0``
            to keep the original segmentation.
        motion_weight: Relative weight on pairwise part mean-displacement RMS distance.
        spatial_weight: Relative weight on pairwise part 3D centroid distance.
        linkage_method: SciPy hierarchical linkage method (default ``"average"``).

    Returns:
        ``(merged_labels, info)`` where ``merged_labels`` has shape ``[N]`` (``int64``)
        and ``info`` records ``initial_n_parts``, ``final_n_parts``, ``merge_map``,
        and ``part_sizes``.
    """
    lbl = np.asarray(labels, dtype=np.int64).copy()
    if lbl.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {lbl.shape}")

    fg_ids = sorted(int(c) for c in np.unique(lbl) if c >= 0)
    m_initial = len(fg_ids)

    if target_n_parts is None or int(target_n_parts) <= 0 or m_initial == 0 or int(target_n_parts) >= m_initial:
        sizes = {int(c): int(np.sum(lbl == c)) for c in fg_ids}
        return lbl, {
            "initial_n_parts": m_initial,
            "final_n_parts": m_initial,
            "target_n_parts": target_n_parts,
            "merge_map": {int(c): int(c) for c in fg_ids},
            "part_sizes": sizes,
        }

    k_target = int(target_n_parts)

    if k_target == 1:
        merged = lbl.copy()
        merged[merged >= 0] = 0
        fg_count = int(np.sum(merged == 0))
        return merged, {
            "initial_n_parts": m_initial,
            "final_n_parts": 1,
            "target_n_parts": 1,
            "merge_map": {int(c): 0 for c in fg_ids},
            "part_sizes": {0: fg_count},
        }

    centroids_xyz, disp = _normalize_trajectories(traj_or_points, len(lbl))

    part_centroids = np.zeros((m_initial, 3), dtype=np.float64)
    part_disp = np.zeros((m_initial, disp.shape[1], 3), dtype=np.float64) if disp is not None else None
    for idx, cid in enumerate(fg_ids):
        mask = lbl == cid
        part_centroids[idx] = centroids_xyz[mask].mean(axis=0)
        if part_disp is not None and disp is not None:
            part_disp[idx] = disp[mask].mean(axis=0)

    # Condensed pairwise distance vector (length M*(M-1)//2)
    n_pairs = m_initial * (m_initial - 1) // 2
    d_spatial = np.zeros(n_pairs, dtype=np.float64)
    d_motion = np.zeros(n_pairs, dtype=np.float64)

    p = 0
    for i in range(m_initial):
        for j in range(i + 1, m_initial):
            d_spatial[p] = float(np.linalg.norm(part_centroids[i] - part_centroids[j]))
            if part_disp is not None:
                diff = part_disp[i] - part_disp[j]  # [T, 3]
                d_motion[p] = float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))
            p += 1

    # Scale-normalize each nonzero distance term by its median so weights are dimensionless
    def _norm(v: np.ndarray) -> np.ndarray:
        nz = v[v > 1e-12]
        if len(nz) == 0:
            return np.zeros_like(v)
        return v / float(np.median(nz))

    if part_disp is not None and motion_weight > 0.0:
        d_comb = float(motion_weight) * _norm(d_motion) + float(spatial_weight) * _norm(d_spatial)
    else:
        d_comb = _norm(d_spatial)

    from scipy.cluster.hierarchy import fcluster, linkage

    Z = linkage(d_comb, method=linkage_method)
    raw_groups = fcluster(Z, t=k_target, criterion="maxclust")  # 1..K

    # Map old IDs -> raw group -> size-sorted contiguous IDs 0..K-1
    group_counts: dict[int, int] = {}
    for idx, cid in enumerate(fg_ids):
        g = int(raw_groups[idx])
        group_counts[g] = group_counts.get(g, 0) + int(np.sum(lbl == cid))

    ordered_groups = sorted(group_counts.keys(), key=lambda g: (-group_counts[g], g))
    group_to_new = {g: new_id for new_id, g in enumerate(ordered_groups)}

    merge_map: dict[int, int] = {}
    merged = lbl.copy()
    for idx, cid in enumerate(fg_ids):
        new_id = group_to_new[int(raw_groups[idx])]
        merge_map[int(cid)] = int(new_id)
        merged[lbl == cid] = new_id

    part_sizes = {int(new_id): int(np.sum(merged == new_id)) for new_id in range(len(ordered_groups))}
    return merged, {
        "initial_n_parts": m_initial,
        "final_n_parts": len(ordered_groups),
        "target_n_parts": k_target,
        "merge_map": merge_map,
        "part_sizes": part_sizes,
    }


def build_per_gaussian_gain(
    labels: np.ndarray,
    base_factor: float,
    *,
    amplify_parts: list[int] | None = None,
    part_amp_factors: dict[int, float] | None = None,
) -> np.ndarray:
    """Build per-Gaussian amplification factor array ``[N]`` (background ``< 0`` stays ``1.0``)."""
    lbl = np.asarray(labels, dtype=np.int64)
    gains = np.ones(len(lbl), dtype=np.float32)

    if part_amp_factors:
        for pid, fac in part_amp_factors.items():
            pid_int = int(pid)
            if pid_int < 0:
                continue
            gains[lbl == pid_int] = float(fac)
        return gains

    if amplify_parts is not None and len(amplify_parts) > 0:
        selected = {int(p) for p in amplify_parts if int(p) >= 0}
        for pid in selected:
            gains[lbl == pid] = float(base_factor)
        return gains

    gains[lbl >= 0] = float(base_factor)
    return gains
