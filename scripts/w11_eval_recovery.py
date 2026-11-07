#!/usr/bin/env python3
"""W11 S1 perfect-case recovery evaluation: trained model vs ground truth.

Compares the trained motion component (amplitude, phase, direction),
responsibility assignment (vs exact GT membership), and static leakage
(background target-band motion) against gt.json from w11_synth_scene.py.
Requires the W9 branch export to have been run on the trained model first.

Host-runnable: uv run python scripts/w11_eval_recovery.py \
    --train runs/w11_s1/train_out --gt data/multipleview/w11_s1/gt.json \
    --branch-export runs/w11_s1/branch_trajectories.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _read_ply_xyz(path: Path) -> np.ndarray:
    """Read vertex xyz from a binary PLY (matches the generator's writer)."""
    raw = Path(path).read_bytes()
    marker = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:marker].decode("ascii")
    n = 0
    for line in header.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
            n = int(parts[2])
    stride = 4 * 6 + 3  # 6 float32 + 3 uchar, per the generator's writer
    payload = np.frombuffer(raw[marker : marker + n * stride], dtype=np.uint8).reshape(n, stride)
    xyz = payload[:, :12].copy().view(np.float32).reshape(n, 3)
    return xyz.astype(np.float64)


def _kdtree(xyz: np.ndarray):
    try:
        from scipy.spatial import cKDTree

        return cKDTree(xyz)
    except ImportError:
        pass
    try:
        from sklearn.neighbors import KDTree

        return KDTree(xyz)
    except ImportError:
        pass

    class _Brute:
        def __init__(self, ref):
            self.ref = ref

        def query(self, pts, k=1):
            d = np.linalg.norm(pts[:, None, :] - self.ref[None, :, :], axis=2)
            idx = np.argmin(d, axis=1)
            return np.take_along_axis(d, idx[:, None], axis=1)[:, 0], idx

    return _Brute(xyz)


def ari(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Adjusted Rand index (contingency-table form, no sklearn dependency)."""
    from collections import Counter

    n = labels_true.shape[0]
    if n < 2:
        return 1.0
    contingency = Counter(zip(labels_true.tolist(), labels_pred.tolist()))
    true_counts = Counter(labels_true.tolist())
    pred_counts = Counter(labels_pred.tolist())

    def comb2(x):
        return x * (x - 1) / 2.0

    sum_nij = sum(comb2(v) for v in contingency.values())
    sum_ai = sum(comb2(v) for v in true_counts.values())
    sum_bj = sum(comb2(v) for v in pred_counts.values())
    total = comb2(n)
    if total == 0:
        return 1.0
    expected = sum_ai * sum_bj / total
    max_index = 0.5 * (sum_ai + sum_bj)
    denom = max_index - expected
    if denom == 0:
        return 1.0
    return float((sum_nij - expected) / denom)


def harmonic_amp(traj: np.ndarray, times_s: np.ndarray, f0: float) -> np.ndarray:
    t = np.asarray(times_s, dtype=np.float64).reshape(-1)
    design = np.column_stack((np.ones_like(t), np.cos(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * t)))
    pinv = np.linalg.pinv(design)
    n = traj.shape[0]
    amp = np.empty(n)
    for s in range(0, n, 8192):
        e = min(s + 8192, n)
        raw = traj[s:e].astype(np.float64)
        coeff = np.einsum("tnb,at->nab", raw.transpose(1, 0, 2), pinv)
        amp[s:e] = np.sqrt(np.sum(coeff[:, 1:, :] ** 2, axis=(1, 2)))
    return amp * 1000.0  # mm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--branch-export", required=True)
    args = parser.parse_args()

    gt = json.load(open(args.gt))
    state = json.load(open(Path(args.train) / "motion_components_state.json"))
    comp = state["components"][0]
    npz = np.load(args.branch_export)
    times = npz["physical_times_s"].astype(np.float64)
    f0 = gt["f0_hz"]
    n_pts = int(npz["canonical_xyz"].shape[0])

    # Densification changes the population: recover GT membership by nearest
    # initial-point label (the initial PLY rows align with gt.json membership).
    gt_scene = Path(args.gt).parent
    init_xyz = _read_ply_xyz(gt_scene / "points3D_multipleview.ply")
    init_membership = np.asarray(gt["membership"], dtype=np.int64)
    if init_membership.shape[0] != init_xyz.shape[0]:
        raise ValueError("gt.json membership does not match the initial PLY")
    tree = _kdtree(init_xyz)
    dist, idx = tree.query(npz["canonical_xyz"], k=1)
    matched = dist <= 0.075  # 7.5 cm surface tolerance
    membership = init_membership[idx]
    membership = np.where(matched, membership, -1)  # -1 = unknown / off-surface
    print(f"GT membership recovered for {int(matched.sum())}/{n_pts} "
          f"({float(matched.mean()):.1%}); unknown excluded from label metrics")

    # --- component parameter recovery ---
    learned_amp = float(comp["effective_amplitude_m"])
    gt_amp = float(gt["motion"]["amplitude_m"])
    a = float(np.asarray(comp["a_trans"]).reshape(-1)[0])
    b = float(np.asarray(comp["b_trans"]).reshape(-1)[0])
    learned_phase = math.degrees(math.atan2(a, b))
    gt_phase = float(gt["motion"]["phase_deg"])
    phase_err = abs((learned_phase - gt_phase + 180.0) % 360.0 - 180.0)
    axis = np.asarray(comp["dominant_axis"], dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    gt_axis = np.asarray(gt["motion"]["axis"], dtype=np.float64)
    gt_axis = gt_axis / np.linalg.norm(gt_axis)
    axis_dot = float(axis @ gt_axis)

    # --- responsibility assignment vs GT membership (matched points only) ---
    q = np.asarray(npz["responsibilities"]).reshape(n_pts, -1)[:, 0]
    matched_mask = membership >= 0
    pred = (q > 0.5).astype(np.int64)
    ari_score = ari(membership[matched_mask], pred[matched_mask])
    tp = int(((pred == 1) & (membership == 1)).sum())
    fp = int(((pred == 1) & (membership == 0)).sum())
    fn = int(((pred == 0) & (membership == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    # --- static leakage: background target-band motion (should be ~0) ---
    bg = membership == 0
    fg = membership == 1
    report = {
        "schema_version": "w11.s1_eval.v1",
        "component": {
            "amplitude_gt_m": gt_amp,
            "amplitude_learned_m": learned_amp,
            "amplitude_ratio": learned_amp / gt_amp,
            "phase_gt_deg": gt_phase,
            "phase_learned_deg": learned_phase,
            "phase_error_deg": phase_err,
            "axis_alignment_cos": axis_dot,
        },
        "responsibility": {
            "ari": ari_score,
            "precision": precision,
            "recall": recall,
            "q_mean_moving": float(q[fg].mean()),
            "q_mean_static": float(q[bg].mean()),
        },
        "static_leakage_mm": {},
        "moving_recovery_mm": {},
    }
    for branch, key in [("hexplane_only", "traj_hexplane_only"), ("component_only", "traj_component_only"), ("combined", "traj")]:
        amp = harmonic_amp(npz[key], times, f0)
        report["static_leakage_mm"][branch] = {
            "background_p50": float(np.percentile(amp[bg], 50)),
            "background_p99": float(np.percentile(amp[bg], 99)),
        }
        report["moving_recovery_mm"][branch] = {
            "moving_p50": float(np.percentile(amp[fg], 50)),
        }
    gt_amp_mm = gt_amp * 1000.0
    report["gates"] = {
        "amplitude_ratio_0.8_1.25": 0.8 <= report["component"]["amplitude_ratio"] <= 1.25,
        "phase_le_10deg": phase_err <= 10.0,
        "ari_ge_0.8": ari_score >= 0.8,
        "static_background_leakage_lt_0.1mm": report["static_leakage_mm"]["combined"]["background_p99"] < 0.1,
        "moving_component_band_dominant": report["moving_recovery_mm"]["component_only"]["moving_p50"] > 0.5 * gt_amp_mm,
    }
    out = Path(args.train).parent / "s1_eval.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
