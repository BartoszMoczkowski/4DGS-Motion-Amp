#!/usr/bin/env python3
"""Export W9 canonical/HexPlane/component/combined trajectories without touching baselines.

This is a diagnostic, artifact-only exporter. It does not train, render, amplify motion,
or modify an existing run. Heavy 4DGS imports are intentionally confined to GPU entry
points so the provenance, timing, and NPZ helpers remain testable in the CPU sandbox.

Example (inside the CUDA environment):
    python scripts/export_w9_branch_trajectories.py \
        --model_path runs/<run_id>/train_out \
        --configs runs/<run_id>/w9_arguments_bridge.py \
        --offsets data/multipleview/<scene>/offsets.json \
        --out runs/w9_branch_exports/<run_id>/branch_trajectories.npz

Historical densification parentage is not recoverable from old checkpoints. IDs therefore
scope each PLY vertex to the exact checkpoint bytes; they are not persistent training IDs
or evidence of a cross-run match.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "w9.branch_trajectories.v1"
IDENTITY_VERSION = "checkpoint_scoped_sha256_ply_vertex_v1"
BRANCH_DECOMPOSITION_ATOL = 1e-5
REPO_ROOT = Path(__file__).resolve().parent.parent
_PLY_SCALAR_SIZES = {
    "char": 1,
    "uchar": 1,
    "int8": 1,
    "uint8": 1,
    "short": 2,
    "ushort": 2,
    "int16": 2,
    "uint16": 2,
    "int": 4,
    "uint": 4,
    "int32": 4,
    "uint32": 4,
    "float": 4,
    "float32": 4,
    "double": 8,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
}


@dataclass(frozen=True)
class CaptureTiming:
    fps: float
    frame_count: int
    n_times: int
    duration_s: float
    times: np.ndarray
    physical_times_s: np.ndarray
    offsets_path: str
    offsets_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ply_vertex_bytes(raw: bytes) -> tuple[int, bytes]:
    """Return vertex count and exact packed vertex rows for a binary PLY checkpoint."""

    marker = re.search(br"end_header\r?\n", raw)
    if marker is None:
        raise ValueError("PLY header has no end_header line")
    try:
        header = raw[: marker.start()].decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("PLY header is not ASCII") from exc

    binary_format = False
    in_vertex = False
    vertex_count: int | None = None
    vertex_stride = 0
    for raw_line in header.splitlines():
        line = raw_line.strip()
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "format":
            binary_format = len(fields) >= 2 and fields[1] in {
                "binary_little_endian",
                "binary_big_endian",
            }
        elif fields[0] == "element":
            if in_vertex:
                break
            in_vertex = len(fields) == 3 and fields[1] == "vertex"
            if in_vertex:
                vertex_count = int(fields[2])
                if vertex_count < 0:
                    raise ValueError("PLY vertex count cannot be negative")
        elif fields[0] == "property" and in_vertex:
            if len(fields) >= 2 and fields[1] == "list":
                raise ValueError("List-valued PLY vertex properties are unsupported")
            if len(fields) != 3 or fields[1] not in _PLY_SCALAR_SIZES:
                raise ValueError(f"Unsupported PLY vertex property: {line!r}")
            vertex_stride += _PLY_SCALAR_SIZES[fields[1]]

    if not binary_format:
        raise ValueError("W9 stable IDs require a binary PLY checkpoint")
    if vertex_count is None or vertex_stride <= 0:
        raise ValueError("PLY checkpoint has no scalar vertex element")
    payload_size = vertex_count * vertex_stride
    vertex_bytes = raw[marker.end() : marker.end() + payload_size]
    if len(vertex_bytes) != payload_size:
        raise ValueError("PLY checkpoint is truncated inside its vertex payload")
    return vertex_count, vertex_bytes


def checkpoint_scoped_gaussian_ids(
    ply_path: Path,
    *,
    expected_count: int | None = None,
) -> np.ndarray:
    """Hash checkpoint digest, row index, and exact row bytes into deterministic local IDs."""

    path = Path(ply_path)
    raw = path.read_bytes()
    checkpoint_sha256 = hashlib.sha256(raw).hexdigest()
    count, vertex_bytes = _ply_vertex_bytes(raw)
    if expected_count is not None and count != int(expected_count):
        raise ValueError(
            f"PLY row count ({count}) does not match loaded Gaussian population ({expected_count})"
        )
    row_size = len(vertex_bytes) // count if count else 0
    ids = []
    for index in range(count):
        row = vertex_bytes[index * row_size : (index + 1) * row_size]
        identity = hashlib.sha256()
        identity.update(checkpoint_sha256.encode("ascii"))
        identity.update(b":")
        identity.update(str(index).encode("ascii"))
        identity.update(b":")
        identity.update(row)
        ids.append(f"w9ckpt-{identity.hexdigest()}")
    return np.asarray(ids, dtype=np.str_)


def resolve_capture_timing(
    offsets_path: Path | None,
    *,
    fps: float | None = None,
    frame_count: int | None = None,
    n_times: int | None = None,
) -> CaptureTiming:
    """Resolve explicit capture timing and reject W9 undersampling."""

    payload: Mapping[str, Any] = {}
    resolved_offsets = Path(offsets_path).resolve() if offsets_path is not None else None
    if resolved_offsets is not None:
        with resolved_offsets.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    if fps is None:
        fps = payload.get("fps")
    if frame_count is None:
        frame_count = payload.get("frame_count")
    if fps is None or frame_count is None:
        raise ValueError("Physical timing requires offsets.json or explicit --fps and --frame-count")
    fps = float(fps)
    frame_count = int(frame_count)
    if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise ValueError("Capture fps and frame_count must be positive")
    if n_times is None:
        n_times = frame_count
    n_times = int(n_times)
    if n_times < frame_count:
        raise ValueError(
            f"W9 rejects undersampling: n_times={n_times} is below capture frame_count={frame_count}"
        )
    duration_s = frame_count / fps
    times = np.linspace(0.0, 1.0, n_times, endpoint=False, dtype=np.float64)
    physical_times_s = times * duration_s
    return CaptureTiming(
        fps=fps,
        frame_count=frame_count,
        n_times=n_times,
        duration_s=duration_s,
        times=times,
        physical_times_s=physical_times_s,
        offsets_path="" if resolved_offsets is None else str(resolved_offsets),
        offsets_sha256="" if resolved_offsets is None else sha256_file(resolved_offsets),
    )


def validate_branch_decomposition(
    canonical_xyz: np.ndarray,
    traj_hexplane_only: np.ndarray,
    traj_component_only: np.ndarray,
    traj_combined: np.ndarray,
    *,
    atol: float = BRANCH_DECOMPOSITION_ATOL,
) -> float:
    """Verify combined = HexPlane + (component position - canonical)."""

    canonical = np.asarray(canonical_xyz)
    hexplane = np.asarray(traj_hexplane_only)
    component = np.asarray(traj_component_only)
    combined = np.asarray(traj_combined)
    if canonical.ndim != 2 or canonical.shape[1] != 3:
        raise ValueError(f"canonical_xyz must have shape (N,3), got {canonical.shape}")
    expected = (canonical.shape[0], hexplane.shape[1], 3) if hexplane.ndim == 3 else None
    if expected is None or any(array.shape != expected for array in (hexplane, component, combined)):
        raise ValueError("Every branch trajectory must have matching shape (N,T,3)")
    if not all(np.all(np.isfinite(array)) for array in (canonical, hexplane, component, combined)):
        raise ValueError("Branch arrays must contain only finite values")
    residual = combined.astype(np.float64) - (
        hexplane.astype(np.float64)
        + component.astype(np.float64)
        - canonical.astype(np.float64)[:, None, :]
    )
    max_abs_error = float(np.max(np.abs(residual))) if residual.size else 0.0
    if max_abs_error > float(atol):
        raise ValueError(
            f"Branch decomposition identity failed: max abs error {max_abs_error:.9g} > {atol:.9g}"
        )
    return max_abs_error


def write_branch_export(
    output_path: Path,
    *,
    canonical_xyz: np.ndarray,
    traj_hexplane_only: np.ndarray,
    traj_component_only: np.ndarray,
    traj_combined: np.ndarray,
    gaussian_ids: np.ndarray,
    times: np.ndarray,
    physical_times_s: np.ndarray,
    metadata: Mapping[str, Any],
    opacity: np.ndarray | None = None,
    scale: np.ndarray | None = None,
    responsibilities: np.ndarray | None = None,
    null_responsibility: np.ndarray | None = None,
    overwrite: bool = False,
) -> Path:
    """Atomically write a non-pickled W9 NPZ with explicit unknown provenance sentinels."""

    output = Path(output_path).resolve()
    if output.name == "trajectories.npz":
        raise ValueError("W9 export refuses to overwrite baseline trajectories.npz")
    if output.exists() and not overwrite:
        raise FileExistsError(f"W9 export already exists; pass --overwrite explicitly: {output}")

    ids = np.asarray(gaussian_ids)
    n = int(np.asarray(canonical_xyz).shape[0])
    if ids.ndim != 1 or ids.shape[0] != n or len(set(ids.tolist())) != n:
        raise ValueError("gaussian_ids must be unique and match the full population")
    normalized = np.asarray(times, dtype=np.float64).reshape(-1)
    physical = np.asarray(physical_times_s, dtype=np.float64).reshape(-1)
    t = int(np.asarray(traj_combined).shape[1])
    if normalized.shape != (t,) or physical.shape != (t,):
        raise ValueError("Normalized and physical time arrays must match trajectory length")
    if not np.all(np.isfinite(normalized)) or not np.all(np.isfinite(physical)):
        raise ValueError("Time arrays must be finite")
    max_error = validate_branch_decomposition(
        canonical_xyz, traj_hexplane_only, traj_component_only, traj_combined
    )

    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA_VERSION),
        "traj": np.asarray(traj_combined),
        "traj_hexplane_only": np.asarray(traj_hexplane_only),
        "traj_component_only": np.asarray(traj_component_only),
        "canonical_xyz": np.asarray(canonical_xyz),
        "times": normalized,
        "physical_times_s": physical,
        "gaussian_ids": ids,
        "gaussian_indices": np.arange(n, dtype=np.int64),
        "parent_ids": np.full(ids.shape, "", dtype=ids.dtype),
        "creation_iteration": np.full(n, -1, dtype=np.int64),
        "existed_before_component_init": np.full(n, -1, dtype=np.int8),
    }
    optional = {
        "opacity": opacity,
        "scale": scale,
        "responsibilities": responsibilities,
        "null_responsibility": null_responsibility,
    }
    for name, value in optional.items():
        if value is not None:
            array = np.asarray(value)
            if array.shape[0] != n:
                raise ValueError(f"{name} does not match the Gaussian population")
            payload[name] = array
    if (responsibilities is None) != (null_responsibility is None):
        raise ValueError("Component and null responsibilities must be exported together")

    complete_metadata = dict(metadata)
    complete_metadata.update(
        {
            "schema_version": SCHEMA_VERSION,
            "identity_version": IDENTITY_VERSION,
            "stable_id_status": "checkpoint_scoped_not_persistent_training_id",
            "cross_run_match_status": "requires_explicit_match_table",
            "parent_provenance_status": "unrecoverable_from_historical_checkpoint",
            "creation_provenance_status": "unrecoverable_from_historical_checkpoint",
            "component_position_definition": "canonical + (combined - HexPlane)",
            "branch_decomposition_atol": BRANCH_DECOMPOSITION_ATOL,
            "branch_decomposition_max_abs_error": max_error,
            "branch_identity_verified": True,
            "time_base": "normalized_capture_duration",
            "physical_time_base": "capture_frame_count_over_fps",
        }
    )
    for key, value in complete_metadata.items():
        payload[key] = np.asarray(value)
    for key, array in payload.items():
        if array.dtype.hasobject:
            raise TypeError(f"NPZ field {key!r} would require pickle serialization")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".w9-", suffix=".npz", delete=False) as handle:
            temporary_name = handle.name
            np.savez(handle, **payload)
        os.replace(temporary_name, output)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return output


def extract_branch_trajectories(
    gaussians: Any,
    times: Sequence[float] | np.ndarray,
    *,
    atol: float = BRANCH_DECOMPOSITION_ATOL,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Sample the shared dispatch independently for all dynamic branches on the GPU."""

    import torch
    from utils.render_utils import get_state_at_time

    class _TimeCam:
        def __init__(self, value: float):
            self.time = value

    normalized = np.asarray(times, dtype=np.float64).reshape(-1)
    n = int(gaussians.get_xyz.shape[0])
    branches = {
        "combined": np.empty((n, len(normalized), 3), dtype=np.float32),
        "hexplane_only": np.empty((n, len(normalized), 3), dtype=np.float32),
        "component_only": np.empty((n, len(normalized), 3), dtype=np.float32),
    }
    with torch.no_grad():
        canonical = gaussians.get_xyz.detach().cpu().numpy().astype(np.float32)
        for time_index, value in enumerate(normalized):
            for branch, output in branches.items():
                state = get_state_at_time(gaussians, _TimeCam(float(value)), motion_branch=branch)
                output[:, time_index, :] = state[0].detach().cpu().numpy()
    max_error = validate_branch_decomposition(
        canonical,
        branches["hexplane_only"],
        branches["component_only"],
        branches["combined"],
        atol=atol,
    )
    return canonical, branches, max_error


def _default_output(model_path: Path) -> Path:
    run_id = model_path.parent.name if model_path.name == "train_out" else model_path.name
    return REPO_ROOT / "runs" / "w9_branch_exports" / run_id / "branch_trajectories.npz"


def main() -> None:
    from argparse import ArgumentParser

    from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel
    from scene import Scene
    from utils.general_utils import safe_state

    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--configs", type=str)
    parser.add_argument("--offsets", type=str, default="")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--frame-count", type=int, default=None)
    parser.add_argument("--n-times", type=int, default=None)
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    args = get_combined_args(parser)
    if args.configs:
        import mmengine
        from utils.params_utils import merge_hparams

        config = mmengine.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    safe_state(True)

    dataset = model.extract(args)
    model_path = Path(dataset.model_path).resolve()
    offsets_value = getattr(args, "offsets", "")
    offsets_path = Path(offsets_value) if offsets_value else Path(dataset.source_path) / "offsets.json"
    explicit_clock = getattr(args, "fps", None) is not None and getattr(args, "frame_count", None) is not None
    if not offsets_path.exists() and explicit_clock:
        offsets_path = None
    timing = resolve_capture_timing(
        offsets_path,
        fps=getattr(args, "fps", None),
        frame_count=getattr(args, "frame_count", None),
        n_times=getattr(args, "n_times", None),
    )

    gaussians = GaussianModel(dataset.sh_degree, hyperparam.extract(args))
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    n = int(gaussians.get_xyz.shape[0])
    iteration = int(scene.loaded_iter)
    checkpoint_dir = model_path / "point_cloud" / f"iteration_{iteration}"
    ply_path = checkpoint_dir / "point_cloud.ply"
    gaussian_ids = checkpoint_scoped_gaussian_ids(ply_path, expected_count=n)
    print(f"[w9-export] loaded {n} Gaussians from {model_path} (iteration {iteration})")

    canonical, branches, max_error = extract_branch_trajectories(gaussians, timing.times)
    opacity = gaussians.get_opacity.detach().cpu().numpy().reshape(-1)
    scale = gaussians.get_scaling.detach().cpu().numpy()
    responsibilities = None
    null_responsibility = None
    motion_components = getattr(gaussians, "motion_components", None)
    if motion_components is not None and getattr(motion_components, "is_active", True):
        q, q0 = motion_components.get_responsibilities(gaussians)
        responsibilities = q.detach().cpu().numpy()
        null_responsibility = q0.detach().cpu().numpy()

    out_value = getattr(args, "out", "")
    output = Path(out_value) if out_value else _default_output(model_path)
    run_id = getattr(args, "run_id", "") or output.parent.name
    metadata = {
        "run_id": run_id,
        "model_path": str(model_path),
        "checkpoint_iteration": iteration,
        "point_cloud_path": str(ply_path.resolve()),
        "point_cloud_sha256": sha256_file(ply_path),
        "capture_fps": timing.fps,
        "capture_frame_count": timing.frame_count,
        "capture_duration_s": timing.duration_s,
        "n_times": timing.n_times,
        "offsets_path": timing.offsets_path,
        "offsets_sha256": timing.offsets_sha256,
        "responsibility_status": (
            "checkpoint_motion_components" if responsibilities is not None else "unavailable_no_active_motion_components"
        ),
        "scale_activation": "GaussianModel.get_scaling",
        "visibility_status": "not_exported_by_w9_branch_trajectory_exporter",
        "direct_evidence_membership_status": "not_available_in_historical_checkpoint",
    }
    deformation_path = checkpoint_dir / "deformation.pth"
    if deformation_path.is_file():
        metadata["deformation_sha256"] = sha256_file(deformation_path)
    components_path = checkpoint_dir / "motion_components.pth"
    if components_path.is_file():
        metadata["motion_components_sha256"] = sha256_file(components_path)

    write_branch_export(
        output,
        canonical_xyz=canonical,
        traj_hexplane_only=branches["hexplane_only"],
        traj_component_only=branches["component_only"],
        traj_combined=branches["combined"],
        gaussian_ids=gaussian_ids,
        times=timing.times,
        physical_times_s=timing.physical_times_s,
        metadata=metadata,
        opacity=opacity,
        scale=scale,
        responsibilities=responsibilities,
        null_responsibility=null_responsibility,
        overwrite=bool(getattr(args, "overwrite", False)),
    )
    print(
        f"[w9-export] wrote {output.resolve()} with N={n}, T={timing.n_times}; "
        f"decomposition max abs error={max_error:.9g} m"
    )


if __name__ == "__main__":
    main()
