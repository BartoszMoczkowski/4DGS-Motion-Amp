"""`amp bg` CLI — versioned static background asset management (build, list, inspect, verify).

Lazy-import rule: typer only at module scope; pipeline/json/pathlib imported inside
command functions so `src/amp/cli.py` stays light (enforced by test_amp_cli.py).
"""

from __future__ import annotations

from typing import Optional

import typer

app = typer.Typer(
    help="Reusable static background assets (build, list, inspect, verify).",
    no_args_is_help=True,
)


def _parse_roi_bbox(raw: Optional[str]) -> Optional[list[float]]:
    if not raw or not raw.strip():
        return None
    parts = raw.replace(",", " ").split()
    if len(parts) != 6:
        raise typer.BadParameter(
            f"--roi-bbox must have 6 floats 'xmin ymin zmin xmax ymax zmax', got {raw!r}"
        )
    vals = [float(p) for p in parts]
    if not (vals[0] < vals[3] and vals[1] < vals[4] and vals[2] < vals[5]):
        raise typer.BadParameter(f"--roi-bbox min bounds must be < max bounds, got {vals}")
    return vals


@app.command("build")
def build(
    scene_dir: str = typer.Argument(..., help="Path to empty-background multipleview scene directory."),
    bg_id: str = typer.Option(..., "--id", help="Immutable version ID (e.g. '8_12_background')."),
    preset: str = typer.Option("real_capture", "--preset", help="Base preset for static training."),
    coarse_iters: int = typer.Option(10000, "--coarse-iters", help="Static 3DGS training iterations."),
    roi_bbox: Optional[str] = typer.Option(
        None, "--roi-bbox", help="Optional target ROI bbox 'xmin ymin zmin xmax ymax zmax'."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing bg_id (use with caution)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print resolved static training plan without executing."),
) -> None:
    """Train a static-only 3DGS background from an empty capture and package it as an immutable asset."""
    import json
    from pathlib import Path

    from pipeline import api
    from pipeline.artifacts import Artifact
    from pipeline.artifacts.bg_assets import package_background_asset, validate_bg_id

    validate_bg_id(bg_id)
    parsed_roi = _parse_roi_bbox(roi_bbox)
    scene_path = Path(scene_dir).resolve()

    overrides = {
        "model": {
            "white_background": False,
            "aabb_percentile": 2.0,
        },
        "optim": {
            "dataloader": True,
            "coarse_iterations": int(coarse_iters),
            "iterations": 0,
            "lambda_dssim": 0.2,
            "densify_until_iter": min(8000, max(500, int(coarse_iters) - 2000)),
            "densify_grad_threshold_coarse": 0.0002,
            "max_points": 250000,
        },
        "train": {
            "save_iterations": sorted({min(5000, int(coarse_iters)), min(10000, int(coarse_iters)), int(coarse_iters)}),
            "test_iterations": sorted({min(5000, int(coarse_iters)), min(10000, int(coarse_iters)), int(coarse_iters)}),
        },
    }
    if parsed_roi is not None:
        overrides["optim"]["roi_bbox"] = parsed_roi

    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "action": "amp bg build",
                    "bg_id": bg_id,
                    "scene_dir": str(scene_path),
                    "preset": preset,
                    "overrides": overrides,
                    "roi_bbox": parsed_roi,
                },
                indent=2,
            )
        )
        return

    if not scene_path.is_dir():
        typer.secho(f"Scene directory not found: {scene_path}", err=True, fg=typer.colors.RED)
        raise typer.Exit(1)

    import uuid
    run_id = f"bg_build_{bg_id}-{uuid.uuid4().hex[:6]}"
    typer.echo(f"Training static background {bg_id!r} from {scene_path} ({coarse_iters} iters)...")
    trained_run_id = api.run_pipeline(
        preset,
        run_id=run_id,
        overrides=overrides,
        only=["train.default"],
        external_artifacts={
            "scene": Artifact(
                name="scene",
                kind="dataset",
                path=str(scene_path),
                producing_stage="external",
            )
        },
        force=force,
    )
    model_art = api.get_artifact(trained_run_id, "model")
    model_dir = Path(model_art["path"] if isinstance(model_art, dict) else model_art.path)
    ply_path = model_dir / "point_cloud" / f"coarse_iteration_{coarse_iters}" / "point_cloud.ply"
    if not ply_path.is_file():
        candidates = sorted((model_dir / "point_cloud").glob("*/point_cloud.ply"))
        if not candidates:
            typer.secho(f"No point_cloud.ply found under {model_dir / 'point_cloud'}", err=True, fg=typer.colors.RED)
            raise typer.Exit(1)
        ply_path = candidates[-1]

    manifest = package_background_asset(
        bg_id=bg_id,
        trained_ply=ply_path,
        source_scene_dir=scene_path,
        roi_bbox=parsed_roi,
        config_snapshot=overrides,
        force=force,
    )
    typer.secho(
        f"Packaged immutable background asset {bg_id!r} "
        f"({manifest.get('n_gaussians')} Gaussians, sha256={manifest['ply_sha256'][:12]}...)",
        fg=typer.colors.GREEN,
    )


@app.command("list")
def list_assets() -> None:
    """List all versioned background assets under assets/backgrounds/."""
    from pipeline.artifacts.bg_assets import get_backgrounds_root, list_background_assets

    assets = list_background_assets()
    if not assets:
        typer.echo(f"No background assets found under {get_backgrounds_root()}")
        return
    for a in assets:
        n_g = a.get("n_gaussians", "?")
        sha = (a.get("ply_sha256") or "")[:12]
        size_mb = (a.get("ply_bytes") or 0) / (1024 * 1024)
        typer.echo(f"{a['bg_id']:24s}  gaussians={str(n_g):>8s}  size={size_mb:6.2f} MB  sha256={sha}")


@app.command("inspect")
def inspect_asset(
    bg_id: str = typer.Argument(..., help="Background asset ID or directory path."),
) -> None:
    """Show full manifest and verify SHA-256 integrity of a background asset."""
    import json

    from pipeline.artifacts.bg_assets import load_background_manifest, verify_background_integrity

    integrity = verify_background_integrity(bg_id)
    manifest = load_background_manifest(bg_id)
    manifest["_integrity"] = integrity
    typer.echo(json.dumps(manifest, indent=2))


@app.command("verify")
def verify_alignment(
    bg_id: str = typer.Argument(..., help="Background asset ID or directory path."),
    dynamic_scene_dir: str = typer.Argument(..., help="Path to dynamic multipleview scene directory."),
    max_trans_mm: float = typer.Option(2.0, "--max-trans-mm", help="Maximum allowed camera center drift (mm)."),
    max_rot_deg: float = typer.Option(0.5, "--max-rot-deg", help="Maximum allowed camera rotation drift (deg)."),
) -> None:
    """Verify background integrity and compare rig calibration (sparse_/) against a dynamic scene."""
    import json
    from pathlib import Path

    from pipeline.artifacts.bg_assets import (
        compare_colmap_sparse_pure,
        resolve_background_asset_dir,
        verify_background_integrity,
    )

    integrity = verify_background_integrity(bg_id)
    bg_dir = resolve_background_asset_dir(bg_id)
    dyn_dir = Path(dynamic_scene_dir).resolve()

    bg_sparse = bg_dir / "sparse_"
    dyn_sparse = dyn_dir / "sparse_"
    if not bg_sparse.is_dir():
        typer.secho(f"Background asset has no sparse_/ directory: {bg_sparse}", err=True, fg=typer.colors.RED)
        raise typer.Exit(1)
    if not dyn_sparse.is_dir():
        typer.secho(f"Dynamic scene has no sparse_/ directory: {dyn_sparse}", err=True, fg=typer.colors.RED)
        raise typer.Exit(1)

    cal = compare_colmap_sparse_pure(bg_sparse, dyn_sparse)
    trans_ok = cal["max_translation_mm"] <= max_trans_mm
    rot_ok = cal["max_rotation_deg"] <= max_rot_deg
    missing_ok = len(cal["missing_in_dynamic"]) == 0
    passed = trans_ok and rot_ok and missing_ok

    out = {
        "integrity": integrity,
        "calibration": cal,
        "thresholds": {"max_trans_mm": max_trans_mm, "max_rot_deg": max_rot_deg},
        "passed": passed,
    }
    typer.echo(json.dumps(out, indent=2))
    if not passed:
        typer.secho(
            f"Calibration verification FAILED: max_trans={cal['max_translation_mm']} mm "
            f"(limit {max_trans_mm}), max_rot={cal['max_rotation_deg']} deg (limit {max_rot_deg}), "
            f"missing={cal['missing_in_dynamic']}",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)
