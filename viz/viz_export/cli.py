"""`amp viz` CLI group — strictly lazy-imported so `amp --help` stays lightweight."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    name="viz",
    help="Export compact 4DGS visualization bundles and launch the native 3D viewer.",
    no_args_is_help=True,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_run_path(run_or_path: str) -> Path:
    p = Path(run_or_path)
    if p.exists():
        return p.resolve()
    cand = _repo_root() / "runs" / run_or_path
    if cand.exists():
        return cand.resolve()
    raise typer.BadParameter(f"Run or path not found: {run_or_path!r} (checked {cand})")


def _find_viewer_binary() -> Optional[Path]:
    root = _repo_root()
    exe_name = "amp-viz.exe" if sys.platform == "win32" else "amp-viz"
    candidates = [
        root / "viz" / "app" / "target" / "release" / exe_name,
        root / "viz" / "app" / "target" / "debug" / exe_name,
        root / "viz" / "bin" / exe_name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


@app.command("export")
def export_cmd(
    run: str = typer.Argument(..., help="Run ID under runs/ or path to a run directory."),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output bundle directory (default: <run>/viz_bundle)."
    ),
    modes: int = typer.Option(
        8, "--modes", "-k", min=1, max=32, help="Number of SVD temporal motion basis modes."
    ),
    min_opacity: float = typer.Option(
        0.01, "--min-opacity", min=0.0, max=0.99, help="Prune Gaussians below this opacity."
    ),
    max_splats: Optional[int] = typer.Option(
        None, "--max-splats", min=1000, help="Optional hard cap on kept Gaussians (importance-sorted)."
    ),
) -> None:
    """Export a trained 4DGS run into a portable binary bundle for the native viewer."""
    from .exporter import export_run_bundle

    run_dir = _resolve_run_path(run)
    out_dir = out.resolve() if out is not None else (run_dir / "viz_bundle")

    typer.echo(f"[viz] Exporting {run_dir.name} -> {out_dir}")
    summary = export_run_bundle(
        run_dir=run_dir,
        out_dir=out_dir,
        n_modes=modes,
        min_opacity=min_opacity,
        max_splats=max_splats,
    )
    stats = summary["motion_stats"]
    typer.echo(
        f"[viz] Done: {summary['n_gaussians']:,} / {summary['n_gaussians_original']:,} splats, "
        f"{summary['n_frames']} frames ({summary['n_modes']} SVD modes, "
        f"var={stats['variance_explained']*100:.2f}%, rmse={stats['rmse']:.5f}), "
        f"{len(summary['cameras'])} cameras, {len(summary['segmentation_tracks'])} seg tracks, "
        f"{summary['total_size_mb']:.2f} MB"
    )


@app.command("info")
def info_cmd(
    bundle: Path = typer.Argument(..., help="Path to an exported viz bundle directory."),
) -> None:
    """Print summary metadata for an exported visualization bundle."""
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise typer.BadParameter(f"Not a viz bundle (missing manifest.json): {bundle}")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    total_mb = sum(p.stat().st_size for p in bundle.iterdir() if p.is_file()) / (1024 * 1024)
    typer.echo(f"Bundle:      {bundle.resolve()}")
    typer.echo(f"Run:         {m.get('run_name')} (preset: {m.get('preset')})")
    typer.echo(f"Splats:      {m.get('n_gaussians'):,} (from {m.get('n_gaussians_original'):,})")
    typer.echo(
        f"Motion:      {m.get('n_frames')} frames, {m.get('n_modes')} modes "
        f"(var={m['motion_stats']['variance_explained']*100:.2f}%, rmse={m['motion_stats']['rmse']:.5f})"
    )
    typer.echo(f"Cameras:     {len(m.get('cameras', []))}")
    tracks = [f"{t['name']} ({t['n_parts']} parts)" for t in m.get("segmentation_tracks", [])]
    typer.echo(f"Seg tracks:  {', '.join(tracks) if tracks else 'none'}")
    typer.echo(f"Bundle size: {total_mb:.2f} MB")


@app.command("open")
def open_cmd(
    target: Optional[str] = typer.Argument(
        None, help="Exported bundle dir OR run ID (auto-exports to <run>/viz_bundle if needed)."
    ),
    fullscreen: bool = typer.Option(False, "--fullscreen", "-f", help="Launch in presentation mode."),
    reexport: bool = typer.Option(False, "--reexport", help="Force re-export if target is a run ID."),
) -> None:
    """Launch the native Rust `amp-viz` desktop viewer."""
    viewer = _find_viewer_binary()
    if viewer is None:
        typer.echo(
            "[viz] Native viewer binary not built yet. Build it with:\n"
            "  cargo build --release --manifest-path viz/app/Cargo.toml",
            err=True,
        )
        raise typer.Exit(code=1)

    bundle_dir: Optional[Path] = None
    if target is not None:
        p = _resolve_run_path(target)
        if (p / "manifest.json").is_file() and (p / "splats.bin").is_file():
            bundle_dir = p
        else:
            bundle_dir = p / "viz_bundle"
            if reexport or not (bundle_dir / "splats.bin").is_file():
                from .exporter import export_run_bundle

                typer.echo(f"[viz] Auto-exporting {p.name} -> {bundle_dir}")
                export_run_bundle(p, bundle_dir)

    cmd = [str(viewer)]
    if bundle_dir is not None:
        cmd.append(str(bundle_dir))
    if fullscreen:
        cmd.append("--fullscreen")

    typer.echo(f"[viz] Launching: {' '.join(cmd)}")
    subprocess.Popen(cmd)
