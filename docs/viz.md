# Interactive 4DGS Visualization & Presentation (`viz/`)

The `viz/` module provides a high-performance interactive 3D viewer for presenting trained 4DGS reconstructions, motion segmentations, and live per-part motion amplification — designed to run smoothly on a presentation laptop without Python, PyTorch, or CUDA.

## Architecture

1. **Bundle Exporter (`viz/viz_export/`, CLI `amp viz`)** — runs on the workstation and packs a `runs/<run_id>/` directory into a portable ~15–35 MB binary bundle:
   - `splats.bin`: DC-only quantized Gaussians (32 bytes/splat), sorted by importance for instant LOD budgeting.
   - `motion_coeffs.bin` + `manifest.json`: truncated SVD/PCA temporal motion basis (`fp16`, default `K = 8` modes) enabling continuous-time interpolation and live GPU amplification.
   - `seg_<track>.bin`: compact `u16` per-Gaussian label arrays for every available segmentation track (e.g. predicted + ground truth).
   - `telemetry.json`: precomputed per-part 3D centroid trajectories, peak displacements, and FFT vibration spectra.
2. **Native Desktop Viewer (`viz/app/`, binary `amp-viz.exe`)** — standalone Rust (`wgpu` + `egui` + `egui_plot`) executable:
   - 100% GPU-resident 4D deformation, per-part motion amplification, 0–100% segmentation color blending, frustum culling, 16-bit parallel radix sort, and instanced Gaussian splatting.
   - Free-float camera (Orbit/Pan/Zoom + WASD/QE fly), capture camera POV snapping (`1`–`9`), smooth Catmull-Rom + Slerp camera-POV spline path, Auto-Orbit, and presenter bookmarks.
   - 3D motion overlays (part centroid trails scaled live by amplification, 3D displacement vectors, camera frustums) and synchronized `egui_plot` displacement + FFT charts.

## Usage

### 1. Export a run on the workstation

```powershell
uv run amp viz export grid-A20mm_M2 --out runs/grid-A20mm_M2/viz_bundle
uv run amp viz info runs/grid-A20mm_M2/viz_bundle
```

Optional flags:
- `--modes 8` (default `8`, up to `32`): number of SVD temporal motion modes.
- `--min-opacity 0.01`: prune near-transparent Gaussians before packing.
- `--max-splats 200000`: hard cap on kept Gaussians (highest-importance splats kept first).

### 2. Build the native viewer (one-time)

```powershell
cargo build --release --manifest-path viz/app/Cargo.toml
```

This produces a standalone executable at `viz/app/target/release/amp-viz.exe`.

### 3. Launch the viewer

```powershell
# Via CLI (auto-exports if given a raw run ID)
uv run amp viz open grid-A20mm_M2

# Or directly (e.g. on your presentation laptop)
amp-viz.exe path\to\viz_bundle --fullscreen
```

To present on your laptop, simply copy `amp-viz.exe` and the exported `viz_bundle/` folder(s) — no Python, CUDA, or extra runtime dependencies are needed. You can also drag-and-drop any bundle folder onto the window or click **Open Bundle...**.

## Keyboard & Mouse Controls

| Input | Action |
|-------|--------|
| Left-drag | Orbit camera |
| Right-drag / Middle-drag | Pan camera |
| Scroll wheel | Zoom |
| `W A S D` / `Q E` (+ `Shift`) | Free-float fly (hold `Shift` for 2.5× speed) |
| `1`–`9` | Smoothly fly to capture camera POV (`cam01`–`cam09`) |
| `Space` | Play / Pause 4D animation |
| `P` | Toggle Presentation Mode (hides side panels, minimal floating bar) |
| `T` | Toggle synchronized Telemetry drawer (3D displacement + FFT charts) |
| `F11` | Toggle borderless fullscreen |
