#![allow(dead_code)]
//! Zero-copy loader for exported 4DGS visualization bundles (`manifest.json` + `.bin` + `telemetry.json`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use glam::Vec3;
use memmap2::Mmap;
use serde::Deserialize;

pub const UNLABELED_SEG_ID: u16 = 0xFFFF;
pub const MAX_GPU_PARTS: usize = 256;

#[derive(Debug, Clone, Deserialize)]
pub struct BundleManifest {
    pub version: u32,
    pub run_name: String,
    #[serde(default)]
    pub preset: String,
    pub n_gaussians: usize,
    #[serde(default)]
    pub n_gaussians_original: usize,
    pub n_frames: usize,
    pub n_modes: usize,
    pub fps: f32,
    #[serde(default)]
    pub times: Vec<f32>,
    pub splats_file: String,
    pub motion_coeffs_file: Option<String>,
    #[serde(default)]
    pub basis_weights: Vec<Vec<f32>>,
    pub motion_stats: MotionStats,
    pub scene_bounds: SceneBounds,
    #[serde(default)]
    pub cameras: Vec<CameraPose>,
    #[serde(default)]
    pub segmentation_tracks: Vec<SegTrackMeta>,
    #[serde(default)]
    pub eval_metrics: HashMap<String, HashMap<String, f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MotionStats {
    pub rmse: f32,
    pub variance_explained: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SceneBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CameraPose {
    pub name: String,
    #[serde(default)]
    pub image_name: String,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub fov_y: f32,
    pub width: u32,
    pub height: u32,
}

impl CameraPose {
    pub fn pos_vec(&self) -> Vec3 {
        Vec3::from_array(self.position)
    }
    pub fn forward_vec(&self) -> Vec3 {
        Vec3::from_array(self.forward).normalize_or_zero()
    }
    pub fn up_vec(&self) -> Vec3 {
        Vec3::from_array(self.up).normalize_or_zero()
    }
    pub fn right_vec(&self) -> Vec3 {
        Vec3::from_array(self.right).normalize_or_zero()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SegTrackMeta {
    pub name: String,
    pub file: String,
    pub n_parts: usize,
    pub n_floaters: usize,
    #[serde(default)]
    pub source_file: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TelemetryFile {
    pub version: u32,
    pub tracks: HashMap<String, TrackTelemetry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrackTelemetry {
    pub n_parts: usize,
    pub n_floaters: usize,
    pub freqs_hz: Vec<f32>,
    pub parts: Vec<PartTelemetry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PartTelemetry {
    pub id: usize,
    pub original_label: i64,
    pub name: String,
    pub count: usize,
    pub color: [f32; 3],
    pub mean_centroid: [f32; 3],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub peak_displacement: f32,
    pub rms_displacement: f32,
    pub dominant_freq_hz: f32,
    pub dominant_cycles: f32,
    pub centroid_curve: Vec<[f32; 3]>,
    pub disp_curve: Vec<[f32; 3]>,
    pub fft_mag: Vec<f32>,
}

pub struct LoadedBundle {
    pub root: PathBuf,
    pub manifest: BundleManifest,
    pub telemetry: TelemetryFile,
    pub splats_mmap: Mmap,
    pub motion_mmap: Option<Mmap>,
    /// Preloaded u16 label arrays (padded to even length for u32 GPU upload)
    pub seg_tracks_u16: HashMap<String, Vec<u16>>,
}

impl LoadedBundle {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let root = dir.as_ref().to_path_buf();
        let manifest_path = root.join("manifest.json");
        let manifest_text = fs::read_to_string(&manifest_path)
            .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
        let manifest: BundleManifest = serde_json::from_str(&manifest_text)
            .with_context(|| format!("Invalid manifest JSON: {}", manifest_path.display()))?;

        if manifest.version != 1 {
            bail!("Unsupported bundle version {} (expected 1)", manifest.version);
        }

        let telemetry_path = root.join("telemetry.json");
        let telemetry: TelemetryFile = if telemetry_path.is_file() {
            let text = fs::read_to_string(&telemetry_path)?;
            serde_json::from_str(&text)?
        } else {
            TelemetryFile {
                version: 1,
                tracks: HashMap::new(),
            }
        };

        let splats_file = File::open(root.join(&manifest.splats_file))
            .with_context(|| format!("Missing {}", manifest.splats_file))?;
        let splats_mmap = unsafe { Mmap::map(&splats_file)? };
        let expected_splat_bytes = manifest.n_gaussians * 32;
        if splats_mmap.len() != expected_splat_bytes {
            bail!(
                "splats.bin size mismatch: got {} bytes, expected {} ({} * 32)",
                splats_mmap.len(),
                expected_splat_bytes,
                manifest.n_gaussians
            );
        }

        let motion_mmap = if let Some(ref mfile) = manifest.motion_coeffs_file {
            if manifest.n_modes > 0 {
                let f = File::open(root.join(mfile))
                    .with_context(|| format!("Missing {}", mfile))?;
                let mmap = unsafe { Mmap::map(&f)? };
                let expected = manifest.n_gaussians * manifest.n_modes * 8;
                if mmap.len() != expected {
                    bail!(
                        "motion_coeffs.bin size mismatch: got {}, expected {}",
                        mmap.len(),
                        expected
                    );
                }
                Some(mmap)
            } else {
                None
            }
        } else {
            None
        };

        let mut seg_tracks_u16 = HashMap::new();
        for track in &manifest.segmentation_tracks {
            let path = root.join(&track.file);
            let bytes = fs::read(&path)
                .with_context(|| format!("Missing segmentation track {}", path.display()))?;
            if bytes.len() != manifest.n_gaussians * 2 {
                bail!(
                    "Track {} size mismatch: got {}, expected {}",
                    track.name,
                    bytes.len(),
                    manifest.n_gaussians * 2
                );
            }
            let mut labels: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            // Pad to even length so it can be uploaded as array<u32>
            if labels.len() % 2 == 1 {
                labels.push(UNLABELED_SEG_ID);
            }
            seg_tracks_u16.insert(track.name.clone(), labels);
        }

        Ok(Self {
            root,
            manifest,
            telemetry,
            splats_mmap,
            motion_mmap,
            seg_tracks_u16,
        })
    }

    /// Interpolate the K temporal basis weights at continuous normalized time t in [0, 1).
    pub fn sample_basis_weights(&self, t_norm: f32) -> [f32; 32] {
        let mut out = [0.0f32; 32];
        let n_frames = self.manifest.basis_weights.len();
        let n_modes = self.manifest.n_modes.min(32);
        if n_frames == 0 || n_modes == 0 {
            return out;
        }
        let t_wrapped = t_norm.rem_euclid(1.0);
        let f_pos = t_wrapped * (n_frames as f32);
        let i0 = (f_pos.floor() as usize) % n_frames;
        let i1 = (i0 + 1) % n_frames;
        let frac = f_pos - f_pos.floor();

        let w0 = &self.manifest.basis_weights[i0];
        let w1 = &self.manifest.basis_weights[i1];
        for k in 0..n_modes {
            out[k] = w0[k] * (1.0 - frac) + w1[k] * frac;
        }
        out
    }
}
