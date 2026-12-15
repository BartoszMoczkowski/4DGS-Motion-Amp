#![allow(dead_code)]
//! Application state: playback, segmentation part controls, overlays, and quality settings.

use crate::bundle::{LoadedBundle, MAX_GPU_PARTS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopMode {
    Loop,
    PingPong,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PalettePreset {
    Tab20,
    OkabeIto,
    HighContrast,
    Pastel,
}

#[derive(Debug, Clone)]
pub struct PartUiState {
    pub id: usize,
    pub original_label: i64,
    pub name: String,
    pub count: usize,
    pub color: [f32; 3],
    pub default_color: [f32; 3],
    /// None = follow global_seg_blend; Some(v) = individual override in [0.0, 1.0]
    pub blend_override: Option<f32>,
    pub amp_factor: f32,
    pub visible: bool,
    pub selected: bool,
}

pub struct AppState {
    // Playback
    pub time_norm: f32,
    pub playing: bool,
    pub playback_speed: f32,
    pub loop_mode: LoopMode,
    pub ping_pong_dir: f32,

    // Amplification
    pub global_amp: f32,

    // Segmentation
    pub active_track: Option<String>,
    pub global_seg_blend: f32,
    pub show_floaters: bool,
    pub floater_dim: f32,
    pub solo_part: Option<usize>,
    pub parts: Vec<PartUiState>,

    // 3D Motion Overlays
    pub show_trails: bool,
    pub show_vectors: bool,
    pub vector_scale: f32,
    pub show_bboxes: bool,
    pub show_cameras: bool,
    pub show_grid: bool,

    // Performance / Quality
    pub splat_budget_pct: f32,
    pub res_scale: f32,
    pub splat_scale_mult: f32,
    pub fps_cap: u32, // 0 = uncapped, else e.g. 30 / 60 / 120
    pub bg_color: [f32; 3],

    // UI Panels & Presentation Mode
    pub presentation_mode: bool,
    pub show_left_panel: bool,
    pub show_right_panel: bool,
    pub show_telemetry_panel: bool,

    // Live telemetry HUD
    pub fps: f32,
    pub frame_ms: f32,
    pub visible_splats: u32,
    pub gpu_name: String,
}

impl AppState {
    pub fn new(gpu_name: String) -> Self {
        Self {
            time_norm: 0.0,
            playing: true,
            playback_speed: 1.0,
            loop_mode: LoopMode::Loop,
            ping_pong_dir: 1.0,

            global_amp: 1.0,

            active_track: None,
            global_seg_blend: 0.45,
            show_floaters: true,
            floater_dim: 0.35,
            solo_part: None,
            parts: Vec::new(),

            show_trails: true,
            show_vectors: true,
            vector_scale: 3.0,
            show_bboxes: false,
            show_cameras: true,
            show_grid: true,

            splat_budget_pct: 100.0,
            res_scale: 1.0,
            splat_scale_mult: 1.0,
            fps_cap: 60,
            bg_color: [0.06, 0.07, 0.09],

            presentation_mode: false,
            show_left_panel: true,
            show_right_panel: true,
            show_telemetry_panel: false,

            fps: 0.0,
            frame_ms: 0.0,
            visible_splats: 0,
            gpu_name,
        }
    }

    pub fn load_track_from_bundle(&mut self, bundle: &LoadedBundle, track_name: &str) {
        self.active_track = Some(track_name.to_string());
        self.solo_part = None;
        self.parts.clear();

        if let Some(track) = bundle.telemetry.tracks.get(track_name) {
            for (idx, p) in track.parts.iter().enumerate() {
                if idx >= MAX_GPU_PARTS - 1 {
                    break;
                }
                self.parts.push(PartUiState {
                    id: p.id,
                    original_label: p.original_label,
                    name: p.name.clone(),
                    count: p.count,
                    color: p.color,
                    default_color: p.color,
                    blend_override: None,
                    amp_factor: 1.0,
                    visible: true,
                    selected: idx < 3, // Pre-select top 3 parts for telemetry charts
                });
            }
        }
    }

    pub fn tick_playback(&mut self, dt_sec: f32, n_frames: usize, fps: f32) {
        if !self.playing || n_frames <= 1 {
            return;
        }
        let duration = (n_frames as f32) / fps.max(1.0);
        let delta_t = (dt_sec * self.playback_speed) / duration.max(0.05);
        match self.loop_mode {
            LoopMode::Loop => {
                self.time_norm = (self.time_norm + delta_t).rem_euclid(1.0);
            }
            LoopMode::PingPong => {
                self.time_norm += delta_t * self.ping_pong_dir;
                if self.time_norm >= 1.0 {
                    self.time_norm = 1.0 - (self.time_norm - 1.0).min(1.0);
                    self.ping_pong_dir = -1.0;
                } else if self.time_norm < 0.0 {
                    self.time_norm = (-self.time_norm).min(1.0);
                    self.ping_pong_dir = 1.0;
                }
            }
        }
    }

    pub fn apply_palette(&mut self, preset: PalettePreset) {
        let palette: &[[f32; 3]] = match preset {
            PalettePreset::Tab20 => &[
                [0.122, 0.467, 0.706], [1.000, 0.498, 0.055], [0.173, 0.627, 0.173],
                [0.839, 0.153, 0.157], [0.580, 0.404, 0.741], [0.549, 0.337, 0.294],
                [0.890, 0.467, 0.761], [0.737, 0.741, 0.133], [0.090, 0.745, 0.812],
                [0.682, 0.780, 0.910], [1.000, 0.733, 0.471], [0.596, 0.875, 0.541],
            ],
            PalettePreset::OkabeIto => &[
                [0.902, 0.624, 0.000], [0.337, 0.706, 0.914], [0.000, 0.620, 0.451],
                [0.941, 0.894, 0.259], [0.000, 0.447, 0.698], [0.835, 0.369, 0.000],
                [0.800, 0.475, 0.655],
            ],
            PalettePreset::HighContrast => &[
                [0.00, 0.95, 1.00], [1.00, 0.20, 0.55], [0.30, 1.00, 0.25],
                [1.00, 0.85, 0.05], [0.65, 0.30, 1.00], [1.00, 0.45, 0.10],
            ],
            PalettePreset::Pastel => &[
                [0.68, 0.85, 0.90], [1.00, 0.76, 0.76], [0.74, 0.94, 0.76],
                [0.98, 0.88, 0.65], [0.83, 0.75, 0.95], [0.97, 0.78, 0.89],
            ],
        };
        for (i, part) in self.parts.iter_mut().enumerate() {
            part.color = palette[i % palette.len()];
        }
    }

    pub fn reset_colors(&mut self) {
        for part in &mut self.parts {
            part.color = part.default_color;
            part.blend_override = None;
        }
    }
}
