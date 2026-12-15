//! Root egui UI orchestration: top bar, side panels, timeline, telemetry drawer, and presentation mode.

pub mod camera_panel;
pub mod parts_panel;
pub mod telemetry_panel;

use egui::Context;

use crate::bundle::LoadedBundle;
use crate::camera::{CameraController, CameraMode};
use crate::state::{AppState, LoopMode};

pub struct UiActions {
    pub open_bundle_dialog: bool,
    pub switch_track: Option<String>,
    pub toggle_fullscreen: bool,
}

pub fn draw_ui(
    ctx: &Context,
    bundle: Option<&LoadedBundle>,
    state: &mut AppState,
    cam: &mut CameraController,
) -> UiActions {
    let mut actions = UiActions {
        open_bundle_dialog: false,
        switch_track: None,
        toggle_fullscreen: false,
    };

    if state.presentation_mode {
        // Minimal floating bottom presentation bar
        egui::TopBottomPanel::bottom("presentation_bar")
            .frame(egui::Frame::window(&ctx.style()).fill(egui::Color32::from_rgba_unmultiplied(16, 18, 24, 210)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.button(if state.playing { "⏸ Pause" } else { "▶ Play" }).clicked() {
                        state.playing = !state.playing;
                    }
                    ui.add(egui::Slider::new(&mut state.time_norm, 0.0..=0.9999).show_value(false));
                    ui.separator();
                    ui.label("Amp:");
                    ui.add(egui::Slider::new(&mut state.global_amp, 0.0..=10.0).suffix("x").max_decimals(1));
                    ui.separator();
                    ui.label("Seg:");
                    let mut pct = state.global_seg_blend * 100.0;
                    if ui.add(egui::Slider::new(&mut pct, 0.0..=100.0).suffix("%").max_decimals(0)).changed() {
                        state.global_seg_blend = pct / 100.0;
                    }
                    ui.separator();
                    ui.selectable_value(&mut cam.mode, CameraMode::FreeFloat, "Free");
                    ui.selectable_value(&mut cam.mode, CameraMode::CameraPath, "Path");
                    ui.selectable_value(&mut cam.mode, CameraMode::AutoOrbit, "Orbit");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Exit Presentation (P)").clicked() {
                            state.presentation_mode = false;
                        }
                        ui.weak(format!("{:.0} FPS", state.fps));
                    });
                });
            });
        return actions;
    }

    // Top bar
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            if ui.button("📂 Open Bundle...").clicked() {
                actions.open_bundle_dialog = true;
            }
            if let Some(b) = bundle {
                ui.separator();
                ui.strong(&b.manifest.run_name);

                // Segmentation track selector
                if !b.manifest.segmentation_tracks.is_empty() {
                    ui.separator();
                    let current = state.active_track.clone().unwrap_or_else(|| "None".into());
                    egui::ComboBox::from_id_salt("seg_track_combo")
                        .selected_text(format!("Track: {current}"))
                        .show_ui(ui, |ui| {
                            for tr in &b.manifest.segmentation_tracks {
                                if ui
                                    .selectable_label(state.active_track.as_deref() == Some(&tr.name), format!("{} ({} parts)", tr.name, tr.n_parts))
                                    .clicked()
                                {
                                    actions.switch_track = Some(tr.name.clone());
                                }
                            }
                        });
                }
            }

            ui.separator();
            ui.toggle_value(&mut state.show_left_panel, "Parts");
            ui.toggle_value(&mut state.show_right_panel, "Camera & Overlays");
            ui.toggle_value(&mut state.show_telemetry_panel, "Telemetry (T)");

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("🎬 Present (P)").clicked() {
                    state.presentation_mode = true;
                }
                if ui.small_button("F11").clicked() {
                    actions.toggle_fullscreen = true;
                }
                ui.separator();
                let n_str = bundle
                    .map(|b| format!("{}k splats", b.manifest.n_gaussians / 1000))
                    .unwrap_or_default();
                ui.weak(format!("{:.0} FPS ({:.1} ms) | {} | {}", state.fps, state.frame_ms, n_str, state.gpu_name));
            });
        });
    });

    // Bottom timeline + optional telemetry drawer
    egui::TopBottomPanel::bottom("bottom_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            if ui.button(if state.playing { "⏸ Pause" } else { "▶ Play" }).clicked() {
                state.playing = !state.playing;
            }
            let n_frames = bundle.map(|b| b.manifest.n_frames).unwrap_or(1).max(1);
            let mut frame_f = state.time_norm * (n_frames as f32);
            ui.label("Time:");
            if ui.add(egui::Slider::new(&mut frame_f, 0.0..=(n_frames as f32 - 0.01)).max_decimals(1).suffix(format!(" / {n_frames}"))).changed() {
                state.time_norm = (frame_f / (n_frames as f32)).clamp(0.0, 0.9999);
            }
            ui.separator();
            ui.label("Speed:");
            ui.add(egui::Slider::new(&mut state.playback_speed, 0.1..=2.5).suffix("x").max_decimals(1));
            if ui
                .button(match state.loop_mode {
                    LoopMode::Loop => "🔁 Loop",
                    LoopMode::PingPong => "↔ PingPong",
                })
                .clicked()
            {
                state.loop_mode = match state.loop_mode {
                    LoopMode::Loop => LoopMode::PingPong,
                    LoopMode::PingPong => LoopMode::Loop,
                };
            }
            ui.separator();
            ui.label("Global Amp:");
            ui.add(egui::Slider::new(&mut state.global_amp, 0.0..=10.0).suffix("x").max_decimals(1));
        });

        if state.show_telemetry_panel {
            ui.separator();
            telemetry_panel::show_telemetry_panel(ui, bundle, state);
        }
    });

    if state.show_left_panel {
        egui::SidePanel::left("left_parts_panel")
            .default_width(280.0)
            .resizable(true)
            .show(ctx, |ui| {
                parts_panel::show_parts_panel(ui, bundle, state, cam);
            });
    }

    if state.show_right_panel {
        egui::SidePanel::right("right_camera_panel")
            .default_width(260.0)
            .resizable(true)
            .show(ctx, |ui| {
                camera_panel::show_camera_panel(ui, bundle, state, cam);
            });
    }

    actions
}
