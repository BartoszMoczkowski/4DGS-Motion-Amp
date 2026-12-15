//! Left panel: Segmentation color blending (0-100% global & per-part), color pickers,
//! solo/visibility, per-part motion amplification, and part focus.

use egui::Ui;
use glam::Vec3;

use crate::bundle::LoadedBundle;
use crate::camera::CameraController;
use crate::state::{AppState, PalettePreset};

pub fn show_parts_panel(
    ui: &mut Ui,
    bundle: Option<&LoadedBundle>,
    state: &mut AppState,
    cam: &mut CameraController,
) {
    ui.heading("Segmentation & Parts");
    ui.separator();

    // Global blend %
    let mut blend_pct = state.global_seg_blend * 100.0;
    ui.horizontal(|ui| {
        ui.label("Color Blend:");
        if ui.add(egui::Slider::new(&mut blend_pct, 0.0..=100.0).suffix("%")).changed() {
            state.global_seg_blend = blend_pct / 100.0;
        }
    });

    ui.horizontal(|ui| {
        if ui.small_button("0% RGB").clicked() { state.global_seg_blend = 0.0; }
        if ui.small_button("40% Tint").clicked() { state.global_seg_blend = 0.4; }
        if ui.small_button("100% Seg").clicked() { state.global_seg_blend = 1.0; }
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label("Palette:");
        if ui.small_button("Tab20").clicked() { state.apply_palette(PalettePreset::Tab20); }
        if ui.small_button("Okabe").clicked() { state.apply_palette(PalettePreset::OkabeIto); }
        if ui.small_button("Neon").clicked() { state.apply_palette(PalettePreset::HighContrast); }
        if ui.small_button("Pastel").clicked() { state.apply_palette(PalettePreset::Pastel); }
        if ui.small_button("Reset").clicked() { state.reset_colors(); }
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.checkbox(&mut state.show_floaters, "Show unlabeled/floaters");
    });
    if state.show_floaters {
        ui.horizontal(|ui| {
            ui.label("Floater opacity:");
            ui.add(egui::Slider::new(&mut state.floater_dim, 0.0..=1.0));
        });
    }

    if state.solo_part.is_some() {
        if ui.button("Clear Solo (Show All)").clicked() {
            state.solo_part = None;
        }
    }

    ui.separator();

    let Some(bundle) = bundle else {
        ui.label("Open a bundle to inspect segmented parts.");
        return;
    };

    let track_tele = state
        .active_track
        .as_ref()
        .and_then(|t| bundle.telemetry.tracks.get(t));

    ui.label(format!("{} parts in active track", state.parts.len()));

    // Sort display indices by peak displacement descending so moving parts appear first
    let mut order: Vec<usize> = (0..state.parts.len()).collect();
    if let Some(tt) = track_tele {
        order.sort_by(|&a, &b| {
            let da = tt.parts.get(a).map(|p| p.peak_displacement).unwrap_or(0.0);
            let db = tt.parts.get(b).map(|p| p.peak_displacement).unwrap_or(0.0);
            db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        for idx in order {
            let peak_disp = track_tele
                .and_then(|tt| tt.parts.get(idx))
                .map(|p| p.peak_displacement)
                .unwrap_or(0.0);
            let centroid = track_tele
                .and_then(|tt| tt.parts.get(idx))
                .map(|p| Vec3::from_array(p.mean_centroid));
            let part_radius = track_tele
                .and_then(|tt| tt.parts.get(idx))
                .map(|p| {
                    let mn = Vec3::from_array(p.aabb_min);
                    let mx = Vec3::from_array(p.aabb_max);
                    (mx - mn).length() * 1.4
                })
                .unwrap_or(1.0);

            let p = &mut state.parts[idx];
            let is_solo = state.solo_part == Some(p.id);

            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.color_edit_button_rgb(&mut p.color);
                    ui.checkbox(&mut p.visible, "");
                    ui.strong(&p.name);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.selectable_label(is_solo, "Solo").clicked() {
                            state.solo_part = if is_solo { None } else { Some(p.id) };
                        }
                        if let Some(c) = centroid {
                            if ui.small_button("Focus").clicked() {
                                cam.focus_point(c, part_radius);
                            }
                        }
                        ui.checkbox(&mut p.selected, "Plot");
                    });
                });

                ui.horizontal(|ui| {
                    ui.weak(format!("{} splats | peak Δ {:.4}", p.count, peak_disp));
                });

                // Per-part amplification
                ui.horizontal(|ui| {
                    ui.label("Amp:");
                    ui.add(egui::Slider::new(&mut p.amp_factor, 0.0..=10.0).suffix("x").max_decimals(1));
                });

                // Optional per-part blend override
                ui.horizontal(|ui| {
                    let mut custom = p.blend_override.is_some();
                    if ui.checkbox(&mut custom, "Custom %").changed() {
                        p.blend_override = if custom { Some(1.0) } else { None };
                    }
                    if let Some(ref mut b) = p.blend_override {
                        let mut pct = *b * 100.0;
                        if ui.add(egui::Slider::new(&mut pct, 0.0..=100.0).suffix("%")).changed() {
                            *b = pct / 100.0;
                        }
                    }
                });
            });
            ui.add_space(2.0);
        }
    });
}
