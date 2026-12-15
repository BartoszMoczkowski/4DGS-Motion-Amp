//! Bottom telemetry drawer: synchronized 3D displacement vs time & FFT frequency spectrum plots.

use egui::{Color32, Ui};
use egui_plot::{Legend, Line, Plot, PlotPoints, VLine};

use crate::bundle::LoadedBundle;
use crate::state::AppState;

pub fn show_telemetry_panel(ui: &mut Ui, bundle: Option<&LoadedBundle>, state: &AppState) {
    let Some(bundle) = bundle else {
        ui.label("No bundle loaded.");
        return;
    };

    let Some(ref track_name) = state.active_track else {
        ui.label("No segmentation track active.");
        return;
    };

    let Some(track) = bundle.telemetry.tracks.get(track_name) else {
        ui.label("No telemetry available for this track.");
        return;
    };

    // Eval metrics summary bar if present
    if !bundle.manifest.eval_metrics.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Eval Metrics:");
            for (k, m) in &bundle.manifest.eval_metrics {
                if let Some(ari) = m.get("ari") {
                    let iou = m.get("mean_iou").copied().unwrap_or(0.0);
                    ui.weak(format!("{k}: ARI={ari:.3}, IoU={iou:.3}  |"));
                }
            }
        });
    }

    let n_frames = bundle.manifest.n_frames.max(1);
    let current_frame = state.time_norm.rem_euclid(1.0) * (n_frames as f32);

    ui.columns(2, |cols| {
        // Left: 3D Displacement Magnitude vs Frame (synced with playhead)
        cols[0].strong("3D Part Displacement Magnitude (live playhead)");
        Plot::new("disp_plot")
            .height(175.0)
            .legend(Legend::default())
            .x_axis_label("Frame")
            .y_axis_label("||Δp|| (scene units)")
            .show(&mut cols[0], |plot_ui| {
                plot_ui.vline(
                    VLine::new(current_frame as f64)
                        .color(Color32::from_rgb(255, 220, 80))
                        .width(1.5),
                );
                for p_ui in state.parts.iter().filter(|p| p.selected) {
                    if let Some(pt) = track.parts.get(p_ui.id) {
                        let eff_amp = state.global_amp * p_ui.amp_factor;
                        let pts: PlotPoints = pt
                            .disp_curve
                            .iter()
                            .enumerate()
                            .map(|(f, d)| {
                                let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * eff_amp;
                                [f as f64, mag as f64]
                            })
                            .collect();
                        let c = Color32::from_rgb(
                            (p_ui.color[0] * 255.0) as u8,
                            (p_ui.color[1] * 255.0) as u8,
                            (p_ui.color[2] * 255.0) as u8,
                        );
                        plot_ui.line(Line::new(pts).name(&p_ui.name).color(c).width(1.8));
                    }
                }
            });

        // Right: FFT Frequency Spectrum
        cols[1].strong("FFT Vibration Spectrum (3-axis combined)");
        Plot::new("fft_plot")
            .height(175.0)
            .legend(Legend::default())
            .x_axis_label("Frequency (Hz)")
            .y_axis_label("Amplitude")
            .show(&mut cols[1], |plot_ui| {
                for p_ui in state.parts.iter().filter(|p| p.selected) {
                    if let Some(pt) = track.parts.get(p_ui.id) {
                        let pts: PlotPoints = track
                            .freqs_hz
                            .iter()
                            .zip(pt.fft_mag.iter())
                            .map(|(&hz, &mag)| [hz as f64, mag as f64])
                            .collect();
                        let c = Color32::from_rgb(
                            (p_ui.color[0] * 255.0) as u8,
                            (p_ui.color[1] * 255.0) as u8,
                            (p_ui.color[2] * 255.0) as u8,
                        );
                        plot_ui.line(
                            Line::new(pts)
                                .name(format!("{} ({:.1} Hz)", p_ui.name, pt.dominant_freq_hz))
                                .color(c)
                                .width(1.8),
                        );
                    }
                }
            });
    });
}
