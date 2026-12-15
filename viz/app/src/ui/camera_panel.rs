//! Right panel: Camera mode (Free-float / Camera POV Path / Auto-Orbit),
//! capture camera list, presenter bookmarks, 3D motion overlays, and performance/LOD controls.

use egui::Ui;

use crate::bundle::LoadedBundle;
use crate::camera::{CameraController, CameraMode};
use crate::state::AppState;

pub fn show_camera_panel(
    ui: &mut Ui,
    bundle: Option<&LoadedBundle>,
    state: &mut AppState,
    cam: &mut CameraController,
) {
    let cameras = bundle.map(|b| b.manifest.cameras.as_slice()).unwrap_or(&[]);

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.heading("Camera Navigation");
        ui.separator();

        ui.horizontal(|ui| {
            ui.selectable_value(&mut cam.mode, CameraMode::FreeFloat, "Free-Float");
            ui.selectable_value(&mut cam.mode, CameraMode::CameraPath, "Cam Path");
            ui.selectable_value(&mut cam.mode, CameraMode::AutoOrbit, "Orbit");
        });

        ui.horizontal(|ui| {
            if ui.button("Reset View").clicked() {
                cam.reset_view(cameras);
            }
            if ui.button("Save Bookmark").clicked() {
                cam.save_bookmark();
            }
        });

        match cam.mode {
            CameraMode::FreeFloat => {
                ui.weak("Drag: Orbit | Right/Mid: Pan | Scroll: Zoom | WASD/QE: Fly");
                ui.horizontal(|ui| {
                    ui.label("Fly Speed:");
                    ui.add(egui::Slider::new(&mut cam.move_speed, 0.2..=20.0));
                });
            }
            CameraMode::CameraPath => {
                ui.horizontal(|ui| {
                    ui.label("Path Speed:");
                    ui.add(egui::Slider::new(&mut cam.path_speed, 0.01..=0.5));
                });
                ui.checkbox(&mut cam.path_loop, "Loop Camera Path");
                ui.checkbox(&mut cam.path_sort_orbit, "Sort Cameras by Orbit Angle");
                ui.horizontal(|ui| {
                    ui.label("Progress:");
                    ui.add(egui::Slider::new(&mut cam.path_t, 0.0..=1.0));
                });
            }
            CameraMode::AutoOrbit => {
                ui.horizontal(|ui| {
                    ui.label("Orbit Speed:");
                    ui.add(egui::Slider::new(&mut cam.orbit_speed, -2.0..=2.0).suffix(" rad/s"));
                });
            }
        }

        // Capture Camera POVs
        if !cameras.is_empty() {
            ui.add_space(6.0);
            ui.collapsing(format!("Capture Cameras ({})", cameras.len()), |ui| {
                for (idx, c) in cameras.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if let Some(en) = cam.path_enabled_cams.get_mut(idx) {
                            ui.checkbox(en, "");
                        }
                        let active = cam.active_pov_idx == Some(idx);
                        if ui.selectable_label(active, &c.name).clicked() {
                            cam.snap_to_camera(c, idx, 0.45);
                        }
                        ui.weak(format!("FOV {:.0}°", c.fov_y.to_degrees()));
                    });
                }
            });
        }

        // Bookmarks
        if !cam.bookmarks.is_empty() {
            ui.add_space(4.0);
            ui.collapsing(format!("Bookmarks ({})", cam.bookmarks.len()), |ui| {
                let mut to_apply = None;
                let mut to_remove = None;
                for (i, bm) in cam.bookmarks.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.button(&bm.name).clicked() {
                            to_apply = Some(bm.clone());
                        }
                        if ui.small_button("✕").clicked() {
                            to_remove = Some(i);
                        }
                    });
                }
                if let Some(bm) = to_apply {
                    cam.apply_bookmark(&bm);
                }
                if let Some(i) = to_remove {
                    cam.bookmarks.remove(i);
                }
            });
        }

        ui.add_space(8.0);
        ui.heading("3D Motion Overlays");
        ui.separator();
        ui.checkbox(&mut state.show_trails, "Part Centroid Trails");
        ui.checkbox(&mut state.show_vectors, "3D Displacement Vectors");
        if state.show_vectors {
            ui.horizontal(|ui| {
                ui.label("Vector Scale:");
                ui.add(egui::Slider::new(&mut state.vector_scale, 0.5..=20.0).suffix("x"));
            });
        }
        ui.checkbox(&mut state.show_bboxes, "Selected Part Bounding Boxes");
        ui.checkbox(&mut state.show_cameras, "Capture Camera Frustums");
        ui.checkbox(&mut state.show_grid, "Reference Grid & Axes");

        ui.add_space(8.0);
        ui.heading("Quality & Performance");
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("FPS Cap:");
            ui.selectable_value(&mut state.fps_cap, 30, "30");
            ui.selectable_value(&mut state.fps_cap, 60, "60");
            ui.selectable_value(&mut state.fps_cap, 120, "120");
            ui.selectable_value(&mut state.fps_cap, 0, "Max");
        });
        ui.horizontal(|ui| {
            ui.label("Splat Budget:");
            ui.add(egui::Slider::new(&mut state.splat_budget_pct, 10.0..=100.0).suffix("%"));
        });
        ui.horizontal(|ui| {
            ui.label("Splat Size:");
            ui.add(egui::Slider::new(&mut state.splat_scale_mult, 0.25..=2.0).suffix("x"));
        });
        ui.horizontal(|ui| {
            ui.label("Background:");
            ui.color_edit_button_rgb(&mut state.bg_color);
        });
    });
}
