//! `amp-viz` — Native Rust (wgpu + egui) 4DGS + Motion Segmentation Presenter.

mod bundle;
mod camera;
mod renderer;
mod state;
mod ui;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalPosition;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

use crate::bundle::{LoadedBundle, SceneBounds};
use crate::camera::CameraController;
use crate::renderer::SplatRenderer;
use crate::state::AppState;
use crate::ui::draw_ui;

#[derive(Parser, Debug)]
#[command(name = "amp-viz", about = "4DGS Motion Amplification Interactive 3D Viewer")]
struct Cli {
    /// Path to an exported visualization bundle directory
    bundle: Option<PathBuf>,
    /// Launch directly in presentation / fullscreen mode
    #[arg(long, short = 'f')]
    fullscreen: bool,
}

struct GpuApp {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    splat_renderer: SplatRenderer,

    bundle: Option<LoadedBundle>,
    state: AppState,
    camera: CameraController,

    last_frame: Instant,
    fps_accum: f32,
    fps_frames: u32,
    left_drag: bool,
    right_drag: bool,
    last_cursor: Option<PhysicalPosition<f64>>,
}

impl GpuApp {
    fn new(window: Arc<Window>, initial_bundle: Option<PathBuf>, start_fullscreen: bool) -> anyhow::Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("No compatible GPU adapter found"))?;

        let gpu_name = adapter.get_info().name;
        log::info!("Using GPU: {gpu_name}");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("amp_viz_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))?;

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let present_mode = wgpu::PresentMode::Fifo;

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let egui_ctx = egui::Context::default();
        egui_ctx.set_visuals(egui::Visuals::dark());
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);
        let splat_renderer = SplatRenderer::new(&device, surface_format);

        let mut state = AppState::new(gpu_name);
        state.presentation_mode = start_fullscreen;
        if start_fullscreen {
            window.set_fullscreen(Some(Fullscreen::Borderless(None)));
        }

        let default_bounds = SceneBounds {
            min: [-1.0, -1.0, -1.0],
            max: [1.0, 1.0, 1.0],
            center: [0.0, 0.0, 0.0],
            radius: 2.0,
        };
        let camera = CameraController::from_bounds(&default_bounds, &[]);

        let mut app = Self {
            window,
            surface,
            device,
            queue,
            surface_config,
            egui_ctx,
            egui_state,
            egui_renderer,
            splat_renderer,
            bundle: None,
            state,
            camera,
            last_frame: Instant::now(),
            fps_accum: 0.0,
            fps_frames: 0,
            left_drag: false,
            right_drag: false,
            last_cursor: None,
        };

        if let Some(path) = initial_bundle {
            if let Err(e) = app.load_bundle_from_path(&path) {
                log::error!("Failed to load initial bundle {}: {e:#}", path.display());
            }
        }

        Ok(app)
    }

    fn load_bundle_from_path(&mut self, path: &PathBuf) -> anyhow::Result<()> {
        let loaded = LoadedBundle::open(path)?;
        self.window
            .set_title(&format!("4DGS Motion Amp — {}", loaded.manifest.run_name));

        let first_track = loaded
            .manifest
            .segmentation_tracks
            .first()
            .map(|t| t.name.clone());

        self.camera = CameraController::from_bounds(&loaded.manifest.scene_bounds, &loaded.manifest.cameras);
        self.splat_renderer
            .load_bundle(&self.device, &loaded, first_track.as_deref());

        if let Some(ref tn) = first_track {
            self.state.load_track_from_bundle(&loaded, tn);
            self.splat_renderer.upload_seg_track(&self.queue, &loaded, tn);
        } else {
            self.state.active_track = None;
            self.state.parts.clear();
        }
        self.state.time_norm = 0.0;
        self.bundle = Some(loaded);
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
    }

    fn render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
        self.last_frame = now;

        self.fps_accum += dt;
        self.fps_frames += 1;
        if self.fps_accum >= 0.35 {
            self.state.fps = (self.fps_frames as f32) / self.fps_accum;
            self.state.frame_ms = 1000.0 / self.state.fps.max(1.0);
            self.fps_accum = 0.0;
            self.fps_frames = 0;
        }

        if let Some(ref b) = self.bundle {
            self.state.tick_playback(dt, b.manifest.n_frames, b.manifest.fps);
            self.camera.update(dt, &b.manifest.cameras);
        } else {
            self.camera.update(dt, &[]);
        }

        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            Err(e) => {
                log::warn!("Surface error: {e:?}");
                return;
            }
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut actions = ui::UiActions {
            open_bundle_dialog: false,
            switch_track: None,
            toggle_fullscreen: false,
        };
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            actions = draw_ui(ctx, self.bundle.as_ref(), &mut self.state, &mut self.camera);
        });

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, image_delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, image_delta);
        }

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        // 1. Render 4DGS splats + 3D motion overlays
        if let Some(ref b) = self.bundle {
            self.splat_renderer.render_frame(
                &self.device,
                &self.queue,
                &mut encoder,
                &view,
                self.surface_config.width,
                self.surface_config.height,
                b,
                &self.state,
                &self.camera,
            );
        } else {
            let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear_empty"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.06,
                            g: 0.07,
                            b: 0.09,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        // 2. Render egui UI on top
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer
                .render(&mut rpass.forget_lifetime(), &tris, &screen_desc);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        // Process deferred UI actions
        if actions.toggle_fullscreen {
            let is_fs = self.window.fullscreen().is_some();
            self.window
                .set_fullscreen(if is_fs { None } else { Some(Fullscreen::Borderless(None)) });
        }
        if let Some(track) = actions.switch_track {
            if let Some(ref b) = self.bundle {
                self.state.load_track_from_bundle(b, &track);
                self.splat_renderer.upload_seg_track(&self.queue, b, &track);
            }
        }
        if actions.open_bundle_dialog {
            if let Some(folder) = rfd::FileDialog::new()
                .set_title("Open 4DGS Visualization Bundle Folder")
                .pick_folder()
            {
                if let Err(e) = self.load_bundle_from_path(&folder) {
                    log::error!("Failed to open {}: {e:#}", folder.display());
                }
            }
        }
    }
}

struct Runner {
    cli: Cli,
    app: Option<GpuApp>,
}

impl ApplicationHandler for Runner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.app.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("4DGS Motion Amp — Interactive 3D Visualizer")
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        match GpuApp::new(window, self.cli.bundle.clone(), self.cli.fullscreen) {
            Ok(app) => self.app = Some(app),
            Err(e) => {
                log::error!("Startup failed: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(app) = &mut self.app else { return };

        let resp = app.egui_state.on_window_event(&app.window, &event);
        if resp.consumed {
            return;
        }

        let wants_ptr = app.egui_ctx.wants_pointer_input();
        let wants_kb = app.egui_ctx.wants_keyboard_input();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => app.resize(size.width, size.height),
            WindowEvent::DroppedFile(path) => {
                let dir = if path.is_file() {
                    path.parent().map(|p| p.to_path_buf()).unwrap_or(path)
                } else {
                    path
                };
                if let Err(e) = app.load_bundle_from_path(&dir) {
                    log::error!("Dropped bundle error: {e:#}");
                }
            }
            WindowEvent::MouseInput { state, button, .. } if !wants_ptr => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => app.left_drag = pressed,
                    MouseButton::Right | MouseButton::Middle => app.right_drag = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(prev) = app.last_cursor {
                    if !wants_ptr {
                        let dx = (position.x - prev.x) as f32;
                        let dy = (position.y - prev.y) as f32;
                        if app.left_drag {
                            app.camera.orbit_drag(dx, dy);
                        } else if app.right_drag {
                            app.camera.pan_drag(dx, dy);
                        }
                    }
                }
                app.last_cursor = Some(position);
            }
            WindowEvent::MouseWheel { delta, .. } if !wants_ptr => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) / 40.0,
                };
                app.camera.zoom_scroll(y);
            }
            WindowEvent::KeyboardInput { event, .. } if !wants_kb => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW => app.camera.fly_keys[0] = pressed,
                        KeyCode::KeyS => app.camera.fly_keys[1] = pressed,
                        KeyCode::KeyA => app.camera.fly_keys[2] = pressed,
                        KeyCode::KeyD => app.camera.fly_keys[3] = pressed,
                        KeyCode::KeyE => app.camera.fly_keys[4] = pressed,
                        KeyCode::KeyQ => app.camera.fly_keys[5] = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => app.camera.shift_held = pressed,
                        KeyCode::Space if pressed => app.state.playing = !app.state.playing,
                        KeyCode::KeyP if pressed => app.state.presentation_mode = !app.state.presentation_mode,
                        KeyCode::KeyT if pressed => app.state.show_telemetry_panel = !app.state.show_telemetry_panel,
                        KeyCode::F11 if pressed => {
                            let is_fs = app.window.fullscreen().is_some();
                            app.window.set_fullscreen(if is_fs { None } else { Some(Fullscreen::Borderless(None)) });
                        }
                        KeyCode::Escape if pressed && app.state.presentation_mode => {
                            app.state.presentation_mode = false;
                        }
                        KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3 | KeyCode::Digit4 |
                        KeyCode::Digit5 | KeyCode::Digit6 | KeyCode::Digit7 | KeyCode::Digit8 |
                        KeyCode::Digit9 if pressed => {
                            let idx = match code {
                                KeyCode::Digit1 => 0,
                                KeyCode::Digit2 => 1,
                                KeyCode::Digit3 => 2,
                                KeyCode::Digit4 => 3,
                                KeyCode::Digit5 => 4,
                                KeyCode::Digit6 => 5,
                                KeyCode::Digit7 => 6,
                                KeyCode::Digit8 => 7,
                                KeyCode::Digit9 => 8,
                                _ => 0,
                            };
                            if let Some(ref b) = app.bundle {
                                if let Some(c) = b.manifest.cameras.get(idx) {
                                    app.camera.snap_to_camera(c, idx, 0.45);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                app.render();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(app) = &self.app {
            if app.state.fps_cap > 0 {
                let target_dt = Duration::from_secs_f64(1.0 / (app.state.fps_cap as f64));
                let next_frame = app.last_frame + target_dt;
                let now = Instant::now();
                if now >= next_frame {
                    app.window.request_redraw();
                    event_loop.set_control_flow(ControlFlow::WaitUntil(now + target_dt));
                } else {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(next_frame));
                }
            } else {
                app.window.request_redraw();
                event_loop.set_control_flow(ControlFlow::Poll);
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();
    let event_loop = EventLoop::new()?;
    let mut runner = Runner { cli, app: None };
    event_loop.run_app(&mut runner)?;
    Ok(())
}
