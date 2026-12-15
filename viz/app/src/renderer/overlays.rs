//! 3D line/arrow/frustum overlay renderer:
//! - Part centroid trajectory trails (scaled live by global_amp * part_amp!)
//! - Instantaneous 3D displacement vectors (arrows with arrowheads)
//! - Selected part AABB wireframes
//! - Capture camera wireframe frustums + camera spline preview
//! - Reference ground grid & world coordinate axes

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::bundle::LoadedBundle;
use crate::camera::{sample_camera_spline, CameraController};
use crate::state::AppState;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OverlayUniforms {
    view_proj: [[f32; 4]; 4],
}

pub struct OverlayRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_buf: wgpu::Buffer,
    vertex_cap: usize,
    vertex_count: u32,
    cpu_verts: Vec<LineVertex>,
}

impl OverlayRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("overlay_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/overlay.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("overlay_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("overlay_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 12,
                            shader_location: 1,
                        },
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay_uniforms"),
            size: std::mem::size_of::<OverlayUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let vertex_cap = 32_768;
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay_verts"),
            size: (vertex_cap * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            uniform_buf,
            bind_group,
            vertex_buf,
            vertex_cap,
            vertex_count: 0,
            cpu_verts: Vec::with_capacity(8192),
        }
    }

    fn push_line(&mut self, a: Vec3, b: Vec3, color: [f32; 4]) {
        self.cpu_verts.push(LineVertex { pos: a.to_array(), color });
        self.cpu_verts.push(LineVertex { pos: b.to_array(), color });
    }

    fn push_arrow(&mut self, origin: Vec3, tip: Vec3, color: [f32; 4]) {
        let d = tip - origin;
        let len = d.length();
        if len < 1e-5 {
            return;
        }
        self.push_line(origin, tip, color);
        let dir = d / len;
        let perp1 = if dir.y.abs() < 0.9 {
            dir.cross(Vec3::Y).normalize()
        } else {
            dir.cross(Vec3::X).normalize()
        };
        let perp2 = dir.cross(perp1).normalize();
        let head_len = (len * 0.22).min(0.15);
        let head_w = head_len * 0.45;
        let base = tip - dir * head_len;
        self.push_line(tip, base + perp1 * head_w, color);
        self.push_line(tip, base - perp1 * head_w, color);
        self.push_line(tip, base + perp2 * head_w, color);
        self.push_line(tip, base - perp2 * head_w, color);
    }

    fn push_aabb(&mut self, mn: Vec3, mx: Vec3, color: [f32; 4]) {
        let c = [
            Vec3::new(mn.x, mn.y, mn.z),
            Vec3::new(mx.x, mn.y, mn.z),
            Vec3::new(mx.x, mx.y, mn.z),
            Vec3::new(mn.x, mx.y, mn.z),
            Vec3::new(mn.x, mn.y, mx.z),
            Vec3::new(mx.x, mn.y, mx.z),
            Vec3::new(mx.x, mx.y, mx.z),
            Vec3::new(mn.x, mx.y, mx.z),
        ];
        let edges = [
            (0,1),(1,2),(2,3),(3,0),
            (4,5),(5,6),(6,7),(7,4),
            (0,4),(1,5),(2,6),(3,7),
        ];
        for (a, b) in edges {
            self.push_line(c[a], c[b], color);
        }
    }

    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        bundle: &LoadedBundle,
        state: &AppState,
        cam_ctrl: &CameraController,
    ) {
        self.cpu_verts.clear();
        let radius = bundle.manifest.scene_bounds.radius.max(0.5);
        let center = Vec3::from_array(bundle.manifest.scene_bounds.center);

        // 1. Subtle reference ground grid + origin axes
        if state.show_grid {
            let up = cam_ctrl.world_up.normalize_or_zero();
            let u = if up.y.abs() < 0.9 { up.cross(Vec3::Y).normalize() } else { up.cross(Vec3::X).normalize() };
            let v = up.cross(u).normalize();
            let base = center - up * (radius * 0.65);
            let half = radius * 1.5;
            let steps = 10i32;
            let grid_col = [0.45, 0.50, 0.58, 0.22];
            for i in -steps..=steps {
                let f = (i as f32) / (steps as f32) * half;
                self.push_line(base + u * f - v * half, base + u * f + v * half, grid_col);
                self.push_line(base + v * f - u * half, base + v * f + u * half, grid_col);
            }
            let ax_len = radius * 0.35;
            self.push_line(center, center + Vec3::X * ax_len, [0.95, 0.25, 0.25, 0.75]);
            self.push_line(center, center + Vec3::Y * ax_len, [0.25, 0.95, 0.35, 0.75]);
            self.push_line(center, center + Vec3::Z * ax_len, [0.30, 0.55, 1.00, 0.75]);
        }

        // 2. Capture camera wireframe frustums + spline path preview
        if state.show_cameras && !bundle.manifest.cameras.is_empty() {
            let f_size = radius * 0.12;
            for (idx, cam) in bundle.manifest.cameras.iter().enumerate() {
                let p = cam.pos_vec();
                let fwd = cam.forward_vec();
                let up = cam.up_vec();
                let right = cam.right_vec();
                let aspect = (cam.width as f32) / (cam.height.max(1) as f32);
                let h = f_size * (cam.fov_y * 0.5).tan();
                let w = h * aspect;
                let fc = p + fwd * f_size;
                let tl = fc - right * w + up * h;
                let tr = fc + right * w + up * h;
                let br = fc + right * w - up * h;
                let bl = fc - right * w - up * h;

                let is_active = cam_ctrl.active_pov_idx == Some(idx);
                let col = if is_active {
                    [1.0, 0.85, 0.20, 0.95]
                } else {
                    [0.55, 0.82, 1.0, 0.55]
                };
                self.push_line(p, tl, col);
                self.push_line(p, tr, col);
                self.push_line(p, br, col);
                self.push_line(p, bl, col);
                self.push_line(tl, tr, col);
                self.push_line(tr, br, col);
                self.push_line(br, bl, col);
                self.push_line(bl, tl, col);
            }

            // Draw smooth spline preview connecting enabled capture cameras in path order
            let active_cams = cam_ctrl.ordered_path_cameras(&bundle.manifest.cameras);
            if active_cams.len() >= 2 {
                let samples = 64;
                let path_col = [0.35, 0.85, 1.0, 0.35];
                let mut prev = sample_camera_spline(&active_cams, 0.0, cam_ctrl.path_loop).0;
                for s in 1..=samples {
                    let t = (s as f32) / (samples as f32);
                    let cur = sample_camera_spline(&active_cams, t, cam_ctrl.path_loop).0;
                    self.push_line(prev, cur, path_col);
                    prev = cur;
                }
            }
        }

        // 3. Per-part 3D motion overlays (centroid trails, instantaneous vectors, AABBs)
        if let Some(ref track_name) = state.active_track {
            if let Some(track) = bundle.telemetry.tracks.get(track_name) {
                for p_ui in &state.parts {
                    let is_visible = match state.solo_part {
                        Some(s) => p_ui.id == s,
                        None => p_ui.visible,
                    };
                    if !is_visible {
                        continue;
                    }
                    let Some(pt) = track.parts.get(p_ui.id) else { continue };
                    let mean_c = Vec3::from_array(pt.mean_centroid);
                    let eff_amp = state.global_amp * p_ui.amp_factor;
                    let col_trail = [p_ui.color[0], p_ui.color[1], p_ui.color[2], 0.85];
                    let col_vec = [
                        (p_ui.color[0] + 0.35).min(1.0),
                        (p_ui.color[1] + 0.35).min(1.0),
                        (p_ui.color[2] + 0.35).min(1.0),
                        0.98,
                    ];

                    let n_f = pt.disp_curve.len();
                    if state.show_trails && n_f >= 2 && pt.peak_displacement > 1e-5 {
                        for f in 0..n_f {
                            let f_next = (f + 1) % n_f;
                            let d0 = Vec3::from_array(pt.disp_curve[f]) * eff_amp;
                            let d1 = Vec3::from_array(pt.disp_curve[f_next]) * eff_amp;
                            self.push_line(mean_c + d0, mean_c + d1, col_trail);
                        }
                    }

                    if state.show_vectors && n_f >= 2 && pt.peak_displacement > 1e-5 {
                        let f_pos = state.time_norm.rem_euclid(1.0) * (n_f as f32);
                        let i0 = (f_pos.floor() as usize) % n_f;
                        let i1 = (i0 + 1) % n_f;
                        let frac = f_pos - f_pos.floor();
                        let d0 = Vec3::from_array(pt.disp_curve[i0]);
                        let d1 = Vec3::from_array(pt.disp_curve[i1]);
                        let disp_now = d0.lerp(d1, frac);
                        let tip = mean_c + disp_now * (eff_amp * state.vector_scale);
                        self.push_arrow(mean_c, tip, col_vec);
                    }

                    if state.show_bboxes && p_ui.selected {
                        self.push_aabb(
                            Vec3::from_array(pt.aabb_min),
                            Vec3::from_array(pt.aabb_max),
                            [p_ui.color[0], p_ui.color[1], p_ui.color[2], 0.5],
                        );
                    }
                }
            }
        }

        // Upload uniforms & dynamic vertex buffer
        let u = OverlayUniforms {
            view_proj: view_proj.to_cols_array_2d(),
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        if self.cpu_verts.len() > self.vertex_cap {
            self.vertex_cap = self.cpu_verts.len().next_power_of_two();
            self.vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("overlay_verts"),
                size: (self.vertex_cap * std::mem::size_of::<LineVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        self.vertex_count = self.cpu_verts.len() as u32;
        if !self.cpu_verts.is_empty() {
            queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&self.cpu_verts));
        }
    }

    pub fn render<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}
