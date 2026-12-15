//! Multi-pass wgpu 4DGS Renderer:
//!   Pass 1: preprocess.wgsl (4D deformation + amplification + color blend + projection + culling)
//!   Pass 2: radix_sort.wgsl (16-bit GPU back-to-front depth sort)
//!   Pass 3: splat.wgsl      (instanced indirect Gaussian splat rasterizer)
//!   Pass 4: overlay.wgsl    (3D motion trails, vectors, camera frustums, grid)

pub mod overlays;
pub mod radix_sort;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::bundle::{LoadedBundle, MAX_GPU_PARTS};
use crate::camera::CameraController;
use crate::state::AppState;

use self::overlays::OverlayRenderer;
use self::radix_sort::GpuRadixSort;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PreprocessUniforms {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    viewport: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
    counts: [u32; 4],
    time_weights: [[f32; 4]; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PartParamGpu {
    color: [f32; 4],
    amp_factor: f32,
    blend_override: f32,
    visible: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplatUniforms {
    viewport: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

struct SceneGpuResources {
    n_gaussians: usize,
    n_modes: usize,
    has_seg: bool,
    seg_buf: wgpu::Buffer,
    preprocess_bg: wgpu::BindGroup,
    splat_bg: wgpu::BindGroup,
    sort_bg0: wgpu::BindGroup,
    sort_bg1: wgpu::BindGroup,
    draw_args_buf: wgpu::Buffer,
    radix_sort: GpuRadixSort,
}

pub struct SplatRenderer {
    preprocess_pipeline: wgpu::ComputePipeline,
    preprocess_bgl: wgpu::BindGroupLayout,
    splat_pipeline: wgpu::RenderPipeline,
    splat_bgl: wgpu::BindGroupLayout,
    preprocess_uniform_buf: wgpu::Buffer,
    splat_uniform_buf: wgpu::Buffer,
    part_params_buf: wgpu::Buffer,
    overlay: OverlayRenderer,
    scene: Option<SceneGpuResources>,
}

impl SplatRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let pre_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("preprocess_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/preprocess.wgsl").into()),
        });
        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/splat.wgsl").into()),
        });

        let ro_storage = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let preprocess_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preprocess_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_storage(1, wgpu::ShaderStages::COMPUTE),
                ro_storage(2, wgpu::ShaderStages::COMPUTE),
                ro_storage(3, wgpu::ShaderStages::COMPUTE),
                ro_storage(4, wgpu::ShaderStages::COMPUTE),
                rw_storage(5),
                rw_storage(6),
                rw_storage(7),
                rw_storage(8),
            ],
        });

        let pre_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preprocess_pl"),
            bind_group_layouts: &[&preprocess_bgl],
            push_constant_ranges: &[],
        });

        let preprocess_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("preprocess_pipeline"),
            layout: Some(&pre_pl),
            module: &pre_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let splat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_storage(1, wgpu::ShaderStages::VERTEX),
                ro_storage(2, wgpu::ShaderStages::VERTEX),
            ],
        });

        let splat_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat_pl"),
            bind_group_layouts: &[&splat_bgl],
            push_constant_ranges: &[],
        });

        let splat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splat_pipeline"),
            layout: Some(&splat_pl),
            vertex: wgpu::VertexState {
                module: &splat_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &splat_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let preprocess_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preprocess_uniforms"),
            size: std::mem::size_of::<PreprocessUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let splat_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat_uniforms"),
            size: std::mem::size_of::<SplatUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let part_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("part_params"),
            size: (MAX_GPU_PARTS * std::mem::size_of::<PartParamGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let overlay = OverlayRenderer::new(device, target_format);

        Self {
            preprocess_pipeline,
            preprocess_bgl,
            splat_pipeline,
            splat_bgl,
            preprocess_uniform_buf,
            splat_uniform_buf,
            part_params_buf,
            overlay,
            scene: None,
        }
    }

    pub fn load_bundle(&mut self, device: &wgpu::Device, bundle: &LoadedBundle, active_track: Option<&str>) {
        let n = bundle.manifest.n_gaussians.max(1);
        let splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splats_buf"),
            contents: &bundle.splats_mmap,
            usage: wgpu::BufferUsages::STORAGE,
        });

        let motion_bytes: &[u8] = match &bundle.motion_mmap {
            Some(m) if !m.is_empty() => m,
            _ => &[0u8; 16],
        };
        let motion_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("motion_coeffs_buf"),
            contents: motion_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        let seg_words = ((n + 1) / 2).max(1);
        let seg_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seg_packed_buf"),
            size: (seg_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("projected_splats_buf"),
            size: (n as u64) * 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let sort_keys_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sort_keys_a"),
            size: (n as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sort_vals_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sort_vals_a"),
            size: (n as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let draw_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("draw_args_buf"),
            contents: bytemuck::bytes_of(&DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        });

        let preprocess_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("preprocess_bg"),
            layout: &self.preprocess_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.preprocess_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: motion_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: seg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.part_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: projected_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: sort_keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: sort_vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: draw_args_buf.as_entire_binding() },
            ],
        });

        let splat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splat_bg"),
            layout: &self.splat_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.splat_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: projected_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sort_vals_a.as_entire_binding() },
            ],
        });

        let radix_sort = GpuRadixSort::new(device, n);
        let (sort_bg0, sort_bg1) = radix_sort.create_bind_groups(device, &draw_args_buf, &sort_keys_a, &sort_vals_a);

        let has_seg = active_track.and_then(|t| bundle.seg_tracks_u16.get(t)).is_some();

        self.scene = Some(SceneGpuResources {
            n_gaussians: bundle.manifest.n_gaussians,
            n_modes: bundle.manifest.n_modes,
            has_seg,
            seg_buf,
            preprocess_bg,
            splat_bg,
            sort_bg0,
            sort_bg1,
            draw_args_buf,
            radix_sort,
        });
    }

    pub fn upload_seg_track(&mut self, queue: &wgpu::Queue, bundle: &LoadedBundle, track_name: &str) {
        if let Some(scene) = &mut self.scene {
            if let Some(labels) = bundle.seg_tracks_u16.get(track_name) {
                queue.write_buffer(&scene.seg_buf, 0, bytemuck::cast_slice(labels));
                scene.has_seg = true;
            } else {
                scene.has_seg = false;
            }
        }
    }

    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        bundle: &LoadedBundle,
        state: &AppState,
        cam: &CameraController,
    ) {
        let Some(scene) = &self.scene else {
            return;
        };

        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let aspect = w / h;
        let view = cam.view_matrix();
        let proj = cam.proj_matrix(aspect);

        let fy = 0.5 * h / (cam.fov_y * 0.5).tan();
        let fx = fy; // square pixels

        let active_splats = ((scene.n_gaussians as f32) * (state.splat_budget_pct / 100.0))
            .round()
            .clamp(1.0, scene.n_gaussians as f32) as u32;

        // Pack temporal basis weights
        let weights = bundle.sample_basis_weights(state.time_norm);
        let mut tw = [[0.0f32; 4]; 8];
        for i in 0..8 {
            tw[i] = [weights[i * 4], weights[i * 4 + 1], weights[i * 4 + 2], weights[i * 4 + 3]];
        }

        let pre_u = PreprocessUniforms {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            viewport: [w, h, fx, fy],
            params0: [cam.near, cam.far, state.global_amp, state.global_seg_blend],
            params1: [state.splat_scale_mult, state.floater_dim, 0.0, 0.0],
            counts: [
                active_splats,
                scene.n_modes as u32,
                if state.show_floaters { 1 } else { 0 },
                if scene.has_seg { 1 } else { 0 },
            ],
            time_weights: tw,
        };
        queue.write_buffer(&self.preprocess_uniform_buf, 0, bytemuck::bytes_of(&pre_u));
        queue.write_buffer(
            &self.splat_uniform_buf,
            0,
            bytemuck::bytes_of(&SplatUniforms { viewport: [w, h, 0.0, 0.0] }),
        );

        // Upload per-part params (color, amp, blend override, visibility)
        let mut gpu_parts = [PartParamGpu {
            color: [0.8, 0.8, 0.8, 1.0],
            amp_factor: 1.0,
            blend_override: -1.0,
            visible: 1,
            _pad: 0,
        }; MAX_GPU_PARTS];
        for p in &state.parts {
            if p.id < MAX_GPU_PARTS {
                let vis = match state.solo_part {
                    Some(s) => p.id == s,
                    None => p.visible,
                };
                gpu_parts[p.id] = PartParamGpu {
                    color: [p.color[0], p.color[1], p.color[2], 1.0],
                    amp_factor: p.amp_factor,
                    blend_override: p.blend_override.unwrap_or(-1.0),
                    visible: if vis { 1 } else { 0 },
                    _pad: 0,
                };
            }
        }
        queue.write_buffer(&self.part_params_buf, 0, bytemuck::cast_slice(&gpu_parts));

        // Reset indirect draw counter to 0
        queue.write_buffer(
            &scene.draw_args_buf,
            0,
            bytemuck::bytes_of(&DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }),
        );

        // Update 3D motion & camera overlays
        self.overlay.update(device, queue, proj * view, bundle, state, cam);

        // Pass 1: Compute preprocess
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splat_preprocess"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.preprocess_pipeline);
            pass.set_bind_group(0, &scene.preprocess_bg, &[]);
            let wgs = (active_splats + 255) / 256;
            pass.dispatch_workgroups(wgs, 1, 1);
        }

        // Pass 2: 16-bit GPU Radix Sort
        scene.radix_sort.encode(encoder, &scene.sort_bg0, &scene.sort_bg1, active_splats);

        // Pass 3 & 4: Render splats + 3D motion overlays
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splat_and_overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: state.bg_color[0] as f64,
                            g: state.bg_color[1] as f64,
                            b: state.bg_color[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.splat_pipeline);
            rpass.set_bind_group(0, &scene.splat_bg, &[]);
            rpass.draw_indirect(&scene.draw_args_buf, 0);

            self.overlay.render(&mut rpass);
        }
    }
}
