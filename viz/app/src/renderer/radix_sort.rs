//! 100% GPU-resident 2-pass 8-bit (16-bit depth key) parallel radix sort in wgpu.

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SortParams {
    shift: u32,
    total_wgs: u32,
    _pad0: u32,
    _pad1: u32,
}

pub struct GpuRadixSort {
    histogram_pipeline: wgpu::ComputePipeline,
    prefix_sum_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_pass0: wgpu::Buffer,
    params_pass1: wgpu::Buffer,
    wg_hist_buf: wgpu::Buffer,
    keys_b: wgpu::Buffer,
    vals_b: wgpu::Buffer,
    total_wgs: u32,
}

impl GpuRadixSort {
    pub fn new(device: &wgpu::Device, max_elements: usize) -> Self {
        let max_elems = max_elements.max(256);
        let total_wgs = ((max_elems + 255) / 256) as u32;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radix_sort_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/radix_sort.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radix_sort_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radix_sort_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let histogram_pipeline = make_pipe("histogram");
        let prefix_sum_pipeline = make_pipe("prefix_sum");
        let scatter_pipeline = make_pipe("scatter");

        let make_params = |shift: u32| {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sort_params"),
                contents: bytemuck::bytes_of(&SortParams {
                    shift,
                    total_wgs,
                    _pad0: 0,
                    _pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };

        let params_pass0 = make_params(0);
        let params_pass1 = make_params(8);

        let wg_hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_wg_hist"),
            size: (256u64 * (total_wgs as u64) * 4).max(1024),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let buf_bytes = (max_elems as u64) * 4;
        let keys_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_keys_b"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let vals_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("radix_vals_b"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        Self {
            histogram_pipeline,
            prefix_sum_pipeline,
            scatter_pipeline,
            bind_group_layout,
            params_pass0,
            params_pass1,
            wg_hist_buf,
            keys_b,
            vals_b,
            total_wgs,
        }
    }

    pub fn create_bind_groups(
        &self,
        device: &wgpu::Device,
        draw_args: &wgpu::Buffer,
        keys_a: &wgpu::Buffer,
        vals_a: &wgpu::Buffer,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radix_bg_pass0"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params_pass0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: draw_args.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.keys_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.vals_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.wg_hist_buf.as_entire_binding() },
            ],
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radix_bg_pass1"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params_pass1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: draw_args.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.keys_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.vals_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.wg_hist_buf.as_entire_binding() },
            ],
        });
        (bg0, bg1)
    }

    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bg0: &wgpu::BindGroup,
        bg1: &wgpu::BindGroup,
        active_splats: u32,
    ) {
        let dispatch_wgs = ((active_splats + 255) / 256).min(self.total_wgs).max(1);
        for bg in [bg0, bg1] {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("radix_histogram"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.histogram_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(dispatch_wgs, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("radix_prefix_sum"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.prefix_sum_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("radix_scatter"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.scatter_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(dispatch_wgs, 1, 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::DeviceExt;

    #[test]
    fn shaders_compile_and_gpu_radix_sort_is_exact() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        }) else {
            // Headless CI without GPU or software rasterizer: skip GPU execution
            return;
        };

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor::default(),
            None,
        ))
        .expect("create device");

        // 1. Validate all 4 WGSL shaders compile cleanly via wgpu/naga
        let _ = crate::renderer::SplatRenderer::new(&device, wgpu::TextureFormat::Bgra8Unorm);

        // 2. Run 16-bit GpuRadixSort on 1500 pseudo-random keys and verify exact sort
        let n = 1500usize;
        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        let mut x: u32 = 0x1234_5678;
        for i in 0..n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            keys.push(x & 0xFFFF);
            vals.push(i as u32);
        }

        let draw_args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_draw_args"),
            contents: bytemuck::cast_slice(&[6u32, n as u32, 0u32, 0u32]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let keys_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_keys"),
            contents: bytemuck::cast_slice(&keys),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let vals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_vals"),
            contents: bytemuck::cast_slice(&vals),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let sorter = GpuRadixSort::new(&device, n);
        let (bg0, bg1) = sorter.create_bind_groups(&device, &draw_args, &keys_buf, &vals_buf);

        let readback_keys = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_keys"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_vals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_vals"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&Default::default());
        sorter.encode(&mut enc, &bg0, &bg1, n as u32);
        enc.copy_buffer_to_buffer(&keys_buf, 0, &readback_keys, 0, (n * 4) as u64);
        enc.copy_buffer_to_buffer(&vals_buf, 0, &readback_vals, 0, (n * 4) as u64);
        queue.submit(std::iter::once(enc.finish()));

        let k_slice = readback_keys.slice(..);
        let v_slice = readback_vals.slice(..);
        k_slice.map_async(wgpu::MapMode::Read, |_| {});
        v_slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);

        let out_keys: Vec<u32> = bytemuck::cast_slice(&k_slice.get_mapped_range()).to_vec();
        let out_vals: Vec<u32> = bytemuck::cast_slice(&v_slice.get_mapped_range()).to_vec();

        // Check sorted order and key-value correspondence
        for i in 1..n {
            assert!(out_keys[i - 1] <= out_keys[i], "unsorted at {i}: {} > {}", out_keys[i - 1], out_keys[i]);
        }
        for i in 0..n {
            let orig_idx = out_vals[i] as usize;
            assert_eq!(keys[orig_idx], out_keys[i], "value mismatch at {i}");
        }
    }
}
