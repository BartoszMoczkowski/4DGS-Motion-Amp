// Pass 3: Instanced Gaussian Splat rasterizer (back-to-front premultiplied alpha).

struct ProjectedSplat {
    ndc_x: f32,
    ndc_y: f32,
    conic_a: f32,
    conic_b: f32,
    conic_c: f32,
    radius_px: f32,
    color_rgba: u32,
    _pad: u32,
};

struct SplatUniforms {
    viewport: vec4<f32>, // width, height, 0, 0
};

@group(0) @binding(0) var<uniform> su: SplatUniforms;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(2) var<storage, read> sorted_vals: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) offset_px: vec2<f32>,
    @location(1) conic: vec3<f32>,
    @location(2) color_alpha: vec4<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) v_idx: u32,
    @builtin(instance_index) i_idx: u32,
) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = quad[v_idx];
    let splat_id = sorted_vals[i_idx];
    let p = projected[splat_id];

    let offset_px = corner * p.radius_px;
    let delta_ndc = vec2<f32>(
        offset_px.x * 2.0 / su.viewport.x,
        offset_px.y * 2.0 / su.viewport.y,
    );

    var out: VsOut;
    out.clip_pos = vec4<f32>(p.ndc_x + delta_ndc.x, p.ndc_y + delta_ndc.y, 0.0, 1.0);
    out.offset_px = offset_px;
    out.conic = vec3<f32>(p.conic_a, p.conic_b, p.conic_c);
    out.color_alpha = unpack4x8unorm(p.color_rgba);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let d = in.offset_px;
    let power = -0.5 * (in.conic.x * d.x * d.x + 2.0 * in.conic.y * d.x * d.y + in.conic.z * d.y * d.y);
    if (power > 0.0) {
        discard;
    }
    let alpha = min(0.99, in.color_alpha.a * exp(power));
    if (alpha < (1.0 / 255.0)) {
        discard;
    }
    // Premultiplied alpha output
    return vec4<f32>(in.color_alpha.rgb * alpha, alpha);
}
