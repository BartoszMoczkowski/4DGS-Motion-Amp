// Pass 1: 4D temporal deformation + per-part motion amplification + 3D->2D EWA projection
// + per-part segmentation color blending + frustum culling + 16-bit depth key emission.

struct SplatPacked {
    px: f32,
    py: f32,
    pz: f32,
    rot_packed: u32,   // 4x i8 snorm (w, x, y, z)
    scale_xy: u32,     // 2x f16 (sx, sy)
    scale_z_op: u32,   // 2x f16 (sz, opacity)
    color_rgba: u32,   // 4x u8 unorm (r, g, b, 255)
    flags: u32,
};

struct MotionCoeff {
    xy: u32, // 2x f16 (dx, dy)
    zw: u32, // 2x f16 (dz, 0)
};

struct PartParam {
    color: vec4<f32>,
    amp_factor: f32,
    blend_override: f32, // < 0.0 => use global_seg_blend
    visible: u32,
    _pad: u32,
};

struct ProjectedSplat {
    ndc_x: f32,
    ndc_y: f32,
    conic_a: f32,
    conic_b: f32,
    conic_c: f32,
    radius_px: f32,
    color_rgba: u32, // pack4x8unorm(r, g, b, opacity)
    _pad: u32,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct Uniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    viewport: vec4<f32>, // width, height, focal_x, focal_y
    params0: vec4<f32>,  // near, far, global_amp, global_seg_blend
    params1: vec4<f32>,  // splat_scale_mult, floater_dim, 0.0, 0.0
    counts: vec4<u32>,   // active_splats, n_modes, show_floaters, has_seg
    time_weights: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> splats: array<SplatPacked>;
@group(0) @binding(2) var<storage, read> motion_coeffs: array<MotionCoeff>;
@group(0) @binding(3) var<storage, read> seg_packed: array<u32>;
@group(0) @binding(4) var<storage, read> part_params: array<PartParam>;
@group(0) @binding(5) var<storage, read_write> projected: array<ProjectedSplat>;
@group(0) @binding(6) var<storage, read_write> sort_keys: array<u32>;
@group(0) @binding(7) var<storage, read_write> sort_vals: array<u32>;
@group(0) @binding(8) var<storage, read_write> draw_args: DrawIndirectArgs;

fn get_time_weight(k: u32) -> f32 {
    let v = u.time_weights[k >> 2u];
    let lane = k & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn read_seg_id(idx: u32) -> u32 {
    if (u.counts.w == 0u) {
        return 0xFFFFu;
    }
    let word = seg_packed[idx >> 1u];
    let shift = (idx & 1u) * 16u;
    return (word >> shift) & 0xFFFFu;
}

fn quat_to_mat3(q_in: vec4<f32>) -> mat3x3<f32> {
    let len = length(q_in);
    let q = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), q_in / len, len > 1e-6);
    let r = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y)),
        vec3<f32>(2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x)),
        vec3<f32>(2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y)),
    );
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.counts.x) {
        return;
    }

    let s = splats[idx];
    let s_xy = unpack2x16float(s.scale_xy);
    let s_zo = unpack2x16float(s.scale_z_op);
    var opacity = s_zo.y;
    if (opacity < 0.004) {
        return;
    }

    let seg_id = read_seg_id(idx);
    let is_floater = (seg_id == 0xFFFFu) || (seg_id >= 255u);

    var part_amp = 1.0;
    var final_rgb = unpack4x8unorm(s.color_rgba).rgb;

    if (u.counts.w != 0u) {
        if (is_floater) {
            if (u.counts.z == 0u) {
                return;
            }
            opacity *= u.params1.y;
        } else {
            let p = part_params[seg_id];
            if (p.visible == 0u) {
                return;
            }
            part_amp = p.amp_factor;
            let blend = select(u.params0.w, p.blend_override, p.blend_override >= 0.0);
            final_rgb = mix(final_rgb, p.color.rgb, clamp(blend, 0.0, 1.0));
        }
    }

    // 1. Evaluate 4D temporal displacement from K SVD modes
    var disp = vec3<f32>(0.0);
    let n_modes = u.counts.y;
    if (n_modes > 0u) {
        let base = idx * n_modes;
        for (var k = 0u; k < n_modes; k++) {
            let mc = motion_coeffs[base + k];
            let c0 = unpack2x16float(mc.xy);
            let c1 = unpack2x16float(mc.zw);
            disp += get_time_weight(k) * vec3<f32>(c0.x, c0.y, c1.x);
        }
    }
    let pos_world = vec3<f32>(s.px, s.py, s.pz) + (u.params0.z * part_amp) * disp;

    // 2. Transform to view & clip space (right-handed: camera looks down -Z)
    let p_view = (u.view * vec4<f32>(pos_world, 1.0)).xyz;
    let depth = -p_view.z;
    let near = u.params0.x;
    let far = u.params0.y;
    if (depth <= near || depth >= far) {
        return;
    }

    let clip = u.proj * vec4<f32>(p_view, 1.0);
    if (clip.w <= 1e-5) {
        return;
    }
    let ndc = clip.xy / clip.w;
    if (abs(ndc.x) > 1.35 || abs(ndc.y) > 1.35) {
        return;
    }

    // 3. Project 3D Gaussian covariance Sigma = R * S * S^T * R^T to 2D screen space
    let rot_mat = quat_to_mat3(unpack4x8snorm(s.rot_packed));
    let scale = vec3<f32>(s_xy.x, s_xy.y, s_zo.x) * u.params1.x;
    let m0 = rot_mat[0] * scale.x;
    let m1 = rot_mat[1] * scale.y;
    let m2 = rot_mat[2] * scale.z;

    // View-space 3D covariance: W * Sigma * W^T where W = mat3(u.view)
    let w_mat = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    let vm0 = w_mat * m0;
    let vm1 = w_mat * m1;
    let vm2 = w_mat * m2;

    // Perspective Jacobian J (for RH view space where z_cam = -depth < 0)
    let fx = u.viewport.z;
    let fy = u.viewport.w;
    let tan_fovx = 0.5 * u.viewport.x / fx;
    let tan_fovy = 0.5 * u.viewport.y / fy;
    let lim_x = 1.3 * tan_fovx;
    let lim_y = 1.3 * tan_fovy;
    let tx = clamp(p_view.x / depth, -lim_x, lim_x) * depth;
    let ty = clamp(p_view.y / depth, -lim_y, lim_y) * depth;
    let inv_z = 1.0 / depth;
    let inv_z2 = inv_z * inv_z;

    // d(screen_x)/d(x,y,z) = (fx/depth, 0, fx*tx/depth^2)
    // d(screen_y)/d(x,y,z) = (0, fy/depth, fy*ty/depth^2)
    let jx = vec3<f32>(fx * inv_z, 0.0, fx * tx * inv_z2);
    let jy = vec3<f32>(0.0, fy * inv_z, fy * ty * inv_z2);

    let px0 = dot(jx, vm0); let px1 = dot(jx, vm1); let px2 = dot(jx, vm2);
    let py0 = dot(jy, vm0); let py1 = dot(jy, vm1); let py2 = dot(jy, vm2);

    let cov_a = px0 * px0 + px1 * px1 + px2 * px2 + 0.3;
    let cov_b = px0 * py0 + px1 * py1 + px2 * py2;
    let cov_c = py0 * py0 + py1 * py1 + py2 * py2 + 0.3;

    let det = cov_a * cov_c - cov_b * cov_b;
    if (det <= 1e-6) {
        return;
    }
    let inv_det = 1.0 / det;
    let conic_a = cov_c * inv_det;
    let conic_b = -cov_b * inv_det;
    let conic_c = cov_a * inv_det;

    let mid = 0.5 * (cov_a + cov_c);
    let disc = sqrt(max(0.1, mid * mid - det));
    let lambda_max = mid + disc;
    let radius_px = min(ceil(3.0 * sqrt(lambda_max)), max(u.viewport.x, u.viewport.y));
    if (radius_px < 0.5) {
        return;
    }

    // 4. Write projected splat and 16-bit back-to-front log-depth sort key
    let slot = atomicAdd(&draw_args.instance_count, 1u);
    projected[idx] = ProjectedSplat(
        ndc.x,
        ndc.y,
        conic_a,
        conic_b,
        conic_c,
        radius_px,
        pack4x8unorm(vec4<f32>(final_rgb, clamp(opacity, 0.0, 1.0))),
        0u,
    );

    let log_norm = clamp(log2(depth / near) / max(log2(far / near), 1e-4), 0.0, 1.0);
    // Invert so farther depth has smaller key => drawn first (back-to-front)
    let depth_key = 65535u - u32(log_norm * 65535.0);
    sort_keys[slot] = depth_key;
    sort_vals[slot] = idx;
}
