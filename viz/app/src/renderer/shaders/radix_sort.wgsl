// 100% GPU-resident stable 8-bit radix sort pass (2 passes = full 16-bit depth sort).
// Dispatched as: histogram -> prefix_sum -> scatter.

struct SortParams {
    shift: u32,     // 0 for low byte, 8 for high byte
    total_wgs: u32, // stride in wg_hist buffer (max workgroups allocated)
    _pad0: u32,
    _pad1: u32,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> sp: SortParams;
@group(0) @binding(1) var<storage, read> draw_args: DrawIndirectArgs;
@group(0) @binding(2) var<storage, read> in_keys: array<u32>;
@group(0) @binding(3) var<storage, read> in_vals: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_vals: array<u32>;
@group(0) @binding(6) var<storage, read_write> wg_hist: array<u32>;

var<workgroup> local_hist: array<atomic<u32>, 256>;
var<workgroup> shared_digits: array<u32, 256>;
var<workgroup> shared_offsets: array<u32, 256>;
var<workgroup> scan_a: array<u32, 256>;
var<workgroup> scan_b: array<u32, 256>;

@compute @workgroup_size(256)
fn histogram(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = draw_args.instance_count;
    let num_wgs = (n + 255u) / 256u;
    if (wid.x >= num_wgs) {
        return;
    }

    atomicStore(&local_hist[lid.x], 0u);
    workgroupBarrier();

    if (gid.x < n) {
        let digit = (in_keys[gid.x] >> sp.shift) & 0xFFu;
        atomicAdd(&local_hist[digit], 1u);
    }
    workgroupBarrier();

    wg_hist[lid.x * sp.total_wgs + wid.x] = atomicLoad(&local_hist[lid.x]);
}

@compute @workgroup_size(256)
fn prefix_sum(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = draw_args.instance_count;
    let num_wgs = (n + 255u) / 256u;
    if (num_wgs == 0u) {
        return;
    }

    let bin = lid.x;
    let base = bin * sp.total_wgs;

    // 1. Exclusive prefix sum across workgroups for this bin
    var running = 0u;
    for (var w = 0u; w < num_wgs; w++) {
        let c = wg_hist[base + w];
        wg_hist[base + w] = running;
        running += c;
    }

    // 2. Exclusive prefix sum across the 256 bin totals (Hillis-Steele double-buffered)
    scan_a[bin] = running;
    workgroupBarrier();

    var step = 1u;
    var flip = false;
    for (var iter = 0u; iter < 8u; iter++) {
        if (!flip) {
            let val = scan_a[bin];
            let add = select(0u, scan_a[bin - step], bin >= step);
            scan_b[bin] = val + add;
        } else {
            let val = scan_b[bin];
            let add = select(0u, scan_b[bin - step], bin >= step);
            scan_a[bin] = val + add;
        }
        flip = !flip;
        step <<= 1u;
        workgroupBarrier();
    }

    // 8 iterations -> result is in scan_a (inclusive); convert to exclusive
    let bin_offset = select(0u, scan_a[bin - 1u], bin > 0u);

    // 3. Add global bin offset to each workgroup's starting slot
    for (var w = 0u; w < num_wgs; w++) {
        wg_hist[base + w] += bin_offset;
    }
}

@compute @workgroup_size(256)
fn scatter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = draw_args.instance_count;
    let num_wgs = (n + 255u) / 256u;
    if (wid.x >= num_wgs) {
        return;
    }

    shared_offsets[lid.x] = wg_hist[lid.x * sp.total_wgs + wid.x];

    var key = 0u;
    var val = 0u;
    var digit = 256u;
    if (gid.x < n) {
        key = in_keys[gid.x];
        val = in_vals[gid.x];
        digit = (key >> sp.shift) & 0xFFu;
    }
    shared_digits[lid.x] = digit;
    workgroupBarrier();

    if (gid.x < n) {
        // Stable local rank among threads in this workgroup with the same digit
        var local_rank = 0u;
        for (var i = 0u; i < lid.x; i++) {
            if (shared_digits[i] == digit) {
                local_rank += 1u;
            }
        }
        let dst = shared_offsets[digit] + local_rank;
        out_keys[dst] = key;
        out_vals[dst] = val;
    }
}
