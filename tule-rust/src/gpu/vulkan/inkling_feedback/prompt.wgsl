// The scaled feedback graph writes three contiguous blended planes. Each
// workgroup normalizes one row in original column order, then applies its gain.
@group(0) @binding(0) var<storage, read> blended: array<f32>;
@group(0) @binding(1) var<storage, read> gains: array<f32>;
@group(0) @binding(2) var<storage, read_write> normalized: array<f32>;
var<workgroup> squares: array<f32, 3072>;
var<workgroup> scale: f32;
@compute @workgroup_size(128)
fn normalize(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3<u32>,
             @builtin(num_workgroups) groups:vec3<u32>) {
    let width = (arrayLength(&gains)-1u)/PLANE_COUNT;
    let base = (group.y*groups.x+group.x)*width;
    for (var col=lane; col<width; col+=128u) {
        let x = blended[base+col];
        squares[col] = x*x;
    }
    workgroupBarrier();
    if lane == 0u {
        var sum = 0.0;
        var col = 0u;
        for (; col+7u<width; col+=8u) {
            sum += squares[col]; sum += squares[col+1u]; sum += squares[col+2u]; sum += squares[col+3u];
            sum += squares[col+4u]; sum += squares[col+5u]; sum += squares[col+6u]; sum += squares[col+7u];
        }
        for (; col<width; col++) { sum += squares[col]; }
        let mean = corrected_div(sum, f32(width));
        scale = corrected_div(1.0, corrected_sqrt(mean + gains[PLANE_COUNT*width]));
    }
    workgroupBarrier();
    for (var col=lane; col<width; col+=128u) {
        normalized[base+col] = (blended[base+col] * scale) * gains[group.y*width+col];
    }
}
