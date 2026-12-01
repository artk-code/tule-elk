// A 64-key shard serves all eight query heads of one Qwen KV head. Each
// key/value vector is loaded once. All reductions and accumulators use FP32.
struct Step {
    batch: u32, start: u32, embedding: u32, kv_width: u32,
    heads: u32, kv_heads: u32, head_dim: u32, intermediate: u32,
    factor_offset: u32, shards: u32, shard_size: u32, epsilon: f32, scale: f32,
}
@group(0) @binding(0) var<uniform> p: Step;
@group(0) @binding(1) var<storage,read> q: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> out: array<f32>;
@group(0) @binding(7) var<storage,read> kv: array<vec2<KvScalar>>;

var<workgroup> low: array<vec4<f32>,64>;
var<workgroup> high: array<vec4<f32>,64>;
var<workgroup> wave_max: array<vec4<f32>,4>;
var<workgroup> wave_sum: array<vec4<f32>,4>;
fn sum16(x: vec4<f32>) -> vec4<f32> {
    let a=x+subgroupShuffleXor(x,8u);
    let b=a+subgroupShuffleXor(a,4u);
    let c=b+subgroupShuffleXor(b,2u);
    return c+subgroupShuffleXor(c,1u);
}
@compute @workgroup_size(64)
fn attend_eight(@builtin(workgroup_id) g: vec3<u32>, @builtin(subgroup_size) size:u32,
                @builtin(subgroup_id) wave:u32, @builtin(subgroup_invocation_id) id:u32) {
    let lane=wave*size+id;
    let feature=id%16u;
    let head=g.x*8u;
    let begin=g.y*64u;
    let count=min(64u,p.start+1u-begin);
    let stride=p.kv_width;
    let kv_head=g.x*64u;
    var qa: array<vec4<f32>,8>;
    var qb: array<vec4<f32>,8>;
    for (var h=0u;h<8u;h++) {
        let row=(head+h)*32u+feature*2u;
        qa[h]=q[row]; qb[h]=q[row+1u];
    }
    for (var i=lane/16u;i<64u;i+=4u) {
        let at=(begin+i)*stride+kv_head+feature*4u;
        var a=vec4<f32>(0); var b=vec4<f32>(0);
        if i<count {
            a=vec4<f32>(vec2<f32>(kv[at]),vec2<f32>(kv[at+1u]));
            b=vec4<f32>(vec2<f32>(kv[at+2u]),vec2<f32>(kv[at+3u]));
        }
        var l: vec4<f32>; var r: vec4<f32>;
        for (var h=0u;h<4u;h++) {
            l[h]=dot(qa[h],a)+dot(qb[h],b);
            r[h]=dot(qa[h+4u],a)+dot(qb[h+4u],b);
        }
        l=sum16(l)*p.scale; r=sum16(r)*p.scale;
        if feature==0u { low[i]=l; high[i]=r; }
    }
    workgroupBarrier();
    let neg=vec4<f32>(-3.402823e38);
    let s0=select(neg,low[lane],lane<count);
    let s1=select(neg,high[lane],lane<count);
    let m0=subgroupMax(s0); let m1=subgroupMax(s1);
    if id==0u { wave_max[wave*2u]=m0; wave_max[wave*2u+1u]=m1; }
    workgroupBarrier();
    let second=(64u/size-1u)*2u;
    let max0=max(wave_max[0],wave_max[second]);
    let max1=max(wave_max[1],wave_max[second+1u]);
    let w0=select(vec4<f32>(0),exp(s0-max0),lane<count);
    let w1=select(vec4<f32>(0),exp(s1-max1),lane<count);
    low[lane]=w0; high[lane]=w1;
    let z0=subgroupAdd(w0); let z1=subgroupAdd(w1);
    if id==0u { wave_sum[wave*2u]=z0; wave_sum[wave*2u+1u]=z1; }
    workgroupBarrier();
    var a0=vec4<f32>(0); var b0=vec4<f32>(0);
    var a1=vec4<f32>(0); var b1=vec4<f32>(0);
    let value=begin*stride+kv_head+stride/2u+lane;
    for (var i=0u;i<count;i++) {
        let v=vec2<f32>(kv[value+i*stride]);
        a0+=v.x*low[i]; b0+=v.y*low[i];
        a1+=v.x*high[i]; b1+=v.y*high[i];
    }
    let mass0=wave_sum[0]+select(vec4<f32>(0),wave_sum[second],second!=0u);
    let mass1=wave_sum[1]+select(vec4<f32>(0),wave_sum[second+1u],second!=0u);
    for (var i=0u;i<4u;i++) {
        let dst=((head+i)*p.shards+g.y)*130u;
        let dst1=dst+4u*p.shards*130u;
        if lane==0u { out[dst]=max0[i]; out[dst+1u]=mass0[i]; out[dst1]=max1[i]; out[dst1+1u]=mass1[i]; }
        out[dst+2u+lane*2u]=a0[i]; out[dst+3u+lane*2u]=b0[i];
        out[dst1+2u+lane*2u]=a1[i]; out[dst1+3u+lane*2u]=b1[i];
    }
}

@group(0) @binding(8) var<storage,read> partials: array<vec2<f32>>;
var<workgroup> factors: array<f32,512>;
var<workgroup> maxima: array<f32,4>;
var<workgroup> totals: array<f32,4>;
var<workgroup> products: array<vec4<f32>,128>;

// One workgroup normalizes one head. Compute each shard's exponential once
// and divide the weighted value reduction among four groups of 32 lanes.
@compute @workgroup_size(128)
fn merge_eight(@builtin(workgroup_id) g:vec3<u32>, @builtin(subgroup_id) wave:u32,
               @builtin(subgroup_size) size:u32, @builtin(subgroup_invocation_id) id:u32) {
    let lane=wave*size+id;
    let first=g.x*p.shards*65u;
    var peak=-3.402823e38;
    for (var i=lane;i<p.shards;i+=128u) { peak=max(peak,partials[first+i*65u].x); }
    let group_max=subgroupMax(peak);
    if id==0u { maxima[wave]=group_max; }
    workgroupBarrier();
    for (var i=0u;i<128u/size;i++) { peak=max(peak,maxima[i]); }
    var z=0.0;
    for (var i=lane;i<p.shards;i+=128u) {
        let info=partials[first+i*65u];
        let f=exp(info.x-peak);
        factors[i]=f;
        z+=info.y*f;
    }
    let group_sum=subgroupAdd(z);
    if id==0u { totals[wave]=group_sum; }
    workgroupBarrier();
    let feature=lane%32u;
    var acc=vec4<f32>(0);
    for (var i=lane/32u;i<p.shards;i+=4u) {
        let at=first+i*65u+1u+feature*2u;
        acc+=factors[i]*vec4<f32>(partials[at],partials[at+1u]);
    }
    products[lane]=acc;
    workgroupBarrier();
    if lane<32u {
        var mass=0.0;
        for (var i=0u;i<128u/size;i++) { mass+=totals[i]; }
        let v=(products[lane]+products[32u+lane]+products[64u+lane]+products[96u+lane])/mass;
        let dst=g.x*128u+lane*4u;
        out[dst]=v.x; out[dst+1u]=v.y; out[dst+2u]=v.z; out[dst+3u]=v.w;
    }
}
