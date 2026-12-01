// Each 16-row matrix fragment covers eight heads at two positions. Adjacent
// query fragments in a workgroup share its K/V loads from the F32 history.
// The softmax, its cross-tile rescaling and the output accumulation use F32.
struct Step {
    batch: u32, start: u32, embedding: u32, kv_width: u32,
    heads: u32, kv_heads: u32, head_dim: u32, intermediate: u32,
    factor_offset: u32, shards: u32, shard_size: u32, epsilon: f32, scale: f32,
}
@group(0) @binding(0) var<uniform> p: Step;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(7) var<storage, read> kv: array<vec4<KvScalar>>;

override QUERY_TILES: u32 = 1u;
override W: u32 = 128u * QUERY_TILES;
override ROWS: u32 = 16u * QUERY_TILES;
const D: u32 = 32u; // four F32 features per vector
const STRIDE: u32 = D + 2u;
const KEYS: u32 = 32u;
const S: u32 = KEYS / 4u;
const NEG: f32 = -3.402823e38;
var<workgroup> query: array<vec4<f16>, ROWS * STRIDE>;
var<workgroup> key_tile: array<vec4<f16>, KEYS * STRIDE>;
var<workgroup> value_tile: array<vec4<f16>, KEYS * STRIDE>;
var<workgroup> probability: array<vec4<f16>, ROWS * S>;
// Scores and products are used at disjoint times.
var<workgroup> tile_result: array<vec4<f32>, ROWS * D>;

fn max8(x: f32) -> f32 {
    let a = max(x,subgroupShuffleXor(x,1u));
    let b = max(a,subgroupShuffleXor(a,2u));
    return max(b,subgroupShuffleXor(b,4u));
}
fn sum8(x: f32) -> f32 {
    let a = x + subgroupShuffleXor(x,1u);
    let b = a + subgroupShuffleXor(a,2u);
    return b + subgroupShuffleXor(b,4u);
}

@compute @workgroup_size(W)
fn attend_qwen_moe(@builtin(workgroup_id) g: vec3<u32>, @builtin(subgroup_id) wave: u32,
                   @builtin(subgroup_size) wave_size: u32, @builtin(subgroup_invocation_id) id: u32) {
    let lane = wave * wave_size + id;
    let waves = W / wave_size;
    let first = g.x * (2u * QUERY_TILES);
    let kv_head = g.z;
    for (var i=lane; i<ROWS*D; i+=W) {
        let row = i / D;
        let token = first + row / 8u;
        let head = kv_head * 8u + row % 8u;
        var x = vec4<f32>(0.0);
        if token < p.batch { x = q[(token*p.heads + head)*D + i%D]; }
        query[row*STRIDE+i%D] = vec4<f16>(x * p.scale);
    }
    let row = lane / 8u;
    let stripe = lane % 8u;
    let token = first + row/8u;
    let last = p.start + token;
    let begin = g.y * p.shard_size;
    let end = min(begin + p.shard_size, p.start + min(first + 2u*QUERY_TILES, p.batch));
    let kv_stride = p.kv_width / 4u;
    var m = NEG;
    var z = 0.0;
    var acc: array<vec4<f32>,4>;
    for (var base=begin; base<end; base+=KEYS) {
        for (var i=lane; i<KEYS*D; i+=W) {
            let t = base + i / D;
            let src = t * 2u*kv_stride + kv_head*D + i%D;
            var k = vec4<f16>(0.0);
            var v = vec4<f16>(0.0);
            if t < end { k = vec4<f16>(kv[src]); v = vec4<f16>(kv[src + kv_stride]); }
            key_tile[(i/D)*STRIDE + i%D] = k;
            value_tile[(i/D)*STRIDE + i%D] = v;
        }
        workgroupBarrier();
        for (var job=wave; job<2u*QUERY_TILES; job+=waves) {
            let fragment = job / 2u;
            let t = job % 2u;
            var dotp = coop_mat16x16<f32,C>();
            for (var feature=0u; feature<D; feature+=4u) {
                let a = coopLoadT<coop_mat16x16<f16,A>>(&query[fragment*16u*STRIDE+feature],STRIDE);
                let b = coopLoad<coop_mat16x16<f16,B>>(&key_tile[t*16u*STRIDE+feature],STRIDE);
                dotp = coopMultiplyAdd(a,b,dotp);
            }
            coopStoreT(dotp,&tile_result[fragment*16u*S+t*4u],S);
        }
        workgroupBarrier();
        let pos = vec4<u32>(base + stripe*4u) + vec4<u32>(0u,1u,2u,3u);
        let visible = (pos <= vec4<u32>(last)) & (pos < vec4<u32>(end));
        let scores = select(vec4<f32>(NEG),tile_result[row*S+stripe],visible);
        let next = max(m,max8(max(max(scores.x,scores.y),max(scores.z,scores.w))));
        let carry = exp(m-next);
        let weights = select(vec4<f32>(0.0),exp(scores-vec4<f32>(next)),visible);
        probability[row*S+stripe] = vec4<f16>(weights);
        m = next;
        z = z*carry + sum8(dot(weights,vec4<f32>(1.0)));
        workgroupBarrier();
        for (var job=wave; job<8u*QUERY_TILES; job+=waves) {
            let fragment = job / 8u;
            let t = job % 8u;
            var prod = coop_mat16x16<f32,C>();
            for (var col=0u; col<2u; col++) {
                let a = coopLoadT<coop_mat16x16<f16,A>>(&probability[fragment*16u*S+col*4u],S);
                let b = coopLoadT<coop_mat16x16<f16,B>>(&value_tile[col*16u*STRIDE+t*4u],STRIDE);
                prod = coopMultiplyAdd(a,b,prod);
            }
            coopStoreT(prod,&tile_result[fragment*16u*D+t*4u],D);
        }
        workgroupBarrier();
        for (var i=0u; i<4u; i++) {
            acc[i] = acc[i]*carry + tile_result[row*D+i*8u+stripe];
        }
        workgroupBarrier();
    }
    if token >= p.batch { return; }
    let head_row = token*p.heads + kv_head*8u + row%8u;
    var dst = head_row*128u;
    var divisor = z;
    if p.shards > 1u {
        dst = (head_row*p.shards + g.y)*130u;
        if stripe==0u { output[dst]=m; output[dst+1u]=z; }
        dst+=2u;
        divisor=1.0;
    }
    for (var i=0u; i<4u; i++) {
        let x = acc[i]/divisor;
        let col = dst + (i*8u + stripe)*4u;
        output[col]=x.x; output[col+1u]=x.y; output[col+2u]=x.z; output[col+3u]=x.w;
    }
}
