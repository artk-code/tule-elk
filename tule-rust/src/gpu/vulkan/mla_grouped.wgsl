// GLM heads at the same position share the latent KV reads. Within each head,
// QK scores, the softmax, and value accumulation follow the scalar kernel.
const GROUPED_HEADS: u32 = 4u;
var<workgroup> head_queries: array<vec4<f32>, 576>;
var<workgroup> head_dots: array<vec4<f32>, LANES>;
var<workgroup> head_scores: array<vec4<f32>, KEY_TILE>;
var<workgroup> head_maximum: vec4<f32>;
var<workgroup> head_denominator: vec4<f32>;
var<workgroup> head_carry: vec4<f32>;

@compute @workgroup_size(128)
fn attend_grouped(@builtin(local_invocation_index) lane: u32,
                  @builtin(workgroup_id) group: vec3<u32>) {
    let query = group.x * GROUPED_HEADS;
    let token = query / p.heads;
    let shard = group.y;
    let width = p.rank + p.rope_dim;
    let row_words = width / CACHE_COLUMNS;
    let rank_words = p.rank / CACHE_COLUMNS;
    let begin = shard * p.shard_size;
    let end = min(p.start + token + 1u, begin + p.shard_size);
    let stripes = (rank_words + LANES - 1u) / LANES;
    var values: array<vec4<f32>, 4>;
    for (var column = lane; column < width; column += LANES) {
        if column < p.rank {
            let offset = query * p.rank + column;
            head_queries[column] = vec4<f32>(
                plain[offset], plain[offset + p.rank],
                plain[offset + 2u * p.rank], plain[offset + 3u * p.rank],
            );
        } else {
            let rope = column - p.rank;
            head_queries[column] = vec4<f32>(
                rotary(query, token, rope), rotary(query + 1u, token, rope),
                rotary(query + 2u, token, rope), rotary(query + 3u, token, rope),
            );
        }
    }
    if lane == 0u {
        head_maximum = vec4<f32>(NEG_INF);
        head_denominator = vec4<f32>(0.0);
    }
    workgroupBarrier();

    let key_lane = lane / DOT_LANES;
    let feature = lane % DOT_LANES;
    for (var base = begin; base < end; base += KEY_TILE) {
        let count = min(KEY_TILE, end - base);
        var dot = vec4<f32>(0.0);
        if key_lane < count {
            let row = (base + key_lane) * row_words;
            for (var word = feature; word < row_words; word += DOT_LANES) {
                let value = cache_word(row + word);
                let column = word * CACHE_COLUMNS;
                dot += head_queries[column] * value.x;
                if CACHE_COLUMNS == 2u {
                    dot += head_queries[column + 1u] * value.y;
                }
            }
        }
        head_dots[lane] = dot;
        workgroupBarrier();
        if lane < count {
            var score = vec4<f32>(0.0);
            for (var i = 0u; i < DOT_LANES; i += 1u) {
                score += head_dots[lane * DOT_LANES + i];
            }
            head_scores[lane] = score * p.scale;
        }
        workgroupBarrier();
        if lane == 0u {
            var next_max = head_maximum;
            for (var i = 0u; i < count; i += 1u) {
                next_max = max(next_max, head_scores[i]);
            }
            head_carry = exp(head_maximum - next_max);
            var next_sum = head_denominator * head_carry;
            for (var i = 0u; i < count; i += 1u) {
                let probability = exp(head_scores[i] - next_max);
                head_scores[i] = probability;
                next_sum += probability;
            }
            head_maximum = next_max;
            head_denominator = next_sum;
        }
        workgroupBarrier();
        for (var stripe = 0u; stripe < stripes; stripe += 1u) {
            let word = lane + stripe * LANES;
            if word < rank_words {
                let index = stripe * CACHE_COLUMNS;
                var first = values[index] * head_carry;
                var second = vec4<f32>(0.0);
                if CACHE_COLUMNS == 2u {
                    second = values[index + 1u] * head_carry;
                }
                for (var i = 0u; i < count; i += 1u) {
                    let value = cache_word((base + i) * row_words + word);
                    first += head_scores[i] * value.x;
                    if CACHE_COLUMNS == 2u {
                        second += head_scores[i] * value.y;
                    }
                }
                values[index] = first;
                if CACHE_COLUMNS == 2u {
                    values[index + 1u] = second;
                }
            }
        }
        workgroupBarrier();
    }

    let split = p.shards > 1u;
    for (var head = 0u; head < GROUPED_HEADS; head += 1u) {
        var offset = (query + head) * p.rank;
        if split {
            offset = ((query + head) * p.shards + shard) * (p.rank + 2u);
            if lane == 0u {
                output[offset] = head_maximum[head];
                output[offset + 1u] = head_denominator[head];
            }
            offset += 2u;
        }
        for (var stripe = 0u; stripe < stripes; stripe += 1u) {
            let word = lane + stripe * LANES;
            if word < rank_words {
                let column = word * CACHE_COLUMNS;
                let index = stripe * CACHE_COLUMNS;
                if split {
                    output[offset + column] = values[index][head];
                    if CACHE_COLUMNS == 2u {
                        output[offset + column + 1u] = values[index + 1u][head];
                    }
                } else {
                    output[offset + column] = values[index][head] / head_denominator[head];
                    if CACHE_COLUMNS == 2u {
                        output[offset + column + 1u] = values[index + 1u][head] / head_denominator[head];
                    }
                }
            }
        }
    }
}
