"""Regenerate the two-layer, straight Inkling 2 text fixture.

After generating the GGUF, compile this directory's reference.cpp against CPU
llama.cpp b12651 (f5e6915c) as in README.md. From this directory run
    /tmp/tule-native-decoder-reference "$LLAMA_CPU_LIB" inkling2.gguf > inkling2.json
The 64 logits on every prefix are independent stock outputs; the head has 72 rows.
"""
import math
import random
from pathlib import Path

from generate import pack, pad, string


def checkpoint(path, *, serving=False):
    rng = random.Random(871)
    width, ffn, heads, kv_heads, dim = 8, 6, 2, 1, 4
    experts, relative, taps = 3, 3, 3
    vocab = 320 if serving else 64
    padded = vocab + 8
    metadata, tensors = [], []

    def meta(name, kind, data):
        metadata.append(string(name) + pack("I", kind) + data)

    def tensor(name, shape, gain=False):
        n = math.prod(shape)
        data = [float(gain) + rng.randrange(-24, 25) / 64 for _ in range(n)]
        tensors.append((name, shape, pad(pack("f" * n, *data))))

    meta("general.architecture", 8, string("inkling2"))
    meta("general.name", 8, string("tule-tiny-inkling2"))
    for name, value in {
        "context_length": 640 if serving else 256, "embedding_length": width, "block_count": 2,
        "feed_forward_length": ffn, "expert_feed_forward_length": ffn,
        "expert_count": experts, "expert_used_count": 2, "attention.head_count": heads,
        "attention.head_count_kv": kv_heads, "attention.key_length": dim, "attention.value_length": dim,
        "attention.sliding_window": 3, "attention.relative_extent": 4, "attention.relative_length": relative,
        "attention.log_scale_floor": 2, "attn_res.block_size": 1, "shortconv.l_cache": taps,
        "vocab_size": padded, "vocab_size_unpadded": vocab,
    }.items():
        meta("inkling2." + name, 4, pack("I", value))
    for name, value in {
        "attention.layer_norm_rms_epsilon": 1e-5, "attention.qk_clip": 1.8,
        "attention.relative_clip": 1.2, "attention.log_scale_alpha": 0.4,
        "activation.situ_beta": 2.0, "activation.situ_linear_beta": 3.0,
        "expert_weights_scale": 1.25, "final_logit_softcapping": 3.5,
    }.items():
        meta("inkling2." + name, 6, pack("f", value))
    meta("inkling2.attention.sliding_window_pattern", 9, pack("IQBB", 7, 2, 1, 0))
    meta("tokenizer.ggml.model", 8, string("llama"))
    tokens = ["<unk>", "<s>", "</s>"] + [f"▁t{i}" for i in range(3, 64)]
    types = [2, 3, 3] + [1] * 61
    if serving:
        tokens.extend(f"<0x{i:02X}>" for i in range(256))
        types.extend([6] * 256)
        meta("tokenizer.ggml.bos_token_id", 4, pack("I", 1))
        meta("tokenizer.ggml.eos_token_id", 4, pack("I", 2))
    meta("tokenizer.ggml.tokens", 9, pack("IQ", 8, vocab) + b"".join(map(string, tokens)))
    meta("tokenizer.ggml.scores", 9, pack("IQ", 6, vocab) + pack("f" * vocab, *([0.] * vocab)))
    meta("tokenizer.ggml.token_type", 9, pack("IQ", 5, vocab) + pack("i" * vocab, *types))
    tensor("token_embd.weight", (width, padded))
    tensor("token_embd_norm.weight", (width,), True)
    tensor("output.weight", (width, padded))
    tensor("output_norm.weight", (width,), True)
    tensor("output_res_query.weight", (width,))
    for layer in range(2):
        def weight(name, shape, gain=False):
            tensor(f"blk.{layer}.{name}.weight", shape, gain)

        for name, projected in [
            ("attn_q", heads * dim), ("attn_k", kv_heads * dim), ("attn_v", kv_heads * dim),
            ("attn_gate", heads * dim), ("attn_rel", heads * relative), ("attn_sink_proj", heads),
        ]:
            weight(name, (width, projected))
        weight("attn_output", (heads * dim, width))
        weight("attn_rel_bias", (relative, 3 if layer == 0 else 4))
        weight("attn_q_clip", (dim, heads), True)
        weight("attn_rel_clip", (relative, heads), True)
        for name in ("attn_k_conv", "attn_v_conv"):
            weight(name, (taps, kv_heads * dim))
        for name in ("attn_post_conv", "ffn_post_conv"):
            weight(name, (taps, width))
        if layer == 0:
            weight("attn_norm", (width,), True)
        else:
            for field in ("q", "k", "v"):
                weight(f"attn_{field}_inp_norm", (width,), True)
            for field in ("k", "v"):
                weight(f"attn_{field}_conv_proj", (width, taps * kv_heads))
            weight("attn_res_query", (width, 3))
        weight("ffn_res_query", (width,))
        weight("ffn_norm", (width,), True)
        weight("ffn_gate_inp", (width, experts))
        if layer == 0:
            tensor(f"blk.{layer}.exp_probs_b.bias", (experts,))
        weight("ffn_gate_up_exps", (width, 2 * ffn, experts))
        weight("ffn_down_exps", (ffn, width, experts))
    header = b"GGUF" + pack("IQQ", 3, len(tensors), len(metadata)) + b"".join(metadata)
    offset = 0
    for name, shape, data in tensors:
        header += string(name) + pack("I", len(shape)) + pack("Q" * len(shape), *shape) + pack("IQ", 0, offset)
        offset += len(data)
    path.write_bytes(pad(header) + b"".join(data for _, _, data in tensors))


if __name__ == "__main__":
    checkpoint(Path(__file__).with_name("inkling2.gguf"))
    checkpoint(Path(__file__).with_name("inkling2-serving.gguf"), serving=True)
