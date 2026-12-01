"""Generate small, deterministic float32 GGUFs for decoder graph parity tests."""
import math
import random
import struct
from pathlib import Path

ROOT = Path(__file__).parent


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def string(value):
    encoded = value.encode()
    return pack("Q", len(encoded)) + encoded


def pad(data):
    return data + bytes(-len(data) % 32)


def checkpoint(arch, routed=False):
    rng = random.Random(82)
    width, head_dim, ffn, vocab = 8, 4, 8, 32
    experts = 8 if arch == "llama" else 4
    wide = arch.startswith("qwen3")
    heads, kv_heads = (4, 2) if wide else (2, 1)
    meta, tensors = [], []

    def metadata(name, kind, value):
        meta.append(string(name) + pack("I", kind) + value)

    def integer(name, value):
        metadata(f"{arch}.{name}", 4, pack("I", value))

    def floating(name, value):
        metadata(f"{arch}.{name}", 6, pack("f", value))

    def tensor(name, dims, gain=False):
        n = math.prod(dims)
        values = [(1.0 if gain else 0.0) + rng.randrange(-16, 17) / 32 for _ in range(n)]
        tensors.append((name, dims, pad(pack(f"{n}f", *values))))

    metadata("general.architecture", 8, string(arch))
    metadata("general.name", 8, string("tule-tiny-" + arch))
    for name, value in {"block_count": 2, "context_length": 64, "embedding_length": width,
                        "attention.head_count": heads, "attention.head_count_kv": kv_heads,
                        "attention.key_length": head_dim, "attention.value_length": head_dim,
                        "feed_forward_length": 16 if arch == "qwen3moe" else ffn,
                        "rope.dimension_count": head_dim}.items():
        integer(name, value)
    floating("attention.layer_norm_rms_epsilon", 1e-5)
    floating("rope.freq_base", 1e4)
    if routed:
        integer("expert_count", experts)
        integer("expert_used_count", 2)
        if arch == "qwen3moe":
            integer("expert_feed_forward_length", ffn)
    metadata("tokenizer.ggml.model", 8, string("llama"))
    tokens = ["<unk>", "<s>", "</s>"] + [f"▁t{i}" for i in range(3, vocab)]
    metadata("tokenizer.ggml.tokens", 9, pack("IQ", 8, vocab) + b"".join(map(string, tokens)))
    metadata("tokenizer.ggml.scores", 9, pack("IQ", 6, vocab) + pack(f"{vocab}f", *([0.] * vocab)))
    metadata("tokenizer.ggml.token_type", 9, pack("IQ", 5, vocab) + pack(f"{vocab}i", 2, 3, 3, *([1] * (vocab - 3))))
    tensor("token_embd.weight", (width, vocab))
    tensor("output_norm.weight", (width,), gain=True)
    if arch != "qwen3":  # Exercise the tied output head on Qwen3 dense.
        tensor("output.weight", (width, vocab))
    if arch == "qwen2":
        tensor("output.bias", (vocab,))
    for layer in range(2):
        prefix = f"blk.{layer}."
        for norm in ("attn_norm", "ffn_norm"):
            tensor(prefix + norm + ".weight", (width,), gain=True)
        for name, projected in (("attn_q", heads * head_dim), ("attn_k", kv_heads * head_dim),
                                ("attn_v", kv_heads * head_dim)):
            tensor(prefix + name + ".weight", (width, projected))
            if arch == "qwen2":
                tensor(prefix + name + ".bias", (projected,))
        if wide:
            for name in ("attn_q_norm", "attn_k_norm"):
                tensor(prefix + name + ".weight", (head_dim,), gain=True)
        tensor(prefix + "attn_output.weight", (heads * head_dim, width))
        if routed:
            tensor(prefix + "ffn_gate_inp.weight", (width, experts))
        for name, dims in (("gate", (width, ffn)), ("up", (width, ffn)), ("down", (ffn, width))):
            suffix = "_exps" if routed else ""
            tensor(f"{prefix}ffn_{name}{suffix}.weight", dims + ((experts,) if routed else ()))
    offset = 0
    header = b"GGUF" + pack("IQQ", 3, len(tensors), len(meta)) + b"".join(meta)
    for name, dims, data in tensors:
        header += string(name) + pack("I", len(dims)) + pack("Q" * len(dims), *dims) + pack("IQ", 0, offset)
        offset += len(data)
    name = "mixtral" if arch == "llama" else arch
    (ROOT / f"{name}.gguf").write_bytes(pad(header) + b"".join(data for _, _, data in tensors))


if __name__ == "__main__":
    checkpoint("qwen2")
    checkpoint("qwen3")
    checkpoint("qwen3moe", routed=True)
    checkpoint("llama", routed=True)
