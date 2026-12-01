"""Reconcile the expert-routed prefill byte counter with Inkling 2 Mini tensor shapes."""
import argparse
import json
import struct
from pathlib import Path


def shapes(path):
    with path.open("rb") as stream:
        def read_number(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

        def read_string():
            return stream.read(read_number("Q")).decode()

        def skip(kind, count=1):
            if kind == 8:  # GGUF string
                for _ in range(count):
                    stream.seek(read_number("Q"), 1)
            elif kind == 9:  # GGUF array
                for _ in range(count):
                    element = read_number("I")
                    skip(element, read_number("Q"))
            else:
                width = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
                         7: 1, 10: 8, 11: 8, 12: 8}[kind]
                stream.seek(count * width, 1)

        if stream.read(4) != b"GGUF" or read_number("I") != 3:
            raise ValueError("expected a GGUF v3 file")
        count, fields = read_number("Q"), read_number("Q")
        model = {}
        for _ in range(fields):
            key, kind = read_string(), read_number("I")
            if key.startswith("inkling2_loop.") and kind == 4:
                model[key.removeprefix("inkling2_loop.")] = read_number("I")
            else:
                skip(kind)
        tensors = {}
        for _ in range(count):
            key, dims = read_string(), read_number("I")
            tensors[key] = [read_number("Q") for _ in range(dims)]
            stream.seek(12, 1)  # element type and payload offset
    return model, tensors


def attribute(path, trace):
    m, tensors = shapes(path)
    start, end, count = (m["loop.start"], m["loop.end"], m["loop.count"])
    visits = (list(range(start)) + list(range(start, end)) * count
              + list(range(end, m["block_count"])))
    prefill = trace["gpu_after_prefill"]
    ready = trace["gpu_preloaded"]
    n = trace["prompt_count"]
    width = m["embedding_length"]
    sizes = {}
    for name in ("attn_q", "attn_gate", "attn_k", "attn_v", "attn_rel", "attn_sink_proj",
                 "attn_k_conv_proj", "attn_v_conv_proj", "attn_output"):
        columns = sum(tensors.get(f"blk.{i}.{name}.weight", (0, 0))[1] for i in visits)
        sizes[name] = 4 * n * columns
    # Replay calls prefill_no_logits on n-1 IDs and eval on the final ID.
    # The single-row tail returns both the expert residual and its convolution history.
    sizes["ffn_result"] = 4 * n * width * len(visits)
    sizes["tail_history"] = 4 * width * len(visits)
    # On revisits, the Q/K/V/FFN controllers each return a blended embedding.
    # The last ID uses CPU feedback and has no device blend readback.
    revisits = (end - start) * (count - 1)
    sizes["feedback_result"] = 4 * (n - 1) * width * 4 * revisits
    sizes["logits"] = 4 * m["vocab_size_unpadded"]
    measured = prefill["activation_readback_bytes"] - ready["activation_readback_bytes"]
    if sum(sizes.values()) != measured:
        raise ValueError(f"attributed {sum(sizes.values())} bytes, trace recorded {measured}")
    return {"bytes_by_tensor_role": sizes, "measured_bytes": measured}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("candidate_trace", type=Path)
    args = parser.parse_args()
    result = attribute(args.model, json.loads(args.candidate_trace.read_text()))
    print(json.dumps(result, indent=2))
