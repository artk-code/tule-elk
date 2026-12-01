#!/usr/bin/env python3
"""Check shared CUDA/HIP decoder source against stored independent GGML fixtures.

This is a host compilation/decoder check, not CUDA or HIP hardware validation.
It never loads an inference runtime. GPU intrinsics are stubbed only so the same
source's scalar decoder can be called against the independent fixture bytes.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    source = root / "src/gpu/quant_matmul.cu"
    fixture_dir = root / "tests/fixtures/quant"
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise SystemExit("g++ or clang++ is required for the decoder source check")
    with tempfile.TemporaryDirectory(prefix="tuleelk-gpu-decoder-") as temp:
        temp = Path(temp)
        wrapper = temp / "decoder.cpp"
        library = temp / "decoder.so"
        wrapper.write_text("""
#include <cstring>
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__
struct dim3 { unsigned int x, y, z; } threadIdx, blockIdx;
inline void __syncthreads() {}
""" + '#include ' + json.dumps(str(source)) + "\n" + """
extern "C" unsigned int fixture_decode_bits(const unsigned char *bytes, unsigned int row,
    unsigned int column, unsigned int kind, unsigned int row_bytes) {
    const float value = decode_weight(bytes, row, column, kind, row_bytes);
    unsigned int bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}
""")
        subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
                        str(wrapper), "-o", str(library)], check=True)
        decoder = ctypes.CDLL(str(library)).fixture_decode_bits
        decoder.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 4
        decoder.restype = ctypes.c_uint32
        count = 0
        formats = []
        for spec in manifest["formats"]:
            encoded = (fixture_dir / spec["encoded"]).read_bytes()
            expected = (fixture_dir / spec["expected"]).read_bytes()
            buffer = ctypes.create_string_buffer(encoded)
            stride = spec["width"] // spec["elements_per_block"] * spec["bytes_per_block"]
            for i in range(len(expected) // 4):
                actual = decoder(buffer, i // spec["width"], i % spec["width"], spec["kind"], stride)
                reference = struct.unpack_from("<I", expected, i * 4)[0]
                if actual != reference:
                    raise AssertionError(f'{spec["name"]} value {i}: {actual:#010x} != {reference:#010x}')
                count += 1
            formats.append(spec["name"])
        # Compare raw bits so all BF16 subnormals, NaN payloads and signed zeros survive.
        bf16_count = 1 << 16
        bf16_weights = ctypes.create_string_buffer(b''.join(struct.pack('<H', i) for i in range(bf16_count)))
        for i in range(bf16_count):
            actual = decoder(bf16_weights, i // 256, i % 256, 30, 512)
            if actual != i << 16:
                raise AssertionError(f'BF16 encoding {i:#06x}: got {actual:#010x}')
        report = {"purpose": "host check of shared CUDA/HIP source against independent decoded fixtures",
                  "hardware_execution_validated": False, "compiler": compiler,
                  "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "formats": formats + ["BF16"], "decoded_values_bitwise_equal": count + bf16_count,
                  "quantized_fixture_values": count, "bf16_encodings": bf16_count}
        text = json.dumps(report, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text)
        print(text, end="")


if __name__ == "__main__":
    main()
