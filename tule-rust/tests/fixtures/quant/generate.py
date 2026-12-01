#!/usr/bin/env python3
"""Generate committed byte->float fixtures using upstream GGML, test-only FFI.

Runtime Rust code never imports or links GGML. Regenerating requires a local
libggml-base.so from llama.cpp. Existing fixtures need no external dependency.
"""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import random
import struct

FORMATS = [(2, 'Q4_0', 32, 18), (3, 'Q4_1', 32, 20),
           (6, 'Q5_0', 32, 22), (7, 'Q5_1', 32, 24),
           (12, 'Q4_K', 256, 144), (13, 'Q5_K', 256, 176),
           (14, 'Q6_K', 256, 210), (20, 'IQ4_NL', 32, 18)]
SCALES = [0x3400, 0xb800, 0, 0x8000, 1, 0x8001, 0x0400,
          0x7bff, 0xfbff, 0x3555, 0xbc00, 0x3e00, 0x4100, 0xc900, 0x3c00]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    args = parser.parse_args()
    library = ctypes.CDLL(str(args.library.resolve()))
    rng = random.Random(0x7E1E_E1C)
    directory = Path(__file__).resolve().parent
    manifest = {'source': 'llama.cpp ggml/src/ggml-quants.c dequantize_row_*',
                'library_sha256': hashlib.sha256(args.library.read_bytes()).hexdigest(),
                'generator': 'generate.py; Python stdlib ctypes; fixed seed 0x7e1ee1c',
                'finite_fp16_scale_bits': SCALES, 'rows': 5, 'blocks_per_row': 3,
                'formats': []}
    for kind, name, elements, block_bytes in FORMATS:
        raw = bytearray()
        for i, scale in enumerate(SCALES):
            if i == 0:
                block = bytearray(block_bytes)
            elif i == 1:
                block = bytearray([255] * block_bytes)
            elif i == 2:
                block = bytearray(([0xaa, 0x55] * block_bytes)[:block_bytes])
            else:
                block = bytearray(rng.randrange(256) for _ in range(block_bytes))
            offset = 208 if kind == 14 else 0
            block[offset:offset+2] = struct.pack('<H', scale)
            if kind in (3, 7, 12, 13):
                block[2:4] = struct.pack('<H', SCALES[(i+5) % len(SCALES)])
            if kind == 14 and i == 2:
                block[192:208] = bytes([0x80, 0x81, 0xff, 0, 1, 63, 126, 127] * 2)
            raw.extend(block)
        function = getattr(library, 'dequantize_row_' + name.lower().replace('_k', '_K'))
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        function.restype = None
        source = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        decoded = (ctypes.c_float * (len(SCALES) * elements))()
        function(source, decoded, len(decoded))
        assert all(math.isfinite(v) for v in decoded)
        expected = struct.pack('<' + str(len(decoded)) + 'f', *decoded)
        encoded_name = name.lower() + '.bin'
        expected_name = name.lower() + '.f32le'
        (directory / encoded_name).write_bytes(raw)
        (directory / expected_name).write_bytes(expected)
        manifest['formats'].append({'kind': kind, 'name': name, 'width': elements*3,
                                    'elements_per_block': elements, 'bytes_per_block': block_bytes,
                                    'encoded': encoded_name, 'expected': expected_name,
                                    'encoded_sha256': hashlib.sha256(raw).hexdigest(),
                                    'expected_sha256': hashlib.sha256(expected).hexdigest()})
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
