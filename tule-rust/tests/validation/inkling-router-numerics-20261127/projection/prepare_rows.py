"""Extract projection inputs from the two deep Rust-turn activation traces."""
import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("stock_trace", type=Path)
parser.add_argument("tule_trace", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
for name in ("captured", "cutoff"):
    (args.output / name).mkdir(parents=True, exist_ok=True)

def read(directory, position, visit):
    row = np.fromfile(directory / f"{position}.ffn_input-{visit}.f32", dtype="<f4")
    assert len(row) == 2304
    return row

rows = [read(directory, position, visit)
        for directory in (args.stock_trace, args.tule_trace)
        for position in range(10319, 10336) for visit in (7, 25, 37)]
np.asarray(rows, dtype="<f4").tofile(args.output / "captured/rows.f32")

left, right = [read(directory, 10324, 25).astype("d")
               for directory in (args.stock_trace, args.tule_trace)]
center = 0.3386846390790841
weights = [center + i * 0.000001 for i in range(-50, 51)]
near = [left + (right - left) * t for t in weights]
np.asarray(near, dtype="<f4").tofile(args.output / "cutoff/rows.f32")
