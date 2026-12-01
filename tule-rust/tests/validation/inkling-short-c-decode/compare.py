"""Compare two streams of native little-endian FP32 logits on one forced trajectory."""
import argparse
import array
import json
import math
import sys
from pathlib import Path


def scores(file, width):
    row = array.array("f")
    row.fromfile(file, width)
    if sys.byteorder != "little":
        row.byteswap()
    return row


def winner(row):
    value = max(row)
    if not math.isfinite(value):
        raise ValueError("invalid maximum logit")
    return row.index(value)


def compare(fixture, stock, tule, width):
    tape = fixture["continuation"]
    if not tape or not fixture["prompt"] or width < 2:
        raise ValueError("expected a nonempty fixture and a vocabulary of at least two")
    result = {"rows": len(tape) + 1, "same_winner": 0, "identical_rows": 0,
              "first_divergence": None, "stock_reproduced_served_tokens": 0}
    for index in range(len(tape) + 1):
        a, b = scores(stock, width), scores(tule, width)
        x, y = winner(a), winner(b)
        result["same_winner"] += x == y
        result["identical_rows"] += a == b
        if index < len(tape):
            result["stock_reproduced_served_tokens"] += x == tape[index]
        if x != y and result["first_divergence"] is None:
            result["first_divergence"] = {
                "output_position_1_based": index + 1,
                "ollama_winner": x, "tule_winner": y,
                "ollama_logits_in_winner_order": [a[x], a[y]],
                "tule_logits_in_same_order": [b[x], b[y]],
            }
    if stock.read(1) or tule.read(1):
        raise ValueError("extra rows in score tape")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "stock", "tule"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--width", type=int, default=200058)
    args = parser.parse_args()
    with args.stock.open("rb") as a, args.tule.open("rb") as b:
        print(json.dumps(compare(json.loads(args.fixture.read_text()), a, b, args.width), indent=2))
