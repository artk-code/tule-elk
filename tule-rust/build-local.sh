#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash tools/cargo-local.sh test --all-targets
bash tools/cargo-local.sh build --release
