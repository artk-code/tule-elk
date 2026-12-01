#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
if command -v cargo >/dev/null 2>&1; then
    exec cargo "$@"
fi
rust_root="$(realpath ../../moeserve/deps/rust/usr)"
export LD_LIBRARY_PATH="$root/.local-toolchain/usr/lib/x86_64-linux-gnu:$rust_root/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RUSTC="$rust_root/bin/rustc-1.93"
export RUSTDOC="$rust_root/bin/rustdoc-1.93"
export RUSTFLAGS="--sysroot $rust_root/lib/rust-1.93 ${RUSTFLAGS:-}"
export CARGO_HOME="$root/.cargo-home"
exec "$root/.local-toolchain/usr/lib/rust-1.93/bin/cargo" "$@"
