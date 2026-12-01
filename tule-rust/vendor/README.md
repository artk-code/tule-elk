# Vulkan command recording

Tule Elk ships wgpu-hal 30.0.2 from the [published crate](https://crates.io/crates/wgpu-hal/30.0.2). The original archive has SHA-256 `a57452fe453658e141aafdb09de1028afa498805fab518238ddf372a518813ff`. Its original [MIT](wgpu-hal/LICENSE.MIT) and [Apache 2.0](wgpu-hal/LICENSE.APACHE) licenses and upstream notices are included.

Tule modifies `wgpu-hal/Cargo.toml` and `wgpu-hal/src/vulkan/command.rs`. The Vulkan backend can mirror one buffer-only compute pass into a secondary command buffer owned by the inference engine. It reuses the actual pipeline, descriptor bindings, push constants, buffer barriers and direct dispatches that wgpu recorded. An indirect dispatch, image transition, in-pass clear or query invalidates capture. For explicitly enabled dynamic Qwen attention, the caller can mark the positions of known direct dispatches and provide an owned indirect buffer containing three CPU-validated counts. The mirror verifies the exact positions and original grid before substituting those calls in the secondary. The ordinary primary command buffer still executes the capture token. The application owns the secondary, its pool and its bound resources until the queue completion callback runs. Native replay surrounds the secondary with Vulkan memory barriers to cover uploads and readbacks performed through wgpu.

The application's Cargo manifest selects this copy. Cargo honors dependency patches from the top-level workspace. When embedding Tule in a separate workspace, add the following to that workspace's manifest to enable native replay, adjusting the path to the Tule checkout.

```toml
[patch.crates-io]
wgpu-hal = { path = "../tuleelk/vendor/wgpu-hal" }
```

A workspace using the upstream HAL can still run resident Qwen decode. The first native capture reports its fallback to the portable dispatch cache.
