# Physical layer 7 router witness

The fixture records logical visit 25, physical layer 7, at input offsets 10,323, 10,324 and 10,325 of the captured Rust tool prompt. The fixture uses the Inkling GGUF with SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`. The complete forced token tape SHA-256 is `3a1e71ada8c05c6c924228a3ec6bf8e4eecf1f4b99a8746e00a88e6f29bb7819`.

The little-endian binary begins with the 128 F32 selection biases. Six records follow, each containing 128 F32 logits and eight ordered U32 bank IDs. The first three records are direct Ollama 0.40.18 `ffn_moe_logits` and `ffn_moe_argsort` captures. The next three contain the release Tule single-token Vulkan router projection of the captured `ffn_input` rows, followed by the bank IDs recorded from the running engine. The final 24 F32 words are the live Tule route weights, in token and rank order. Each Vulkan test submits these same projected logits to both selectors. This arrangement isolates selection from changes in upstream activations or the router matrix multiplication.

The router matrix and bias SHA-256 digests are `b51fd03488320e290518ab9f45ad4e02114aa24a69878a068fd730eb6efda0f7` and `40e0fe9893f3adefcf06960b34aa9d74eefb7798532e64bced9ba6c0c0f3cc8f`. The resulting 3,872-byte fixture SHA-256 is `2439a95ae91d94a1eb1e740708bda5f3aafc172ae0b1a3a4015cbbcb35cabf0e`.
