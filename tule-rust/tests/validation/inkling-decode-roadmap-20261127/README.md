# Inkling decode and branch rewind on Radeon 8060S

The worker probe prefills 11,000 fixed IDs and consumes the same 32 continuation IDs. All probes use the Inkling GGUF with SHA-256 beginning `cbdf3fa9dc50`, 8 CPU workers, a 1,024-token prompt batch, resident Vulkan attention and CPU decode feedback. Each complete worker score tape contains 33 × 200,058 float32 logits. The release tape SHA-256 is `08f5fd100e184c43dd01474bf7c5b6833922048e6b64787b3acd196f5888fbd4`.

## Branch rewind

The old session discarded all valid device KV rows when truncating past an applied token. Rewind now intersects each layer's valid absolute range with the convolution checkpoint. Sliding rings retain only the token positions still present. If the beginning of a rewound attention window fell out of a ring, Tule stages that missing interval and the new suffix from canonical host rows. Forks still start with their own independent GPU mirrors.

The control invalidated device KV after advancing 384 tokens beyond offset 10,240. Both setups rewound to 10,243, supplied the same alternative token and captured every vocabulary score. Eight interleaved trials from one prefilled session used the orders A/B/B/A and B/A/A/B. The four control times were 258.09, 246.03, 255.79, 244.59 ms. The retained-prefix times were 189.75, 199.01, 185.79, 182.35 ms. Median resumed-forward wall fell from 250.91 to 187.77 ms. Activation uploads fell from 517,054,976 to 13,902,336 bytes. Both paths read back 13,383,144 bytes. Every score row was identical. This measures the first resumed forward after a rewind. Full workflow timings are independent.

The targeted hardware test compares the Radeon output with scalar attention for two relative-bias extents across a wrapped 1,151-slot ring, then changes suffix values and performs two rewinds. The library and targeted oracle results are in the evidence archive.

## Fresh worker forwards

| Path | Forward ms/token | Scheduled GPU ms/token | Issuing CPU ms/token | Readbacks/token | Dispatches/token | Uploaded bytes/token |
|---|---:|---:|---:|---:|---:|---:|
| Published main | 52.028 | 34.755 | 12.240 | 97 | 785 | 4,392,384 |
| Single-submit control | 54.468 | 37.347 | 12.548 | 77 | 805 | 5,001,560 |
| Three-row device O history | 53.654 | 37.303 | 11.819 | 77 | 805 | 4,448,600 |
| Fourth feedback controller on GPU | 56.421 | 40.360 | 11.469 | 77 | 865 | 4,624,024 |
| Vector host blend | 52.073 | 34.715 | 12.638 | 97 | 785 | 4,392,384 |

Forward time surrounds each native eval. The broader interval captures issuing-thread CPU and the amdgpu client scheduled clock, including the score-copy bookkeeping. The clocks overlap and cannot be added. Every fresh long-worker path in this table produced the release tape digest.

The fourth feedback graph retains the attention residual through the ordered rank-64 control projection, gain/forget blend, final norm and expert router on the 20 eligible feedback visits. The targeted GPU oracle compares all 64 gate channels and all 2,304 normalized outputs with ordered Rust calculations. It passed. Moving this controller to the GPU adds 80 dispatches/token and 5.60 ms/token of scheduled GPU work, while issuing CPU falls by 0.77 ms/token. The measured GPU tradeoff fails the roadmap's criterion for moving the three preceding Q/K/V controllers to the same graph.

The per-logical-layer O-history ring saved 552,960 upload bytes/token. It improved the prototype by 0.814 ms/token on the fresh worker. GPU scheduled time barely changed, and the ring remained 1.626 ms/token slower than published main. Together these measurements identify the staged history transfer as a host cost and rule it out as the main cause of the graph regression.

The component GPU trace recorded 32 consecutive copies of the rank-64 down projection, gain/forget expansion and blend, and final normalization, with one timestamp after each dispatch. Median times after the first repetition were 86.44, 18.39, and 50.46 µs respectively. At 20 controller visits those medians correspond to 3.11 ms/token. A separate rational tanh trial passed the same oracle and brought expansion/blend to 16.11 µs, about 0.046 ms/token at this visit count. These timings isolate hot controller kernels with repeated synthetic operands. The elapsed full-worker regression includes scheduling and other kernels.

With the O-history ring enabled, three post-rewind full-vocabulary rows were bit-identical to a fresh session. A 1,183-token divergent request reused 1,027 parent tokens and produced the same four continuation IDs as a cold request. The separate sliding KV oracle exercises changed suffix rows after the ring has wrapped.

The resident fourth-controller branch also reused 1,027 prefix tokens and reproduced the cold continuation. Three full-vocabulary rows after rewind matched the fresh continuation exactly.

The resident edge oracle reproduced host convolution, residual and FFN mix bits on Vulkan and declined the graph after a constrained weight budget was applied.

## Host controller scheduling

Four counterbalanced observations per path on the same warmed 11k worker produced median wall times of 51.798 ms/token for the reference, 51.373 for the vector gain/forget blend, 52.440 for grouped per-controller work with scalar tanh, and 51.315 for grouped work with vector tanh. The vector routine matched all 126,889,144 tested positive moderate-domain float inputs against GNU 2.43 tanhf on this host. All 16 complete score tapes matched. Fresh vector blend alone measured 52.073 versus 52.028 for the published main control. These differences are inside control variation.

## Repeated graph cases

fourthonly 56.511 ms/token, old 53.892 ms/token, ring 54.006 ms/token. Values are median 32-token forwards across counterbalanced warmed repetitions.

## Residual scoring and controller composition

avxwide 51.371 ms/token, base 51.608 ms/token, portable 52.376 ms/token, wide 52.260 ms/token. Values are median 32-token forwards across counterbalanced warmed repetitions.

The counterbalanced ring comparison did not reproduce its single fresh-process timing difference. Both the ring and the original single-submit graph remained slower than published main. Both prototypes stay experimental.

## Separate release process check

The original release took 263.7, 249.1, 255.0, 248.2 ms after advancing 384, 128, 256 and 384 tokens. The retained-prefix build took 189.9, 179.6, 181.6, 183.9 ms. The SHA-256 of the four complete vocabulary rows is `937ff65ab35e9ccf86dcf7b7aa0f6d4e8f36550e74d7c050e7f9f4d2f6e3a9d6` on both binaries. Fresh process startup, prefill and all four branches together used 41.87/40.41 s, peak driver VRAM 17.729/17.733 GiB, peak Linux RAM 12.492/12.509 GiB, and wall × VRAM 742.3/716.6 GiB·s, in control/candidate order. The elapsed gain on that whole run is sensitive to unrelated prefill and startup variation. The repeated resume clocks isolate the change.

Run measurements · Evidence and reproduction scripts
