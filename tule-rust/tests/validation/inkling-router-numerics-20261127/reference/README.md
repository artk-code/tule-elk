# Sigmoid rounding on the Radeon host

The deterministic CPU router matched the existing GNU x86-64 Rust sigmoid bit for bit on 1,670,151 finite test inputs. The reference evaluates the mathematical sigmoid at binary128 precision, then rounds to binary32. Inputs include a uniform grid from −104 to 104, samples stratified across all finite FP32 exponents, walks around saturation and normal/subnormal boundaries, and a repeatable sample from −20 to 20.

| Comparison with rounded binary128 | Results |
|---|---:|
| Maximum absolute error vs the binary32-rounded reference | 5.96046448 × 10⁻⁸ |
| Maximum absolute error vs the mathematical reference before binary32 rounding | 8.90977943 × 10⁻⁸ at logit 8.660656 |
| Maximum ULP error for the 1,367,902 rows with absolute logit ≤88 | 2 |
| Rows with absolute logit ≤16 where the result differed from rounded binary128 | 158,649 of 537,986 |
| Maximum ULP error over all sampled finite rows | 2,097,151 |

At logit −88.72284, the existing host sigmoid's intermediate FP32 exponential overflows. The router returns zero and the mathematical sigmoid rounds to a subnormal around 2.94 × 10⁻³⁹. This accounts for the large tail ULP count. On the host, the mean over four timed passes was 1.873 ns/scalar for the native implementation and 8.858 ns/scalar for deterministic scoring. These timings isolate the probability calculation.

From a fresh source checkout on a GNU x86-64 system with GCC libquadmath and Rust, run the following from this directory on one idle CPU core.

```sh
gcc -O2 -c reference.c -o /tmp/router_reference.o
rustc --edition=2024 -C opt-level=3 check.rs -C link-arg=/tmp/router_reference.o -l quadmath -o /tmp/router_check
taskset -c 6 /tmp/router_check
```

Measured outputs · Error before binary32 rounding

The Radeon intermediate sweep compared 1,408,007 input rows with Rust across four values per row. Every probability, biased score, ordered two-term mass and scaled normalized weight matched bit for bit. The inputs exercise finite FP32 exponents and mantissas plus dense samples near saturation and gradual underflow. Run the hardware test with `TULEELK_INKLING_DETERMINISTIC_ROUTER=1 cargo test --release --features gpu-vulkan deterministic_router_score_sweep_matches_cpu -- --ignored --nocapture`. Hardware output
