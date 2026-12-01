.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
.text
.globl strix_gemv_q8_0_asm
.p2align 8
.type strix_gemv_q8_0_asm, @function
// Bare-metal AMD RDNA 3.5 (gfx1151) Wave32 Q8_0 GEMV kernel!
// Args:
//   0:  const int8_t*   d_qs  (8B) -> s[4:5]
//   8:  const uint16_t* d_d   (8B) -> s[6:7]
//   16: const strix_q8_block* d_xq (8B) -> s[8:9]
//   24: float*          d_y   (8B) -> s[10:11]
//   32: uint32_t        N     (4B) -> s12
//   36: uint32_t        K     (4B) -> s13
// Grid: (N, 1, 1), Block: (32, 1, 1) -> 1 Wave32 per row, 16 Q8_0 blocks (512 weights) per iter!
strix_gemv_q8_0_asm:
    s_load_b256 s[4:11], s[0:1], 0x0
    s_load_b64  s[12:13], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)

    // if (row >= N) return
    s_cmp_ge_u32 s2, s12
    s_cbranch_scc1 .Lend

    // nb = K >> 5
    s_lshr_b32 s14, s13, 5

    // d_qs += (uint64_t)row * K
    s_mul_i32 s16, s2, s13
    s_mul_hi_u32 s17, s2, s13
    s_add_u32 s4, s4, s16
    s_addc_u32 s5, s5, s17

    // d_d += (uint64_t)row * nb * 2
    s_lshl_b32 s15, s14, 1
    s_mul_i32 s16, s2, s15
    s_mul_hi_u32 s17, s2, s15
    s_add_u32 s6, s6, s16
    s_addc_u32 s7, s7, s17

    // Lane constants:
    // v1 = lane >> 1 (block_in_step 0..15)
    // v2 = lane & 1  (half 0..1)
    // v3 = lane << 4 (qs byte offset: 0, 16, ..., 496)
    v_lshrrev_b32_e32 v1, 1, v0
    v_and_b32_e32     v2, 1, v0
    v_lshlrev_b32_e32 v3, 4, v0

    // v12 = v1 * 48 + (v2 << 4)  (x_q8.qs byte offset)
    // v13 = v1 * 48 + 32         (x_q8.d  byte offset)
    // v14 = v1 << 1              (d_w     byte offset)
    v_mul_lo_u32      v23, v1, 48
    v_lshlrev_b32_e32 v24, 4, v2
    v_add_nc_u32_e32  v12, v23, v24
    v_add_nc_u32_e32  v13, 32, v23
    v_lshlrev_b32_e32 v14, 1, v1

    v_mov_b32_e32 v15, 0      // fp32 acc = 0.0
    s_mov_b32     s18, 0      // b_base = 0

.Lloop:
    v_add_nc_u32_e32 v16, s18, v1
    v_cmp_gt_u32_e32 vcc_lo, s14, v16
    s_and_saveexec_b32 s19, vcc_lo

    // Coalesced 128-bit weight load (non-temporal!) + activation load + scales
    global_load_b128 v[4:7],  v3,  s[4:5]  slc
    global_load_b128 v[8:11], v12, s[8:9]
    global_load_u16  v17,     v14, s[6:7]  slc
    global_load_b32  v18,     v13, s[8:9]
    s_waitcnt vmcnt(0)

    // 4x bare-metal RDNA 3.5 int8 dot4 (16 MACs per lane = 512 MACs per wave!)
    v_dot4_i32_i8 v19, v4, v8,  0
    v_dot4_i32_i8 v19, v5, v9,  v19
    v_dot4_i32_i8 v19, v6, v10, v19
    v_dot4_i32_i8 v19, v7, v11, v19

    v_cvt_f32_i32_e32 v19, v19
    v_cvt_f32_f16_e32 v17, v17
    v_mul_f32_e32     v17, v17, v18
    v_fma_f32         v15, v19, v17, v15

    s_mov_b32 exec_lo, s19

    // Advance pointers: qs += 512, d += 32, xq += 768 (16*48)
    s_add_u32  s4, s4, 512
    s_addc_u32 s5, s5, 0
    s_add_u32  s6, s6, 32
    s_addc_u32 s7, s7, 0
    s_add_u32  s8, s8, 768
    s_addc_u32 s9, s9, 0
    s_add_u32  s18, s18, 16
    s_cmp_lt_u32 s18, s14
    s_cbranch_scc1 .Lloop

    // Wave32 butterfly reduction via ds_swizzle_b32 + ds_bpermute_b32 (zero LDS!)
    ds_swizzle_b32 v20, v15 offset:0x041f
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v15, v15, v20

    ds_swizzle_b32 v20, v15 offset:0x081f
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v15, v15, v20

    ds_swizzle_b32 v20, v15 offset:0x101f
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v15, v15, v20

    ds_swizzle_b32 v20, v15 offset:0x201f
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v15, v15, v20

    // XOR 16 across upper/lower half of Wave32
    v_xor_b32_e32     v21, 16, v0
    v_lshlrev_b32_e32 v21, 2, v21
    ds_bpermute_b32   v20, v21, v15
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v15, v15, v20

    // Lane 0 stores d_y[row]
    v_cmp_eq_u32_e32 vcc_lo, 0, v0
    s_and_saveexec_b32 s19, vcc_lo
    s_lshl_b32 s16, s2, 2
    v_mov_b32_e32 v22, s16
    global_store_b32 v22, v15, s[10:11]
.Lend:
    s_endpgm
.Lfunc_end0:
    .size strix_gemv_q8_0_asm, .Lfunc_end0-strix_gemv_q8_0_asm

// =========================================================================
// Live GLM-4.7-Flash Bare-Metal RDNA 3.5 (gfx1151) Deterministic Split-K=4 QKV_a GEMV
// Transposed layout: d_qs [4, N, 512], d_d [4, N, 16], K=2048 (512 weights/split)
// Args:
//   0:  const int8_t*         d_qs    (8B) -> s[4:5]
//   8:  const uint16_t*       d_d     (8B) -> s[6:7]
//   16: const strix_q8_block* d_xq    (8B) -> s[8:9]
//   24: float*                d_part4 (8B) -> s[10:11]
//   32: uint32_t              N       (4B) -> s12
// Grid: ((N+1)/2, 4, 1) = (672, 4, 1), Block: (64, 1, 1) = 2 Wave32s/WG!
// =========================================================================
.globl strix_qkv_a_splitk4_det_asm
.p2align 8
.type strix_qkv_a_splitk4_det_asm, @function
strix_qkv_a_splitk4_det_asm:
    s_load_b256 s[4:11], s[0:1], 0x0
    s_load_b32  s12,     s[0:1], 0x20

    // wave = v0 >> 5 (0 or 1), lane = v0 & 31 (0..31)
    v_lshrrev_b32_e32  v1, 5, v0
    v_and_b32_e32      v0, 31, v0
    v_readfirstlane_b32 s13, v1

    // row = blockIdx.x * 2 + wave (uniform per wave!)
    s_lshl_b32 s14, s2, 1
    s_add_u32  s14, s14, s13

    s_waitcnt lgkmcnt(0)
    s_cmp_ge_u32 s14, s12
    s_cbranch_scc1 .Lqkv_end

    // srow = sk * N + row (s3 = blockIdx.y = sk in 0..3)
    s_mul_i32 s15, s3, s12
    s_add_u32 s15, s15, s14

    // d_qs += (uint64_t)srow * 512
    s_lshl_b32 s16, s15, 9
    s_lshr_b32 s17, s15, 23
    s_add_u32  s4, s4, s16
    s_addc_u32 s5, s5, s17

    // d_d += (uint64_t)srow * 32 (16 fp16 scales)
    s_lshl_b32 s16, s15, 5
    s_lshr_b32 s17, s15, 27
    s_add_u32  s6, s6, s16
    s_addc_u32 s7, s7, s17

    // d_xq += sk * 768 (16 blocks * 48 bytes)
    s_mul_i32  s16, s3, 768
    s_add_u32  s8, s8, s16
    s_addc_u32 s9, s9, 0

    // Per-lane offsets: b_local = lane >> 1 (0..15), half = lane & 1 (0..1)
    v_lshrrev_b32_e32 v1,  1, v0
    v_and_b32_e32     v2,  1, v0
    v_lshlrev_b32_e32 v3,  4, v0
    v_mul_lo_u32      v12, v1, 48
    v_lshlrev_b32_e32 v13, 4, v2
    v_add_nc_u32_e32  v13, v12, v13
    v_add_nc_u32_e32  v15, 32, v12
    v_lshlrev_b32_e32 v14, 1, v1

    // Issue streaming 128-bit weight + L0/L1 activation + scale loads concurrently
    global_load_b128 v[4:7],  v3,  s[4:5] slc
    global_load_b128 v[8:11], v13, s[8:9]
    global_load_u16  v1,      v14, s[6:7] slc
    global_load_b32  v2,      v15, s[8:9]
    s_waitcnt vmcnt(0)

    // 4x bare-metal v_dot4_i32_i8 (512 int8 MACs per Wave32)
    v_dot4_i32_i8 v3, v4, v8,  0
    v_dot4_i32_i8 v3, v5, v9,  v3
    v_dot4_i32_i8 v3, v6, v10, v3
    v_dot4_i32_i8 v3, v7, v11, v3

    v_cvt_f32_i32_e32 v3, v3
    v_cvt_f32_f16_e32 v1, v1
    v_mul_f32_e32     v3, v3, v1
    v_mul_f32_e32     v6, v3, v2

    // Zero-LDS Wave32 butterfly reduction (ds_swizzle_b32 + ds_bpermute_b32)
    ds_swizzle_b32 v4, v6 offset:0x041f
    s_waitcnt lgkmcnt(0)
    v_fma_f32 v3, v2, v3, v4

    ds_swizzle_b32 v4, v3 offset:0x081f
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v3, v3, v4

    ds_swizzle_b32 v4, v3 offset:0x101f
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v3, v3, v4

    ds_swizzle_b32 v4, v3 offset:0x201f
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v3, v3, v4

    v_xor_b32_e32     v5, 16, v0
    v_lshlrev_b32_e32 v5, 2, v5
    ds_bpermute_b32   v4, v5, v3
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v3, v3, v4

    // Lane 0 stores d_part4[sk * N + row]
    v_cmp_eq_u32_e32 vcc_lo, 0, v0
    s_and_saveexec_b32 s18, vcc_lo
    s_lshl_b32 s16, s15, 2
    s_lshr_b32 s17, s15, 30
    s_add_u32  s10, s10, s16
    s_addc_u32 s11, s11, s17
    v_mov_b32_e32 v4, 0
    global_store_b32 v4, v3, s[10:11]
.Lqkv_end:
    s_endpgm
.Lfunc_end1:
    .size strix_qkv_a_splitk4_det_asm, .Lfunc_end1-strix_qkv_a_splitk4_det_asm

.rodata
.p2align 6
.amdhsa_kernel strix_gemv_q8_0_asm
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 40
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 28
    .amdhsa_next_free_sgpr 24
    .amdhsa_wavefront_size32 1
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel

.p2align 6
.amdhsa_kernel strix_qkv_a_splitk4_det_asm
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 36
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 24
    .amdhsa_wavefront_size32 1
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space: global
        .offset: 0
        .size: 8
        .value_kind: global_buffer
      - .address_space: global
        .offset: 8
        .size: 8
        .value_kind: global_buffer
      - .address_space: global
        .offset: 16
        .size: 8
        .value_kind: global_buffer
      - .address_space: global
        .offset: 24
        .size: 8
        .value_kind: global_buffer
      - .offset: 32
        .size: 4
        .value_kind: by_value
      - .offset: 36
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 40
    .max_flat_workgroup_size: 32
    .name: strix_gemv_q8_0_asm
    .private_segment_fixed_size: 0
    .sgpr_count: 24
    .symbol: strix_gemv_q8_0_asm.kd
    .vgpr_count: 28
    .wavefront_size: 32
  - .args:
      - .address_space: global
        .offset: 0
        .size: 8
        .value_kind: global_buffer
      - .address_space: global
        .offset: 8
        .size: 8
        .value_kind: global_buffer
      - .address_space: global
        .offset: 16
        .size: 8
        .value_kind: global_buffer
      - .address_space: global
        .offset: 24
        .size: 8
        .value_kind: global_buffer
      - .offset: 32
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .max_flat_workgroup_size: 64
    .name: strix_qkv_a_splitk4_det_asm
    .private_segment_fixed_size: 0
    .sgpr_count: 24
    .symbol: strix_qkv_a_splitk4_det_asm.kd
    .vgpr_count: 16
    .wavefront_size: 32
amdhsa.target: amdgcn-amd-amdhsa--gfx1151
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
