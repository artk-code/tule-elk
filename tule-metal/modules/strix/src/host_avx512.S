.text
.intel_syntax noprefix

// float strix_avx512_dot_f32_asm(const float *a [rdi], const float *b [rsi], size_t n [rdx])
.globl strix_avx512_dot_f32_asm
.type strix_avx512_dot_f32_asm, @function
.p2align 5
strix_avx512_dot_f32_asm:
    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    vxorps zmm2, zmm2, zmm2
    vxorps zmm3, zmm3, zmm3
    xor rax, rax

    // 4x unrolled 64 floats per iteration (4 x 512-bit AVX-512 FMA!)
    cmp rdx, 64
    jb .Ldot_16
.Ldot_64:
    vmovups zmm4, [rdi + rax*4]
    vmovups zmm5, [rdi + rax*4 + 64]
    vmovups zmm6, [rdi + rax*4 + 128]
    vmovups zmm7, [rdi + rax*4 + 192]
    vfmadd231ps zmm0, zmm4, [rsi + rax*4]
    vfmadd231ps zmm1, zmm5, [rsi + rax*4 + 64]
    vfmadd231ps zmm2, zmm6, [rsi + rax*4 + 128]
    vfmadd231ps zmm3, zmm7, [rsi + rax*4 + 192]
    add rax, 64
    lea rcx, [rax + 64]
    cmp rcx, rdx
    jbe .Ldot_64

    vaddps zmm0, zmm0, zmm1
    vaddps zmm2, zmm2, zmm3
    vaddps zmm0, zmm0, zmm2

.Ldot_16:
    lea rcx, [rax + 16]
    cmp rcx, rdx
    ja .Ldot_hsum
.Ldot_16_loop:
    vmovups zmm4, [rdi + rax*4]
    vfmadd231ps zmm0, zmm4, [rsi + rax*4]
    add rax, 16
    lea rcx, [rax + 16]
    cmp rcx, rdx
    jbe .Ldot_16_loop

.Ldot_hsum:
    // Horizontal reduce zmm0 -> xmm0
    vextractf64x4 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm1, xmm0
    vaddss xmm0, xmm0, xmm1

    // Scalar tail
.Ldot_tail:
    cmp rax, rdx
    jae .Ldot_done
    vmovss xmm1, [rdi + rax*4]
    vfmadd231ss xmm0, xmm1, [rsi + rax*4]
    inc rax
    jmp .Ldot_tail

.Ldot_done:
    vzeroupper
    ret
.size strix_avx512_dot_f32_asm, .-strix_avx512_dot_f32_asm

// void strix_avx512_rmsnorm_f32_asm(const float *x [rdi], const float *w [rsi], float *out [rdx], size_t n [rcx], float eps [xmm0])
.globl strix_avx512_rmsnorm_f32_asm
.type strix_avx512_rmsnorm_f32_asm, @function
.p2align 5
strix_avx512_rmsnorm_f32_asm:
    vmovaps xmm8, xmm0          // save eps
    vxorps zmm0, zmm0, zmm0
    vxorps zmm1, zmm1, zmm1
    xor rax, rax

    cmp rcx, 32
    jb .Lrms_16
.Lrms_32:
    vmovups zmm2, [rdi + rax*4]
    vmovups zmm3, [rdi + rax*4 + 64]
    vfmadd231ps zmm0, zmm2, zmm2
    vfmadd231ps zmm1, zmm3, zmm3
    add rax, 32
    lea r8, [rax + 32]
    cmp r8, rcx
    jbe .Lrms_32
    vaddps zmm0, zmm0, zmm1

.Lrms_16:
    lea r8, [rax + 16]
    cmp r8, rcx
    ja .Lrms_hsum
.Lrms_16_loop:
    vmovups zmm2, [rdi + rax*4]
    vfmadd231ps zmm0, zmm2, zmm2
    add rax, 16
    lea r8, [rax + 16]
    cmp r8, rcx
    jbe .Lrms_16_loop

.Lrms_hsum:
    vextractf64x4 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm1, xmm0
    vaddss xmm0, xmm0, xmm1

.Lrms_tail1:
    cmp rax, rcx
    jae .Lrms_scale
    vmovss xmm1, [rdi + rax*4]
    vfmadd231ss xmm0, xmm1, xmm1
    inc rax
    jmp .Lrms_tail1

.Lrms_scale:
    // inv_rms = 1.0f / sqrtf(ss / (float)n + eps)
    vcvtsi2ss xmm1, xmm1, rcx
    vdivss xmm0, xmm0, xmm1
    vaddss xmm0, xmm0, xmm8
    vsqrtss xmm0, xmm0, xmm0
    mov eax, 0x3f800000
    vmovd xmm1, eax
    vdivss xmm0, xmm1, xmm0
    vbroadcastss zmm0, xmm0

    xor rax, rax
    cmp rcx, 16
    jb .Lrms_apply_tail
.Lrms_apply_16:
    vmovups zmm2, [rdi + rax*4]
    vmulps zmm2, zmm2, zmm0
    vmulps zmm2, zmm2, [rsi + rax*4]
    vmovups [rdx + rax*4], zmm2
    add rax, 16
    lea r8, [rax + 16]
    cmp r8, rcx
    jbe .Lrms_apply_16

.Lrms_apply_tail:
    cmp rax, rcx
    jae .Lrms_done
    vmovss xmm2, [rdi + rax*4]
    vmulss xmm2, xmm2, xmm0
    vmulss xmm2, xmm2, [rsi + rax*4]
    vmovss [rdx + rax*4], xmm2
    inc rax
    jmp .Lrms_apply_tail

.Lrms_done:
    vzeroupper
    ret
.size strix_avx512_rmsnorm_f32_asm, .-strix_avx512_rmsnorm_f32_asm

// void strix_avx512_repack_q8_0_asm(const void *src [rdi], int8_t *dst_qs [rsi], uint16_t *dst_d [rdx], size_t n_blocks [rcx])
// Splits packed 34-byte gguf_block_q8_0 -> 32-byte aligned dst_qs + 2-byte dst_d using AVX2/AVX-512 256-bit moves
.globl strix_avx512_repack_q8_0_asm
.type strix_avx512_repack_q8_0_asm, @function
.p2align 5
strix_avx512_repack_q8_0_asm:
    test rcx, rcx
    jz .Lr8_done
    cmp rcx, 4
    jb .Lr8_loop1

.Lr8_loop4:
    movzx eax, word ptr [rdi]
    movzx r8d, word ptr [rdi + 34]
    movzx r9d, word ptr [rdi + 68]
    movzx r10d, word ptr [rdi + 102]
    vmovdqu ymm0, [rdi + 2]
    vmovdqu ymm1, [rdi + 36]
    vmovdqu ymm2, [rdi + 70]
    vmovdqu ymm3, [rdi + 104]
    mov word ptr [rdx], ax
    mov word ptr [rdx + 2], r8w
    mov word ptr [rdx + 4], r9w
    mov word ptr [rdx + 6], r10w
    vmovdqu [rsi], ymm0
    vmovdqu [rsi + 32], ymm1
    vmovdqu [rsi + 64], ymm2
    vmovdqu [rsi + 96], ymm3
    add rdi, 136
    add rsi, 128
    add rdx, 8
    sub rcx, 4
    cmp rcx, 4
    jae .Lr8_loop4

.Lr8_loop1:
    test rcx, rcx
    jz .Lr8_done
.Lr8_one:
    movzx eax, word ptr [rdi]
    vmovdqu ymm0, [rdi + 2]
    mov word ptr [rdx], ax
    vmovdqu [rsi], ymm0
    add rdi, 34
    add rsi, 32
    add rdx, 2
    dec rcx
    jnz .Lr8_one

.Lr8_done:
    vzeroupper
    ret
.size strix_avx512_repack_q8_0_asm, .-strix_avx512_repack_q8_0_asm

.section .note.GNU-stack,"",@progbits
