// SysV x86-64: subtract alpha times a cached Green column from a result.
// Separate multiply and subtract preserve the scalar order and rounding.
.text
.globl thpu_green_update_avx2
.hidden thpu_green_update_avx2
.type thpu_green_update_avx2,@function
thpu_green_update_avx2:
    vbroadcastsd %xmm0, %ymm1
    cmpq $4, %rdx
    jb .Ltail
.Lfour:
    vmulpd (%rsi), %ymm1, %ymm2
    vmovupd (%rdi), %ymm3
    vsubpd %ymm2, %ymm3, %ymm3
    vmovupd %ymm3, (%rdi)
    addq $32, %rsi
    addq $32, %rdi
    subq $4, %rdx
    cmpq $4, %rdx
    jae .Lfour
.Ltail:
    testq %rdx,%rdx
    je .Ldone
.Lone:
    vmulsd (%rsi), %xmm0, %xmm2
    vmovsd (%rdi), %xmm3
    vsubsd %xmm2, %xmm3, %xmm3
    vmovsd %xmm3, (%rdi)
    addq $8, %rsi
    addq $8, %rdi
    decq %rdx
    jne .Lone
.Ldone:
    vzeroupper
    ret
.size thpu_green_update_avx2,.-thpu_green_update_avx2
.section .note.GNU-stack,"",@progbits
