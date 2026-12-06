.intel_syntax noprefix
.text
.globl thpu_bilerp8_avx2_asm
.type thpu_bilerp8_avx2_asm, @function
# System V AMD64 ABI: rdi=c00, rsi=c10, rdx=c01, rcx=c11, r8=tx, r9=ty, [rsp+8]=out
thpu_bilerp8_avx2_asm:
    vmovups ymm0, ymmword ptr [rdi]
    vmovups ymm1, ymmword ptr [rsi]
    vmovups ymm2, ymmword ptr [rdx]
    vmovups ymm3, ymmword ptr [rcx]
    vmovups ymm4, ymmword ptr [r8]
    vmovups ymm5, ymmword ptr [r9]

    vsubps ymm1, ymm1, ymm0
    vfmadd231ps ymm0, ymm1, ymm4
    vsubps ymm3, ymm3, ymm2
    vfmadd231ps ymm2, ymm3, ymm4
    vsubps ymm2, ymm2, ymm0
    vfmadd231ps ymm0, ymm2, ymm5

    mov rax, qword ptr [rsp + 8]
    vmovups ymmword ptr [rax], ymm0
    vzeroupper
    ret
.size thpu_bilerp8_avx2_asm, .-thpu_bilerp8_avx2_asm
.section .note.GNU-stack,"",@progbits
