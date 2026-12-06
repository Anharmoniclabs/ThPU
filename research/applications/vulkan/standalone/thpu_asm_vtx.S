.intel_syntax noprefix
.text
.globl thpu_transform_avx2_asm
.type thpu_transform_avx2_asm, @function
# System V AMD64 ABI: rdi=mat4*, rsi=in_verts*, rdx=out_verts*, rcx=count
thpu_transform_avx2_asm:
    vbroadcastf128 ymm0, xmmword ptr [rdi + 0]
    vbroadcastf128 ymm1, xmmword ptr [rdi + 16]
    vbroadcastf128 ymm2, xmmword ptr [rdi + 32]
    vbroadcastf128 ymm3, xmmword ptr [rdi + 48]

    cmp rcx, 2
    jb .Ltail
.Lloop2:
    vmovups ymm4, ymmword ptr [rsi]
    vshufps ymm5, ymm4, ymm4, 0x00
    vmulps  ymm6, ymm0, ymm5
    vshufps ymm5, ymm4, ymm4, 0x55
    vfmadd231ps ymm6, ymm1, ymm5
    vshufps ymm5, ymm4, ymm4, 0xAA
    vfmadd231ps ymm6, ymm2, ymm5
    vshufps ymm5, ymm4, ymm4, 0xFF
    vfmadd231ps ymm6, ymm3, ymm5
    vmovups ymmword ptr [rdx], ymm6

    add rsi, 32
    add rdx, 32
    sub rcx, 2
    cmp rcx, 2
    jae .Lloop2

.Ltail:
    test rcx, 1
    jz .Ldone
    vmovups xmm4, xmmword ptr [rsi]
    vshufps xmm5, xmm4, xmm4, 0x00
    vmulps  xmm6, xmm0, xmm5
    vshufps xmm5, xmm4, xmm4, 0x55
    vfmadd231ps xmm6, xmm1, xmm5
    vshufps xmm5, xmm4, xmm4, 0xAA
    vfmadd231ps xmm6, xmm2, xmm5
    vshufps xmm5, xmm4, xmm4, 0xFF
    vfmadd231ps xmm6, xmm3, xmm5
    vmovups xmmword ptr [rdx], xmm6

.Ldone:
    vzeroupper
    ret
.size thpu_transform_avx2_asm, .-thpu_transform_avx2_asm
.section .note.GNU-stack,"",@progbits
