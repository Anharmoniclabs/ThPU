.intel_syntax noprefix
.text
.globl warp_axpy
.type warp_axpy,@function
warp_axpy:
    vbroadcastss ymm0,DWORD PTR [rsi]
.Lvector:
    cmp edi,8
    jb .Ltail
    vmovups ymm1,[rcx]
    vfmadd231ps ymm1,ymm0,[rdx]
    vmovups [rcx],ymm1
    add rdx,32
    add rcx,32
    sub edi,8
    jmp .Lvector
.Ltail:
    test edi,edi
    jz .Ldone
    vmovss xmm1,DWORD PTR [rcx]
    vfmadd231ss xmm1,xmm0,DWORD PTR [rdx]
    vmovss DWORD PTR [rcx],xmm1
    add rdx,4
    add rcx,4
    dec edi
    jmp .Ltail
.Ldone:
    vzeroupper
    ret
.size warp_axpy,.-warp_axpy
.section .note.GNU-stack,"",@progbits
