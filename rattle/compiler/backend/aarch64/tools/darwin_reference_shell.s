.global _main
.align 2
_main:
    mov x16, #4
    mov x0, #1
    adrp x1, msg@PAGE
    add x1, x1, msg@PAGEOFF
    mov x2, #14
    svc #0x80
    mov x16, #1
    mov x0, #42
    svc #0x80
.data
msg: .ascii "hello darwin write\n"
