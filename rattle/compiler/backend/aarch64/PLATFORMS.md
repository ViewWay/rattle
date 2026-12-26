# The AArch64 ABI on Linux, macOS and Windows

The instruction encodings in `inst/` are the same on every operating system.
The ABI is not: the Procedure Call Standard for the AArch64 Architecture
(AAPCS64) leaves choices to the platform, and Apple and Windows make others.
This is the list that `abi/` encodes, each rule with the text it was read
from on 2026-12-22.

Sources:

- **AAPCS64**: ARM-software/abi-aa, `aapcs64/aapcs64.rst`, the standard that
  Linux follows.
- **Windows**: Microsoft Learn, "Overview of ARM64 ABI conventions",
  <https://learn.microsoft.com/en-us/cpp/build/arm64-windows-abi-conventions>
  (last updated 2025-11-05).
- **Apple**: Apple Developer Documentation, "Writing ARM64 code for Apple
  platforms",
  <https://developer.apple.com/documentation/xcode/writing-arm64-code-for-apple-platforms>
  (iOS, tvOS and macOS).

## The same everywhere

| Rule | Source |
|---|---|
| Integer arguments in X0-X7, floating-point and vector arguments in V0-V7, integer result in X0 | AAPCS64: "The first eight registers, r0-r7, are used to pass argument values into a subroutine and to return result values from a function" |
| The address of a large indirect result travels in X8 | AAPCS64 Table 2: "r8 \| Indirect result location register (Caller-saved)"; Windows: "passed as another argument to the function in x8" |
| X19-X28 are callee-saved scratch registers, X29 the frame pointer, X30 the link register | AAPCS64: "Registers r19-r29 and SP are Callee-saved"; Windows: "x19-x28 \| Non-volatile", "x29/fp \| Non-volatile \| Frame pointer" |
| The low 64 bits of V8-V15 are callee-saved | AAPCS64: "Registers v8-v15 are Callee-saved ... only the bottom 64 bits of each value stored in v8-v15"; Windows: "v8-v15 \| Both \| Low 64 bits are Non-Volatile. High 64 bits are Volatile." |
| The stack pointer is a multiple of 16 at a call | AAPCS64: "SP mod 16 = 0. The stack must be quad-word aligned."; Windows: "the stack must always remain 16-byte aligned"; Apple: "requires 16-byte alignment" |
| The first stacked argument is at SP | AAPCS64, stage A.3: "The next stacked argument address (NSAA) is set to the current stack-pointer value (SP)." |
| A composite larger than 16 bytes is copied and passed by reference | AAPCS64, stage B.3: "If the argument type is a Composite Type that is larger than 16 bytes, then the argument is copied to memory allocated by the caller and the argument is replaced by a pointer to the copy." |
| A stack argument is aligned to the larger of 8 and its natural alignment | AAPCS64, stage C.13: "The NSAA is rounded up to the nearest multiple of the larger of 8 or the Natural Alignment of the argument's type." |
| Windows passes non-variadic arguments by ARM's rules | Windows: "For non-variadic functions, the Windows ABI follows the rules specified by ARM for parameter passing." |

## Where they differ

| Rule | Linux (AAPCS64) | Windows | Apple |
|---|---|---|---|
| Variadic arguments | As named ones: "a non-variadic subroutine can be considered to be identical to a variadic subroutine that takes no optional arguments" | "SIMD and Floating-point Registers aren't used ... the first 64 bytes of the stack are loaded into x0-x7"; composites get no special treatment | Always on the stack: "Assign the variadic argument to the appropriate number of 8-byte stack slots"; "`va_list` is an alias for `char *`" |
| Composite size rounded to 8 | Yes, stage B.4 | Yes (ARM's stage B) | No: "Function arguments may consume slots on the stack that are not multiples of 8 bytes" |
| 16-byte argument starts in an even X register | Yes, stage C.8 | Yes | No: "Apple platforms allow the argument to start in an odd-numbered `xN` register" |
| Narrow arguments are extended by | The callee (the standard's note at C.15) | The callee | The caller: "The caller of a function is responsible for signing or zero-extending any argument with fewer than 32 bits" |
| X18 | "The Platform Register, if needed; otherwise a Caller-saved register" | Reserved: "In user mode, points to TEB" | Reserved: "The platforms reserve register `x18`. Don't use this register." |
| Frame record chain | Platform's choice | "x29 (fp) points to the next link in the chain, which is an {fp, lr} pair" | "The frame pointer register (`x29`) must always address a valid frame record" |
| Red zone below SP | None in the standard | "The 16-byte area immediately below the current stack pointer is reserved for use by analysis and dynamic patching scenarios" | "The ARM64 red zone consists of the 128 bytes immediately below the stack pointer" |
| Large frames | No rule | "Functions that allocate 4k or more worth of stack must ensure that each page before the final page is touched in order"; `__chkstk` takes the allocation in X15 | No rule |
| Empty structures as parameters | Not addressed | Not addressed | "Functions may ignore parameters that contain empty struct types" |
| `long double` | 128 bits, 16-byte alignment (clang probe, 2026-12-26: `sizeof(long double) == 16`, `_Alignof(long double) == 16`, `offsetof(struct { char c; long double ld; }, ld) == 16`) | 64 bits, as `double` (clang probe on `aarch64-pc-windows-msvc`: `sizeof(long double) == 8`, offset 8) | 64 bits, as `double` (clang probe on `arm64-apple-macos`: `sizeof(long double) == 8`, offset 8) |

In `abi/`: `Platform`, `Variadic`, `variadic_arguments`, `rounds_composites_to_eight`,
`passed_composite_size`, `aligns_register_pairs`, `caller_extends_narrow_arguments`,
`reserves_platform_register`, `red_zone_bytes`, `callee_saved`, `composite_by_reference`,
`stack_argument_alignment`, `MemberField`, `round_up`, `member_alignment`,
`member_offsets`, `member_size`, `long_double_layout` and `MAX_MEMBER_ALIGNMENT`.

## System calls on macOS

The macOS kernel is xnu; its sources are `apple-oss-distributions/xnu`.

| Rule | Source |
|---|---|
| The numbers are the BSD ones: `exit` is 1, `read` 3, `write` 4 | `bsd/kern/syscalls.master`: "1 AUE_EXIT ... int exit(int rval)", "4 AUE_NULL ... write(int fd, user_addr_t cbuf, user_size_t nbyte)" |
| The number travels in X16, the arguments in X0-X5, and the trap is `SVC #0x80` | `libsyscall/custom/SYS.h`: "ARM64 system call interface: `mov x16, #(num)` / `svc #SWI_SYSCALL` / `b.cc 2f`"; `SWI_SYSCALL` is `0x80` in `osfmk/mach/arm/vm_param.h` |
| A set carry flag reports an error, with its number in X0 | the same `b.cc 2f`: success falls through, an error calls the C error handler |
| The kernel does not start `LC_UNIXTHREAD` programs on Apple silicon: the kernel ignores `LC_MAIN`'s entry offset, but modern macOS's AppleSystemPolicy also kills a main executable that carries `LC_UNIXTHREAD`, and a purely static arm64 executable even when `ld -adhoc_codesign` signed it. The program must go through dyld | `bsd/kern/mach_loader.c`: "kernel does *not* use entryoff from LC_MAIN. Dyld uses it."; verified on this machine 2026-12-24: `LC_UNIXTHREAD` and static layouts both die with `AppleSystemPolicy: Security policy would not allow process`, a `LC_LOAD_DYLINKER` + `LC_MAIN` layout runs |
| A main executable goes through dyld: `LC_LOAD_DYLINKER` for `/usr/lib/dyld` and `LC_MAIN | LC_REQ_DYLD` with the entry as a file offset | the same probe; the smallest working layout is `__PAGEZERO`, a one-page `__TEXT` (vmsize = filesize = 16 KiB, the arm64 page), a `__LINKEDIT` over the signature, `LC_LOAD_DYLINKER`, `LC_MAIN`, `LC_BUILD_VERSION` (macOS 11.0) and `LC_CODE_SIGNATURE`, with flags `MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE` |
| Every arm64 executable carries at least an ad-hoc code signature; the slot is a 12-byte empty SuperBlob (`fade0cc0`, 12, 0) that `codesign -s - <file>` rewrites into the real signature | verified on this machine: the unsigned file is SIGKILLed; after `codesign -s -` it runs |

In `runtime/`: `DARWIN_SYS_WRITE`, `DARWIN_SYS_EXIT`, `DARWIN_NUMBER_REGISTER`, `svc_0x80`,
`darwin_write_leaf`, `darwin_exit_leaf` and `hello_macos`. In `link/`:
`macho_executable`, with `__PAGEZERO`, a one-page `__TEXT`, a `__LINKEDIT`
holding the signature placeholder, `LC_LOAD_DYLINKER`, `LC_MAIN` and
`LC_BUILD_VERSION`.

## Executable formats

| Platform | Format | Writer |
|---|---|---|
| Linux | ELF64, `EM_AARCH64`, one `PT_LOAD` | `link::executable` |
| macOS | Mach-O 64, `CPU_TYPE_ARM64`, `MH_EXECUTE`, dyld handoff (`LC_LOAD_DYLINKER` + `LC_MAIN`), signature slot for `codesign -s -` | `link::macho_executable` |
| Windows | PE32+, machine `0xAA64`, one `.text` section, an import directory for `KERNEL32.dll` | `link::pe_executable` |

Windows has no system call instruction for user programs: a program reaches the kernel
through the DLLs it imports, so its entry point must read addresses from an import
address table. `runtime::hello_windows_block` places three slots (`GetStdHandle`,
`WriteFile`, `ExitProcess`) after its code and takes each with `ADR` and `LDR`; the
arguments follow the Windows ABI above (X0-X7, no shadow space, X19 keeping the
handle), and the 32 bytes below SP hold the `written` count of `WriteFile`. The
PE writer fills the slots and appends the lookup table, the names and the directory;
`llvm-readobj --coff-imports` reads the result. The image has no relocations and no
dynamic base, so the loader honours `0x140000000`, and the code is PC-relative anyway.

## Not yet modelled

Argument classification by type (HFAs and HVAs, short vectors, 128-bit
integers across two registers), the placement of floating-point arguments,
the Windows stack probe, and the frame record itself. Member layout is
modelled: `member_offsets`, `member_size` and `member_alignment` place a
composite's members in declaration order, each at the cursor rounded up to
its own alignment, with the whole size rounded to the composite's largest
member alignment — the same rules the x86-64 `abi/layout` crate and the
semantics' `Layout.Rules.antt` describe, and the same on all three
operating systems except for `long double`, which Linux keeps at 128 bits
and Darwin and Windows at 64 (both pinned by clang `offsetof` probes
across the three aarch64 triples, 2026-12-26). The pieces that remain
need the type layout of `compiler/abi/layout`,
which is written for x86-64.
