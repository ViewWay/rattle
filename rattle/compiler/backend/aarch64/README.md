# AArch64 groundwork

Isolated pieces for a future AArch64 backend of Rattle. None of this is a
backend yet: the compiler, its ABI, runtime, syscall lowering and ELF writing
are still x86-64 Linux only.

| Crate | Bazel target | What it holds |
|---|---|---|
| `inst` | `//compiler/backend/aarch64/inst` | 1669 bit-exact encoders: arithmetic (register, extended register and immediate forms, flag-setting too), multiply, divide, long and high multiplies, variable and immediate shifts, bitfield moves, logical operations with shifted registers and bitmask immediates (`bitmask_fields`), `CMP`/`CMN`/`CCMP`, `CSEL` and its kin, `MOVZ`/`MOVK`/`MOVN`/`MOV`, `ADR`/`ADRP`, every branch form, unsigned-offset, register-offset, unscaled, pre- and post-indexed, extending and paired loads and stores, PC-relative literals, `LDAR`/`STLR`, the exclusive pairs `LDXR`/`STXR`/`LDAXR`/`STLXR`, the LSE atomics `LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`SWP`/`CAS` with their orderings, `PRFM`, `MRS`/`MSR` (including `TPIDR_EL0`), barriers, `NOP`, `BRK #0`, `SVC #0`, `RET`, and the scalar floating-point core (`FADD`/`FSUB`/`FMUL`/`FDIV`/`FMADD` family in D and S, `FCMP`, `FSEL`, `FABS`/`FNEG`, `SCVTF`/`UCVTF`, `FCVTZS`/`FCVTZU`, `FCVT` between S, D and H, `FMOV` register, integer and immediate, `LDR`/`STR D`). An out-of-range register, offset or condition gives `None`. |
| `assembler` | `//compiler/backend/aarch64/assembler` | Labels and fixups over `inst`: `emit` appends an encoder's bytes, `jump` appends a reference (`B`, `BL`, `B.cond`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`, `ADR`, `ADRP`, a literal load) to a label, `new_label`/`label_here`/`bind` place labels, and `finish` resolves every offset in instructions through the encoders, refusing a target that is too far or never bound. A reference may cross objects: `jump_symbol` appends a zero-offset `B`/`BL`/`B.cond`/`ADR`/`ADRP` against another object's symbol (`RelocatedOp`), and `finish_relocatable` resolves the internal references and exports each external one as a `Relocation` — byte offset, external index, a verified `R_AARCH64_*` type (`JUMP26`, `CALL26`, `ADR_PREL_LO21`, `ADR_PREL_PG_HI21`), zero addend — whose tuples feed `link::object_file` after adding two to each index for the null and `.text` section symbols. The compare-branch and literal shapes carry no relocation type in the AArch64 ELF ABI, so they stay label-only. The names mirror `x86/assembler`; that one is proved, this one is not. |
| `abi` | `//compiler/backend/aarch64/abi` | The AAPCS64 scalar register map: integer arguments in X0-X7, the integer result in X0, 16-byte stack alignment, stack slots of later arguments; callee-saved registers, composites by size, and the rules that differ per operating system (variadic arguments, rounding, register pairs, narrow arguments, X18, the red zone). `PLATFORMS.md` quotes each rule's source. |
| `runtime` | `//compiler/backend/aarch64/runtime` | The smallest Linux runtime as bytes, assembled with `assembler`: a `write` leaf, an `exit_group` leaf, a six-argument `syscall` wrapper in musl's style, and an entry point that writes a message and exits; the same two leaves and an entry point for macOS through `SVC #0x80`; and a Windows entry block that calls `GetStdHandle`, `WriteFile` and `ExitProcess` through import slots. Nothing is linked into an executable by the compiler yet. |
| `link` | `//compiler/backend/aarch64/link` | Wraps code into executables. Linux: a static ELF64 file (`EM_AARCH64`) with one read-and-execute `PT_LOAD` segment that holds the headers and the code at `0x10000`, entry at the first code byte; no sections, relocations or data segment. macOS: a Mach-O 64 file whose layout hands the program to dyld (`LC_LOAD_DYLINKER` + `LC_MAIN`, a one-page `__TEXT`, a `__LINKEDIT` holding a signature slot that `codesign -s -` fills; the layout is verified to run on Apple silicon — `LC_UNIXTHREAD` and purely static executables are killed there). Windows: a PE32+ file with one section and an import directory for `KERNEL32.dll`. `linux_program_executable` and `macos_program_executable` wrap a program of `baseline` behind a three-instruction entry that calls it and exits with its result. |
| `baseline` | `//compiler/backend/aarch64/baseline` | MIR to machine code in one pass, no register allocation, with three entries: `compile_mir_function(&mir::Function)` reads the real MIR and lowers the mirror's subset of it onto the mirror before the same generator runs (integer locals and constants of up to 64 bits, `Neg` and `Not`, integer arithmetic, comparisons, bit logic and wrapping shifts on 64-bit integers, a strict add, subtract and multiply that traps on overflow, a saturating add and subtract, a division or remainder whose zero divisor traps, an integer widening `Cast` and a truncating `TruncatingCast`, `Assign`, a `Load`, a `Store` and an `AddressOf` whose place is a bare dereference of an address the function has (loaded and stored at the integer's or pointer's own width, a projected place and a non-slot type refused), a final `Return`, and a `Call` of a direct item the program has, its first eight arguments in X0-X7 and its result in the local — a function compiled alone has no program to call into, so every call of its own is `NoSuchFunction`), `compile_mir_program(&mir::Function, &[Callee])` compiles the entry and its direct callees into one program where each call's `bl` lands on its callee's first word, and `compile_program` reads the mirrored input (locals, constants, integer binary and unary operators including signed and unsigned division and remainder, narrowing casts, checked arithmetic that traps on overflow (division also traps on a zero divisor and `MIN / -1`), assignment, a two-armed conditional, a switch on constants, calls between the functions of a program, addresses of locals, pointer offsets, stores and loads of 8, 16, 32 and 64 bits through them): every local an 8-byte stack slot, the link register saved in each frame, operands through X9-X11, arguments in X0-X7, the result in X0; the counterpart of `codegen/baseline`. |
| `scalar` | `//compiler/backend/aarch64/scalar` | Leaf-function bodies composed from `abi` and `inst`: the wrapping `ADD X0, X0, X1; RET X30` and its `SUB` twin, and checked twins `ADDS; B.VC +1; BRK #0; RET` that trap with `BRK #0` on signed overflow. |
| `sys` | `//compiler/backend/aarch64/sys` | Linux syscall numbers for AArch64 (the asm-generic table), the `SVC #0` encoding, and the call convention: number in X8, arguments in X0-X5, result in X0. |

Each crate has a `rattle_test` target: `inst_run`, `assembler_run`, `runtime_run`,
`link_run`, `baseline_run`, `abi_run`, `scalar_run` and `sys_run`. The committed
`tests` phase in `.github/scripts/bootstrap-stage.sh` runs all eight in stage 3. Every test is a
hand-derived bit-exact vector, cross-checked against LLVM's `llvm-mc` (all
forms assemble to the same bytes) and against the constants extracted from the
Rust sources. The executables `link` writes run for real: on Apple silicon the
Mach-O hello prints its message after `codesign -s -` signs it.

## What was checked against an independent source (2026-12-22)

- The seventeen base opcodes and their field placements in `inst`, and
  `SVC #0`, against QEMU's decode tree `target/arm/tcg/a64.decode`.
- The syscall numbers against the kernel's `include/uapi/asm-generic/unistd.h`
  (`__NR_mmap` resolves to `__NR3264_mmap`, 222); `SIGNAL_SET_BYTES` against
  `arch/arm64/include/uapi/asm/signal.h`, which includes
  `include/uapi/asm-generic/signal.h`; and the register convention against
  `arch/arm64/kernel/syscall.c` (the number from `regs[8]`) and
  `arch/arm64/include/asm/syscall.h` (arguments from `orig_x0` and
  `regs[1..5]`, the result written to `regs[0]`).

- The AAPCS64 register map and stack alignment in `abi` against the ARM
  specification text `aapcs64/aapcs64.rst` (ARM-software/abi-aa): r0-r7 carry
  arguments and results, "SP mod 16 = 0", and later arguments start at SP in
  slots rounded to 8 bytes.
- All 1782 bit-exact vectors against an independent Python model of the
  encoders, `tools/llvm_mc_check.py` (whose bitmask encoder is itself checked
  against ARM's `DecodeBitMasks` rule), which also assembles each vector's
  instruction with LLVM's `llvm-mc` for a third opinion (see below).

The leaf bodies in `scalar` are concatenations of the checked encoders and
have no separate check.

## Limits

- The encoders cover fixed forms only: no SIMD vector lanes, no floating-point
  moves by immediate searched from constants, and no instruction *data model*
  like `x86/inst`'s.
- The wrapping bodies do not implement what the Rattle `+` and `-` operators
  mean. The trapping bodies check the signed-overflow flag only (an unsigned
  carry wraps) and use `BRK #0` in place of Rattle's panic path.
- `sys` is a table and a convention, not a syscall lowering or a runtime.
- All eight crates are committed (`9441d58ee`); CI verification awaits the repository's Actions, which are disabled, and the Linux and Windows executables' runs await their machines.

## Checking with LLVM

```
python3 tools/llvm_mc_check.py --llvm-mc /opt/homebrew/opt/llvm/bin/llvm-mc \
    --triple aarch64-linux-gnu --triple arm64-apple-darwin --triple aarch64-pc-windows-msvc
python3 tools/llvm_mc_check.py --elf    # writes /tmp/rattle-aarch64-hello.elf
python3 tools/elf_emu_check.py          # runs both without qemu: hello, exit 42
python3 tools/acceptance_check.py       # the whole battery, plus the documents' numbers
python3 tools/llvm_mc_check.py --macho  # /tmp/rattle-macos-hello and /tmp/rattle-macos-return (exit 42)
python3 tools/llvm_mc_check.py --pe      # writes /tmp/rattle-windows-hello.exe (runs on Windows on ARM64)
python3 tools/llvm_mc_check.py --static  # the encoders' constants against the model's
```

On Apple silicon, `/tmp/rattle-macos-hello` prints its message and `/tmp/rattle-macos-return`
exits with status 42, which is the result of a program compiled by `baseline`: the first
end-to-end runs of generated code. On Linux on AArch64, or under `qemu-aarch64`, the two
`/tmp/rattle-aarch64-*.elf` files do the same; where no user-mode emulator
is installed, `tools/elf_emu_check.py` decodes the instruction forms that
`baseline` emits and services the write and exit syscalls itself, printing
hello's message and `exit=42`.

reads every `assert_eq!` vector in `inst/tests/src/tests.rt`, re-encodes it with its
own model, assembles the same instruction with `llvm-mc`, and compares all
three. `--model-only` needs no LLVM. The AArch64 encodings do not depend on the
operating system; the triples only show that the same machine code is accepted
for every target. The programs with labels and the ELF are checked the same
way: `llvm-mc` assembles their listing, and `llvm-readelf` and `llvm-objdump`
read and disassemble the executable.

## Distance to a real backend

The target name is already accepted at the front: `BuildTarget::Aarch64Linux`
parses `"aarch64-linux"` in `compiler/resolve/src/collect/options.rt`, and the
resolve tests assert both names. `BuildTarget` has just the two variants;
`#![targets(..)]` takes several names, a dependency that lacks a crate's
target is refused (`DependencyLacksTarget`), and the value has an AnTT format
(`compiler/resolve/specs/Formats/CollectOptionsBuildTarget.antt`). The
driver's dispatch is two-tier (`compiler/driver/src/outputs.rt`): `lay_out`
accepts a crate that names any target with a generator (`has_a_backend`,
both variants), so an aarch64 crate runs every target-independent pass; the
machine-code entries (`prepare_code`, `object`) call `proved_target`, which
stops with `UnsupportedTarget(Aarch64Linux)` because the proved generator has
no route from its MIR to the machine-code entries. `baseline` now reads the
real MIR through `compile_mir_function`, so the unproved route is a driver
that hands the function to it; the proved route is the step left. On 2026-12-22, 262 files under `rattle/` carried
`#![targets("x86_64-linux")]`, and no other target string appeared anywhere:

| Area | Files |
|---|---|
| `compiler/backend` | 163, of which `codegen/optimizing` 62, `codegen/quick` 11, `passes/quick-specialize` 10, `codegen/baseline` 9 |
| `compiler/proving` | 17 |
| `compiler/base` | 9 |
| `compiler/cli`, `compiler/driver` | 7, 6 |
| `compiler/lower`, `compiler/types`, `compiler/syntax`, `compiler/typeck`, `compiler/traits` | 5, 4, 4, 3, 3 |
| `tools/frames`, `tools/format` | 5, 3 |

The ISA-specific parts are small (`x86/encode` and `x86/assembler`: 4 files;
`abi/tables` and `abi/ffi`: 8), but the optimizing code generator, the ABI
layout and the runtime are written against x86-64. The pieces in this
directory are the only AArch64-specific code in the tree.
