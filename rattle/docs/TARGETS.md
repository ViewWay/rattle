# Targets

Rattle names two targets, `x86_64-linux` and `aarch64-linux`, and has a backend for one of them. This page says where the compiler assumes its target, what a second one needs, and in which order to add it.

## What exists

- `resolve/src/collect/options.rt`: `BuildTarget` is the list of targets. A crate's `#![targets("..")]` names them, each dependency has to support them, and an interface file stores one as a byte.
- `driver/src/outputs.rt`: `TARGET` is the target that the driver builds for. It is a constant, `X64Linux`, and a crate that doesn't list it gets `UnsupportedTarget`. There is no command-line option yet.
- `logic/semantics/language/src/Target.antt`: the semantics take a `Target` record, with its pointer size, endianness, largest atomic and page size. It has one value, `x86_64`.
- `x86-model/`: the model of the processor and of a Linux process, in Lean and in AnTT. The backend's theorem is stated against its AnTT version.

## What is bound to x86-64

| Part | Where | What it assumes |
|---|---|---|
| Lowering | `compiler/lower/src/constants.rt` | `usize` and `isize` become `u64` and `i64`. |
| Layout | `compiler/backend/abi/layout/src/{layout,repr}.rt` | A pointer is 8 bytes; scalars are at most 8. |
| Instructions | `compiler/backend/x86/` | Registers, the `inst` enum, the encoder and the assembler. |
| Code generation | `compiler/backend/codegen/{baseline,quick,optimizing}/` | The argument registers, `rbp`/`rsp`, and x86 instructions. |
| System calls | `compiler/backend/runtime/src/linux.rt` | Numbers in `rax`, `syscall`, the result in `rax`. |
| Object and linker | `compiler/backend/link/src/elf/`, `object/` | `EM_X86_64`, `R_X86_64_*`, a 64-bit little-endian ELF. |
| Inline assembly | `compiler/resolve/src/error.rt`, `logic/assembly/` | Only `x86-64-v3` and the later x86-64 levels. |
| Proofs | `logic/generated/`, `logic/checker/src/Proofs/Constants/`, `backend/refinement/`, `backend/codegen/specs/` | `target ≡ x86_64` in generated statements and in the code generators' specifications. |

About 250 crates say `#![targets("x86_64-linux")]`, the compiler and library among them.

## What a second target needs

A backend is proved, so a target is finished only when each of these is done. The earlier ones let the later ones be tested.

1. **The target in the driver.** `TARGET` becomes a setting of a session, and each of the compiler's crates says which targets it supports. Until the library supports the new target, nothing that imports it can either.
2. **Layout and lowering without a fixed width.** `usize` follows `Target.pointer_size`, as the semantics already do. This is what a 32-bit target needs first, and it is the step that finds every hidden 8.
3. **Instructions, encoding and an assembler.** For aarch64: registers, a fixed-width instruction encoding, and its weaker memory order, which the atomics passes rely on. Load-linked and store-conditional loops are not modeled yet (`logic/semantics/README.md`), so aarch64 needs its LSE instructions.
4. **The runtime and the executable.** System calls by the new ABI, an ELF for the machine, and relocations to match.
5. **A model of the processor and of a process on it**, in Lean and in AnTT, with a claim for each. This is the largest part: the x86 one is about 60,000 lines in Lean and 106,000 in AnTT, beside 48,000 for the process model.
6. **The refinement proof** for the new code, and the generated statements and specifications without `x86_64`.

## An order

- **aarch64-linux** has the same pointer size, word order and float format, so steps 1, 2 and 4 are small. Steps 3, 5 and 6 are a new machine.
- **A 32-bit x86 target** reuses the processor model, which already covers its modes, but not the process model (`x86-model/x86-user/docs/COVERAGE.md`). It is the cheapest way to make step 2 honest, since a `usize` that is 32 bits breaks every assumption of 8.

A crate with `#![targets("aarch64-linux")]` is read, checked against its dependencies, and refused by the driver for now.
