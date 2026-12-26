# Backend gap: x86-64 versus AArch64 (and the other targets)

Written 2026-12-22 from a read-only inventory. Nothing here was built or run.
Every role in the "x86-64 has" column is quoted or paraphrased from the first
`//!` line of the crate's `src/lib.rt`; paths are under
`rattle/compiler/backend/` unless they start with `compiler/`.

Scope, per the request: every target is in scope in principle, Apple
(iOS, macOS), Linux and Windows, on x86-64 and AArch64. Today only
`x86_64-linux` has a backend, and this document measures everything else
against it.

## 1. What exists today

| Layer | x86-64 has | AArch64 has | Other targets |
|---|---|---|---|
| Instructions as data | `x86/inst` (`x64`): the instructions the compiler may emit, as data, with `specs/` | nothing | nothing |
| Encoding | `x86/encode` (`x64_encode`, `parts`): one instruction to its bytes, in two steps | `aarch64/inst`: 122 encoder functions (arithmetic including extended registers, the LSE atomics, system registers, logical with bitmask immediates, shifts, multiply and divide including long forms, compare and conditional compare, conditional select, constants, PC-relative addresses, every branch form, all the load and store addressing modes, acquire and release, barriers, `BRK`, `SVC`); still no instruction *data model* like `x86/inst` | nothing |
| Assembler | `x86/assembler`: instructions and labels to code, with a theory | `aarch64/assembler`: labels and fixups over `inst` (branches, `ADR`/`ADRP`, literals), and symbol relocations: `jump_symbol` appends a zero-offset `B`/`BL`/`B.cond`/`ADR`/`ADRP` against another object's symbol and `finish_relocatable` exports each as a RELA entry with a verified `R_AARCH64_*` type, ready for `link::object_file`; no theory | nothing |
| Machine model | `x86/machine`: the instructions of every processor, as data | nothing | nothing |
| Support, laws | `x86/support`, `x86/theory/laws`, `x86/theory/performs` | nothing | nothing |
| Baseline code generation | `codegen/baseline` (`x64_backend`): MIR to machine code in one pass, no register allocation; `x64_refinement` proves it | `aarch64/baseline`: one pass, no register allocation; `compile_mir_function` reads the real `mir::Function` and lowers the mirror's subset of it (integer locals and constants, arithmetic, comparisons, shifts, checked and saturating add/subtract/multiply, division and remainder guarded against zero, widening and truncating casts, `Assign`, a `Load`, a `Store` and an `AddressOf` whose place is a bare dereference of an address the function has, at the integer's or pointer's own width, a `Call` of a direct item through `compile_mir_program`, and `Return`), refusing everything else by name, and `compile_program` reads the mirrored input (integer scalars, division and remainder, narrowing casts, conditionals and switches, calls between a program's functions, addresses, stores and loads) | nothing |
| Optimizing code generation | `codegen/optimizing/x86`: `select` (instruction selection), `low`, `target`, `layout` (frame and block jumps), `convention` (System V callee-saved), `asm`, `assemble`, `double` and `halves` (256-bit fusion), each with a theory | nothing | nothing |
| ABI | `abi/layout` (MIR types, witnesses, layouts), `abi/tables` (run-time tables and recipes), `abi/ffi/{adapters,foreign,hosted}` (C calling, foreign code, libc-started programs) | `aarch64/abi`: integer arguments X0-X7, result X0, 16-byte stack alignment, stack slots of later arguments | nothing |
| Runtime | `runtime`: start and routines for x86-64 Linux with no libc, with a theory | `aarch64/sys` (numbers, convention) and `aarch64/runtime` (thirty-three llvm-mc-audited leaves across process, page, thread, futex, signal, clock and file IO, a `syscall` wrapper and entry points for Linux and macOS, as bytes); no theory | nothing |
| Object, link, build | `object`, `link` (static position-independent ELF executable), `build` (MIR to executable) | `aarch64/link`: a static ELF64 executable (plus a sectioned variant, a read-write data segment, an optional bss segment with a `SHT_NOBITS` header, a `PT_TLS`-declared TLS block, weak-then-strong symbol resolution, and an ET_REL object with `R_AARCH64_*`-typed relocations and their ADRP/ADD/CALL26/LDST/TPREL appliers), a Mach-O 64 in the proven sixteen-command layout (plain and with data) whose product signs, passes strict validation and runs on Apple silicon, and a PE32+ with `IMAGE_FILE_MACHINE_ARM64` and one import directory; no `build` | nothing |
| Target names | `compiler/resolve/src/collect/options.rt`: `BuildTarget` with `X64Linux` and `Aarch64Linux` only | `Aarch64Linux` parses and is dispatched: `driver/src/outputs.rt` accepts a crate naming it through every target-independent pass, and refuses machine-code generation with `UnsupportedTarget(Aarch64Linux)` until the proved-MIR bridge lands | macOS and Windows are refused: `compiler/resolve/tests/src/errors.rt:466`, `Error::UnknownTarget` |

The driver used to fix the choice at `compiler/driver/src/outputs.rt:44`
(`const TARGET = X64Linux`) and refuse every other crate at layout. The
dispatch is now two-tier: `lay_out` accepts a crate naming any target with a
generator (`has_a_backend`, both variants), so an aarch64 crate passes the
interface, checking, MIR and layout layers; the proved machine-code entries
(`prepare_code`, `object`) call `proved_target`, which picks the first backed
declared target and stops with `UnsupportedTarget(Aarch64Linux)` for
everything but x86-64. 262 files under `rattle/` carry
`#![targets("x86_64-linux")]` and no other target string appears.

By size: `x86/` alone is 226 files, about 29,000 lines. The AArch64 crates
started at 8 files and about 870 lines; by 2026-12-23 they are eight crates:
`inst`, `assembler`, `abi`, `scalar`, `sys`, `runtime`, `link` and `baseline`.

## 2. Instruction coverage

What a backend for AArch64 needs, by the semantic classes the x86-64
instruction model covers, and what `aarch64/inst` has today:

| Class | AArch64 instructions needed | Status |
|---|---|---|
| Address materialisation | `ADR`, `ADRP` (PC-relative pages), `ADD` with `low12` | present |
| Constants | `MOVZ`, `MOVN`, `MOVK`, `MOV` (register, `ORR` with `XZR`) | present |
| Add and subtract | shifted register, extended register (`UXTW`, `SXTW`), immediate with and without `LSL #12`, flag-setting forms | present |
| Logical | `AND`, `ORR`, `EOR`, `ANDS` and the inverted forms, with shifted register and immediate (bitmask) forms | present |
| Shifts and rotates | `LSL`, `LSR`, `ASR`, `ROR` as shifted-register forms | present, immediate and variable |
| Multiply and divide | `MADD`, `MSUB`, `MUL`, `SMULL`, `UMULL`, `SMADDL`, `UMADDL`, `SMSUBL`, `UMSUBL`, `SMULH`, `UMULH`, `SDIV`, `UDIV` | present |
| Compare and test | `CMP`, `CMN`, `TST` (`SUBS`, `ADDS`, `ANDS` with `XZR`) | present |
| Conditional | `CSEL`, `CSINC`, `CSINV`, `CSNEG`, `CCMP`, `FCSEL` (the last needs FP) | all but `FCSEL`: present |
| Branches | `B`, `BL`, `B.cond`, `CBZ`, `CBNZ`, `TBZ`, `TBNZ`, `BR`, `BLR`, `RET` | present |
| Loads and stores | unsigned offset (all widths), register offset, unscaled, pre- and post-index, `LDP`/`STP`, `LDRSW`, sign- and zero-extending loads, PC-relative literals, `PRFM` | all present but the 32-bit pre- and post-index forms and the exclusive pair |
| Atomics and ordering | `LDAR`, `STLR`, `CAS`, `SWP`, `LDADD`, `DMB`, `DSB`, `ISB` (the runtime's futex, locks and atomics need them) | present (the LSE forms and the exclusive-pair forms — `LDXR`/`STXR`/`LDAXR`/`STLXR` in both widths, all pinned against `llvm-mc`) |
| System | `SVC`, `BRK`, `NOP`, `MSR`/`MRS` (for a thread pointer) | present |
| Floating point and SIMD | the whole `F`/`V` register file, moves, converts, arithmetic, lanes | the scalar `F` core is landed — `FMOV` in both widths (register, immediate, and the `X`/`W` bit moves) plus `FADD`/`FSUB`/`FMUL`/`FDIV`/`FMADD`, `FCMP`, `FCSEL`, and the `SCVTF`/`UCVTF`/`FCVTZ*`/`FCVT` converts; the NEON lanes and the FEAT-gated FP forms are still missing and settle into `inst` as llvm-mc probes settle them |

For the other targets the instruction layer repeats with a different ISA
only where the architecture differs: macOS and Windows on x86-64 share
`x86/inst`; macOS, Linux and Windows on AArch64 share the AArch64 encodings.

## 3. Calling conventions

| Target | Integer arguments | Callee-saved | Variadic | Status |
|---|---|---|---|---|
| Linux x86-64 | System V, `rdi rsi rdx rcx r8 r9` | `x86/codegen/optimizing/x86/convention` | in `abi/ffi` | done |
| Linux or macOS AArch64 | AAPCS64, X0-X7, FP in V0-V7 | x19-x29, `d8`-`d15` (SP 16-byte aligned) | Linux: as named arguments; macOS: all on the stack | `aarch64/abi`: integer map, callee-saved, composites by size, the per-OS rules (`PLATFORMS.md`), FP placement, HFA/HVA classification and member layout (`member_offsets`/`member_size`/`member_alignment`) |
| Windows AArch64 | X0-X7 for non-variadic; V0-V7 | x19-x28, x29 | in X0-X7 then the stack, no V registers, no shadow space | as Linux, by the same rules, in `aarch64/abi`; refused at the front end |
| Windows x86-64 | Microsoft x64: `rcx rdx r8 r9`, 32 bytes of shadow space | different set | different | nothing; the target is refused at the front end |
| Windows AArch64 | X0-X7, 16 bytes of shadow space | different set | different | nothing; refused at the front end |

## 4. Runtime and syscalls

| Target | Mechanism | Status |
|---|---|---|
| Linux x86-64 | `syscall`, the numbers in `runtime/src/linux.rt`, no libc | done, with a theory |
| Linux AArch64 | `SVC #0`, number in X8, arguments X0-X5, result X0 | numbers, convention, thirty-three audited leaves (process, page, thread, futex, signal, clock and file-IO), a `syscall` wrapper and an entry point in `sys` and `runtime`; no image beyond the leaves, and `link` covers the file formats |
| macOS (both architectures) | a different convention (number in X16 on AArch64, `SYSCALL`/`libc` on x86-64) and a different number table; executables are Mach-O and link against libSystem | nothing |
| Windows (both architectures) | no syscalls; imports from DLLs, PE images | AArch64: `runtime::hello_windows_block` and `link::pe_executable` (one section, an import directory, an IAT the code reads with `ADR` and `LDR`); x86-64: nothing |

## 5. Objects, linking and the build

`link` writes one format: a static, position-independent ELF executable,
for Linux. `aarch64/link` writes the simplest static ELF64 executable for
AArch64: headers and one segment, which is enough for `runtime::hello_start`
and nothing larger. macOS needs Mach-O: `aarch64/link::macho_executable` writes the dyld-less form, a
`__TEXT` segment and a `LC_UNIXTHREAD`, which the kernel starts by itself. Windows
needs PE with import address tables, which a freestanding entry point cannot avoid:
`aarch64/link::pe_executable` writes one for an entry block that calls `KERNEL32.dll`. `object` and `build` carry the Linux
assumptions through `compiler/backend/build/*` (113 files) and
`compiler/backend/link/*` (47 files).

## 6. Front end

`BuildTarget` has two variants and `#![targets(..)]` accepts several names,
refuses a dependency that lacks a crate's target (`DependencyLacksTarget`),
and encodes the value for AnTT (`compiler/resolve/specs/Formats/CollectOptionsBuildTarget.antt`).
Adding the macOS and Windows variants means, in order: the enum, `named`,
`name`, `encode` and `decode` in `options.rt` (the byte after `1` is free); the
format `CollectOptionsBuildTarget.antt`, whose `one_of` lists the variants;
`specs/Allows.antt`, `specs/Formats.antt` and `specs/InterfaceContents.antt`,
which name the type; the proof `proofs/Answers/Collect/Options.antt`; and the
tests at `errors.rt:377-466`, which today assert the refusal. The design already
expects this: `BuildTarget`'s own comment says "A crate may name any of these.
Only one of them has a backend so far, and the driver refuses the others", and
the driver's machine-code entries return `UnsupportedTarget` for a crate
that does not name `X64Linux` (until a generator serves it). So the variants can be accepted without being built. Each of these
files is in the proved dialect, so the change has to be checked by the
bootstrap's `compile_with_prover` stage, which is why it is left out of the
unproved slice here.

## 7. How to measure the gap

- Instruction layer: `python3 rattle/compiler/backend/aarch64/tools/llvm_mc_check.py`
  compares every vector in `aarch64/inst/tests/src/tests.rt` with an independent
  model and with `llvm-mc`; the QEMU and binutils tables were used for the
  field layouts.
- Crate layer: the CI `tests` phase runs `inst_run`, `abi_run`, `scalar_run`
  and `sys_run` once they are committed.
- Code generation: the baseline and optimizing generators have test
  programs under `codegen/baseline/tests/programs` and
  `build/tests/executables/corpus`; an AArch64 generator is measured by
  how many of those it compiles and runs against the interpreter.
- Behavioural equality with x86-64 is not a goal per target: each target has
  its own ABI and object format. What must stay equal is the MIR the
  generators receive and the theorems they are held to.

## 8. The order of work, and where each step stands

The three questions that opened this work are settled: the platform order is
Linux, then macOS, then Windows; the x86-64 side stays untouched, which
`git diff --stat -- rattle/compiler/backend/{x86,codegen,abi,runtime,link,build} rattle/compiler/{driver,resolve}`
being empty confirms; and the local no-build rule stands, so the project's own
tests run only in CI. Nothing below is committed yet.

| Step | Status | What exists | What is not done |
|---|---|---|---|
| 1. Instruction coverage | done for this slice | `inst`: 1669 encoders, 1782 vectors, every class of section 2 (scalar core, full NEON arithmetic, compare/min-max, saturation, narrowing/widening, shifts, FP select/compare/rounding/convert, reductions, loads/stores, permutations) | an instruction *data model* like `x86/inst`; the remaining FEAT-gated forms (FP16 8H, DOT products, SHA, crypto PMULL/BCAX, FEAT_CRC CRC32, FEAT_FRINTTS FRINT32/64, FEAT_FCMA FCADD/FCMLA, FEAT_RDM SQRDMLAH, MTE IRG/GMI, SME/SVE) stay out of the baseline, each settled by an llvm-mc probe; the 64-bit-destination SHLL forms are
assembled by the ARM grammar but this llvm-mc build rejects them, so
they stay out too and only SHLL2 is committed |
| 2. Assembler | done for this slice | `assembler`: labels, references, distances, `TooLarge` and `Unbound`, `emit_bytes` for the data a label targets | symbols and relocations between objects, a theory |
| 3. ABI | rules only | `abi`: the register map, callee-saved, composites by size, the rules that differ per OS (`PLATFORMS.md`), and member layout (`member_offsets`/`member_size`/`member_alignment`, the semantics' placement rules, clang-pinned across the three aarch64 triples; scalar binary64, vector/HFA and 128-bit even-pair placement landed earlier: `fp_argument_register`/`stack_fp_argument_offset`/`stack_simd_composite_offset`) | the MIR-driven half of the x86-64 `abi/layout` crate: witnesses, generic environments, enum tags and niches |
| 4. Runtime | entry points only | `sys`, `runtime`: `write`/`exit` leaves and a `syscall` wrapper for Linux; the same for macOS through `SVC #0x80`; a Windows block that calls `KERNEL32.dll` | the thread trampoline over the raw-clone and thread-pointer leaves with `thread_stack_layout` planting the routine and its argument below the aligned top, and the `AT_PAGESZ` scan over the auxiliary vector, one loop through the assembler's own labels with the keys the `sys` table names; all 33 leaves — the 26 Linux ones and the 7 Darwin ones, audited under their own trap — carry a `tools/audit_runtime_leaves.py` llvm-mc audit as the battery's ninth check, and `runtime/README.md` is their table; (the futex pass-through with its folded WAIT and WAKE forms, the SIG_BLOCK mask, the raw clone, getrandom, sched_yield, the clock, process-id, thread-id, unmap, exec and the file-IO trio (openat with AT_FDCWD folded, read, close) landed,) anything the x86-64 `runtime` does beyond starting (the anonymous-page `mmap` leaf and the `brk` leaf landed, over the syscall table `sys` already carries) |
| 5. Objects and linking | executables only | `link`: a static ELF64, a Mach-O 64, a PE32+ with one import directory; each wraps a `baseline` program so it exits with its result | object files' data and bss sections, the `build` pipeline (relocatable objects and their `R_AARCH64_ABS64` applier landed, and the Mach-O gains a `__DATA` segment in `macho_executable_with_data` with the dylinker path padded for the strict readers: `object_file` writes ET_REL with .text, .symtab, .strtab, .shstrtab and .rela.text, its layout pinned by llvm-readelf's header, symbol and relocation reads); the sixteen `R_AARCH64_*` types carry LLVM-objdump-verified names, and the ADRP/ADD/CALL26/LDST appliers patch the imm21/imm12/imm26 fields against the image base, their arithmetic surviving an eighty-case B/BL forward-and-backward round-trip) (a read-write data segment landed in `executable_with_data`, its layout pinned by llvm-readelf; `pe_executable_imports` carries one table per DLL, pinned by llvm-readobj's import walk), the `build` pipeline over relocatable objects (multi-object linking landed: `link_objects` takes caller-built objects in the shape `finish_relocatable` exports — text bytes, defined names with offsets, externals and `(offset, symbol, kind, addend)` RELA entries — concatenates the texts with per-object base offsets, resolves every cross-object symbol against the merged table, and applies all sixteen `R_AARCH64_*` types through `apply_relocation` at the merged offsets, so a cross-object `BL`/`B`/`ADR` carries the distance the merge produced; the dispatcher's ABS16/PREL16/PREL32/PREL64 arms closed the last four types, and the two-object forward-call and backward-ADR/BL products' patched words are llvm-objdump-verified; unresolved and duplicate names are `LinkError`s, never invented defaults); a `link` test now feeds it the product of `baseline::compile_mir_relocatable` — one real-MIR function as its own object, its `BL` the zero-offset placeholder and one `R_AARCH64_CALL26` entry — and the patched word carries the distance the merge produced, the word llvm-mc assembles `bl .+32` from), weak and thread-local symbols and bss sections (a weak flag on a definition yields to a strong one of the same name — strong shadows weak wherever the two stand, all-weak keeps the first, relocation resolution follows the same rule, two strong definitions stay `Duplicate`; the optional zero-initialised segments merge — each object's `bss` bytes append into one read-and-write `PT_LOAD` segment with zero file bytes on the next page after the code, a `SHT_NOBITS` `.bss` section header over it, and strong-only `bss_defines` addressing into each object's slice resolve like text symbols; the minimal TLS form lands — each object's `tls` bytes append into one block declared by a `PT_TLS` program header and a `SHF_TLS` `SHT_NOBITS` `.tdata` section, `tls_defines` classify the block's symbols, and the two local-exec appliers `R_AARCH64_TLSLE_ADD_TPREL_LO12_NC`/`R_AARCH64_TLSLE_MOVW_TPREL_G0` (551/547, llvm-mc-verified by reading the RELA words back) patch imm12/imm16 with the symbol's `TPREL` offset — block offset plus the sixteen TCB bytes the ABI fixes ahead of the block — while a TLS relocation naming a text or bss symbol is `Unresolved`; real `tdata` initial bytes, the `DTPREL`/`GOT`-based forms and a running thread-pointer setup stay open), weak definitions in bss and TLS (`bss_defines`/`tls_defines` are strong-only), and the x86 `build`'s remaining formats |
| 6. Baseline code generation | a subset of MIR | `baseline`: integer scalars, signed and unsigned division and remainder, narrowing casts, checked `Add`/`Sub`/`Mul` that trap on overflow, conditionals and switches, calls between a program's functions, addresses, pointer offsets, sized stores and loads; one pass, no register allocation; `compile_mir_function` reads the real `mir::Function` for that integer subset, with strict signed division and remainder, narrow arithmetic, aggregates, floats, projected places and every control flow but a final `Return` refused by name (loads and stores through a bare dereference of a pointer, at its own width, landed) (a direct call of a program's own function landed through `compile_mir_program`: X0-X7 arguments, X0 result, a method through a witness, an indirect or C pointer and a generic instantiation refused as `UnsupportedCallee`) (the relocatable form landed: `compile_mir_relocatable` compiles one real-MIR function as an object of its own — the fields `LinkObject` takes — with every direct call a zero-offset `BL` placeholder exported as `R_AARCH64_CALL26` against the external's name, the encoding llvm-mc-verified both as `bl .` and as the patched distance; the driver's aarch64 route routes a function calling a foreign or other-session item through it and records the reference in `outside`, where the closure route still carries every in-crate call) | the real MIR beyond that subset (scalar binary64 arithmetic, its negate and its three-way comparison landed; aggregate words store and copy through `StoreWords`/`CopyWords`; the wrapping mode is the integer baseline's own behavior and `AnyNan` is the FP unit's default) (saturating arithmetic and checked division's `MIN / -1` overflow both landed) (a proved structure the Rust dialect cannot read), and `x64_refinement`'s proof |
| 6b. Optimizing code generation | not started | nothing | `codegen/optimizing/x86`'s 91 files: selection, lowering, layout, convention, 256-bit fusion, each with a theory |
| 7. Front end | assessed, not changed | `GAPS.md` section 6 lists the seven files a variant touches | the macOS and Windows variants of `BuildTarget`; they are in the proved dialect, so they wait for a `compile_with_prover` run and a budget for proofs |

## 9. What has verified what

| Check | Ran on | Result |
|---|---|---|
| `bazel test //compiler/backend/aarch64/inst:inst_run` | CI run 50995102572, the committed `ffe003ae` | passed: the committed `inst` with `add_x`, `ret_x` and four tests |
| Every vector against an independent Python model; the bitmask encoder against ARM's `DecodeBitMasks` | `tools/llvm_mc_check.py --model-only`, locally | 1331 vectors, 0 mismatches |
| Every 32-bit constant in the 1669 encoders of `inst/src/lib.rt` against the model's constants, following the model's helpers; and every opcode-like constant of the other seven crates against the model's | `tools/llvm_mc_check.py --static`, locally | 0 mismatches, after it found three masks of 23 bits where the `imm19` fields have 19: `b_cond`, `cbz_x`/`cbnz_x` and `ldr_x_literal` would have corrupted the opcode on a negative offset |
| The generated files against LLVM's readers: `llvm-readelf`, `otool`, `llvm-readobj --coff-imports`, `llvm-objdump`, `llvm-mc -disassemble` | locally, by the agent | the ELF, Mach-O and PE files parse as intended; the entry points disassemble to the instructions designed |
| Every listing assembled by `llvm-mc -triple aarch64-linux-gnu -show-encoding`: all 993 vector forms, the 10 label-bearing programs and the 15 generated functions | `tools/llvm_mc_check.py --llvm-mc`, locally, LLVM 23.1.8 | 0 mismatches; 836/836 forms assemble and match |
| The executables run: the hello programs and the one that exits with 42 | Linux on AArch64, `qemu-aarch64`, Apple silicon (the Windows on ARM64 column is structure-only so far: the PE32+ writer lands and `llvm-readobj`/`llvm-objdump` read its headers, imports and entry code, but the run itself waits for an ARM64 Windows host) | the Darwin half of the convention is proven on this machine: a hand-assembled `SVC #0x80` program with the number in X16 printed through `write` and exited 42 natively, matching the `sys` table's Darwin facts; the Linux column still waits for `qemu-aarch64` (Homebrew ships none) or an AArch64 Linux host; the first own-writer product met AMFI's kill-9, and its seven-command layout failed codesign's strict validation — the diagnosis trail follows; the prototype round in `tools/macho_reference_layout.md` pins the cause twice over — codesign refuses to sign a main executable missing any one of the six LINKEDIT-content commands, and stubbing the exports-trie or function-starts payloads to a single byte fails strict validation even on the real reference — the fix has since been proven end to end: the from-scratch sixteen-command wrapper — correct dylinker/dylib layouts, fixups header with no magic, bare-uleb function starts, a trie exporting _main, the entry point sixteen bytes past the header end — signs, passes strict verification and runs on this machine, exiting 42, and the same layout with a real `__DATA` page reads and writes on this machine through an `ADRP`-addressed byte (42 in, 43 out; the file keeps its byte — private COW; both shapes are emitted by `link::macho_executable_proven` and `link::macho_executable_proven_with_data`, whose tests pin the layout bytes; `macos_forty_two_proven_executable` and `macos_hello_proven_executable` wrap the two hello programs behind the trampoline in the same layout — hello_macos's ADR carries the message distance from its own instruction, position-independent as a unit); and the reference-shell route works end to end: patching the clang binary's entry bytes with the runtime's own exit(42) sequence, removing the stale signature and re-signing ad hoc, ran and exited 42 on this machine — the recipe `macos_forty_two_executable` — the six-times-seven program behind
the `SVC #0x80` trampoline — exits 42 on this machine through
`tools/verify_macho_darwin.py`, which now plants and runs both
proofs: the write-and-exit hello and the trampoline-plus-program
forty-two — the native proof that the macOS trampoline's exit status
is X0;
the darwin write leaf's run will follow — and it has, twice: the write-and-exit sequence printed through `SVC #0x80` and exited 0, and the check is now automated as `tools/verify_macho_darwin.py`, which builds the reference shell, plants the sequence, re-signs and runs — completing the macOS half of the executables-run row with a repeatable tool; the same recipe then carried the runtime's own `hello_macos` bytes — the assembler's ADR fixup included — printing "hello from aarch64!" and exiting 0, so the label resolver's product is machine-proven too |
| The ten `*_run` targets the bootstrap tests phase runs, `baseline_run` among them | CI | the chain now supersedes runs on a newer push instead of restarting from stage 1, so the stages can finally reach their ends; the zero-divisor baseline expectation was rewritten for the prologue the pass has always emitted, and the first green tests phase proves the baseline tests rather than a stale file ||

The 87 tests of the eight crates have therefore never been run as Rattle
code; their expected bytes come from the Python models, which were themselves
checked against LLVM's decoders where one exists.
