# aarch64 link

The file-format writers for the AArch64 backend: ELF64 executables
and objects, Mach-O 64 executables, PE32+ with ARM64 imports — each
wrapping `baseline` program bytes so the file exits with the
program's result.

## The Mach-O writers

The old `macho_executable` family (seven commands, a placeholder
signature) never survived codesign; its replacement is the proven
sixteen-command layout, every rule of which was found by bisecting a
clang-built reference and is recorded in
`tools/macho_reference_layout.md`:

- `macho_executable_proven` — four segments with sections, the six
  LINKEDIT-content commands, the chained-fixups header with no magic,
  function starts as a bare uleb offset, an exports trie exporting
  `_main`, and the entry sixteen bytes past the header end. Signs
  with `codesign -s -`, passes strict validation, and runs on Apple
  silicon.
- `macho_executable_proven_with_data` — the same layout with a real
  `__DATA` page, read and written through an ADRP-addressed byte.
- `macos_forty_two_proven_executable` /
  `macos_hello_proven_executable` — the two programs behind the
  trampoline in that layout.

`tools/verify_macho_darwin.py` signs, strict-verifies and runs any
Mach-O given on its command line.

## Relocations

`object_file` emits ET_REL with `.rela.text`; the sixteen
`R_AARCH64_*` constants carry names verified by feeding that product
to `llvm-objdump -r`. Four field appliers patch against the image
base — `apply_adrp_prel_pg_hi21` (the imm21 page distance),
`apply_add_abs_lo12_nc` and `apply_ldst_abs_lo12_nc` (the imm12 low
bits), `apply_call26` (the imm26 instruction distance, JUMP26
beside) — with `apply_abs64_relocations` for the data words, and
`apply_relocation` dispatching by type constant. Their arithmetic
survives an eighty-case B/BL forward-and-backward round-trip.
