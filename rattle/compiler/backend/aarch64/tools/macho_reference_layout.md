# The clang reference Mach-O layout

The layout `otool -l` reports for a clang-built arm64 executable of
`tools/darwin_reference_shell.s` — the checklist the self-built
wrapper must satisfy before `codesign` strict validation accepts it.
Every LINKEDIT content command carries a `dataoff` into the LINKEDIT
segment, and the offsets must pack in this exact order:

| # | Command | Size | Carries |
|---|---|---|---|
| 1 | LC_SEGMENT_64 `__PAGEZERO` | 72 | nothing mapped |
| 2 | LC_SEGMENT_64 `__TEXT` | 152 | vmaddr 0x100000000, fileoff 0, 16384 |
| 3 | LC_SEGMENT_64 `__DATA` | 152 | vmaddr 0x100004000, fileoff 16384 |
| 4 | LC_SEGMENT_64 `__LINKEDIT` | 72 | fileoff 32768 |
| 5 | LC_DYLD_CHAINED_FIXUPS | 16 | dataoff 32768 |
| 6 | LC_DYLD_EXPORTS_TRIE | 16 | dataoff 32824 |
| 7 | LC_SYMTAB | 24 | symoff 32880, nsyms 3, stroff 32928, strsize 32 |
| 8 | LC_DYSYMTAB | 80 | every offset 0 (no ext/loc/indirect symbols) |
| 9 | LC_LOAD_DYLINKER | 32 | /usr/lib/dyld |
| 10 | LC_UUID | 24 | any 16 bytes |
| 11 | LC_BUILD_VERSION | 32 | platform macOS, new SDK |
| 12 | LC_SOURCE_VERSION | 16 | 0 |
| 13 | LC_MAIN | 24 | entryoff into __TEXT |
| 14 | LC_LOAD_DYLIB | 56 | libc |
| 15 | LC_FUNCTION_STARTS | 16 | dataoff 32872 |
| 16 | LC_DATA_IN_CODE | 16 | dataoff 32880 |
| 17 | LC_CODE_SIGNATURE | 16 | dataoff 32960, appended after signing |

The wrapper's seven commands (four segments plus dylinker, main and
build-version) leave out every LINKEDIT-content command — and that is
the strict-validation failure, proven by bisection: starting from the
unsigned reference (whose own strip-and-re-sign runs and exits 42),
removing *any one* of the six LINKEDIT-content commands —
LC_DYLD_CHAINED_FIXUPS, LC_DYLD_EXPORTS_TRIE, LC_SYMTAB, LC_DYSYMTAB,
LC_FUNCTION_STARTS, LC_DATA_IN_CODE — makes `codesign -s -` itself
refuse the file with `main executable failed strict validation`; none
of them can be dropped, and each must point into the LINKEDIT segment
with its `dataoff`. The wrapper's fix is therefore additive, not
subtractive: emit all seventeen commands, packing the six content
blobs into LINKEDIT after the last real byte (small empty-payload
forms suffice — a zero-count function-starts, a zero-count data-in-
code, a minimal symtab pair).

## The prototype round's second layer of facts

Building minimal wrappers from scratch and mutating the unsigned
reference in place narrowed the requirement further:

1. `otool -l` parses a wrapper the way this file's first table
   describes, but `codesign`'s own parser is stricter: a chained-
   fixups blob without the `0x517ED6B2` magic makes codesign report
   `object file format unrecognized` before validation even begins.
2. On the real reference, zeroing the `LC_DYSYMTAB` counters and
   shrinking `LC_SYMTAB` to one symbol still signs. The symbol-table
   pair tolerates minimization.
3. Shrinking `LC_DYLD_EXPORTS_TRIE` or `LC_FUNCTION_STARTS` payloads
   to a single `0x00` byte makes even the real reference fail strict
   validation — those blobs must carry genuine content: the exports
   trie must export at least one symbol and the function starts must
   list real entry offsets.
4. The wrapper fix is therefore: all seventeen commands, a chained-
   fixups blob with the magic, an exports trie exporting one symbol,
   function starts naming the entry, and a symbol table consistent
   with the trie — the segments' file ranges packed page-aligned and
   non-overlapping.


## The from-scratch wrapper now signs

The third round cracked the remaining format bugs, each found by
bisecting the unsigned reference one command at a time:

1. `LC_LOAD_DYLINKER`'s string offset is 12 — the path begins right
   after the name-offset field, and `cmdsize` 32 is 12 plus the
   padded path; a first draft declared offset 1.
2. `LC_LOAD_DYLIB` has no linkage fields: `cmd, cmdsize, name-offset,
   timestamp, current-version, compat-version` — twenty bytes — then
   the path; a first draft appended three phantom fields, making the
   real length 60 against a declared 56.
3. The `__LINKEDIT` `filesize` sits at segment offset 48 (not 56,
   which is `maxprot`) and must cover the whole remaining page so
   the appended signature has room; a tight filesize fails strict
   validation at signing time.
4. The chained-fixups blob has **no magic**: its first field is
   `fixups_version` 0, then starts-offset, starts-count,
   imports-offset, imports-count, symbols-offset, symbols-count. A
   blob starting with a made-up magic is rejected as unrecognized.

With those fixes the from-scratch sixteen-command wrapper signs and
passes `codesign --verify --strict`. Its last obstacle is runtime:
dyld performs one bind of a null symbol (`bind#0 -> 0x0 <(null)>`)
and aborts — the chained-fixups header's starts table is the
suspect, and the proven workaround stays the mutation path until
that table is written correctly.
