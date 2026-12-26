# aarch64 runtime

The smallest Linux and macOS runtimes for the AArch64 backend: the
entry-point leaves a program needs, assembled through `assembler` and
`inst`, each verified byte-for-byte against `llvm-mc` by
`tools/audit_runtime_leaves.py` (the battery's ninth check).

## The leaves

Every leaf is a handful of instructions. The direct pass-throughs keep
the arguments where the calling convention already put them and add
only the syscall number in X8 and the trap:

| Leaf | Syscall | Words |
|---|---|---|
| `exit_group_leaf` | 94 | 3 |
| `exit_thread_leaf` | 93 | 3 |
| `write_leaf` | 64 | 3 |
| `exit_leaf` | 94 | 2 |
| `syscall6` | any (X8 from X6) | 9 |
| `getpid_leaf` | 172 | 3 |
| `gettid_leaf` | 178 | 3 |
| `sched_yield_leaf` | 124 | 3 |
| `brk_leaf` | 214 | 3 |
| `munmap_leaf` | 215 | 3 |
| `execve_leaf` | 221 | 3 |
| `getrandom_leaf` | 278 | 3 |
| `futex_leaf` | 98 | 3 |
| `close_leaf` | 57 | 3 |
| `read_leaf` | 63 | 3 |

The folded leaves place a constant the caller should not have to:

| Leaf | Folds | Words |
|---|---|---|
| `mmap_anonymous_leaf` | kernel-picked address; R+W; private anon; fd −1; off 0 | 9 |
| `openat_leaf` | `AT_FDCWD` (−100) in X0 | 6 |
| `futex_wait_leaf` | `FUTEX_WAIT` in X1 | 4 |
| `futex_wake_leaf` | `FUTEX_WAKE` in X1 | 4 |
| `clock_monotonic_leaf` | `CLOCK_MONOTONIC` in X0 | 4 |
| `signals_block_leaf` | `SIG_BLOCK`, old-set NULL, 8-byte set | 6 |

## Threads

The raw pieces the thread path needs, each with its kernel protocol:

- `raw_clone_leaf` — five arguments in X0–X4; both sides of the fork
  return through X0, so the caller tells child from parent.
- `thread_stack_layout(base, bytes)` — where the spawner writes the
  routine and its argument: sixteen-byte-aligned top, two words below.
- `thread_trampoline` — reads `[SP]` (the routine) and `[SP + 8]`
  (its argument), calls it, and leaves through `exit_group(0)`.
- `tls_get_leaf` / `tls_set_leaf` — the thread pointer through
  `TPIDR_EL0`.

## macOS and Windows

`auxv_page_size_leaf` is the one looped scan — its branch
instructions ride the inst encoders the model audits, outside the
fixed-count walk — and `exit_leaf` is `exit_group`'s two-word alias.

The BSD file-IO quartet rides the same trap: `darwin_read_leaf`,
`darwin_write_gen_leaf` (the general write beside the fixed-hello
`darwin_write_leaf`), `darwin_open_leaf` and `darwin_close_leaf` —
numbers 3, 4, 5 and 6 — and `darwin_exit_leaf` leaves through
`exit(1)`.

`darwin_mmap_anonymous_leaf` folds the R+W private-anonymous-JIT page
over the length in X1 — the code-capable page a thread spawner needs
before planting its trampoline.

## macOS and Windows

`hello_macos` uses `SVC #0x80` with the syscall number in X16
(`write` 4, `exit` 1); `hello_windows_block` calls `KERNEL32.dll`
through the import-address table a `link::pe_executable` writes. The
Darwin convention is proven on Apple silicon:
`tools/verify_macho_darwin.py` plants the write-and-exit sequence in a
clang-built reference shell, re-signs ad hoc and runs it — printing
the message and exiting 0.

## Measuring

`python3 tools/audit_runtime_leaves.py` (or the battery's ninth check)
assembles all thirty-three leaves — Linux and Darwin — under `llvm-mc`; the count of words
per leaf is the table above, so a drift shows as a word-count failure.
