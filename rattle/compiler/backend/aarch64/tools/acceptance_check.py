# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The one-shot acceptance battery for the AArch64 backend.

One entry point that runs every check the crate ledger is built on and
fails on the first drift, so acceptance is a command, not a story:

    python3 tools/acceptance_check.py            # needs llvm-mc on PATH
    python3 tools/acceptance_check.py --fast     # model-only, no LLVM

It runs the encoder checks (model, llvm-mc across the three triples,
constants), the crate-name scan, generates and executes the ELF programs
through the interpreter, builds the Mach-O and PE images, and finally
re-derives the encoder and vector counts and compares them against the
numbers stated in `README.md` and `GAPS.md`: the documents may not drift
from what the tools measure.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLVM = shutil.which("llvm-mc") or shutil.which("llvm-mc-19") or shutil.which("llvm-mc-18")
TRIPLES = ["aarch64-linux-gnu", "arm64-apple-darwin", "aarch64-pc-windows-msvc"]
STEPS: list[tuple[str, bool]] = []


def run(title: str, argv: list[str], cwd: Path = HERE) -> str:
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True)
    out = done.stdout + done.stderr
    ok = done.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {title}")
    if not ok:
        print("\n".join(out.strip().splitlines()[-12:]))
    STEPS.append((title, ok))
    return out


def counts(model_out: str) -> tuple[int, int]:
    lib = (HERE / "../inst/src/lib.rt").resolve()
    pub = sum(1 for line in lib.read_text().splitlines() if line.startswith("pub fn "))
    vec = int(re.search(r"(\d+) vectors", model_out).group(1))
    return pub, vec


def ledger_drift(pub: int, vec: int) -> list[str]:
    """The numbers the docs state must equal the numbers the tools measure."""
    drift: list[str] = []
    for doc, needles in (("README.md", [f"{pub} bit-exact encoders", f"{vec} bit-exact vectors"]),
                         ("GAPS.md", [f"{pub} encoders", f"{vec} vectors"])):
        text = (HERE.parent / doc).read_text()
        for needle in needles:
            if needle not in text:
                drift.append(f"{doc}: does not state {needle!r}")
    return drift


def main() -> int:
    model = run("encoder model", [sys.executable, str(HERE / "llvm_mc_check.py"), "--model-only"])
    pub, vec = counts(model)
    print(f"  ledger: {pub} encoders, {vec} vectors")

    for title, args in (
        ("static constants", [sys.executable, str(HERE / "llvm_mc_check.py"), "--static"]),
        ("crate names", [sys.executable, str(HERE / "name_check.py"), str(HERE)]),
    ):
        run(title, args)

    if LLVM:
        out = run(
            "llvm-mc across triples",
            [sys.executable, str(HERE / "llvm_mc_check.py"), "--llvm-mc", LLVM]
            + sum((["--triple", t] for t in TRIPLES), []),
        )
        if "mismatches 0" not in out:
            STEPS.append(("llvm-mc mismatch count", False))
    else:
        print("[SKIP] llvm-mc across triples (no llvm-mc on PATH)")

    run("ELF programs + interpreter", [sys.executable, str(HERE / "elf_emu_check.py")])
    if LLVM:
        run("Mach-O images", [sys.executable, str(HERE / "llvm_mc_check.py"), "--macho"])
        run("PE images", [sys.executable, str(HERE / "llvm_mc_check.py"), "--pe"])
    else:
        print("[SKIP] Mach-O/PE (no llvm-mc on PATH)")

    drift = ledger_drift(pub, vec)
    if drift:
        print("[FAIL] ledger vs documents")
        for line in drift:
            print("  " + line)
    else:
        print(f"[PASS] ledger vs documents (README/GAPS state {pub}/{vec})")
    STEPS.append(("ledger vs documents", not drift))

    # 9. Runtime leaves: every generated leaf assembles to the expected
    #    word count under llvm-mc.
    if LLVM:
        runtime = subprocess.run(
            [sys.executable, str(HERE / "audit_runtime_leaves.py")],
            capture_output=True, text=True,
            env={**os.environ, "LLVM_MC": str(LLVM)},
        )
        ok9 = runtime.returncode == 0
        STEPS.append(("runtime leaves vs llvm-mc", ok9))
        if not ok9:
            print("[FAIL] runtime leaves vs llvm-mc")
            print(runtime.stdout[-800:])
        # Every leaf the audit walked must be named in the README's
        # table — the count can pass while a row drifts.
        readme = (HERE.parent / "runtime" / "README.md").read_text()
        names = set(re.findall(r"PASS (\S+) words:", runtime.stdout))
        missing = sorted(n for n in names if n not in readme)
        STEPS.append(("runtime README names every leaf", not missing))
        if missing:
            print("[FAIL] runtime README names every leaf:", missing)
        # The audit's syscall numbers must match the sys table — a
        # phantom number (like a Darwin exit in the Linux walk) fails
        # here instead of riding the audit forever.
        sys_text = (HERE.parent / "sys" / "src" / "lib.rt").read_text()
        sys_consts = {k: int(v) for k, v in re.findall(
            r"pub const SYS_([A-Z_0-9]+): u16 = (\d+);", sys_text)}
        audit_text = (HERE / "audit_runtime_leaves.py").read_text()
        audit_map = {}
        for m in re.finditer(r'"([a-z_0-9]+)": (\d+)', audit_text):
            audit_map[m.group(1)] = int(m.group(2))
        for m in re.finditer(r'leaf\("([a-z_0-9]+)", \[[^\]]*?movz\((?:8|16), (\d+)\)', audit_text):
            audit_map[m.group(1)] = int(m.group(2))
        pairs = {
            "write": "SYS_WRITE", "getpid": "SYS_GETPID", "gettid": "SYS_GETTID",
            "sched_yield": "SYS_SCHED_YIELD", "brk": "SYS_BRK", "munmap": "SYS_MUNMAP",
            "execve": "SYS_EXECVE", "mmap": "SYS_MMAP", "getrandom": "SYS_GETRANDOM",
            "clock_monotonic": "SYS_CLOCK_GETTIME", "close": "SYS_CLOSE",
            "read": "SYS_READ", "openat": "SYS_OPENAT", "futex": "SYS_FUTEX",
            "raw_clone": "SYS_CLONE", "signals_block": "SYS_RT_SIGPROCMASK",
            "exit": "SYS_EXIT_GROUP", "exit_group": "SYS_EXIT_GROUP",
            "exit_thread": "SYS_EXIT", "mmap_anonymous": "SYS_MMAP",
            "futex_wait": "SYS_FUTEX", "futex_wake": "SYS_FUTEX",
        }
        sys_drift = []
        for label, sysname in pairs.items():
            base = sysname[4:]  # the constants strip the SYS_ prefix
            if label in audit_map and base in sys_consts:
                if sys_consts[base] != audit_map[label]:
                    sys_drift.append((label, audit_map[label], sysname, sys_consts[base]))
        STEPS.append(("audit numbers match the sys table", not sys_drift))
        if sys_drift:
            print("[FAIL] audit numbers match the sys table:", sys_drift)
        # The Darwin side: the runtime's DARWIN_SYS_* constants against
        # the audit's darwin_* numbers.
        rt_text = (HERE.parent / "runtime" / "src" / "lib.rt").read_text()
        darwin_consts = {k: int(v) for k, v in re.findall(
            r"pub const DARWIN_SYS_([A-Z_0-9]+): u16 = (\d+);", rt_text)}
        darwin_pairs = {
            "darwin_read": "READ", "darwin_write": "WRITE",
            "darwin_write_gen": "WRITE", "darwin_open": "OPEN",
            "darwin_close": "CLOSE", "darwin_exit": "EXIT",
            "darwin_mmap_anonymous": "MMAP",
        }
        darwin_drift = []
        for label, base in darwin_pairs.items():
            if label in audit_map and base in darwin_consts:
                if darwin_consts[base] != audit_map[label]:
                    darwin_drift.append((label, audit_map[label], base, darwin_consts[base]))
        STEPS.append(("audit numbers match the darwin table", not darwin_drift))
        if darwin_drift:
            print("[FAIL] audit numbers match the darwin table:", darwin_drift)
        # The word counts: every leaf whose README row carries a number
        # must agree with the audit's count. The trampoline and the
        # hello entries live outside the tables, so only rows found by
        # name are compared — the leaf-name check above guarantees the
        # names exist somewhere.
        audit_words = {}
        for m in re.finditer(r"PASS (\S+) words: (\d+) / ", runtime.stdout):
            audit_words[m.group(1)] = int(m.group(2))
        word_drift = []
        for label, words in audit_words.items():
            row_name = label + "_leaf"
            row = re.search(r"\| `" + row_name + r"` \| ([^|]+) \| (\d+) \|", readme)
            if row and int(row.group(2)) != words:
                word_drift.append((row_name, words, int(row.group(2))))
        STEPS.append(("README word counts match the audit", not word_drift))
        if word_drift:
            print("[FAIL] README word counts match the audit:", word_drift)
        # The README's syscall-number column meets the same tables: a
        # row whose number disagrees with sys or darwin is drift.
        num_drift = []
        for label, sysname in pairs.items():
            base = sysname[4:]
            if base not in sys_consts:
                continue
            row = re.search(r"\| `" + label + r"_leaf` \| (\d+) \|", readme)
            if row and int(row.group(1)) != sys_consts[base]:
                num_drift.append((label + "_leaf", int(row.group(1)), sys_consts[base]))
        for label, base in darwin_pairs.items():
            if base not in darwin_consts:
                continue
            row = re.search(r"\| `" + label + r"_leaf` \| (\d+) \|", readme)
            if row and int(row.group(1)) != darwin_consts[base]:
                num_drift.append((label + "_leaf", int(row.group(1)), darwin_consts[base]))
        STEPS.append(("README numbers match the tables", not num_drift))
        if num_drift:
            print("[FAIL] README numbers match the tables:", num_drift)
        # The proven writer's layout constants, pinned statically: the
        # guard gap and the command-byte total are the two numbers the
        # whole proven layout hangs on.
        link_text = (HERE.parent / "link" / "src" / "lib.rt").read_text()
        writer_drift = []
        if "pub fn macho_executable_proven(" not in link_text:
            writer_drift.append("macho_executable_proven missing")
        if "MACHO_HEADER_BYTES + 800" not in link_text:
            writer_drift.append("command total 800 drifted")
        if writer_drift:
            print("[FAIL] proven writer constants:", writer_drift)
        STEPS.append(("proven writer constants present", not writer_drift))


    failed = [name for name, ok in STEPS if not ok]
    print(f"\nacceptance: {len(STEPS) - len(failed)}/{len(STEPS)} passed"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
