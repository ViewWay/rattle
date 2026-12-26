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


    failed = [name for name, ok in STEPS if not ok]
    print(f"\nacceptance: {len(STEPS) - len(failed)}/{len(STEPS)} passed"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
