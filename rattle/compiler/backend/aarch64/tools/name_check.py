"""Static name-resolution check for the AArch64 crates (no execution).

For every crate directory that has a `src/lib.rt`:

* every name in `use super::{..}` in `src/tests.rt` must be a `pub` item of
  `src/lib.rt` and must appear in the tests' body at least once;
* every name in `use <crate>::{..}` in `src/lib.rt` must be a public item of
  that sibling crate's `src/lib.rt`;
* every plain function called in `src/tests.rt` must resolve to an imported
  name, a local function, a public item, or a builtin.

Usage: python3 tools/name_check.py [DIR]   (DIR defaults to this crate's parent)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

BUILTINS = {
    "assert", "assert_eq", "assert_ne", "panic", "vec", "print", "println", "format", "matches",
    "Some", "None", "Ok", "Err", "BinaryOp", "UnaryOp", "Rvalue", "Statement", "Operand", "Width",
    "Checked", "Narrow", "Load", "LoadSized", "Offset",
    "AddressOf", "u8", "u16", "u32", "u64", "u128", "i8", "i16", "i32", "i64",
    "i128", "usize", "isize", "bool", "char", "str", "String", "Vec", "Option", "Result",
}

def public_items(text: str) -> dict[str, str]:
    return {m.group(1): m.group(0) for m in re.finditer(
        r"^pub (?:const|fn|struct|enum) ([A-Za-z_][A-Za-z0-9_]*)", text, re.M)}

def duplicate_definitions(text: str) -> list[str]:
    counts: dict[str, int] = {}
    for m in re.finditer(r"^pub (?:const|fn|struct|enum) ([A-Za-z_][A-Za-z0-9_]*)", text, re.M):
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    return sorted(n for n, c in counts.items() if c > 1)

def rattle_name(crate: Path) -> str:
    """A crate's Rattle name: the `rattle_library`'s `name`, or its directory."""
    build = crate / "BUILD.bazel"
    if build.exists():
        m = re.search(r'rattle_library\(\s*\n\s*name = "([A-Za-z_][A-Za-z0-9_]*)"', build.read_text())
        if m:
            return m.group(1)
    return crate.name

def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    crates = sorted(p for p in root.iterdir() if (p / "src" / "lib.rt").exists())
    crate_names = {c: rattle_name(c) for c in crates}
    pubs = {crate_names[c]: public_items((c / "src" / "lib.rt").read_text()) for c in crates}
    problems = 0
    for crate in crates:
        dups = duplicate_definitions((crate / "src" / "lib.rt").read_text())
        for n in dups:
            print(f"PROBLEM {crate.name}/lib.rt: `{n}` is defined more than once")
            problems += 1
    for crate in crates:
        lib = (crate / "src" / "lib.rt").read_text()
        tests_path = crate / "src" / "tests.rt"
        if not tests_path.exists():
            continue
        tests = tests_path.read_text()
        for m in re.finditer(r"^use\s+([A-Za-z_][A-Za-z0-9_:]*)::\{([^}]*)\}\s*;", lib, re.M | re.S):
            module = m.group(1).split("::")[0]
            if module in pubs:
                for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m.group(2)):
                    if name not in pubs[module]:
                        print(f"PROBLEM {crate.name}/lib.rt: `{name}` is not public in {module}")
                        problems += 1
        imported: set[str] = set()
        own = crate_names[crate]
        for m in re.finditer(r"^use\s+([A-Za-z_][A-Za-z0-9_:]*)::\{([^}]*)\}\s*;", tests, re.M | re.S):
            module = m.group(1).split("::")[0]
            names = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m.group(2))
            imported |= set(names)
            if module == "super":
                for n in names:
                    if n not in pubs[own]:
                        print(f"PROBLEM {crate.name}/tests.rt: `{n}` is not public in super")
                        problems += 1
            elif module in pubs:
                for n in names:
                    if n not in pubs[module]:
                        print(f"PROBLEM {crate.name}/tests.rt: `{n}` is not public in {module}")
                        problems += 1
        body = re.sub(r"^use\s+[^;]*;", "", tests, flags=re.M | re.S)
        for n in sorted(imported):
            if not re.search(rf"\b{re.escape(n)}\b", body):
                print(f"PROBLEM {crate.name}/tests.rt: `{n}` is imported but never used")
                problems += 1
        local_fns = set(re.findall(r"\bfn ([A-Za-z_][A-Za-z0-9_]*)", body))
        called = set(re.findall(r"(?<![.\w:])([A-Za-z_][A-Za-z0-9_]*)\(", body))
        unresolved = called - imported - local_fns - BUILTINS - set(pubs.get(own, {}))
        for n in sorted(unresolved):
            print(f"PROBLEM {crate.name}/tests.rt: call to `{n}` resolves to nothing")
            problems += 1
        print(f"{own}: {len(pubs[own])} public items, "
              f"tests import {len(imported)}, {len(called)} distinct calls checked")
    print(f"{len(crates)} crates: {'no problems' if problems == 0 else f'{problems} problems'}")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
