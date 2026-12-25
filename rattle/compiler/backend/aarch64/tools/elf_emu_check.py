# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Runs the two baseline ELF programs without a target machine.

`llvm_mc_check.py --elf` writes `/tmp/rattle-aarch64-hello.elf` and
`/tmp/rattle-aarch64-return.elf`. On a machine without `qemu-aarch64` this
script executes both: it maps the one `PT_LOAD` segment at 0x10000, decodes
the instruction forms that `baseline` emits for its subset (MOVZ, MOV
register, ADR, ADD/SUB immediate, MUL, STR/LDR X with an unsigned or
unscaled offset, BL, RET, SVC) and services the write and exit syscalls.

    python3 tools/elf_emu_check.py          # --elf first if the files are absent
    python3 tools/elf_emu_check.py HELLO RETURN

It prints one line per program: hello's message and `exit=0`, then
`exit=42`, which is 6*7 computed by `baseline`-generated code.
"""
import struct
import sys


def load(path):
    data = open(path, "rb").read()
    # The ELF64 header's entry field sits at 0x18.
    assert data[:4] == b"\x7fELF"
    entry = struct.unpack_from("<Q", data, 0x18)[0]
    mem = bytearray(0x110000 + 0x10000)  # image plus a stack above it
    mem[0x10000:0x10000 + len(data)] = data
    return mem, entry


def run(mem, entry):
    x = [0] * 32
    sp = 0x10000 + 0x100000
    lr = 0
    pc = entry
    out = bytearray()
    exit_code = None

    def u32(a):
        return struct.unpack_from("<I", mem, a)[0]

    while exit_code is None:
        i = u32(pc)
        sf = (i >> 31) & 1
        nxt = pc + 4
        if (i & 0x7F800000) == 0x52800000 and sf:  # MOVZ (wide move)
            x[i & 0x1F] = ((i >> 5) & 0xFFFF) << (16 * ((i >> 21) & 3))
        elif (i & 0x7F801FE0) == 0x2A0003E0 and sf:  # MOV register (ORR)
            x[i & 0x1F] = x[(i >> 16) & 0x1F]
        elif (i >> 24) == 0x10:  # ADR
            imm = ((i >> 5) & 0x7FFFF) << 2 | ((i >> 29) & 3)
            if imm & (1 << 20):
                imm -= 1 << 21
            x[i & 0x1F] = pc + imm
        elif (i & 0x7F800000) == 0x51000000 and sf:  # SUB immediate
            imm = (i >> 10) & 0xFFF
            r = (sp if (i >> 5) & 0x1F == 31 else x[(i >> 5) & 0x1F]) - imm
            r &= 0xFFFFFFFFFFFFFFFF
            if i & 0x1F == 31:
                sp = r
            else:
                x[i & 0x1F] = r
        elif (i & 0x7F800000) == 0x11000000 and sf:  # ADD immediate
            imm = (i >> 10) & 0xFFF
            r = (sp if (i >> 5) & 0x1F == 31 else x[(i >> 5) & 0x1F]) + imm
            r &= 0xFFFFFFFFFFFFFFFF
            if i & 0x1F == 31:
                sp = r
            else:
                x[i & 0x1F] = r
        elif (i >> 24) == 0x9B and (i >> 10) & 0x3F == 31:  # MUL (MADD, XZR)
            rd, rn, rm = i & 0x1F, (i >> 5) & 0x1F, (i >> 16) & 0x1F
            x[rd] = (x[rn] * x[rm]) & 0xFFFFFFFFFFFFFFFF
        elif (i & 0xFFC00000) == 0xF9000000:  # STR X, unsigned or simm9
            rt, rn = i & 0x1F, (i >> 5) & 0x1F
            imm9 = (i >> 12) & 0x1FF
            if imm9 & 0x100:
                imm9 -= 0x200
            a = (sp if rn == 31 else x[rn]) + imm9
            struct.pack_into("<Q", mem, a, x[rt])
        elif (i & 0xFFC00000) == 0xF9400000:  # LDR X, unsigned or simm9
            rt, rn = i & 0x1F, (i >> 5) & 0x1F
            imm9 = (i >> 12) & 0x1FF
            if imm9 & 0x100:
                imm9 -= 0x200
            a = (sp if rn == 31 else x[rn]) + imm9
            x[rt] = struct.unpack_from("<Q", mem, a)[0]
        elif i >> 26 == 0x25:  # BL
            imm26 = i & 0x3FFFFFF
            if imm26 & (1 << 25):
                imm26 -= 1 << 26
            lr = pc + 4
            nxt = pc + imm26 * 4
        elif i == 0xD65F03C0:  # RET
            nxt = lr
        elif i == 0xD4000001:  # SVC #0
            n, fd, buf, ln = x[8], x[0], x[1], x[2]
            if n == 64:
                chunk = bytes(mem[buf:buf + ln])
                if fd == 1:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                out.extend(chunk)
                x[0] = ln
            elif n in (93, 94):  # exit / exit_group
                exit_code = x[0]
            else:
                raise SystemExit(f"unhandled syscall {n}")
        else:
            raise SystemExit(f"unhandled instruction {i:08x} at {pc:#x}")
        if exit_code is None:
            pc = nxt
    return exit_code, bytes(out)


def check():
    import subprocess
    import tempfile
    from pathlib import Path
    here = Path(__file__).resolve().parent
    tmp = Path(tempfile.mkdtemp(prefix="rattle-aarch64-"))
    subprocess.run(
        [sys.executable, str(here / "llvm_mc_check.py"), "--elf"],
        check=True, capture_output=True,
    )
    paths = sorted(tmp.glob("*.elf")) if False else [
        Path("/tmp/rattle-aarch64-hello.elf"), Path("/tmp/rattle-aarch64-return.elf"),
    ]
    ok = True
    for path, want in zip(paths, (0, 42)):
        mem, entry = load(path)
        code, out = run(mem, entry)
        line = f"{path.name}: exit={code}"
        if out:
            line += f" stdout={out!r}"
        print(line)
        if code != want:
            ok = False
    if paths[0].exists():
        _, out = run(*load(paths[0]))
        if out != b"hello from aarch64!\n":
            ok = False
    print("ELF emu:", "ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 1:
        raise SystemExit(check())
    for path in sys.argv[1:]:
        mem, entry = load(path)
        code, out = run(mem, entry)
        print(f"{path}: exit={code}" + (f" stdout={out!r}" if out else ""))
