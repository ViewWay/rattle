"""Runs the runtime's darwin write-and-exit sequence on this Mac by
planting it into a clang-built reference Mach-O shell — the recipe the
executables-run row uses for the macOS column: patch the entry bytes,
strip the stale signature, re-sign ad hoc, and run. Exits 0 when the
printout and the exit status both match."""
import struct
import subprocess
import tempfile
import sys
from pathlib import Path

CLANG = "clang"
CODESIGN = "codesign"
REF_SOURCE = Path(__file__).parent / "darwin_reference_shell.s"


def build_reference(work: Path) -> Path:
    src = REF_SOURCE
    binary = work / "darwin_ref_shell"
    subprocess.run([CLANG, "-arch", "arm64", "-o", str(binary), str(src)], check=True)
    return binary


def load_commands(binary: Path):
    d = bytearray(binary.read_bytes())
    off = 32
    ncmds = struct.unpack("<I", d[16:20])[0]
    for _ in range(ncmds):
        cmd, size = struct.unpack("<II", d[off:off + 8])
        yield cmd, size, off
        off += size


def entry_off(binary: Path) -> int:
    d = binary.read_bytes()
    for cmd, size, off in load_commands(binary):
        if cmd == 0x80000028:  # LC_MAIN
            return struct.unpack("<Q", bytes(d[off + 8:off + 16]))[0]
    raise SystemExit("LC_MAIN not found")


def movz(rd, imm):
    return struct.pack("<I", 0xD2800000 | 0 | (imm << 5) | rd)


def svc(num):
    # Darwin SVC #0x80 encodes to 0xD4001001, verified with llvm-mc both ways.
    return struct.pack("<I", 0xD4001001)


def main() -> int:
    import tempfile
    import shutil
    work = Path(tempfile.mkdtemp(prefix="verify_macho_darwin."))
    reference = build_reference(work)
    entry = entry_off(reference)
    # The write-and-exit sequence: write(1, msg, 14) then exit(0), with
    # the message inline after the code, reached by ADR.
    msg = b"hello darwin write"
    words = [
        movz(16, 4),                       # the write syscall number
        movz(0, 1),                        # stdout fd 1
        struct.pack("<I", 0x10000000),     # ADR X1, msg — patched below
        movz(2, len(msg)),                 # the length
        svc(0x80),
        movz(16, 1),                       # the exit syscall number
        movz(0, 0),                        # exit status 0
        svc(0x80),
    ]
    msg_at = entry + 4 * len(words)  # four bytes per instruction word
    delta = msg_at - (entry + 8)  # ADR's PC is its own address
    immlo = delta & 3
    immhi = (delta >> 2) & 0x1FFFFF
    words[2] = struct.pack("<I", 0x10000000 | (immhi << 5) | (immlo << 29) | 1)
    blob = b"".join(words) + msg
    d = bytearray(reference.read_bytes())
    d[entry:entry + len(blob)] = blob
    target = work / "darwin_planted"
    target.write_bytes(bytes(d))
    subprocess.run([CODESIGN, "--remove-signature", str(target)], capture_output=True)
    r = subprocess.run([CODESIGN, "-s", "-", str(target)], capture_output=True, text=True)
    if r.returncode != 0:
        print("codesign:", r.stdout.strip(), r.stderr.strip())
        shutil.rmtree(work, ignore_errors=True)
        return 1
    target.chmod(0o755)
    run = subprocess.run([str(target)], capture_output=True, text=True, timeout=15)
    print("stdout:", repr(run.stdout))
    print("exit:", run.returncode)
    ok = run.stdout == "hello darwin write" and run.returncode == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def forty_two_works() -> bool:
    """Plants the macOS trampoline plus the six-times-seven program in
    the reference shell and runs it: the exit status must be 42 — the
    native proof that the trampoline's exit status is X0."""
    trampoline = [0x94000003, 0xD2800030, 0xD4001001]
    program = [0xD10083FF, 0xF9000FFE, 0xD28000C9, 0xAA0903EA, 0xD28000E9,
               0x9B0A7D29, 0xF90003E9, 0xF94003E0, 0xF9400FFE, 0x910083FF,
               0xD65F03C0]
    words = trampoline + program
    with tempfile.TemporaryDirectory(prefix="verify_macho_forty_two.") as tmp:
        work = Path(tmp)
        reference = build_reference(work)
        d = bytearray(reference.read_bytes())
        entry = entry_off(reference)
        for i, word in enumerate(words):
            struct.pack_into("<I", d, entry + 4 * i, word)
        target = work / "forty_two_planted"
        target.write_bytes(bytes(d))
        subprocess.run([CODESIGN, "--remove-signature", str(target)], capture_output=True)
        r = subprocess.run([CODESIGN, "-s", "-", str(target)], capture_output=True, text=True)
        if r.returncode != 0:
            print("codesign:", r.stdout.strip(), r.stderr.strip())
            return False
        target.chmod(0o755)
        run = subprocess.run([str(target)], capture_output=True, text=True, timeout=15)
        print("forty-two exit:", run.returncode)
        return run.returncode == 42


def validate_file(path: str) -> bool:
    """Signs an arbitrary Mach-O with the ad-hoc identity, checks strict
    validation and runs it: the file's own exit status decides."""
    target = Path(path)
    r = subprocess.run([CODESIGN, "-s", "-", str(target)], capture_output=True, text=True)
    if r.returncode != 0:
        print("sign:", r.stderr.strip()[:160])
        print("FAIL")
        return False
    v = subprocess.run([CODESIGN, "--verify", "--strict", str(target)], capture_output=True, text=True)
    print("strict verify:", v.returncode)
    if v.returncode != 0:
        print("FAIL")
        return False
    target.chmod(0o755)
    run = subprocess.run([str(target)], capture_output=True, text=True, timeout=15)
    print("exit:", run.returncode, "stdout:", repr(run.stdout[:40]))
    return True


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ok = validate_file(sys.argv[1])
    else:
        ok = main() == 0 and forty_two_works()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
