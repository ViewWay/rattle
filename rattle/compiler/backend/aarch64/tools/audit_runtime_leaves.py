import subprocess
import os
MC = os.environ.get("LLVM_MC", "/opt/homebrew/opt/llvm/bin/llvm-mc")
def parse_words(stdout):
    words = []
    for line in stdout.splitlines():
        if "encoding: [" not in line:
            continue
        body = line.split("encoding: [")[1]
        if "]" not in body:
            continue
        body = body.split("]")[0]
        hexes = [h for h in body.split(",") if h.strip().startswith("0x")]
        words.append(bytes(int(h, 16) for h in hexes))
    return words

def asm(lines, append=True):
    text = "\n".join(lines)
    if append and not text.rstrip().endswith("ret"):
        text += "\nret\n"
    r = subprocess.run([MC, "-triple=aarch64-linux-gnu", "-show-encoding"], input=text, capture_output=True, text=True)
    words = []
    words = parse_words(r.stdout)
    return words, r.stderr.strip()
def movn(rd, imm): return "movn x%d, #%d" % (rd, imm)
def movz(rd, imm): return "movz x%d, #%d" % (rd, imm)
def leaf(name, seq, n, append=True):
    w, e = asm(seq, append)
    ok = len(w) == n and not e
    print(("PASS" if ok else "FAIL"), name, "words:", len(w), "/", n, (e[:60] if e else ""))
    return ok
total = fails = 0
passthrough = {"getpid": 172, "gettid": 178, "sched_yield": 124, "brk": 214,
               "munmap": 215, "execve": 221, "mmap": 222, "getrandom": 278,
               "close": 57, "read": 63, "openat": 56, "futex": 98, "raw_clone": 220,
               "write": 64}
for name, num in sorted(passthrough.items()):
    total += 1
    if not leaf(name, [movz(8, num), "svc #0"], 3):
        fails += 1
def mov(rd, rm): return "mov x%d, x%d" % (rd, rm)
total += 1
total += 1
total += 1
if not leaf("clock_monotonic", [movz(0, 1), movz(8, 113), "svc #0"], 4):
    fails += 1
total += 1
if not leaf("signals_block", [movz(8, 135), movz(1, 0), movz(2, 0), movz(3, 8), "svc #0"], 6):
    fails += 1
if not leaf("syscall6", ["mov x8, x0", "mov x0, x1", "mov x1, x2", "mov x2, x3",
                         "mov x3, x4", "mov x4, x5", "mov x5, x6", "svc #0"], 9):
    fails += 1
if not leaf("mmap_anonymous", [mov(1, 0), movz(0, 0), movz(8, 222), movz(2, 3), movz(3, 34), movn(4, 0), movz(5, 0), "svc #0"], 9):
    fails += 1
total += 1
if not leaf("openat", [mov(5, 1), movn(0, 100), movz(4, 0), movz(8, 56), "svc #0"], 6):
    fails += 1
total += 1
if not leaf("futex_wait", [movz(1, 0), movz(8, 98), "svc #0"], 4):
    fails += 1
total += 1
if not leaf("futex_wake", [movz(1, 1), movz(8, 98), "svc #0"], 4):
    fails += 1
total += 1
if not leaf("tls_get", ["mrs x0, tpidr_el0"], 2):
    fails += 1
total += 1
if not leaf("tls_set", ["msr tpidr_el0, x0"], 2):
    fails += 1
total += 1
if not leaf("thread_trampoline", ["ldr x1, [sp]", "ldr x0, [sp, #8]", "blr x1", movz(8, 94), "svc #0"], 5, append=False):
    fails += 1

total += 1
if not leaf("exit_group", [movz(8, 94), "svc #0"], 3):
    fails += 1
total += 1
if not leaf("exit_thread", [movz(8, 93), "svc #0"], 3):
    fails += 1

# --- darwin leaves: the number rides X16 and the trap is SVC #0x80 ---
total += 1
if not leaf("darwin_write", [movz(16, 4), "svc #0x80"], 3):
    fails += 1
total += 1
if not leaf("darwin_exit", [movz(16, 1), "svc #0x80"], 2, append=False):
    fails += 1
total += 1
if not leaf("darwin_read", [movz(16, 3), "svc #0x80"], 3):
    fails += 1
total += 1
if not leaf("darwin_write_gen", [movz(16, 4), "svc #0x80"], 3):
    fails += 1
total += 1
if not leaf("darwin_close", [movz(16, 6), "svc #0x80"], 3):
    fails += 1
total += 1
if not leaf("darwin_open", [movz(16, 5), "svc #0x80"], 3):
    fails += 1
total += 1
if not leaf("darwin_mmap_anonymous", [movz(0, 0), "mov x2, x1", movz(3, 3), movz(4, 0x1802), "movn x5, #0", movz(6, 0), movz(16, 197), "svc #0x80"], 9):
    fails += 1
print("TOTAL:", total, "FAILS:", fails)

import sys
sys.exit(1 if fails else 0)
