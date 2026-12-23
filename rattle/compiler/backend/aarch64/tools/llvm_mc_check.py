"""Three-way check of the AArch64 encoders' test vectors.

For every `assert_eq!(f(args), Some([...]))` in `../inst/src/tests.rt` this
compares:

1. the bytes written in the test,
2. an independent Python model of the encoder (this file), and
3. what LLVM's assembler produces for the same instruction.

With `--model-only` step 3 is skipped, so the check needs nothing but Python.
Otherwise `llvm-mc` (from an LLVM installation) assembles each instruction for
the given triple; the encodings are the same for every AArch64 operating
system, only the object format differs, so several triples can be given.

Usage:
  python3 tools/llvm_mc_check.py                 # all three, Linux triple
  python3 tools/llvm_mc_check.py --model-only
  python3 tools/llvm_mc_check.py --llvm-mc /opt/homebrew/opt/llvm/bin/llvm-mc \
      --triple aarch64-linux-gnu --triple arm64-apple-darwin
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent.parent / "inst" / "src" / "tests.rt"
COND_NAMES = ["eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"]
CONSTS = {"COND_VS": 6, "COND_VC": 7, "u8::MAX": 255, "EXT_UXTB": 0, "EXT_UXTH": 1,
           "EXT_UXTW": 2, "EXT_UXTX": 3, "EXT_SXTB": 4, "EXT_SXTH": 5, "EXT_SXTW": 6, "EXT_SXTX": 7}


def le(word: int) -> list[int]:
    return [(word >> (8 * i)) & 0xFF for i in range(4)]


def reg(*rs: int) -> bool:
    return all(0 <= r <= 31 for r in rs)


# --- the model -----------------------------------------------------------------

def add_x(rd, rn, rm):
    return le(0x8B000000 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def sub_x(rd, rn, rm):
    return le(0xCB000000 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def adds_x(rd, rn, rm):
    return le(0xAB000000 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def subs_x(rd, rn, rm):
    return le(0xEB000000 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def _imm(base, rd, rn, imm12, shift):
    if not reg(rd, rn) or imm12 > 4095:
        return None
    return le(base | (shift << 22) | (imm12 << 10) | (rn << 5) | rd)


def add_imm_x(rd, rn, imm12):
    return _imm(0x91000000, rd, rn, imm12, 0)


def sub_imm_x(rd, rn, imm12):
    return _imm(0xD1000000, rd, rn, imm12, 0)


def add_imm_x_shift12(rd, rn, imm12):
    return _imm(0x91000000, rd, rn, imm12, 1)


def sub_imm_x_shift12(rd, rn, imm12):
    return _imm(0xD1000000, rd, rn, imm12, 1)


def cmp_x(rn, imm12, shift12):
    return _imm(0xF1000000, 31, rn, imm12, 1 if shift12 else 0)


def cmn_x(rn, imm12, shift12):
    return _imm(0xB1000000, 31, rn, imm12, 1 if shift12 else 0)


def _uimm(base, rt, rn, off, scale):
    if not reg(rt, rn) or off % scale or off > 4095 * scale:
        return None
    return le(base | ((off // scale) << 10) | (rn << 5) | rt)


def ldr_x_uimm(rt, rn, off):
    return _uimm(0xF9400000, rt, rn, off, 8)


def str_x_uimm(rt, rn, off):
    return _uimm(0xF9000000, rt, rn, off, 8)


def ldr_w_uimm(rt, rn, off):
    return _uimm(0xB9400000, rt, rn, off, 4)


def str_w_uimm(rt, rn, off):
    return _uimm(0xB9000000, rt, rn, off, 4)


def ldr_h_uimm(rt, rn, off):
    return _uimm(0x79400000, rt, rn, off, 2)


def str_h_uimm(rt, rn, off):
    return _uimm(0x79000000, rt, rn, off, 2)


def ldr_b_uimm(rt, rn, off):
    return _uimm(0x39400000, rt, rn, off, 1)


def str_b_uimm(rt, rn, off):
    return _uimm(0x39000000, rt, rn, off, 1)


def ldrsb_x(rt, rn, off):
    return _uimm(0x39800000, rt, rn, off, 1)


def ldrsh_x(rt, rn, off):
    return _uimm(0x79800000, rt, rn, off, 2)


def ldrsw_x(rt, rn, off):
    return _uimm(0xB9800000, rt, rn, off, 4)


def ret_x(rn):
    return le(0xD65F0000 | (rn << 5)) if reg(rn) else None


def b_cond(off, cond):
    if off < -262144 or off > 262143 or cond > 15:
        return None
    return le(0x54000000 | ((off & 0x7FFFF) << 5) | cond)


def brk0():
    return le(0xD4200000)


def _wide(base, rd, hw, imm16):
    if rd > 31 or hw > 3:
        return None
    return le(base | (hw << 21) | (imm16 << 5) | rd)


def movz_x(rd, hw, imm16):
    return _wide(0xD2800000, rd, hw, imm16)


def movn_x(rd, hw, imm16):
    return _wide(0x92800000, rd, hw, imm16)


def movk_x(rd, hw, imm16):
    return _wide(0xF2800000, rd, hw, imm16)


def mov_x(rd, rm):
    return le(0xAA0003E0 | (rm << 16) | rd) if reg(rd, rm) else None


def _logical(base, rd, rn, rm, shift, amount):
    if not reg(rd, rn, rm) or shift > 3 or amount > 63:
        return None
    field = shift << 22
    return le(base | field | (rm << 16) | (amount << 10) | (rn << 5) | rd)


def and_x(rd, rn, rm, shift, amount):
    return _logical(0x8A000000, rd, rn, rm, shift, amount)


def orr_x(rd, rn, rm, shift, amount):
    return _logical(0xAA000000, rd, rn, rm, shift, amount)


def eor_x(rd, rn, rm, shift, amount):
    return _logical(0xCA000000, rd, rn, rm, shift, amount)


def ands_x(rd, rn, rm, shift, amount):
    return _logical(0xEA000000, rd, rn, rm, shift, amount)


def _ubfm(rd, rn, immr, imms):
    if not reg(rd, rn) or immr > 63 or imms > 63:
        return None
    return le(0xD3800000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)


def lsl_x(rd, rn, amount):
    if not reg(rd, rn) or not 1 <= amount <= 63:
        return None
    return _ubfm(rd, rn, 64 - amount, 63)


def lsr_x(rd, rn, amount):
    if not reg(rd, rn) or not 1 <= amount <= 63:
        return None
    return _ubfm(rd, rn, 0, 63 - amount)


def asr_x(rd, rn, amount):
    if not reg(rd, rn) or not 1 <= amount <= 63:
        return None
    return le(0x93800000 | ((63 - amount) << 10) | (rn << 5) | rd)


def extr_x(rd, rn, rm, amount):
    if not reg(rd, rn, rm) or amount > 63:
        return None
    return le(0x93C00000 | (rm << 16) | (amount << 10) | (rn << 5) | rd)


def _3r(base, rd, rn, rm):
    return le(base | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def lslv_x(rd, rn, rm):
    return _3r(0x9AC02000, rd, rn, rm)


def lsrv_x(rd, rn, rm):
    return _3r(0x9AC02400, rd, rn, rm)


def asrv_x(rd, rn, rm):
    return _3r(0x9AC02800, rd, rn, rm)


def rorv_x(rd, rn, rm):
    return _3r(0x9AC02C00, rd, rn, rm)


def sdiv_x(rd, rn, rm):
    return _3r(0x9AC00C00, rd, rn, rm)


def udiv_x(rd, rn, rm):
    return _3r(0x9AC00800, rd, rn, rm)


def _mul(base, rd, rn, rm, ra):
    if not reg(rd, rn, rm, ra):
        return None
    return le(base | (rm << 16) | (ra << 10) | (rn << 5) | rd)


def madd_x(rd, rn, rm, ra):
    return _mul(0x9B000000, rd, rn, rm, ra)


def msub_x(rd, rn, rm, ra):
    return _mul(0x9B008000, rd, rn, rm, ra)


def mul_x(rd, rn, rm):
    return _mul(0x9B000000, rd, rn, rm, 31)


def _cond(base, rd, rn, rm, cond):
    if not reg(rd, rn, rm) or cond > 15:
        return None
    return le(base | (rm << 16) | (cond << 12) | (rn << 5) | rd)


def csel_x(rd, rn, rm, cond):
    return _cond(0x9A800000, rd, rn, rm, cond)


def csinc_x(rd, rn, rm, cond):
    return _cond(0x9A800400, rd, rn, rm, cond)


def csinv_x(rd, rn, rm, cond):
    return _cond(0xDA800000, rd, rn, rm, cond)


def csneg_x(rd, rn, rm, cond):
    return _cond(0xDA800400, rd, rn, rm, cond)


def _b26(base, off):
    if off < -33554432 or off > 33554431:
        return None
    return le(base | (off & 0x3FFFFFF))


def b_x(off):
    return _b26(0x14000000, off)


def bl_x(off):
    return _b26(0x94000000, off)


def br_x(rn):
    return le(0xD61F0000 | (rn << 5)) if reg(rn) else None


def blr_x(rn):
    return le(0xD63F0000 | (rn << 5)) if reg(rn) else None


def _cb(base, rt, off):
    if rt > 31 or off < -262144 or off > 262143:
        return None
    return le(base | ((off & 0x7FFFF) << 5) | rt)


def cbz_x(rt, off):
    return _cb(0xB4000000, rt, off)


def cbnz_x(rt, off):
    return _cb(0xB5000000, rt, off)


def _tb(base, rt, bit, off):
    if rt > 31 or bit > 63 or off < -8192 or off > 8191:
        return None
    return le(base | ((bit >> 5) << 31) | ((bit & 31) << 19) | ((off & 0x3FFF) << 5) | rt)


def tbz_x(rt, bit, off):
    return _tb(0x36000000, rt, bit, off)


def tbnz_x(rt, bit, off):
    return _tb(0x37000000, rt, bit, off)


def _reg(base, rt, rn, rm, scaled):
    if not reg(rt, rn, rm):
        return None
    return le(base | ((1 << 12) if scaled else 0) | (rm << 16) | (rn << 5) | rt)


def ldr_x_reg(rt, rn, rm, scaled):
    return _reg(0xF8606800, rt, rn, rm, scaled)


def str_x_reg(rt, rn, rm, scaled):
    return _reg(0xF8206800, rt, rn, rm, scaled)


def ldr_w_reg(rt, rn, rm, scaled):
    return _reg(0xB8606800, rt, rn, rm, scaled)


def str_w_reg(rt, rn, rm, scaled):
    return _reg(0xB8206800, rt, rn, rm, scaled)


def ldr_b_reg(rt, rn, rm):
    return _reg(0x38600800, rt, rn, rm, False)


def ldr_h_reg(rt, rn, rm, scaled):
    return _reg(0x78600800, rt, rn, rm, scaled)


def ldrsw_reg(rt, rn, rm, scaled):
    return _reg(0xB8A06800, rt, rn, rm, scaled)


def _idx(base, rt, rn, imm9, nonzero):
    if rt > 31 or rn > 31 or imm9 < -256 or imm9 > 255 or (nonzero and imm9 == 0):
        return None
    return le(base | ((imm9 & 0x1FF) << 12) | (rn << 5) | rt)


def ldr_x_pre(rt, rn, imm9):
    return _idx(0xF8400C00, rt, rn, imm9, False)


def str_x_pre(rt, rn, imm9):
    return _idx(0xF8000C00, rt, rn, imm9, False)


def ldr_x_post(rt, rn, imm9):
    return _idx(0xF8400400, rt, rn, imm9, True)


def str_x_post(rt, rn, imm9):
    return _idx(0xF8000400, rt, rn, imm9, True)


def _pair(base, rt, rt2, rn, off, nonzero):
    if rt > 31 or rt2 > 31 or rn > 31 or off % 8 or off < -512 or off > 504 or (nonzero and off == 0):
        return None
    return le(base | (((off // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt)


def ldp_x(rt, rt2, rn, off):
    return _pair(0xA9400000, rt, rt2, rn, off, False)


def stp_x(rt, rt2, rn, off):
    return _pair(0xA9000000, rt, rt2, rn, off, False)


def stp_x_pre(rt, rt2, rn, imm9):
    return _pair(0xA9800000, rt, rt2, rn, imm9, False)


def ldp_x_pre(rt, rt2, rn, imm9):
    return _pair(0xA9C00000, rt, rt2, rn, imm9, False)


def ldp_x_post(rt, rt2, rn, imm9):
    return _pair(0xA8C00000, rt, rt2, rn, imm9, True)


def stp_x_post(rt, rt2, rn, imm9):
    return _pair(0xA8800000, rt, rt2, rn, imm9, True)


def ldar_x(rt, rn):
    return le(0xC8DFFC00 | (rn << 5) | rt) if reg(rt, rn) else None


def stlr_x(rt, rn):
    return le(0xC89FFC00 | (rn << 5) | rt) if reg(rt, rn) else None


def dsb_sy():
    return le(0xD503309F)


def dmb_sy():
    return le(0xD50330BF)


def isb_sy():
    return le(0xD5033FDF)


def nop():
    return le(0xD503201F)


MODEL = {f.__name__: f for f in (
    add_x, sub_x, adds_x, subs_x, add_imm_x, sub_imm_x, add_imm_x_shift12, sub_imm_x_shift12,
    cmp_x, cmn_x, ldr_x_uimm, str_x_uimm, ldr_w_uimm, str_w_uimm, ldr_h_uimm, str_h_uimm,
    ldr_b_uimm, str_b_uimm, ldrsb_x, ldrsh_x, ldrsw_x, ret_x, b_cond, brk0, movz_x, movn_x,
    movk_x, mov_x, and_x, orr_x, eor_x, ands_x, lsl_x, lsr_x, asr_x, extr_x, lslv_x, lsrv_x,
    asrv_x, rorv_x, sdiv_x, udiv_x, madd_x, msub_x, mul_x, csel_x, csinc_x, csinv_x, csneg_x,
    b_x, bl_x, br_x, blr_x, cbz_x, cbnz_x, tbz_x, tbnz_x, ldr_x_reg, str_x_reg, ldr_w_reg,
    str_w_reg, ldr_b_reg, ldr_h_reg, ldrsw_reg, ldr_x_pre, str_x_pre, ldr_x_post, str_x_post,
    ldp_x, stp_x, stp_x_pre, ldp_x_pre, ldp_x_post, stp_x_post, ldar_x, stlr_x, dsb_sy, dmb_sy,
    isb_sy, nop,
)}

# --- batch 2: the model ---------------------------------------------------------

def _pcrel(base, rd, imm21):
    if rd > 31 or imm21 < -(1 << 20) or imm21 >= (1 << 20):
        return None
    imm = imm21 & 0x1FFFFF
    return le(base | ((imm & 3) << 29) | ((imm >> 2) << 5) | rd)


def adr_x(rd, off):
    return _pcrel(0x10000000, rd, off)


def adrp_x(rd, off):
    if off % 4096 or not -(1 << 20) <= off // 4096 < (1 << 20):
        return None
    return _pcrel(0x90000000, rd, off // 4096)


def _ext(base, rd, rn, rm, ext, amount):
    if rd > 31 or rn > 31 or rm > 31 or ext > 7 or amount > 4:
        return None
    return le(base | (rm << 16) | (ext << 13) | (amount << 10) | (rn << 5) | rd)


def add_x_ext(rd, rn, rm, ext, amount):
    return _ext(0x8B200000, rd, rn, rm, ext, amount)


def adds_x_ext(rd, rn, rm, ext, amount):
    return _ext(0xAB200000, rd, rn, rm, ext, amount)


def sub_x_ext(rd, rn, rm, ext, amount):
    return _ext(0xCB200000, rd, rn, rm, ext, amount)


def subs_x_ext(rd, rn, rm, ext, amount):
    return _ext(0xEB200000, rd, rn, rm, ext, amount)


def cmp_x_ext(rn, rm, ext, amount):
    return subs_x_ext(31, rn, rm, ext, amount)


def sxtw_x(rd, rm):
    return add_x_ext(rd, 31, rm, 6, 0)


def uxtw_x(rd, rm):
    return add_x_ext(rd, 31, rm, 2, 0)


def orn_x(rd, rn, rm, shift, amount):
    return _logical(0xAA200000, rd, rn, rm, shift, amount)


def bic_x(rd, rn, rm, shift, amount):
    return _logical(0x8A200000, rd, rn, rm, shift, amount)


def eon_x(rd, rn, rm, shift, amount):
    return _logical(0xCA200000, rd, rn, rm, shift, amount)


def bics_x(rd, rn, rm, shift, amount):
    return _logical(0xEA200000, rd, rn, rm, shift, amount)


def bitmask_fields(mask):
    for size in (2, 4, 8, 16, 32, 64):
        for run in range(1, size):
            ones = (1 << run) - 1
            for rotate in range(size):
                low = (1 << 64) - 1 if size == 64 else (1 << size) - 1
                pattern = ones if rotate == 0 else ((ones >> rotate) | (ones << (size - rotate))) & low
                full, width = pattern, size
                while width < 64:
                    full |= full << width
                    width *= 2
                if full == mask:
                    # ones above bit len, a zero at bit len, run - 1 in the low len bits
                    size_log = size.bit_length() - 1
                    return (1 if size == 64 else 0, rotate, (0x3F & ~((1 << (size_log + 1)) - 1)) | (run - 1))
    return None


def decode_bitmask(n, immr, imms):
    """ARM's DecodeBitMasks for 64-bit: the value a logical immediate stands for."""
    size_log = ((n << 6) | ((~imms) & 0x3F)).bit_length() - 1
    if size_log < 1:
        return None
    ones = (1 << size_log) - 1
    if imms & ones == ones:
        return None
    run = (1 << ((imms & ones) + 1)) - 1
    r = immr & ones
    esize = 1 << size_log
    element = ((run >> r) | (run << (esize - r))) & ((1 << esize) - 1) if r else run
    full, width = element, 1 << size_log
    while width < 64:
        full |= full << width
        width *= 2
    return full


def _limm(base, rd, rn, mask):
    if rd > 31 or rn > 31:
        return None
    f = bitmask_fields(mask & ((1 << 64) - 1))
    if f is None:
        return None
    n, immr, imms = f
    return le(base | (n << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)


def and_x_imm(rd, rn, mask):
    return _limm(0x92000000, rd, rn, mask)


def orr_x_imm(rd, rn, mask):
    return _limm(0xB2000000, rd, rn, mask)


def eor_x_imm(rd, rn, mask):
    return _limm(0xD2000000, rd, rn, mask)


def ands_x_imm(rd, rn, mask):
    return _limm(0xF2000000, rd, rn, mask)


def _lmul(base, rd, rn, rm, ra):
    if not reg(rd, rn, rm, ra):
        return None
    return le(base | (rm << 16) | (ra << 10) | (rn << 5) | rd)


def smaddl_x(rd, rn, rm, ra):
    return _lmul(0x9B200000, rd, rn, rm, ra)


def smsubl_x(rd, rn, rm, ra):
    return _lmul(0x9B208000, rd, rn, rm, ra)


def umaddl_x(rd, rn, rm, ra):
    return _lmul(0x9BA00000, rd, rn, rm, ra)


def umsubl_x(rd, rn, rm, ra):
    return _lmul(0x9BA08000, rd, rn, rm, ra)


def smull_x(rd, rn, rm):
    return _lmul(0x9B200000, rd, rn, rm, 31)


def umull_x(rd, rn, rm):
    return _lmul(0x9BA00000, rd, rn, rm, 31)


def smulh_x(rd, rn, rm):
    return _3r(0x9B407C00, rd, rn, rm)


def umulh_x(rd, rn, rm):
    return _3r(0x9BC07C00, rd, rn, rm)


def _unscaled(base, rt, rn, imm9):
    if rt > 31 or rn > 31 or imm9 < -256 or imm9 > 255:
        return None
    return le(base | ((imm9 & 0x1FF) << 12) | (rn << 5) | rt)


def ldur_x(rt, rn, imm9):
    return _unscaled(0xF8400000, rt, rn, imm9)


def stur_x(rt, rn, imm9):
    return _unscaled(0xF8000000, rt, rn, imm9)


def ldr_x_literal(rt, off):
    if rt > 31 or off < -262144 or off > 262143:
        return None
    return le(0x58000000 | ((off & 0x7FFFF) << 5) | rt)


def ccmp_x(rn, rm, nzcv, cond):
    if rn > 31 or rm > 31 or nzcv > 15 or cond > 15:
        return None
    return le(0xFA400000 | (rm << 16) | (cond << 12) | (rn << 4) | nzcv)


def ccmp_x_imm(rn, imm5, nzcv, cond):
    if rn > 31 or imm5 > 31 or nzcv > 15 or cond > 15:
        return None
    return le(0xFA400800 | (imm5 << 16) | (cond << 12) | (rn << 4) | nzcv)

MODEL.update({f.__name__: f for f in (
    adr_x, adrp_x, add_x_ext, adds_x_ext, sub_x_ext, subs_x_ext, cmp_x_ext, sxtw_x, uxtw_x,
    orn_x, bic_x, eon_x, bics_x, and_x_imm, orr_x_imm, eor_x_imm, ands_x_imm, smaddl_x, smsubl_x,
    umaddl_x, umsubl_x, smull_x, umull_x, smulh_x, umulh_x, ldur_x, stur_x, ldr_x_literal, ccmp_x,
    ccmp_x_imm,
)})

# --- batch 3: the model ---------------------------------------------------------

def _lse(base, rs, rn, rt, a, r):
    if not reg(rs, rn, rt):
        return None
    return le(base | ((a and 1) << 23) | ((r and 1) << 22) | (rs << 16) | (rn << 5) | rt)


def ldadd_x(rs, rn, rt, a, r):
    return _lse(0xF8200000, rs, rn, rt, a, r)


def ldclr_x(rs, rn, rt, a, r):
    return _lse(0xF8201000, rs, rn, rt, a, r)


def ldeor_x(rs, rn, rt, a, r):
    return _lse(0xF8202000, rs, rn, rt, a, r)


def ldset_x(rs, rn, rt, a, r):
    return _lse(0xF8203000, rs, rn, rt, a, r)


def swp_x(rs, rn, rt, a, r):
    return _lse(0xF8208000, rs, rn, rt, a, r)


def cas_x(rs, rn, rt, a, l):
    if not reg(rs, rn, rt):
        return None
    return le(0xC8A07C00 | ((a and 1) << 22) | ((l and 1) << 15) | (rs << 16) | (rn << 5) | rt)


def prfm_uimm(op, rn, off):
    if op > 31 or rn > 31 or off % 8 or off > 32760:
        return None
    return le(0xF9800000 | ((off // 8) << 10) | (rn << 5) | op)


def _sysreg(l, op0, op1, crn, crm, op2, rt):
    if not 1 <= op0 <= 3 or op1 > 7 or crn > 15 or crm > 15 or op2 > 7 or rt > 31:
        return None
    return le(0xD5000000 | (l << 21) | (op0 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt)


def mrs_x(op0, op1, crn, crm, op2, rt):
    return _sysreg(1, op0, op1, crn, crm, op2, rt)


def msr_x(op0, op1, crn, crm, op2, rt):
    return _sysreg(0, op0, op1, crn, crm, op2, rt)


def mrs_tpidr_el0(rt):
    return mrs_x(3, 3, 13, 0, 2, rt)


def msr_tpidr_el0(rt):
    return msr_x(3, 3, 13, 0, 2, rt)

MODEL.update({f.__name__: f for f in (
    ldadd_x, ldclr_x, ldeor_x, ldset_x, swp_x, cas_x, prfm_uimm, mrs_x, msr_x, mrs_tpidr_el0,
    msr_tpidr_el0,
)})

# --- assembly text -------------------------------------------------------------

def g(r: int) -> str:
    return "xzr" if r == 31 else f"x{r}"


def sp(r: int) -> str:
    return "sp" if r == 31 else f"x{r}"


def w(r: int) -> str:
    return "wzr" if r == 31 else f"w{r}"


def off(off: int) -> str:
    return f".{'+' if off >= 0 else ''}{off * 4}"


LOGICAL = {"and_x": "and", "orr_x": "orr", "eor_x": "eor", "ands_x": "ands"}
SHIFTS = ["lsl", "lsr", "asr", "ror"]
VSHIFTS = {"lslv_x": "lsl", "lsrv_x": "lsr", "asrv_x": "asr", "rorv_x": "ror"}
CSEL = {"csel_x": "csel", "csinc_x": "csinc", "csinv_x": "csinv", "csneg_x": "csneg"}
PAIR = {"ldp_x": ("ldp", ""), "stp_x": ("stp", ""), "stp_x_pre": ("stp", "!"), "ldp_x_pre": ("ldp", "!"),
        "ldp_x_post": ("ldp", ",#"), "stp_x_post": ("stp", ",#")}


def asm(name: str, a: list) -> str | None:
    for part in (asm2, asm3):
        later = part(name, a)
        if later is not None:
            return later
    if name in ("add_x", "sub_x", "adds_x", "subs_x"):
        return f"{name[:-2]} {g(a[0])}, {g(a[1])}, {g(a[2])}"
    if name in ("add_imm_x", "sub_imm_x", "add_imm_x_shift12", "sub_imm_x_shift12"):
        tail = ", lsl #12" if name.endswith("shift12") else ""
        return f"{name[:3]} {sp(a[0])}, {sp(a[1])}, #{a[2]}{tail}"
    if name == "cmp_x":
        return f"cmp {g(a[0])}, #{a[1]}" + (", lsl #12" if a[2] else "")
    if name == "cmn_x":
        return f"cmn {g(a[0])}, #{a[1]}" + (", lsl #12" if a[2] else "")
    if name.endswith("_uimm"):
        mn = {"ldr_x": "ldr x", "str_x": "str x", "ldr_w": "ldr w", "str_w": "str w",
              "ldr_h": "ldrh w", "str_h": "strh w", "ldr_b": "ldrb w", "str_b": "strb w"}[name[:-5]]
        rt, rn = (w(a[0]) if mn.endswith(" w") else g(a[0])), sp(a[1])
        return f"{mn[:-2]} {rt}, [{rn}, #{a[2]}]"
    if name in ("ldrsb_x", "ldrsh_x", "ldrsw_x"):
        return f"{name[:-2]} {g(a[0])}, [{sp(a[1])}, #{a[2]}]"
    if name == "ret_x":
        return f"ret {g(a[0])}"
    if name == "b_cond":
        return f"b.{COND_NAMES[a[1]]} {off(a[0])}"
    if name == "brk0":
        return "brk #0"
    if name in ("movz_x", "movn_x", "movk_x"):
        tail = f", lsl #{16 * a[1]}" if a[1] else ""
        return f"{name[:-2]} {g(a[0])}, #{a[2]}{tail}"
    if name == "mov_x":
        return f"mov {g(a[0])}, {g(a[1])}"
    if name in LOGICAL:
        tail = f", {SHIFTS[a[3]]} #{a[4]}" if a[4] else ""
        return f"{LOGICAL[name]} {g(a[0])}, {g(a[1])}, {g(a[2])}{tail}"
    if name in ("lsl_x", "lsr_x", "asr_x"):
        return f"{name[:-2]} {g(a[0])}, {g(a[1])}, #{a[2]}"
    if name == "extr_x":
        return f"extr {g(a[0])}, {g(a[1])}, {g(a[2])}, #{a[3]}"
    if name in VSHIFTS:
        return f"{VSHIFTS[name]} {g(a[0])}, {g(a[1])}, {g(a[2])}"
    if name in ("madd_x", "msub_x"):
        return f"{name[:-2]} {g(a[0])}, {g(a[1])}, {g(a[2])}, {g(a[3])}"
    if name in ("mul_x", "sdiv_x", "udiv_x"):
        return f"{name[:-2]} {g(a[0])}, {g(a[1])}, {g(a[2])}"
    if name in CSEL:
        return f"{CSEL[name]} {g(a[0])}, {g(a[1])}, {g(a[2])}, {COND_NAMES[a[3]]}"
    if name in ("b_x", "bl_x"):
        return f"{name[:-2]} {off(a[0])}"
    if name in ("br_x", "blr_x"):
        return f"{name[:-2]} {g(a[0])}"
    if name in ("cbz_x", "cbnz_x"):
        return f"{name[:-2]} {g(a[0])}, {off(a[1])}"
    if name in ("tbz_x", "tbnz_x"):
        return f"{name[:-2]} {g(a[0])}, #{a[1]}, {off(a[2])}"
    if name.endswith("_reg"):
        mn, scale = {"ldr_x_reg": ("ldr x", 3), "str_x_reg": ("str x", 3), "ldr_w_reg": ("ldr w", 2),
                     "str_w_reg": ("str w", 2), "ldr_b_reg": ("ldrb w", 0), "ldr_h_reg": ("ldrh w", 1),
                     "ldrsw_reg": ("ldrsw x", 2)}[name]
        rt = w(a[0]) if mn.endswith(" w") else g(a[0])
        tail = f", lsl #{scale}" if len(a) == 4 and a[3] else ""
        return f"{mn[:-2]} {rt}, [{sp(a[1])}, {g(a[2])}{tail}]"
    if name in ("ldr_x_pre", "str_x_pre"):
        return f"{name[:3]} {g(a[0])}, [{sp(a[1])}, #{a[2]}]!"
    if name in ("ldr_x_post", "str_x_post"):
        return f"{name[:3]} {g(a[0])}, [{sp(a[1])}], #{a[2]}"
    if name in PAIR:
        mn, form = PAIR[name]
        rt, rt2, rn, imm = g(a[0]), g(a[1]), sp(a[2]), a[3]
        if form == "!":
            return f"{mn} {rt}, {rt2}, [{rn}, #{imm}]!"
        if form == ",#":
            return f"{mn} {rt}, {rt2}, [{rn}], #{imm}"
        return f"{mn} {rt}, {rt2}, [{rn}, #{imm}]"
    if name in ("ldar_x", "stlr_x"):
        return f"{name[:-2]} {g(a[0])}, [{sp(a[1])}]"
    if name in ("dsb_sy", "dmb_sy", "isb_sy"):
        return f"{name[:3]} sy"
    if name == "nop":
        return "nop"
    return None


EXT_NAMES = ["uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx"]
INVERTED = {"orn_x": "orn", "bic_x": "bic", "eon_x": "eon", "bics_x": "bics"}
LIMM = {"and_x_imm": "and", "orr_x_imm": "orr", "eor_x_imm": "eor", "ands_x_imm": "ands"}
LMUL = {"smaddl_x": ("smaddl", True), "smsubl_x": ("smsubl", True), "umaddl_x": ("umaddl", True),
        "umsubl_x": ("umsubl", True), "smull_x": ("smull", False), "umull_x": ("umull", False)}


LSE = {"ldadd_x": "ldadd", "ldclr_x": "ldclr", "ldeor_x": "ldeor", "ldset_x": "ldset", "swp_x": "swp"}
PRF_OPS = {0: "pldl1keep", 1: "pldl1strm", 2: "pldl2keep", 3: "pldl2strm", 4: "pldl3keep", 5: "pldl3strm",
           24: "pstl1keep", 25: "pstl1strm", 26: "pstl2keep", 27: "pstl2strm", 28: "pstl3keep", 29: "pstl3strm"}


def asm3(name, a):
    if name in LSE:
        return f"{LSE[name]}{'a' if a[3] else ''}{'l' if a[4] else ''} {g(a[0])}, {g(a[2])}, [{sp(a[1])}]"
    if name == "cas_x":
        return f"cas{'a' if a[3] else ''}{'l' if a[4] else ''} {g(a[0])}, {g(a[2])}, [{sp(a[1])}]"
    if name == "prfm_uimm":
        if a[0] not in PRF_OPS:
            return None
        return f"prfm {PRF_OPS[a[0]]}, [{sp(a[1])}, #{a[2]}]"
    if name == "mrs_tpidr_el0":
        return f"mrs {g(a[0])}, tpidr_el0"
    if name == "msr_tpidr_el0":
        return f"msr tpidr_el0, {g(a[0])}"
    if name == "mrs_x":
        return f"mrs {g(a[5])}, s{a[0]}_{a[1]}_c{a[2]}_c{a[3]}_{a[4]}"
    if name == "msr_x":
        return f"msr s{a[0]}_{a[1]}_c{a[2]}_c{a[3]}_{a[4]}, {g(a[5])}"
    return None

def asm2(name, a):
    if name == "adr_x":
        return f"adr {g(a[0])}, .{'+' if a[1] >= 0 else ''}{a[1]}"
    if name == "adrp_x":
        return f"adrp {g(a[0])}, .{'+' if a[1] >= 0 else ''}{a[1]}"
    if name in ("add_x_ext", "adds_x_ext", "sub_x_ext", "subs_x_ext"):
        tail = f" #{a[4]}" if a[4] else ""
        src = ("wzr" if a[2] == 31 else f"w{a[2]}") if a[3] in (0, 1, 2, 4, 5, 6) else g(a[2])
        return f"{name[:name.index('_x')]} {sp(a[0])}, {sp(a[1])}, {src}, {EXT_NAMES[a[3]]}{tail}"
    if name == "cmp_x_ext":
        reg_txt = ("w" if a[2] in (0, 1, 2, 4, 5, 6) else "x") + ("zr" if a[1] == 31 else str(a[1]))
        tail = f" #{a[3]}" if a[3] else ""
        return f"cmp {sp(a[0])}, {reg_txt}, {EXT_NAMES[a[2]]}{tail}"
    if name in ("sxtw_x", "uxtw_x"):
        return f"{name[:4]} {g(a[0])}, {'wzr' if a[1] == 31 else 'w' + str(a[1])}"
    if name in INVERTED:
        tail = f", {SHIFTS[a[3]]} #{a[4]}" if a[4] else ""
        return f"{INVERTED[name]} {g(a[0])}, {g(a[1])}, {g(a[2])}{tail}"
    if name in LIMM:
        return f"{LIMM[name]} {sp(a[0])}, {sp(a[1])}, #{a[2]:#x}"
    if name in LMUL:
        mn, with_ra = LMUL[name]
        wn = "wzr" if a[1] == 31 else f"w{a[1]}"
        wm = "wzr" if a[2] == 31 else f"w{a[2]}"
        return f"{mn} {g(a[0])}, {wn}, {wm}" + (f", {g(a[3])}" if with_ra else "")
    if name in ("smulh_x", "umulh_x"):
        return f"{name[:-2]} {g(a[0])}, {g(a[1])}, {g(a[2])}"
    if name in ("ldur_x", "stur_x"):
        return f"{name[:4]} {g(a[0])}, [{sp(a[1])}, #{a[2]}]"
    if name == "ldr_x_literal":
        return f"ldr {g(a[0])}, .{'+' if a[1] >= 0 else ''}{a[1] * 4}"
    if name == "ccmp_x":
        return f"ccmp {g(a[0])}, {g(a[1])}, #{a[2]}, {COND_NAMES[a[3]]}"
    if name == "ccmp_x_imm":
        return f"ccmp {g(a[0])}, #{a[1]}, #{a[2]}, {COND_NAMES[a[3]]}"
    return None


# --- programs with labels: the assembler and the runtime ------------------------

SVC = le(0xD4000001)
SVC_MACOS = le(0xD4001001)
RUNTIME_MESSAGE = b"hello from aarch64!\n"


def model_words():
    """The instructions of `assembler`'s and `runtime`'s tests, in order, as a
    model of their `Assembler`, next to the text llvm-mc assembles for them."""
    svc = lambda: SVC
    def adr(rd, target, at):
        return adr_x(rd, (target - at) * 4)
    return {
        "branches": (
            [nop(), b_cond(2, 6), b_x(-2)],
            "1:\nnop\nb.vs 2f\nb 1b\n2:\n",
        ),
        "literal_adr": (
            [ldr_x_literal(0, 3), adr_x(1, 8), ret_x(30), nop()],
            "ldr x0, 2f\nadr x1, 2f\nret x30\nnop\n2:\n",
        ),
        "write_leaf": ([movz_x(8, 0, 64), svc(), ret_x(30)], "mov x8, #64\nsvc #0\nret x30\n"),
        "exit_leaf": ([movz_x(8, 0, 94), svc()], "mov x8, #94\nsvc #0\n"),
        "syscall6": (
            [mov_x(8, 0), mov_x(0, 1), mov_x(1, 2), mov_x(2, 3), mov_x(3, 4), mov_x(4, 5), mov_x(5, 6),
             svc(), ret_x(30)],
            "mov x8, x0\nmov x0, x1\nmov x1, x2\nmov x2, x3\nmov x3, x4\nmov x4, x5\nmov x5, x6\n"
            "svc #0\nret x30\n",
        ),
        "darwin_write_leaf": (
            [movz_x(16, 0, 4), SVC_MACOS, ret_x(30)],
            "mov x16, #4\nsvc #0x80\nret x30\n",
        ),
        "darwin_exit_leaf": ([movz_x(16, 0, 1), SVC_MACOS], "mov x16, #1\nsvc #0x80\n"),
        "hello_macos": (
            [movz_x(0, 0, 1), adr_x(1, 7 * 4), movz_x(2, 0, len(RUNTIME_MESSAGE)), movz_x(16, 0, 4), SVC_MACOS,
             movz_x(0, 0, 0), movz_x(16, 0, 1), SVC_MACOS],
            "mov x0, #1\nadr x1, 2f\nmov x2, #20\nmov x16, #4\nsvc #0x80\nmov x0, #0\nmov x16, #1\n"
            "svc #0x80\n2:\n",
        ),
        "windows_hello_code": (
            [le(0xD10083FF), movn_x(0, 0, 10), adr_x(9, 84), ldr_x_uimm(9, 9, 0), blr_x(9), mov_x(19, 0), adr_x(1, 48),
             mov_x(0, 19), movz_x(2, 0, 20), le(0x910003E3), movz_x(4, 0, 0), adr_x(9, 48), ldr_x_uimm(9, 9, 8), blr_x(9),
             movz_x(0, 0, 0), adr_x(9, 32), ldr_x_uimm(9, 9, 16), blr_x(9)],
            "sub sp, sp, #32\nmov x0, #-11\nadr x9, 2f\nldr x9, [x9]\nblr x9\nmov x19, x0\nadr x1, 1f\nmov x0, x19\n"
            "mov x2, #20\nadd x3, sp, #0\nmov x4, #0\nadr x9, 2f\nldr x9, [x9, #8]\nblr x9\nmov x0, #0\nadr x9, 2f\n"
            "ldr x9, [x9, #16]\nblr x9\n1:\n.ascii \"hello from aarch64!\\n\"\n2:\n",
        ),
        "hello_start": (
            [movz_x(0, 0, 1), adr_x(1, 7 * 4), movz_x(2, 0, len(RUNTIME_MESSAGE)), movz_x(8, 0, 64), svc(),
             movz_x(0, 0, 0), movz_x(8, 0, 94), svc()],
            "mov x0, #1\nadr x1, 2f\nmov x2, #20\nmov x8, #64\nsvc #0\nmov x0, #0\nmov x8, #94\n"
            "svc #0\n2:\n",
        ),
    }


def check_programs(llvm_mc, triple):
    """Assembles each program's text with llvm-mc and compares it with the model."""
    bad = 0
    for name, (words, text) in model_words().items():
        got = assemble(llvm_mc, triple, text, many=True)
        if got is None:
            print(f"LLVM could not assemble {name}:\n{text}")
            bad += 1
            continue
        if got != [w for word in words for w in word]:
            print(f"LLVM MISMATCH {name}: model {[w for word in words for w in word]}, llvm-mc {got}")
            bad += 1
    print(f"{len(model_words())} label-bearing programs; llvm-mc mismatches {bad}")
    return bad

# --- the ELF executable ------------------------------------------------------------------

LOAD_ADDRESS = 0x10000


def build_elf(code: bytes) -> bytes:
    """The model of `link::executable`: ELF header, one PT_LOAD header, the code."""
    filesz = 64 + 56 + len(code)
    ident = b"\x7fELF" + bytes([2, 1, 1, 0, 0]) + b"\x00" * 7
    ehdr = ident + struct.pack("<HHIQQQIHHHHHH", 2, 183, 1, LOAD_ADDRESS + 120, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    phdr = struct.pack("<IIQQQQQQ", 1, 5, 0, LOAD_ADDRESS, LOAD_ADDRESS, filesz, filesz, 0x10000)
    return ehdr + phdr + code


def check_elf(path: Path) -> int:
    """Builds the hello executable, reads it back with `struct`, and lets LLVM
    read and disassemble it when llvm-readelf and llvm-objdump are at hand."""
    words, _ = model_words()["hello_start"]
    code = bytes(b for w in words for b in w) + RUNTIME_MESSAGE
    image = build_elf(code)
    path.write_bytes(image)
    image = path.read_bytes()
    ident = image[:16]
    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize,
     e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<HHIQQQIHHHHHH", image, 16)
    (p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align) = struct.unpack_from("<IIQQQQQQ", image, 64)
    checks = [
        ("magic and class", ident[:6] == b"\x7fELF\x02\x01"),
        ("type and machine", (e_type, e_machine, e_version) == (2, 183, 1)),
        ("entry", e_entry == LOAD_ADDRESS + 120),
        ("header sizes and count", (e_ehsize, e_phentsize, e_phnum, e_shoff, e_shnum) == (64, 56, 1, 0, 0)),
        ("segment", (p_type, p_flags, p_offset, p_vaddr, p_filesz, p_memsz, p_align)
         == (1, 5, 0, LOAD_ADDRESS, 120 + len(code), 120 + len(code), 0x10000)),
        ("code follows the headers", image[120:] == code),
    ]
    bad = 0
    for name, ok in checks:
        if not ok:
            print(f"ELF CHECK FAILED: {name}")
            bad += 1
    print(f"{path}: {len(image)} bytes, entry {e_entry:#x}, segment {p_filesz} bytes; failed checks {bad}")
    # An executable whose exit status is a compiled program's result: 6 * 7.
    program, _ = codegen_programs()["codegen_return42"]
    trampoline = b"".join(bytes(w) for w in [bl_x(3), movz_x(8, 0, 94), SVC])
    returning = path.with_name("rattle-aarch64-return.elf")
    returning.write_bytes(build_elf(trampoline + bytes(program)))
    print(f"{returning}: exits with status 42 when run (Linux on AArch64, or qemu-aarch64)")
    for tool, args in (("llvm-readelf", ["-h", "-l"]), ("llvm-objdump", ["-d"])):
        exe = shutil.which(tool) or f"/opt/homebrew/opt/llvm/bin/{tool}"
        if not Path(exe).exists():
            print(f"{tool} not found; skipped")
            continue
        proc = subprocess.run([exe, *args, str(path)], capture_output=True, text=True)
        print(f"--- {tool} {' '.join(args)} (exit {proc.returncode})")
        print("\n".join(proc.stdout.splitlines()[:40]))
        if proc.returncode != 0:
            print(proc.stderr[:400])
            bad += 1
    return bad

# --- the baseline generator's listings ------------------------------------------------

MAX_LOCALS = 510
CSET_INVERT = {"eq": 1, "ne": 0, "lt": 10, "le": 12, "gt": 11, "ge": 9}


def _codegen_program(functions):
    """A model of `baseline::compile_program` for the test programs: each
    instruction's text and bytes, with labels for the conditionals and calls.
    Every local is a slot at sp + 8*i; the link register is saved at
    sp + frame - 8; operands go through x9 and x10, addresses through x11."""
    words, text, labels, refs = [], [], [], []

    def emit(w, line):
        words.append(w); text.append(line)

    def constant(value, reg=9):
        first = True
        for k in range(4):
            piece = (value >> (16 * k)) & 0xFFFF
            if piece == 0 and not (first and k == 3):
                continue
            if first:
                emit(movz_x(reg, k, piece), f"mov x{reg}, #{piece:#x}, lsl #{16 * k}" if k else f"mov x{reg}, #{piece:#x}")
                first = False
            else:
                emit(movk_x(reg, k, piece), f"movk x{reg}, #{piece:#x}, lsl #{16 * k}")
        if first:
            emit(movz_x(reg, 0, 0), f"mov x{reg}, #0")

    def narrow(width, signed):
        if width == 32 and not signed:
            emit(and_x_imm(9, 9, 0xFFFFFFFF), "and x9, x9, #0xffffffff")
        else:
            ext = {(8, False): 0, (8, True): 4, (16, False): 1, (16, True): 5, (32, False): 2, (32, True): 6}[(width, signed)]
            emit(add_x_ext(9, 31, 9, ext, 0), f"{['uxtb', 'uxth', 'uxtw', 'uxtx', 'sxtb', 'sxth', 'sxtw', 'sxtx'][ext]} x9, w9")

    def operand(op):
        if op[0] == "copy":
            emit(ldr_x_uimm(9, 31, 8 * op[1]), f"ldr x9, [sp, #{8 * op[1]}]")
        else:
            constant(op[1])

    def checked(op, left, right):
        operand(left); emit(mov_x(10, 9), "mov x10, x9"); operand(right)
        if op in ("add", "sub"):
            emit(adds_x(9, 9, 10) if op == "add" else subs_x(9, 9, 10), f"{op}s x9, x9, x10")
            emit(b_cond(1, 7), "b.vc .+8")
            emit(brk0(), "brk #0")
        else:
            emit(smulh_x(11, 9, 10), "smulh x11, x9, x10"); emit(mul_x(12, 9, 10), "mul x12, x9, x10")
            emit(asr_x(13, 12, 63), "asr x13, x12, #63"); emit(le(0xEB00001F | (13 << 16) | (11 << 5)), "cmp x11, x13")
            emit(b_cond(1, 0), "b.eq .+8"); emit(brk0(), "brk #0"); emit(mov_x(9, 12), "mov x9, x12")

    def rvalue(rv):
        if rv[0] == "operand":
            operand(rv[1]); return
        if rv[0] == "address":
            emit(le(0x91000000 | ((8 * rv[1]) << 10) | (31 << 5) | 9), f"add x9, sp, #{8 * rv[1]}"); return
        if rv[0] == "load":
            operand(rv[1]); emit(ldr_x_uimm(9, 9, 0), "ldr x9, [x9]"); return
        if rv[0] == "narrow":
            operand(rv[3]); narrow(rv[1], rv[2]); return
        if rv[0] == "checked":
            checked(rv[1], rv[2], rv[3]); return
        if rv[0] == "offset":
            operand(rv[1]); emit(mov_x(11, 9), "mov x11, x9"); operand(rv[2]); emit(add_x(9, 11, 9), "add x9, x11, x9"); return
        if rv[0] == "loadsized":
            width, signed = rv[1], rv[2]; operand(rv[3])
            if width == 64: emit(ldr_x_uimm(9, 9, 0), "ldr x9, [x9]"); return
            if width == 32 and signed: emit(ldrsw_x(9, 9, 0), "ldrsw x9, [x9]"); return
            emit({8: ldr_b_uimm, 16: ldr_h_uimm, 32: ldr_w_uimm}[width](9, 9, 0), {8: "ldrb w9, [x9]", 16: "ldrh w9, [x9]", 32: "ldr w9, [x9]"}[width])
            if width != 32: narrow(width, signed)
            return
        if rv[0] == "unary":
            operand(rv[2]); emit(sub_x(9, 31, 9) if rv[1] == "neg" else orn_x(9, 31, 9, 0, 0),
                                 "neg x9, x9" if rv[1] == "neg" else "mvn x9, x9"); return
        operand(rv[2]); emit(mov_x(10, 9), "mov x10, x9"); operand(rv[3])
        arith = {"add": (add_x, "add"), "sub": (sub_x, "sub"), "mul": (mul_x, "mul"), "bitand": (and_x, "and"),
                 "bitor": (orr_x, "orr"), "bitxor": (eor_x, "eor"), "shl": (lslv_x, "lsl"), "lshr": (lsrv_x, "lsr"),
                 "ashr": (asrv_x, "asr"), "udiv": (udiv_x, "udiv"), "sdiv": (sdiv_x, "sdiv")}
        if rv[1] in ("urem", "srem"):
            div = udiv_x if rv[1] == "urem" else sdiv_x
            emit(div(11, 9, 10), f"{rv[1][:4]} x11, x9, x10"); emit(msub_x(9, 11, 10, 9), "msub x9, x11, x10, x9"); return
        if rv[1] in arith:
            f, name = arith[rv[1]]; emit(f(9, 9, 10), f"{name} x9, x9, x10"); return
        emit(le(0xEB00001F | (10 << 16) | (9 << 5)), "cmp x9, x10")
        emit(csinc_x(9, 31, 31, CSET_INVERT[rv[1]]), f"cset x9, {rv[1]}")

    def block(stmts, entries):
        for st in stmts:
            if st[0] == "assign":
                rvalue(st[2]); emit(str_x_uimm(9, 31, 8 * st[1]), f"str x9, [sp, #{8 * st[1]}]")
            elif st[0] == "store":
                operand(st[1]); emit(mov_x(11, 9), "mov x11, x9"); operand(st[2]); emit(str_x_uimm(9, 11, 0), "str x9, [x11]")
            elif st[0] == "storesized":
                width = st[1]; operand(st[2]); emit(mov_x(11, 9), "mov x11, x9"); operand(st[3])
                emit({8: str_b_uimm, 16: str_h_uimm, 32: str_w_uimm, 64: str_x_uimm}[width](9, 11, 0),
                     {8: "strb w9, [x11]", 16: "strh w9, [x11]", 32: "str w9, [x11]", 64: "str x9, [x11]"}[width])
            elif st[0] == "switch":
                end = len(labels); labels.append(None)
                for value, arm_body in st[2]:
                    operand(st[1]); constant(value, 10)
                    emit(le(0xEB00001F | (10 << 16) | (9 << 5)), "cmp x9, x10")
                    emit(csinc_x(9, 31, 31, 1), "cset x9, eq")
                    nxt = len(labels); labels.append(None)
                    refs.append((len(words), lambda off, rt=9: cbz_x(rt, off), nxt)); words.append([0] * 4)
                    text.append(f"cbz x9, L{nxt}")
                    block(arm_body, entries)
                    refs.append((len(words), b_x, end)); words.append([0] * 4); text.append(f"b L{end}")
                    labels[nxt] = len(words); text.append(f"L{nxt}:")
                block(st[3], entries)
                labels[end] = len(words); text.append(f"L{end}:")
            elif st[0] == "call":
                for i, arg in enumerate(st[3]):
                    operand(arg); emit(mov_x(i, 9), f"mov x{i}, x9")
                at = len(words); refs.append((at, bl_x, entries[st[2]])); words.append([0] * 4); text.append(f"bl F{st[2]}")
                emit(str_x_uimm(0, 31, 8 * st[1]), f"str x0, [sp, #{8 * st[1]}]")
            else:
                operand(st[1])
                other, end = len(labels), len(labels) + 1
                labels.extend([None, None])
                refs.append((len(words), lambda off, rt=9: cbz_x(rt, off), other)); words.append([0] * 4)
                text.append(f"cbz x9, L{other}")
                block(st[2], entries)
                refs.append((len(words), b_x, end)); words.append([0] * 4); text.append(f"b L{end}")
                labels[other] = len(words); text.append(f"L{other}:")
                block(st[3], entries)
                labels[end] = len(words); text.append(f"L{end}:")

    entries = list(range(len(functions)))
    labels.extend([None] * len(functions))
    for (params, locals_, body), entry in zip(functions, entries):
        frame = (8 * locals_ + 8 + 15) // 16 * 16
        labels[entry] = len(words); text.append(f"F{entry}:")
        emit(le(0xD10003FF | (frame << 10)), f"sub sp, sp, #{frame}")
        emit(str_x_uimm(30, 31, frame - 8), f"str x30, [sp, #{frame - 8}]")
        for i in range(params):
            emit(str_x_uimm(i, 31, 8 * i), f"str x{i}, [sp, #{8 * i}]")
        block(body, entries)
        emit(ldr_x_uimm(0, 31, 0), "ldr x0, [sp]")
        emit(ldr_x_uimm(30, 31, frame - 8), f"ldr x30, [sp, #{frame - 8}]")
        emit(le(0x910003FF | (frame << 10)), f"add sp, sp, #{frame}")
        emit(ret_x(30), "ret x30")
    for at, enc, i in refs:
        words[at] = enc(labels[i] - at)
    return [b for w in words for b in w], "\n".join(text) + "\n"


def codegen_programs():
    A = lambda local, rv: ("assign", local, rv)
    B = lambda op, l, r: ("binary", op, l, r)
    U = lambda op, x: ("unary", op, x)
    C = lambda i: ("copy", i)
    K = lambda v: ("constant", v)
    OP = lambda o: ("operand", o)
    IF = lambda c, t, e: ("cond", c, t, e)
    ADDR = lambda i: ("address", i)
    LOAD = lambda a: ("load", a)
    CALL = lambda local, fn, args: ("call", local, fn, args)
    STORE = lambda addr, value: ("store", addr, value)
    NARROW = lambda w, s, x: ("narrow", w, s, x)
    SWITCH = lambda scrut, arms, default: ("switch", scrut, arms, default)
    CHK = lambda op, l, r: ("checked", op, l, r)
    OFF = lambda a, b: ("offset", a, b)
    LOADS = lambda w, s, a: ("loadsized", w, s, a)
    STORES = lambda w, a, v: ("storesized", w, a, v)
    progs = {
        "codegen_add": [(2, 3, [A(0, B("add", C(0), C(1)))])],
        "codegen_max": [(2, 3, [A(2, B("lt", C(0), C(1))), IF(C(2), [A(0, OP(C(1)))], [])])],
        "codegen_const": [(0, 2, [A(1, OP(K(0x1234567890))), A(0, U("not", C(1)))])],
        "codegen_shift": [(2, 3, [A(0, B("shl", C(0), K(3))), A(0, U("neg", C(0)))])],
        "codegen_empty": [(1, 1, [])],
        "codegen_call": [(2, 4, [CALL(2, 1, [C(0), C(1)]), CALL(3, 1, [C(2), K(7)]), A(0, OP(C(3)))]),
                         (2, 3, [A(0, B("add", C(0), C(1))), A(0, B("mul", C(0), K(2)))])],
        "codegen_memory": [(0, 4, [A(1, ADDR(2)), STORE(C(1), K(42)), A(3, LOAD(C(1))), A(0, U("neg", C(3)))])],
        "codegen_return42": [(0, 2, [A(0, B("mul", K(6), K(7)))])],
        "codegen_pointer": [(0, 5, [A(1, ADDR(3)), A(2, OFF(C(1), K(8))), STORE(C(2), K(7)), A(4, LOAD(C(2))), A(0, OP(C(4)))])],
        "codegen_sized": [(0, 5, [A(1, ADDR(2)), STORES(8, C(1), K(0x1234)), A(3, LOADS(8, False, C(1))),
                                 STORES(16, C(1), K(0x89AB)), A(4, LOADS(16, True, C(1))), A(0, B("add", C(3), C(4)))])],
        "codegen_checked": [(2, 3, [A(0, CHK("add", C(0), C(1))), A(1, CHK("sub", C(0), C(1))), A(2, CHK("mul", C(0), C(1)))])],
        "codegen_sdiv": [(2, 3, [A(0, B("sdiv", C(0), C(1))), A(2, B("srem", C(0), C(1))), A(0, B("add", C(0), C(2)))])],
        "codegen_divrem": [(2, 3, [A(0, B("udiv", C(0), C(1))), A(2, B("urem", C(0), C(1))), A(0, B("add", C(0), C(2)))])],
        "codegen_narrow": [(1, 3, [A(1, NARROW(8, False, C(0))), A(2, NARROW(32, True, C(0))), A(0, NARROW(16, False, C(2))),
                                   A(0, NARROW(32, False, C(0)))])],
        "codegen_switch": [(1, 2, [SWITCH(C(0), [(1, [A(0, OP(K(10)))]), (2, [A(0, OP(K(20)))])], [A(0, OP(K(0)))])])],
    }
    return {name: _codegen_program(spec) for name, spec in progs.items()}


def check_codegen(llvm_mc, triple):
    bad = 0
    for name, (expected, text) in codegen_programs().items():
        got = assemble(llvm_mc, triple, text, many=True)
        if got != expected:
            print(f"LLVM MISMATCH {name}: model {expected}, llvm-mc {got}\n{text}")
            bad += 1
    print(f"{len(codegen_programs())} generated functions; llvm-mc mismatches {bad}")
    return bad

# --- the Mach-O executable ----------------------------------------------------------------

MACHO_LOAD_ADDRESS = 0x100000000
SVC_0X80 = le(0xD4001001)


def build_macho(code: bytes) -> bytes:
    """The model of `link::macho_executable`: header, LC_SEGMENT_64 with no
    sections, LC_UNIXTHREAD with the AArch64 thread state, the code, pad to a page."""
    header_size = 32 + 72 + 288
    filesz = header_size + len(code)
    vmsize = (filesz + 0x3FFF) // 0x4000 * 0x4000
    header = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 2, 72 + 288, 1, 0)
    segment = struct.pack("<II16sQQQQiiII", 0x19, 72, b"__TEXT", MACHO_LOAD_ADDRESS, vmsize, 0, filesz, 5, 5, 0, 0)
    state = [0] * 34
    state[32] = MACHO_LOAD_ADDRESS + header_size
    thread = struct.pack("<IIII", 5, 288, 6, 68) + b"".join(struct.pack("<Q", w) for w in state)
    return header + segment + thread + code + b"\x00" * (vmsize - filesz)


def macos_hello_code() -> bytes:
    words = [movz_x(0, 0, 1), adr_x(1, 7 * 4), movz_x(2, 0, len(RUNTIME_MESSAGE)), movz_x(16, 0, 4), SVC_0X80,
             movz_x(0, 0, 0), movz_x(16, 0, 1), SVC_0X80]
    return bytes(b for w in words for b in w) + RUNTIME_MESSAGE


def check_macho(path: Path) -> int:
    """Builds the macOS hello executable, reads it back with `struct`, and shows
    it to otool and llvm-objdump when they are at hand. Running it is left to
    the reader: on an Apple silicon Mac, `path` prints the message and exits 0."""
    image = build_macho(macos_hello_code())
    path.write_bytes(image)
    path.chmod(0o755)
    image = path.read_bytes()
    magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, _ = struct.unpack_from("<IiiIIIII", image, 0)
    cmd, cmdsize = struct.unpack_from("<II", image, 32)
    segname, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, segflags = struct.unpack_from("<16sQQQQiiII", image, 40)
    tcmd, tcmdsize, flavor, count = struct.unpack_from("<IIII", image, 104)
    pc = struct.unpack_from("<Q", image, 104 + 16 + 32 * 8)[0]
    checks = [
        ("header", (magic, cputype, filetype, ncmds, sizeofcmds) == (0xFEEDFACF, 0x0100000C, 2, 2, 360)),
        ("segment", (cmd, cmdsize, segname.rstrip(b"\x00"), vmaddr, fileoff, filesize, maxprot, initprot, nsects)
         == (0x19, 72, b"__TEXT", MACHO_LOAD_ADDRESS, 0, 444, 5, 5, 0)),
        ("thread", (tcmd, tcmdsize, flavor, count, pc) == (5, 288, 6, 68, MACHO_LOAD_ADDRESS + 392)),
        ("code and padding", image[392:444] == macos_hello_code() and len(image) == 0x4000),
    ]
    bad = 0
    for name, ok in checks:
        if not ok:
            print(f"MACH-O CHECK FAILED: {name}")
            bad += 1
    print(f"{path}: {len(image)} bytes, entry {pc:#x}; failed checks {bad}")
    # The same for a compiled program: the process exits with the program's result.
    program, _ = codegen_programs()["codegen_return42"]
    trampoline = b"".join(bytes(w) for w in [bl_x(3), movz_x(16, 0, 1), SVC_0X80])
    returning = path.with_name("rattle-macos-return")
    returning.write_bytes(build_macho(trampoline + bytes(program)))
    returning.chmod(0o755)
    print(f"{returning}: prints nothing and exits with status 42 on Apple silicon")
    for exe, args in (("otool", ["-l"]), ("llvm-objdump", ["-d", "--triple=arm64-apple-darwin"])):
        found = shutil.which(exe) or f"/opt/homebrew/opt/llvm/bin/{exe}"
        if not Path(found).exists():
            print(f"{exe} not found; skipped")
            continue
        proc = subprocess.run([found, *args, str(path)], capture_output=True, text=True)
        print(f"--- {exe} {' '.join(args)} (exit {proc.returncode})")
        print("\n".join(proc.stdout.splitlines()[:36]))
    return bad

# --- the PE32+ executable -----------------------------------------------------------------

PE_IMAGE_BASE = 0x140000000
PE_SECTION_RVA = 0x1000
PE_FILE_ALIGNMENT = 0x200
WINDOWS_DLL = b"KERNEL32.dll"
WINDOWS_IMPORTS = [b"GetStdHandle", b"WriteFile", b"ExitProcess"]


def windows_hello_block():
    """The model of `runtime::hello_windows_block`: code, message, IAT slots."""
    words = [le(0xD10083FF), movn_x(0, 0, 10), adr_x(9, (23 - 2) * 4), ldr_x_uimm(9, 9, 0), blr_x(9),
             mov_x(19, 0), adr_x(1, (18 - 6) * 4), mov_x(0, 19), movz_x(2, 0, len(RUNTIME_MESSAGE)), le(0x910003E3),
             movz_x(4, 0, 0), adr_x(9, (23 - 11) * 4), ldr_x_uimm(9, 9, 8), blr_x(9), movz_x(0, 0, 0),
             adr_x(9, (23 - 15) * 4), ldr_x_uimm(9, 9, 16), blr_x(9)]
    text = ["sub sp, sp, #32", "mov x0, #-11", "adr x9, L3", "ldr x9, [x9]", "blr x9", "mov x19, x0", "adr x1, L2",
            "mov x0, x19", "mov x2, #20", "add x3, sp, #0", "mov x4, #0", "adr x9, L3", "ldr x9, [x9, #8]", "blr x9",
            "mov x0, #0", "adr x9, L3", "ldr x9, [x9, #16]", "blr x9", "L2:", '.ascii "hello from aarch64!\\n"', "L3:", ".zero 24"]
    words += [list(RUNTIME_MESSAGE[i:i + 4]) for i in range(0, 20, 4)] + [[0] * 4] * 6
    return bytes(b for w in words for b in w), "\n".join(text) + "\n"


def build_pe(block: bytes, iat_offset: int, dll: bytes, names) -> bytes:
    """The model of `link::pe_executable`."""
    data = bytearray(block)
    n = len(names)
    lookup_off = len(data)
    data += b"\x00" * (8 * (n + 1))
    name_rvas = []
    for name in names:
        name_rvas.append(PE_SECTION_RVA + len(data))
        data += b"\x00\x00" + name + b"\x00"
        if len(data) % 2:
            data += b"\x00"
    dll_rva = PE_SECTION_RVA + len(data)
    data += dll + b"\x00"
    if len(data) % 2:
        data += b"\x00"
    directory_off = len(data)
    data += b"\x00" * 40
    lookup_rva, iat_rva = PE_SECTION_RVA + lookup_off, PE_SECTION_RVA + iat_offset
    for i, rva in enumerate(name_rvas):
        struct.pack_into("<Q", data, lookup_off + 8 * i, rva)
        struct.pack_into("<Q", data, iat_offset + 8 * i, rva)
    struct.pack_into("<IIIII", data, directory_off, lookup_rva, 0, 0, dll_rva, iat_rva)
    raw = bytes(data)
    raw_size = (len(raw) + PE_FILE_ALIGNMENT - 1) // PE_FILE_ALIGNMENT * PE_FILE_ALIGNMENT
    size_of_image = (PE_SECTION_RVA + len(raw) + 0xFFF) // 0x1000 * 0x1000
    out = bytearray(b"MZ" + b"\x00" * 58 + struct.pack("<I", 64) + b"PE\x00\x00")
    out += struct.pack("<HHIIIHH", 0xAA64, 1, 0, 0, 0, 240, 0x0022)
    out += struct.pack("<HBB", 0x20B, 14, 0)
    out += struct.pack("<IIIII", raw_size, len(raw), 0, PE_SECTION_RVA, PE_SECTION_RVA)
    out += struct.pack("<QII", PE_IMAGE_BASE, 0x1000, PE_FILE_ALIGNMENT)
    out += struct.pack("<HHHHHHI", 6, 0, 0, 0, 6, 0, 0)
    out += struct.pack("<IIIHH", size_of_image, PE_FILE_ALIGNMENT, 0, 3, 0)
    out += struct.pack("<QQQQII", 0x100000, 0x1000, 0x100000, 0x1000, 0, 16)
    dirs = [(0, 0)] * 16
    dirs[1] = (PE_SECTION_RVA + directory_off, 40)
    dirs[12] = (iat_rva, 8 * n)
    for rva, size in dirs:
        out += struct.pack("<II", rva, size)
    out += b".text".ljust(8, b"\x00")
    out += struct.pack("<IIIIIIHHI", len(raw), PE_SECTION_RVA, raw_size, PE_FILE_ALIGNMENT, 0, 0, 0, 0, 0x60000020)
    out += b"\x00" * (PE_FILE_ALIGNMENT - len(out))
    out += raw.ljust(raw_size, b"\x00")
    return bytes(out)


def check_pe(path: Path) -> int:
    """Builds the Windows hello executable and shows it to llvm-readobj and
    llvm-objdump. It cannot run here: Windows on ARM64 would."""
    block, text = windows_hello_block()
    image = build_pe(block, 92, WINDOWS_DLL, WINDOWS_IMPORTS)
    path.write_bytes(image)
    image = path.read_bytes()
    # DOS header 64, signature 4, COFF header 20, optional header 240, section header 40.
    machine, sections, _, _, _, optional_size, characteristics = struct.unpack_from("<HHIIIHH", image, 68)
    magic, = struct.unpack_from("<H", image, 88)
    entry, = struct.unpack_from("<I", image, 88 + 16)
    import_rva, import_size = struct.unpack_from("<II", image, 88 + 112 + 8)
    sec_name = image[328:336].rstrip(b"\x00")
    sec_chars, = struct.unpack_from("<I", image, 328 + 36)
    checks = [
        ("COFF header", (machine, sections, optional_size, characteristics) == (0xAA64, 1, 240, 0x22)),
        ("optional header", (magic, entry, image_base_of(image)) == (0x20B, PE_SECTION_RVA, PE_IMAGE_BASE)),
        ("section", (sec_name, sec_chars) == (b".text", 0x60000020)),
        ("block before the IAT", image[0x200:0x200 + 92] == block[:92]),
    ]
    # The descriptor: lookup table, zero, zero, the DLL name, the IAT; then the slots.
    directory = 0x200 + import_rva - PE_SECTION_RVA
    lookup, _, _, dll_rva, iat = struct.unpack_from("<IIIII", image, directory)
    slots = struct.unpack_from("<QQQ", image, 0x200 + 92)
    checks.append(("import directory", (import_size, lookup, iat, dll_rva > lookup, iat)
                   == (40, PE_SECTION_RVA + 116, PE_SECTION_RVA + 92, True, PE_SECTION_RVA + 92)))
    checks.append(("IAT slots", all(PE_SECTION_RVA + 116 < slot < import_rva for slot in slots)))
    bad = 0
    for name, ok in checks:
        if not ok:
            print(f"PE CHECK FAILED: {name}")
            bad += 1
    print(f"{path}: {len(image)} bytes, entry {entry:#x}, imports from {import_rva:#x}; failed checks {bad}")
    for exe, args in (("llvm-readobj", ["--coff-imports", "--file-headers"]), ("llvm-objdump", ["-d"])):
        found = shutil.which(exe) or f"/opt/homebrew/opt/llvm/bin/{exe}"
        if not Path(found).exists():
            print(f"{exe} not found; skipped")
            continue
        proc = subprocess.run([found, *args, str(path)], capture_output=True, text=True)
        print(f"--- {exe} {' '.join(args)} (exit {proc.returncode})")
        print("\n".join(proc.stdout.splitlines()[:32]))
        if proc.returncode != 0:
            print(proc.stderr[:300])
            bad += 1
    return bad


def image_base_of(image: bytes) -> int:
    return struct.unpack_from("<Q", image, 88 + 24)[0]


# --- the encoders' constants, Rust against the model -----------------------------------------

def check_constants(lib: Path) -> int:
    """Every 32-bit constant an encoder in `inst/src/lib.rt` writes must be a
    constant its model uses, so a typo in a base opcode shows up before CI."""
    import inspect
    rust = lib.read_text()
    constants = lambda text: {int(c.replace("_", ""), 16) for c in re.findall(r"0x([0-9A-Fa-f_]+)", text)}
    rust_functions = {}
    for match in re.finditer(r"^(?:pub )?fn ([a-z_0-9]+)\([^)]*\)[^{]*\{(.*?)^\}", rust, re.S | re.M):
        rust_functions[match.group(1)] = constants(match.group(2))
    # The helpers the public encoders delegate to, with the models that hold the same constants.
    delegates = {
        "move_wide_x": ["movz_x", "movn_x", "movk_x"], "logical_shift_x": ["and_x", "orr_x", "eor_x", "ands_x", "orn_x"],
        "ubfm_x": ["lsl_x", "lsr_x"], "add_sub_imm_x": ["add_imm_x", "sub_imm_x", "cmp_x"],
        "add_sub_ext_x": ["add_x_ext", "sub_x_ext", "cmp_x_ext"], "pc_relative_x": ["adr_x", "adrp_x"],
        "data_3r_x": ["lslv_x", "rorv_x", "udiv_x"], "multiply_x": ["madd_x", "msub_x"],
        "conditional_x": ["csel_x", "csinv_x"], "compare_branch_x": ["cbz_x", "cbnz_x"],
        "test_branch_x": ["tbz_x", "tbnz_x"], "load_store_reg": ["ldr_x_reg", "str_b_reg"],
        "load_store_idx": ["ldr_x_pre", "str_x_post"], "load_store_x_uimm_scaled": ["ldrsb_x", "ldrsw_x"],
        "load_store_pair": ["ldp_x", "stp_x_post"], "atomic_lse_x": ["ldadd_x", "swp_x"],
        "high_multiply_x": ["smulh_x", "umulh_x"], "unscaled_x": ["ldur_x", "stur_x"],
        "logical_imm_x": ["and_x_imm"], "long_multiply_x": ["smaddl_x", "umsubl_x"],
        "system_reg_x": ["mrs_x", "msr_x"],
        "load_store_bh_uimm": ["ldr_b_uimm", "ldr_h_uimm", "str_b_uimm", "str_h_uimm"],
        "load_store_x_uimm": ["ldr_x_uimm", "str_x_uimm"], "load_store_w_uimm": ["ldr_w_uimm", "str_w_uimm"],
        "add_sub_flags_x": ["adds_x", "subs_x"], "bitmask_fields": ["bitmask_fields"],
    }
    family = lambda name: [n for n in MODEL if n.split("_")[0] in name.split("_")]
    checked, bad = 0, 0
    for name, rust_constants in sorted(rust_functions.items()):
        if not rust_constants:
            continue
        names = delegates.get(name) or ([name] if name in MODEL else []) or family(name)
        allowed = set()
        # The model delegates to helper functions; follow the calls two levels deep.
        module_functions = {n: f for n, f in vars(sys.modules[__name__]).items() if inspect.isfunction(f)}
        pending = [module_functions[n] for n in names if n in module_functions]
        seen = set()
        while pending and len(seen) < 12:
            f = pending.pop()
            if f in seen:
                continue
            seen.add(f)
            try:
                source = inspect.getsource(f)
            except (OSError, TypeError):
                continue
            allowed |= constants(source)
            pending += [module_functions[c] for c in re.findall(r"\b([a-z_0-9]+)\(", source) if c in module_functions]
        checked += 1
        if not rust_constants <= allowed:
            bad += 1
            print(f"CONSTANT MISMATCH {name}: Rust {sorted(hex(c) for c in rust_constants)}, model {sorted(hex(c) for c in allowed)}")
    print(f"{checked} encoders' constants checked against the model; mismatches {bad}")
    # The other crates: every opcode-like constant must be one the model knows.
    module = sys.modules[__name__]
    known = constants(Path(__file__).read_text())   # module-level constants and tables too
    for name, value in vars(module).items():
        if isinstance(value, int) and value >= 0x10000000:
            known.add(value)
        elif isinstance(value, (bytes, list)) and value:
            pass
    for name, f in vars(module).items():
        if inspect.isfunction(f):
            try:
                known |= constants(inspect.getsource(f))
            except (OSError, TypeError):
                pass
    for crate in ["assembler", "baseline", "runtime", "link", "sys", "scalar", "abi"]:
        path = lib.parents[2] / crate / "src" / "lib.rt"
        if not path.exists():
            continue
        big = {c for c in constants(path.read_text()) if c >= 0x10000000}
        unknown = sorted(hex(c) for c in big if c not in known)
        if unknown:
            bad += 1
            print(f"CONSTANT MISMATCH {crate}: not in the model: {unknown}")
    print("the other crates' opcode-like constants checked; mismatches", bad)
    return bad

# --- the test file -------------------------------------------------------------

CALL = re.compile(
    r"assert_eq!\(\s*(\w+)\(([^()]*)\)\s*,\s*(?:Some\(\[([^\]]*)\]\)|(\[[^\]]*\]))\s*\)", re.S
)


def parse_args(text: str) -> list:
    out = []
    for tok in [t.strip() for t in text.split(",") if t.strip()]:
        if tok in CONSTS:
            out.append(CONSTS[tok])
        elif tok in ("true", "false"):
            out.append(tok == "true")
        else:
            out.append(int(tok.replace("_", ""), 0))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-only", action="store_true")
    ap.add_argument("--llvm-mc", default=None)
    ap.add_argument("--triple", action="append", default=[])
    ap.add_argument("--tests", default=str(TESTS))
    ap.add_argument("--elf", action="store_true",
                    help="build the hello executable and check it with LLVM's ELF tools")
    ap.add_argument("--elf-out", default="/tmp/rattle-aarch64-hello.elf")
    ap.add_argument("--macho", action="store_true",
                    help="build the macOS hello executable and show it to otool and llvm-objdump")
    ap.add_argument("--macho-out", default="/tmp/rattle-macos-hello")
    ap.add_argument("--pe", action="store_true",
                    help="build the Windows hello executable and show it to llvm-readobj and llvm-objdump")
    ap.add_argument("--pe-out", default="/tmp/rattle-windows-hello.exe")
    ap.add_argument("--static", action="store_true",
                    help="compare the encoders' constants in inst/src/lib.rt with the model's")
    opts = ap.parse_args()
    if opts.elf:
        return 1 if check_elf(Path(opts.elf_out)) else 0
    if opts.macho:
        return 1 if check_macho(Path(opts.macho_out)) else 0
    if opts.pe:
        return 1 if check_pe(Path(opts.pe_out)) else 0
    if opts.static:
        return 1 if check_constants(TESTS.with_name("lib.rt")) else 0

    triples = opts.triple or ["aarch64-linux-gnu"]
    llvm_mc = opts.llvm_mc or shutil.which("llvm-mc") or "/opt/homebrew/opt/llvm/bin/llvm-mc"
    if not opts.model_only and not Path(llvm_mc).exists():
        print(f"llvm-mc not found at {llvm_mc}; pass --llvm-mc PATH or use --model-only")
        return 2

    text = Path(opts.tests).read_text()
    # The bitmask encoder is checked in both directions: its fields must decode
    # back to the mask through ARM's own rule.
    for probe in (1, 3, 0x5555555555555555, 0x00FF00FF00FF00FF, 0x0000FFFF0000FFFF,
                  0xF0F0F0F0F0F0F0F0, 0x8000000000000000, 0xFFFF0000FFFF0000, 0x7F):
        fields = bitmask_fields(probe)
        if fields is None or decode_bitmask(*fields) != probe:
            print(f"BITMASK SELF-TEST FAILED for {probe:#x}: fields {fields}, "
                  f"decoded {decode_bitmask(*fields) if fields else None}")
            return 1
    for bad in (0, 0x5, 0x0000_0001_0000_0002, (1 << 64) - 1):
        if bitmask_fields(bad) is not None:
            print(f"BITMASK SELF-TEST: {bad:#x} is not a logical immediate but was encoded")
            return 1
    rows = []
    for m in CALL.finditer(text):
        name, argtext, some_bytes, bare_bytes = m.groups()
        if name not in MODEL:
            continue
        bytetext = some_bytes if some_bytes is not None else bare_bytes
        expected = [int(b, 16) for b in re.findall(r"0x[0-9A-Fa-f]+", bytetext)]
        rows.append((name, parse_args(argtext), expected, some_bytes is not None))

    bad_model = bad_llvm = 0
    encodings: dict[str, list[int] | None] = {}
    for name, args, expected, _ in rows:
        got = MODEL[name](*args)
        if got != expected:
            bad_model += 1
            print(f"MODEL MISMATCH {name}({', '.join(map(str, args))}): test {expected}, model {got}")
        if not opts.model_only:
            line = asm(name, args)
            if line is None:
                print(f"NO ASM for {name}")
                bad_llvm += 1
                continue
            for triple in triples:
                key = f"{name}({', '.join(map(str, args))})@{triple}"
                got = assemble(llvm_mc, triple, line)
                encodings[key] = got
                if got != expected:
                    bad_llvm += 1
                    print(f"LLVM MISMATCH {key}: `{line}` test {expected}, llvm-mc {got}")

    print(f"{len(rows)} vectors; model mismatches {bad_model}; llvm-mc mismatches {bad_llvm}")
    if not opts.model_only:
        shown = sum(1 for v in encodings.values() if v is not None)
        print(f"llvm-mc assembled {shown}/{len(encodings)} instruction forms across {len(triples)} triple(s)")
        bad_llvm += check_programs(llvm_mc, triples[0])
        bad_llvm += check_codegen(llvm_mc, triples[0])
    return 1 if (bad_model or bad_llvm) else 0


def assemble(llvm_mc: str, triple: str, line: str, many: bool = False) -> list[int] | None:
    proc = subprocess.run([llvm_mc, f"-triple={triple}", "-show-encoding"], input=line + "\n",
                          capture_output=True, text=True)
    found = re.findall(r"encoding = \[(0x[0-9a-f]+), ?(0x[0-9a-f]+), ?(0x[0-9a-f]+), ?(0x[0-9a-f]+)\]", proc.stdout)
    if proc.returncode != 0 or not found:
        return None
    words = [[int(b, 16) for b in group] for group in found]
    return [b for word in words for b in word] if many else words[0]


if __name__ == "__main__":
    sys.exit(main())
