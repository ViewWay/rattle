"""Three-way check of the AArch64 encoders' test vectors.

For every `assert_eq!(f(args), Some([...]))` in `../inst/tests/src/tests.rt` this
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

TESTS = Path(__file__).resolve().parent.parent / "inst" / "tests" / "src" / "tests.rt"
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
    return le(0xD3400000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)


def lsl_x(rd, rn, amount):
    if not reg(rd, rn) or not 1 <= amount <= 63:
        return None
    return _ubfm(rd, rn, 64 - amount, 63 - amount)


def lsr_x(rd, rn, amount):
    if not reg(rd, rn) or not 1 <= amount <= 63:
        return None
    return _ubfm(rd, rn, amount, 63)


def asr_x(rd, rn, amount):
    if not reg(rd, rn) or not 1 <= amount <= 63:
        return None
    return le(0x93400000 | (amount << 16) | (63 << 10) | (rn << 5) | rd)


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
    return _reg(0x38606800, rt, rn, rm, False)


def ldr_h_reg(rt, rn, rm, scaled):
    return _reg(0x78607800 if scaled else 0x78606800, rt, rn, rm, False)


def ldrsw_reg(rt, rn, rm, scaled):
    return _reg(0xB8A06800, rt, rn, rm, scaled)


def _fp2(base_d, base_s, double, rd, rn, rm):
    if rd > 31 or rn > 31 or rm > 31:
        return None
    return le((base_d if double else base_s) | (rm << 16) | (rn << 5) | rd)


def fadd_d(rd, rn, rm):
    return _fp2(0x1E602800, 0x1E202800, True, rd, rn, rm)


def fadd_s(rd, rn, rm):
    return _fp2(0x1E602800, 0x1E202800, False, rd, rn, rm)


def fsub_d(rd, rn, rm):
    return _fp2(0x1E603800, 0x1E203800, True, rd, rn, rm)


def fsub_s(rd, rn, rm):
    return _fp2(0x1E603800, 0x1E203800, False, rd, rn, rm)

ZERO_ARR = {"cmeq_4h_zero": "4h", "cmeq_2s_zero": "2s", "cmeq_8b_zero": "8b", "cmeq_2d_zero": "2d",
    "cmlt_4h_zero": "4h", "cmlt_2s_zero": "2s", "cmlt_2d_zero": "2d",
    "cmle_4h_zero": "4h", "cmle_2s_zero": "2s", "cmge_4h_zero": "4h", "cmgt_4h_zero": "4h",
    "movi_8b_zero": "8b", "movi_4h_zero": "4h", "movi_8h_zero": "8h", "movi_2s_zero": "2s"}

def sqshl_8b(rd, rn, rm):
    return _vec3(0x0E204C00, rd, rn, rm)

def sqshl_16b(rd, rn, rm):
    return _vec3(0x4E204C00, rd, rn, rm)

def sqshl_8h_r(rd, rn, rm):
    return _vec3(0x4E604C00, rd, rn, rm)

def uqshl_8b(rd, rn, rm):
    return _vec3(0x2E204C00, rd, rn, rm)

def uqshl_16b(rd, rn, rm):
    return _vec3(0x6E204C00, rd, rn, rm)

def uqshl_8h(rd, rn, rm):
    return _vec3(0x6E604C00, rd, rn, rm)

def uqshl_4h(rd, rn, rm):
    return _vec3(0x2E604C00, rd, rn, rm)

def uqshl_2s(rd, rn, rm):
    return _vec3(0x2EA04C00, rd, rn, rm)

def sqrshl_8b(rd, rn, rm):
    return _vec3(0x0E205C00, rd, rn, rm)

def sqrshl_16b(rd, rn, rm):
    return _vec3(0x4E205C00, rd, rn, rm)

def sqrshl_8h(rd, rn, rm):
    return _vec3(0x4E605C00, rd, rn, rm)

def sqrshl_2s(rd, rn, rm):
    return _vec3(0x0EA05C00, rd, rn, rm)

def sqrshl_4s(rd, rn, rm):
    return _vec3(0x4EA05C00, rd, rn, rm)

def sqrshl_2d(rd, rn, rm):
    return _vec3(0x4EE05C00, rd, rn, rm)

def uqrshl_8b(rd, rn, rm):
    return _vec3(0x2E205C00, rd, rn, rm)

def uqrshl_16b(rd, rn, rm):
    return _vec3(0x6E205C00, rd, rn, rm)

def uqrshl_8h(rd, rn, rm):
    return _vec3(0x6E605C00, rd, rn, rm)

def uqrshl_4h(rd, rn, rm):
    return _vec3(0x2E605C00, rd, rn, rm)

def uqrshl_2s(rd, rn, rm):
    return _vec3(0x2EA05C00, rd, rn, rm)

def uqrshl_4s(rd, rn, rm):
    return _vec3(0x6EA05C00, rd, rn, rm)

def sqshl_8b(rd, rn, rm):
    return _vec3(0x0E204C00, rd, rn, rm)

def sqshl_16b(rd, rn, rm):
    return _vec3(0x4E204C00, rd, rn, rm)

def sqshl_8h_r(rd, rn, rm):
    return _vec3(0x4E604C00, rd, rn, rm)

def uqshl_8b(rd, rn, rm):
    return _vec3(0x2E204C00, rd, rn, rm)

def uqshl_16b(rd, rn, rm):
    return _vec3(0x6E204C00, rd, rn, rm)

def uqshl_8h(rd, rn, rm):
    return _vec3(0x6E604C00, rd, rn, rm)

def uqshl_2s(rd, rn, rm):
    return _vec3(0x2EA04C00, rd, rn, rm)

def sqrshl_8b(rd, rn, rm):
    return _vec3(0x0E205C00, rd, rn, rm)

def sqrshl_16b(rd, rn, rm):
    return _vec3(0x4E205C00, rd, rn, rm)

def sqrshl_8h(rd, rn, rm):
    return _vec3(0x4E605C00, rd, rn, rm)

def sqrshl_2s(rd, rn, rm):
    return _vec3(0x0EA05C00, rd, rn, rm)

def sqrshl_4s(rd, rn, rm):
    return _vec3(0x4EA05C00, rd, rn, rm)

def sqrshl_2d(rd, rn, rm):
    return _vec3(0x4EE05C00, rd, rn, rm)

def uqrshl_8b(rd, rn, rm):
    return _vec3(0x2E205C00, rd, rn, rm)

def uqrshl_16b(rd, rn, rm):
    return _vec3(0x6E205C00, rd, rn, rm)

def uqrshl_8h(rd, rn, rm):
    return _vec3(0x6E605C00, rd, rn, rm)

def uqrshl_2s(rd, rn, rm):
    return _vec3(0x2EA05C00, rd, rn, rm)

def uqrshl_4s(rd, rn, rm):
    return _vec3(0x6EA05C00, rd, rn, rm)

def sqshl_8b(rd, rn, rm):
    return _vec3(0x0E204C00, rd, rn, rm)

def sqshl_16b(rd, rn, rm):
    return _vec3(0x4E204C00, rd, rn, rm)

def sqshl_8h_r(rd, rn, rm):
    return _vec3(0x4E604C00, rd, rn, rm)

def uqshl_8b(rd, rn, rm):
    return _vec3(0x2E204C00, rd, rn, rm)

def uqshl_16b(rd, rn, rm):
    return _vec3(0x6E204C00, rd, rn, rm)

def uqshl_8h(rd, rn, rm):
    return _vec3(0x6E604C00, rd, rn, rm)

def uqshl_2s(rd, rn, rm):
    return _vec3(0x2EA04C00, rd, rn, rm)

def sqrshl_8b(rd, rn, rm):
    return _vec3(0x0E205C00, rd, rn, rm)

def sqrshl_16b(rd, rn, rm):
    return _vec3(0x4E205C00, rd, rn, rm)

def sqrshl_8h(rd, rn, rm):
    return _vec3(0x4E605C00, rd, rn, rm)

def sqrshl_2s(rd, rn, rm):
    return _vec3(0x0EA05C00, rd, rn, rm)

def sqrshl_2d(rd, rn, rm):
    return _vec3(0x4EE05C00, rd, rn, rm)

def uqrshl_8b(rd, rn, rm):
    return _vec3(0x2E205C00, rd, rn, rm)

def uqrshl_16b(rd, rn, rm):
    return _vec3(0x6E205C00, rd, rn, rm)

def uqrshl_8h(rd, rn, rm):
    return _vec3(0x6E605C00, rd, rn, rm)

def uqrshl_2s(rd, rn, rm):
    return _vec3(0x2EA05C00, rd, rn, rm)

def sshl_8b(rd, rn, rm):
    return _vec3(0x0E204400, rd, rn, rm)

def sshl_4h(rd, rn, rm):
    return _vec3(0x0E604400, rd, rn, rm)

def sshl_2s(rd, rn, rm):
    return _vec3(0x0EA04400, rd, rn, rm)

def sshl_2d(rd, rn, rm):
    return _vec3(0x4EE04400, rd, rn, rm)

def sshl_8h(rd, rn, rm):
    return _vec3(0x4E604400, rd, rn, rm)

def ushl_8b(rd, rn, rm):
    return _vec3(0x2E204400, rd, rn, rm)

def ushl_16b(rd, rn, rm):
    return _vec3(0x6E204400, rd, rn, rm)

def ushl_4h(rd, rn, rm):
    return _vec3(0x2E604400, rd, rn, rm)

def ushl_8h(rd, rn, rm):
    return _vec3(0x6E604400, rd, rn, rm)

def ushl_2s(rd, rn, rm):
    return _vec3(0x2EA04400, rd, rn, rm)

def ushl_2d(rd, rn, rm):
    return _vec3(0x6EE04400, rd, rn, rm)

def sshl_8b(rd, rn, rm):
    return _vec3(0x0E204400, rd, rn, rm)

def sshl_4h(rd, rn, rm):
    return _vec3(0x0E604400, rd, rn, rm)

def sshl_2s(rd, rn, rm):
    return _vec3(0x0EA04400, rd, rn, rm)

def sshl_2d(rd, rn, rm):
    return _vec3(0x4EE04400, rd, rn, rm)

def sshl_8h(rd, rn, rm):
    return _vec3(0x4E604400, rd, rn, rm)

def ushl_8b(rd, rn, rm):
    return _vec3(0x2E204400, rd, rn, rm)

def ushl_4h(rd, rn, rm):
    return _vec3(0x2E604400, rd, rn, rm)

def ushl_8h(rd, rn, rm):
    return _vec3(0x6E604400, rd, rn, rm)

def ushl_2s(rd, rn, rm):
    return _vec3(0x2EA04400, rd, rn, rm)

def ushl_2d(rd, rn, rm):
    return _vec3(0x6EE04400, rd, rn, rm)

def urhadd_8b(rd, rn, rm):
    return _vec3(0x2E201400, rd, rn, rm)

def urhadd_4h(rd, rn, rm):
    return _vec3(0x2E601400, rd, rn, rm)

def urhadd_2s(rd, rn, rm):
    return _vec3(0x2EA01400, rd, rn, rm)

def srhadd_8b(rd, rn, rm):
    return _vec3(0x0E201400, rd, rn, rm)

def srhadd_4h(rd, rn, rm):
    return _vec3(0x0E601400, rd, rn, rm)

def srhadd_2s(rd, rn, rm):
    return _vec3(0x0EA01400, rd, rn, rm)

def shadd_8b(rd, rn, rm):
    return _vec3(0x0E200400, rd, rn, rm)

def shadd_4h(rd, rn, rm):
    return _vec3(0x0E600400, rd, rn, rm)

def shadd_2s(rd, rn, rm):
    return _vec3(0x0EA00400, rd, rn, rm)

def uhadd_4h(rd, rn, rm):
    return _vec3(0x2E600400, rd, rn, rm)

def uhadd_2s(rd, rn, rm):
    return _vec3(0x2EA00400, rd, rn, rm)

def uhsub_8b(rd, rn, rm):
    return _vec3(0x2E202400, rd, rn, rm)

def uhsub_4h(rd, rn, rm):
    return _vec3(0x2E602400, rd, rn, rm)

def uhsub_2s(rd, rn, rm):
    return _vec3(0x2EA02400, rd, rn, rm)

def shsub_4h(rd, rn, rm):
    return _vec3(0x0E602400, rd, rn, rm)

def shsub_2s(rd, rn, rm):
    return _vec3(0x0EA02400, rd, rn, rm)

def addp_2s(rd, rn, rm):
    return _vec3(0x0EA0BC00, rd, rn, rm)

def addp_8b(rd, rn, rm):
    return _vec3(0x0E20BC00, rd, rn, rm)

def addp_4h(rd, rn, rm):
    return _vec3(0x0E60BC00, rd, rn, rm)

def faddp_2s(rd, rn, rm):
    return _vec3(0x2E20D400, rd, rn, rm)

def addp_2s(rd, rn, rm):
    return _vec3(0x0EA0BC00, rd, rn, rm)

def addp_8b(rd, rn, rm):
    return _vec3(0x0E20BC00, rd, rn, rm)

def faddp_2s(rd, rn, rm):
    return _vec3(0x2E20D400, rd, rn, rm)


def _dup_narrow(rd, rn, lane, shift):
    if rd > 31 or rn > 31:
        return None
    if shift == 1 and lane > 15:
        return None
    if shift == 2 and lane > 7:
        return None
    if shift == 3 and lane > 3:
        return None
    imm5 = (lane << shift) | (1 << (shift - 1))
    return le(0x0E000400 | (imm5 << 16) | (rn << 5) | rd)


def dup_8b_elt(rd, rn, lane):
    return _dup_narrow(rd, rn, lane, 1)

def dup_4h_elt(rd, rn, lane):
    return _dup_narrow(rd, rn, lane, 2)

def dup_2s_elt(rd, rn, lane):
    return _dup_narrow(rd, rn, lane, 3)

def sqshlu_8b(rd, rn, shift):
    return _shacc2(0x2F006400, 0x08, rd, rn, shift)

def sqshlu_16b(rd, rn, shift):
    return _shacc2(0x6F006400, 0x08, rd, rn, shift)

def sqshlu_4h(rd, rn, shift):
    return _shacc2(0x2F006400, 0x10, rd, rn, shift)

def sqshlu_8h(rd, rn, shift):
    return _shacc2(0x6F006400, 0x10, rd, rn, shift)

def sqshlu_2s(rd, rn, shift):
    return _shacc2(0x2F006400, 0x20, rd, rn, shift)

def sqshlu_4s(rd, rn, shift):
    return _shacc2(0x6F006400, 0x20, rd, rn, shift)

def sqshlu_2d(rd, rn, shift):
    return _shacc2(0x6F006400, 0x40, rd, rn, shift)

def sqshl_8b_imm(rd, rn, shift):
    return _shacc2(0x0F007400, 0x08, rd, rn, shift)

def sqshl_16b_imm(rd, rn, shift):
    return _shacc2(0x4F007400, 0x08, rd, rn, shift)

def sqshl_8h_imm(rd, rn, shift):
    return _shacc2(0x4F007400, 0x10, rd, rn, shift)

def sqshl_2s_imm(rd, rn, shift):
    return _shacc2(0x0F007400, 0x20, rd, rn, shift)

def sqshl_4s_imm_dup(rd, rn, shift):
    return _shacc2(0x4F007400, 0x20, rd, rn, shift)

def sqshl_2d_imm_dup(rd, rn, shift):
    return _shacc2(0x4F007400, 0x40, rd, rn, shift)

def uqshl_8b_imm(rd, rn, shift):
    return _shacc2(0x2F007400, 0x08, rd, rn, shift)

def uqshl_16b_imm(rd, rn, shift):
    return _shacc2(0x6F007400, 0x08, rd, rn, shift)

def uqshl_4h_imm(rd, rn, shift):
    return _shacc2(0x2F007400, 0x10, rd, rn, shift)

def uqshl_8h_imm(rd, rn, shift):
    return _shacc2(0x6F007400, 0x10, rd, rn, shift)

def uqshl_2s_imm(rd, rn, shift):
    return _shacc2(0x2F007400, 0x20, rd, rn, shift)

def uqshl_2d_imm_dup(rd, rn, shift):
    return _shacc2(0x6F007400, 0x40, rd, rn, shift)

def shl_8b(rd, rn, shift):
    return _shacc2(0x0F005400, 0x08, rd, rn, shift)

def shl_16b(rd, rn, shift):
    return _shacc2(0x4F005400, 0x08, rd, rn, shift)

def sli_2s(rd, rn, shift):
    return _shacc2(0x2F005400, 0x20, rd, rn, shift)

def sli_4h(rd, rn, shift):
    return _shacc2(0x2F005400, 0x10, rd, rn, shift)

def sri_2s(rd, rn, shift):
    return _shacc2(0x2F004400, 0x3C, rd, rn, shift)

def sri_4h(rd, rn, shift):
    return _shacc2(0x2F004400, 0x1C, rd, rn, shift)



def sqshrun_4h_s(rd, rn, shift):
    return _shacc2(0x2F008400, 0x18, rd, rn, shift)

def sqshrun2_4s_d(rd, rn, shift):
    return _shacc2(0x6F408400, 0x40, rd, rn, shift)

def smlal_8h_b(rd, rn, rm):
    return _vec3(0x0E208000, rd, rn, rm)

def smlal2_8h_b(rd, rn, rm):
    return _vec3(0x4E208000, rd, rn, rm)

def smlsl_8h_b(rd, rn, rm):
    return _vec3(0x0E20A000, rd, rn, rm)

def smlsl2_8h_b(rd, rn, rm):
    return _vec3(0x4E20A000, rd, rn, rm)

def smull_8h_b(rd, rn, rm):
    return _vec3(0x0E20C000, rd, rn, rm)

def smull2_8h_b(rd, rn, rm):
    return _vec3(0x4E20C000, rd, rn, rm)

def umlal_8h_b(rd, rn, rm):
    return _vec3(0x2E208000, rd, rn, rm)

def umlal2_8h_b(rd, rn, rm):
    return _vec3(0x6E208000, rd, rn, rm)

def umull2_8h_b(rd, rn, rm):
    return _vec3(0x6E20C000, rd, rn, rm)

def smlal2_8h_b(rd, rn, rm):
    return _vec3(0x4E208000, rd, rn, rm)

def smlsl_8h_b(rd, rn, rm):
    return _vec3(0x0E20A000, rd, rn, rm)

def smlsl2_8h_b(rd, rn, rm):
    return _vec3(0x4E20A000, rd, rn, rm)

def smull_8h_b(rd, rn, rm):
    return _vec3(0x0E20C000, rd, rn, rm)

def smull2_8h_b(rd, rn, rm):
    return _vec3(0x4E20C000, rd, rn, rm)

def umlal_8h_b(rd, rn, rm):
    return _vec3(0x2E208000, rd, rn, rm)

def umlal2_8h_b(rd, rn, rm):
    return _vec3(0x6E208000, rd, rn, rm)

def umull2_8h_b(rd, rn, rm):
    return _vec3(0x6E20C000, rd, rn, rm)

def sqdmulh_2s(rd, rn, rm):
    return _vec3(0x0EA0B400, rd, rn, rm)

def sqrdmulh_2s(rd, rn, rm):
    return _vec3(0x2EA0B400, rd, rn, rm)

def sqdmulh_8h(rd, rn, rm):
    return _vec3(0x6E60B400, rd, rn, rm)

def sqrdmulh_8h(rd, rn, rm):
    return _vec3(0x6E60B400, rd, rn, rm)


def _fbits_v(base, lane_bits, rd, rn, fbits):
    if rd > 31 or rn > 31 or fbits == 0 or fbits >= lane_bits:
        return None
    immh = lane_bits - fbits
    return le(base | (immh << 16) | (rn << 5) | rd)


def scvtf_v_2s_f(rd, rn, fbits):
    return _fbits_v(0x0F00E400, 0x40, rd, rn, fbits)

def ucvtf_v_2s_f(rd, rn, fbits):
    return _fbits_v(0x2F00E400, 0x40, rd, rn, fbits)

def fcvtzs_v_2s_f(rd, rn, fbits):
    return _fbits_v(0x0F00FC00, 0x40, rd, rn, fbits)

def fcvtzu_v_2s_f(rd, rn, fbits):
    return _fbits_v(0x2F00FC00, 0x40, rd, rn, fbits)

def fcvtps_s(rd, rn):
    return le(0x5EA1A800 | (rn << 5) | rd)

def fcvtpu_s(rd, rn):
    return le(0x7EA1A800 | (rn << 5) | rd)

def fcvtms_s(rd, rn):
    return le(0x5E21B800 | (rn << 5) | rd)

def fcvtmu_s(rd, rn):
    return le(0x7E21B800 | (rn << 5) | rd)

def fcvtas_s(rd, rn):
    return le(0x5E21C800 | (rn << 5) | rd)

def fcvtau_s(rd, rn):
    return le(0x7E21C800 | (rn << 5) | rd)

def fcvtns_s(rd, rn):
    return le(0x5E21A800 | (rn << 5) | rd)

def fcvtnu_s(rd, rn):
    return le(0x7E21A800 | (rn << 5) | rd)

def fcvtps_w_s(rd, rn):
    return le(0x1E280000 | (rn << 5) | rd)

def fcvtau_w_s(rd, rn):
    return le(0x1E250000 | (rn << 5) | rd)

def fcvtns_w_s(rd, rn):
    return le(0x1E200000 | (rn << 5) | rd)

def fcvtnu_w_s(rd, rn):
    return le(0x1E210000 | (rn << 5) | rd)

def fcvtmu_w_s(rd, rn):
    return le(0x1E310000 | (rn << 5) | rd)

def fcvtps_w_d(rd, rn):
    return le(0x1E680000 | (rn << 5) | rd)

def fcvtau_w_d(rd, rn):
    return le(0x1E650000 | (rn << 5) | rd)

def fcvtns_w_d(rd, rn):
    return le(0x1E600000 | (rn << 5) | rd)

def fcvtnu_w_d(rd, rn):
    return le(0x1E610000 | (rn << 5) | rd)

def fcvtmu_w_d(rd, rn):
    return le(0x1E710000 | (rn << 5) | rd)

def fcvtms_w_d(rd, rn):
    return le(0x1E700000 | (rn << 5) | rd)

def fcvtpu_w_d(rd, rn):
    return le(0x1E690000 | (rn << 5) | rd)

def fcvtzs_w_s_f(rd, rn, fbits):
    if rd > 31 or rn > 31 or fbits == 0 or fbits > 32:
        return None
    scale = 64 - fbits
    return le(0x1E180000 | (scale << 10) | (rn << 5) | rd)

def fcvtzu_w_s_f(rd, rn, fbits):
    if rd > 31 or rn > 31 or fbits == 0 or fbits > 32:
        return None
    scale = 64 - fbits
    return le(0x1E190000 | (scale << 10) | (rn << 5) | rd)

def fcvtzs_w_d_f(rd, rn, fbits):
    if rd > 31 or rn > 31 or fbits == 0 or fbits > 32:
        return None
    scale = 64 - fbits
    return le(0x1E580000 | (scale << 10) | (rn << 5) | rd)

def fcvtzu_w_d_f(rd, rn, fbits):
    if rd > 31 or rn > 31 or fbits == 0 or fbits > 32:
        return None
    scale = 64 - fbits
    return le(0x1E590000 | (scale << 10) | (rn << 5) | rd)


def fabd_s(rd, rn, rm):
    return _fp2(0x7ea0d400, 0x7ea0d400, True, rd, rn, rm)

def fabd_d(rd, rn, rm):
    return _fp2(0x7ee0d400, 0x7ee0d400, True, rd, rn, rm)

def fnmul_s(rd, rn, rm):
    return _fp2(0x1e208800, 0x1e208800, True, rd, rn, rm)

def fnmul_d(rd, rn, rm):
    return _fp2(0x1e608800, 0x1e608800, True, rd, rn, rm)

def ld2_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C408000 | (rn << 5) | rt)

def ld2_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C408400 | (rn << 5) | rt)

def ld2_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C408800 | (rn << 5) | rt)

def ld2_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C408C00 | (rn << 5) | rt)

def st2_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C008000 | (rn << 5) | rt)

def st2_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C808400 | (rn << 5) | rt)

def st2_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C008800 | (rn << 5) | rt)

def st2_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C008C00 | (rn << 5) | rt)

def ld2_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C408000 | (rn << 5) | rt)

def ld2_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C408400 | (rn << 5) | rt)

def ld2_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C408C00 | (rn << 5) | rt)

def st2_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C008000 | (rn << 5) | rt)

def st2_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C008800 | (rn << 5) | rt)

def st2_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C008C00 | (rn << 5) | rt)

def ld3_3reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C404000 | (rn << 5) | rt)

def ld3_3reg_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C404400 | (rn << 5) | rt)

def ld3_3reg_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C404400 | (rn << 5) | rt)

def ld3_3reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C404800 | (rn << 5) | rt)

def ld3_3reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C404C00 | (rn << 5) | rt)

def st3_3reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C004000 | (rn << 5) | rt)

def st3_3reg_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C004400 | (rn << 5) | rt)

def st3_3reg_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C004400 | (rn << 5) | rt)

def st3_3reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C004800 | (rn << 5) | rt)

def st3_3reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C004C00 | (rn << 5) | rt)

def ld4_4reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C400000 | (rn << 5) | rt)

def ld4_4reg_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C400400 | (rn << 5) | rt)

def ld4_4reg_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C400400 | (rn << 5) | rt)

def ld4_4reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C400800 | (rn << 5) | rt)

def ld4_4reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C400C00 | (rn << 5) | rt)

def st4_4reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C000000 | (rn << 5) | rt)

def st4_4reg_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C000400 | (rn << 5) | rt)

def st4_4reg_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C000400 | (rn << 5) | rt)

def st4_4reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C000800 | (rn << 5) | rt)

def st4_4reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C000C00 | (rn << 5) | rt)

def ld1_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C407000 | (rn << 5) | rt)

def ld1_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C407400 | (rn << 5) | rt)

def ld1r_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D40C000 | (rn << 5) | rt)

def ld1r_1d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D40CC00 | (rn << 5) | rt)

def ld2r_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60C000 | (rn << 5) | rt)

def ld2r_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60C400 | (rn << 5) | rt)

def ld2r_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60C800 | (rn << 5) | rt)

def ld2r_1d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60CC00 | (rn << 5) | rt)

def ld3r_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D40E000 | (rn << 5) | rt)

def ld3r_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D40E400 | (rn << 5) | rt)

def ld3r_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D40E800 | (rn << 5) | rt)

def ld3r_1d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D40EC00 | (rn << 5) | rt)

def ld4r_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60E000 | (rn << 5) | rt)

def ld4r_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60E400 | (rn << 5) | rt)

def ld4r_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60E800 | (rn << 5) | rt)

def ld4r_1d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0D60EC00 | (rn << 5) | rt)

def ld1_2reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C40A000 | (rn << 5) | rt)

def ld1_2reg_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C40A400 | (rn << 5) | rt)

def ld1_2reg_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C40A400 | (rn << 5) | rt)

def ld1_2reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C40A800 | (rn << 5) | rt)

def ld1_2reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C40AC00 | (rn << 5) | rt)

def ld1_3reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C406000 | (rn << 5) | rt)

def ld1_3reg_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C406400 | (rn << 5) | rt)

def ld1_3reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C406800 | (rn << 5) | rt)

def ld1_3reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C406C00 | (rn << 5) | rt)

def ld1_4reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C402000 | (rn << 5) | rt)

def ld1_4reg_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C402400 | (rn << 5) | rt)

def ld1_4reg_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C402400 | (rn << 5) | rt)

def ld1_4reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C402800 | (rn << 5) | rt)

def ld1_4reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C402C00 | (rn << 5) | rt)

def st1_2reg_4h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C00A400 | (rn << 5) | rt)

def st1_2reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C00AC00 | (rn << 5) | rt)

def st1_3reg_8b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C006000 | (rn << 5) | rt)

def st1_3reg_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C006C00 | (rn << 5) | rt)

def st1_4reg_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x0C002800 | (rn << 5) | rt)

def saddw2_2d_s(rd, rn, rm):
    return _vec3(0x4EA01000, rd, rn, rm)

def ssubw2_2d_s(rd, rn, rm):
    return _vec3(0x4EA03000, rd, rn, rm)

def uaddw2_2d_s(rd, rn, rm):
    return _vec3(0x6EA01000, rd, rn, rm)

def usubw2_2d_s(rd, rn, rm):
    return _vec3(0x6EA03000, rd, rn, rm)

def cmeq_4h_zero(rd, rn):
    return le(0x0E609800 | (rn << 5) | rd)

def cmeq_2s_zero(rd, rn):
    return le(0x0EA09800 | (rn << 5) | rd)

def cmeq_8b_zero(rd, rn):
    return le(0x0E209800 | (rn << 5) | rd)

def cmeq_2d_zero(rd, rn):
    return le(0x4EE09800 | (rn << 5) | rd)

def cmlt_4h_zero(rd, rn):
    return le(0x0E60A800 | (rn << 5) | rd)

def cmlt_2s_zero(rd, rn):
    return le(0x0EA0A800 | (rn << 5) | rd)

def cmlt_2d_zero(rd, rn):
    return le(0x4EE0A800 | (rn << 5) | rd)

def cmle_4h_zero(rd, rn):
    return le(0x2E609800 | (rn << 5) | rd)

def cmle_2s_zero(rd, rn):
    return le(0x2EA09800 | (rn << 5) | rd)

def cmge_4h_zero(rd, rn):
    return le(0x2E608800 | (rn << 5) | rd)

def cmgt_4h_zero(rd, rn):
    return le(0x0E608800 | (rn << 5) | rd)

def movi_8b_zero(rd, rn):
    return le(0x0F00E400 | rd)

def movi_4h_zero(rd, rn):
    return le(0x0F008400 | rd)

def movi_8h_zero(rd, rn):
    return le(0x4F008400 | rd)

def movi_2s_zero(rd, rn):
    return le(0x0F000400 | rd)

def cmtst_4h(rd, rn):
    return le(0x0E608C00 | (rn << 5) | rd)

def cmtst_2s(rd, rn):
    return le(0x0EA08C00 | (rn << 5) | rd)

def cmtst_4h(rd, rn, rm):
    return _vec3(0x0E608C00, rd, rn, rm)

def cmtst_2s(rd, rn, rm):
    return _vec3(0x0EA08C00, rd, rn, rm)


def _lane_ldst1(name, rt, rn, lane):
    if rt > 30 or rn > 31:
        return None
    if name.endswith("_b"):
        base = 0x0D000000
        if name.startswith("ld1"):
            base = 0x0D400000
        if lane > 15:
            return None
        return le(base | ((lane & 7) << 10) | ((lane >> 3) << 30) | (rn << 5) | rt)
    if name.endswith("_h"):
        base = 0x0D004000
        if name.startswith("ld1"):
            base = 0x0D404000
        if lane > 7:
            return None
        return le(base | ((lane >> 1) & 1) << 12 | ((lane & 1) << 11) | ((lane >> 2) << 30) | (rn << 5) | rt)
    if name.endswith("_s"):
        base = 0x0D008000
        if name.startswith("ld1"):
            base = 0x0D408000
        if lane > 3:
            return None
        return le(base | ((lane & 1) << 12) | ((lane >> 1) << 30) | (rn << 5) | rt)
    base = 0x0D008400
    if name.startswith("ld1"):
        base = 0x0D408400
    if lane > 1:
        return None
    return le(base | (lane << 30) | (rn << 5) | rt)

def ld2_lane_s(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 3:
        return None
    return le(0x0D608000 | ((lane & 1) << 12) | ((lane >> 1) << 30) | (rn << 5) | rt)

def ld2_lane_d(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 1:
        return None
    return le(0x0D608400 | (lane << 30) | (rn << 5) | rt)

def ld3_lane_s(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 3:
        return None
    return le(0x0D40A000 | ((lane & 1) << 12) | ((lane >> 1) << 30) | (rn << 5) | rt)

def ld3_lane_d(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 1:
        return None
    return le(0x0D40A400 | (lane << 30) | (rn << 5) | rt)

def ld4_lane_s(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 3:
        return None
    return le(0x0D60A000 | ((lane & 1) << 12) | ((lane >> 1) << 30) | (rn << 5) | rt)

def ld4_lane_d(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 1:
        return None
    return le(0x0D60A400 | (lane << 30) | (rn << 5) | rt)

def st2_lane_s(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 3:
        return None
    return le(0x0D208000 | ((lane & 1) << 12) | ((lane >> 1) << 30) | (rn << 5) | rt)

def st2_lane_d(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 1:
        return None
    return le(0x0D208400 | (lane << 30) | (rn << 5) | rt)

def st3_lane_s(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 3:
        return None
    return le(0x0D00A000 | ((lane & 1) << 12) | ((lane >> 1) << 30) | (rn << 5) | rt)

def st3_lane_d(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 1:
        return None
    return le(0x0D00A400 | (lane << 30) | (rn << 5) | rt)

def st4_lane_s(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 3:
        return None
    return le(0x0D20A000 | ((lane & 1) << 12) | ((lane >> 1) << 30) | (rn << 5) | rt)

def st4_lane_d(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 1:
        return None
    return le(0x0D20A400 | (lane << 30) | (rn << 5) | rt)


def ld2_lane_b(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 15:
        return None
    return le(0x0D600000 | ((lane & 7) << 10) | ((lane >> 3) << 30) | (rn << 5) | rt)

def ld2_lane_h(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 7:
        return None
    return le(0x0D604000 | (((lane >> 1) & 1) << 12) | ((lane & 1) << 11) | ((lane >> 2) << 30) | (rn << 5) | rt)

def ld3_lane_b(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 15:
        return None
    return le(0x0D402000 | ((lane & 7) << 10) | ((lane >> 3) << 30) | (rn << 5) | rt)

def ld3_lane_h(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 7:
        return None
    return le(0x0D406000 | (((lane >> 1) & 1) << 12) | ((lane & 1) << 11) | ((lane >> 2) << 30) | (rn << 5) | rt)

def ld4_lane_b(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 15:
        return None
    return le(0x0D602000 | ((lane & 7) << 10) | ((lane >> 3) << 30) | (rn << 5) | rt)

def ld4_lane_h(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 7:
        return None
    return le(0x0D606000 | (((lane >> 1) & 1) << 12) | ((lane & 1) << 11) | ((lane >> 2) << 30) | (rn << 5) | rt)

def st2_lane_b(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 15:
        return None
    return le(0x0D200000 | ((lane & 7) << 10) | ((lane >> 3) << 30) | (rn << 5) | rt)

def st2_lane_h(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 7:
        return None
    return le(0x0D204000 | (((lane >> 1) & 1) << 12) | ((lane & 1) << 11) | ((lane >> 2) << 30) | (rn << 5) | rt)

def st3_lane_b(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 15:
        return None
    return le(0x0D002000 | ((lane & 7) << 10) | ((lane >> 3) << 30) | (rn << 5) | rt)

def st3_lane_h(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 7:
        return None
    return le(0x0D006000 | (((lane >> 1) & 1) << 12) | ((lane & 1) << 11) | ((lane >> 2) << 30) | (rn << 5) | rt)

def st4_lane_b(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 15:
        return None
    return le(0x0D202000 | ((lane & 7) << 10) | ((lane >> 3) << 30) | (rn << 5) | rt)

def st4_lane_h(rt, rn, lane):
    if rt > 30 or rn > 31 or lane > 7:
        return None
    return le(0x0D206000 | (((lane >> 1) & 1) << 12) | ((lane & 1) << 11) | ((lane >> 2) << 30) | (rn << 5) | rt)


def ld1_lane_b(rt, rn, lane):
    return _lane_ldst1("ld1_lane_b", rt, rn, lane)

def ld1_lane_h(rt, rn, lane):
    return _lane_ldst1("ld1_lane_h", rt, rn, lane)

def ld1_lane_s(rt, rn, lane):
    return _lane_ldst1("ld1_lane_s", rt, rn, lane)

def ld1_lane_d(rt, rn, lane):
    return _lane_ldst1("ld1_lane_d", rt, rn, lane)

def st1_lane_b(rt, rn, lane):
    return _lane_ldst1("st1_lane_b", rt, rn, lane)

def st1_lane_h(rt, rn, lane):
    return _lane_ldst1("st1_lane_h", rt, rn, lane)

def st1_lane_s(rt, rn, lane):
    return _lane_ldst1("st1_lane_s", rt, rn, lane)

def st1_lane_d(rt, rn, lane):
    return _lane_ldst1("st1_lane_d", rt, rn, lane)


def fmul_d(rd, rn, rm):
    return _fp2(0x1E600800, 0x1E200800, True, rd, rn, rm)


def fmul_s(rd, rn, rm):
    return _fp2(0x1E600800, 0x1E200800, False, rd, rn, rm)


def fdiv_d(rd, rn, rm):
    return _fp2(0x1E601800, 0x1E201800, True, rd, rn, rm)


def fdiv_s(rd, rn, rm):
    return _fp2(0x1E601800, 0x1E201800, False, rd, rn, rm)


def _vec3(base, rd, rn, rm):
    if rd > 31 or rn > 31 or rm > 31:
        return None
    return le(base | (rm << 16) | (rn << 5) | rd)


def add_16b(rd, rn, rm):
    return _vec3(0x4E208400, rd, rn, rm)


def sub_16b(rd, rn, rm):
    return _vec3(0x6E208400, rd, rn, rm)


def mul_8h(rd, rn, rm):
    return _vec3(0x4E609C00, rd, rn, rm)


def and_16b(rd, rn, rm):
    return _vec3(0x4E201C00, rd, rn, rm)


def orr_16b(rd, rn, rm):
    return _vec3(0x4EA01C00, rd, rn, rm)


def eor_16b(rd, rn, rm):
    return _vec3(0x6E201C00, rd, rn, rm)


def fadd_4s(rd, rn, rm):
    return _vec3(0x4E20D400, rd, rn, rm)


def fadd_2d(rd, rn, rm):
    return _vec3(0x4E60D400, rd, rn, rm)


def fsub_4s(rd, rn, rm):
    return _vec3(0x4EA0D400, rd, rn, rm)


def fmul_4s(rd, rn, rm):
    return _vec3(0x6E20DC00, rd, rn, rm)


def fmul_2d(rd, rn, rm):
    return _vec3(0x6E60DC00, rd, rn, rm)


def fdiv_2d(rd, rn, rm):
    return _vec3(0x6E60FC00, rd, rn, rm)


def fmov_d_imm(rd, imm8):
    if rd > 31:
        return None
    return le(0x1E601000 | ((imm8 & 0xFF) << 13) | rd)


def fmov_s_imm(rd, imm8):
    if rd > 31:
        return None
    return le(0x1E201000 | ((imm8 & 0xFF) << 13) | rd)


def scvtf_d_w(rd, rn):
    return _fconv(0x1E620000, 0x1E220000, True, rd, rn)


def ucvtf_d_w(rd, rn):
    return _fconv(0x1E630000, 0x1E230000, True, rd, rn)


def fcvtzs_w_d(rd, rn):
    return _fconv(0x1E780000, 0x1E380000, True, rd, rn)


def fcvtzu_w_d(rd, rn):
    return _fconv(0x1E790000, 0x1E390000, True, rd, rn)


def fcvtzs_x_s(rd, rn):
    return _fconv(0x9E380000, 0x1E380000, True, rd, rn)


def fcvt_s_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1EE24000 | (rn << 5) | rd)


def fcvt_h_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E23C000 | (rn << 5) | rd)


def ldr_q_uimm(rt, rn, byte_offset):
    if rt > 31 or rn > 31 or byte_offset % 16 or byte_offset > 240:
        return None
    return le(0x3DC00000 | ((byte_offset // 16) << 10) | (rn << 5) | rt)


def str_q_uimm(rt, rn, byte_offset):
    if rt > 31 or rn > 31 or byte_offset % 16 or byte_offset > 240:
        return None
    return le(0x3D800000 | ((byte_offset // 16) << 10) | (rn << 5) | rt)


def movi_16b_zero(rd):
    if rd > 31:
        return None
    return le(0x4F00E400 | rd)


def movi_4s_zero(rd):
    if rd > 31:
        return None
    return le(0x4F000400 | rd)


def movi_2d_zero(rd):
    if rd > 31:
        return None
    return le(0x6F00E400 | rd)


def fmla_4s(rd, rn, rm):
    return _vec3(0x4E20CC00, rd, rn, rm)


def fmla_2d(rd, rn, rm):
    return _vec3(0x4E60CC00, rd, rn, rm)


def dup_4s_w(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E040C00 | (rn << 5) | rd)


def _lane(base, shift, code, rd, rn, index):
    if rd > 31 or rn > 31:
        return None
    return le(base | (((index << shift) | code) << 16) | (rn << 5) | rd)


def umov_w_b(rd, rn, index):
    if rd > 31 or rn > 31 or index > 15:
        return None
    return _lane(0x0E003C00, 1, 1, rd, rn, index)


def umov_w_h(rd, rn, index):
    if rd > 31 or rn > 31 or index > 7:
        return None
    return _lane(0x0E003C00, 2, 2, rd, rn, index)


def umov_w_s(rd, rn, index):
    if rd > 31 or rn > 31 or index > 3:
        return None
    return _lane(0x0E003C00, 3, 4, rd, rn, index)


def ins_b_w(rd, rn, index):
    if rd > 31 or rn > 31 or index > 15:
        return None
    return _lane(0x4E001C00, 1, 1, rd, rn, index)


def ins_h_w(rd, rn, index):
    if rd > 31 or rn > 31 or index > 7:
        return None
    return _lane(0x4E001C00, 2, 2, rd, rn, index)


def ins_s_w(rd, rn, index):
    if rd > 31 or rn > 31 or index > 3:
        return None
    return _lane(0x4E001C00, 3, 4, rd, rn, index)


def sqdmulh_4h(rd, rn, rm):
    return _vec3(0x0E60B400, rd, rn, rm)


def sqrdmulh_4h(rd, rn, rm):
    return _vec3(0x2E60B400, rd, rn, rm)


def umov_x_d(rd, rn, index):
    if rd > 31 or rn > 31 or index > 1:
        return None
    return _lane(0x4E003C00, 4, 8, rd, rn, index)


def ins_d_x(rd, rn, index):
    if rd > 31 or rn > 31 or index > 1:
        return None
    return _lane(0x4E001C00, 4, 8, rd, rn, index)


def _shift_r(q, u, esize2, shift, rd, rn):
    if rd > 31 or rn > 31 or shift == 0 or shift >= esize2 // 2:
        return None
    imm6 = (esize2 - shift) & 0x3F
    return le(0x0F000000 | (q << 30) | (u << 29) | (imm6 << 16) | (1 << 10) | (rn << 5) | rd)


def sshr_16b(rd, rn, shift):
    return _shift_r(0, 0, 16, shift, rd, rn)


def ushr_16b(rd, rn, shift):
    return _shift_r(1, 1, 16, shift, rd, rn)


def ushr_8h(rd, rn, shift):
    return _shift_r(1, 1, 32, shift, rd, rn)


def sshr_4s(rd, rn, shift):
    return _shift_r(1, 0, 64, shift, rd, rn)


def shl_4s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 31:
        return None
    imm6 = (32 + shift) & 0x3F
    return le(0x0F000000 | (1 << 30) | (imm6 << 16) | (0b010101 << 10) | (rn << 5) | rd)


def smull_4s_h(rd, rn, rm):
    return _vec3(0x0E60C000, rd, rn, rm)


def smull2_4s_h(rd, rn, rm):
    return _vec3(0x4E60C000, rd, rn, rm)


def umull_4s_h(rd, rn, rm):
    return _vec3(0x2E60C000, rd, rn, rm)


def addv_h_4h(rd, rn):
    return _fconv(0x0E71B800, 0x0E71B800, True, rd, rn)


def addv_s_4s(rd, rn):
    return _fconv(0x4EB1B800, 0x4EB1B800, True, rd, rn)


def addv_s_4s_pair(rd, rn):
    return _fconv(0x4EB1B800, 0x4EB1B800, True, rd, rn)


def addp_d_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x5EF1B800 | (rn << 5) | rd)


def saddlv_h_8b(rd, rn):
    return _fconv(0x0E303800, 0x0E303800, True, rd, rn)





def sqadd_16b(rd, rn, rm):
    return _vec3(0x4E200C00, rd, rn, rm)


def uqadd_16b(rd, rn, rm):
    return _vec3(0x6E200C00, rd, rn, rm)


def sqsub_8h(rd, rn, rm):
    return _vec3(0x4E602C00, rd, rn, rm)


def sqxtn_4h_s(rd, rn):
    return _fconv(0x0E614800, 0x0E614800, True, rd, rn)


def sqxtn2_8h_s(rd, rn):
    return _fconv(0x4E614800, 0x4E614800, True, rd, rn)


def addhn_4h(rd, rn, rm):
    return _vec3(0x0E604000, rd, rn, rm)


def raddhn_4h(rd, rn, rm):
    return _vec3(0x2E604000, rd, rn, rm)


def fcvtl_4s_h(rd, rn):
    return _fconv(0x0E217800, 0x0E217800, True, rd, rn)


def fcvtl2_4s_h(rd, rn):
    return _fconv(0x4E217800, 0x4E217800, True, rd, rn)


def fcvtn_4h_s(rd, rn):
    return _fconv(0x0E216800, 0x0E216800, True, rd, rn)


def fcvtn2_8h_s(rd, rn):
    return _fconv(0x4E216800, 0x4E216800, True, rd, rn)


def zip1_4s(rd, rn, rm):
    return _vec3(0x4E823800, rd, rn, rm)


def zip2_4s(rd, rn, rm):
    return _vec3(0x4E827800, rd, rn, rm)


def zip1_16b(rd, rn, rm):
    return _vec3(0x4E023800, rd, rn, rm)


def uzp1_4s(rd, rn, rm):
    return _vec3(0x4E821800, rd, rn, rm)


def uzp2_4s(rd, rn, rm):
    return _vec3(0x4E825800, rd, rn, rm)


def fcvtas_w_s(rd, rn):
    return _fconv(0x1E240000, 0x1E240000, False, rd, rn)


def fcvtms_x_d(rd, rn):
    return _fconv(0x9E700000, 0x9E700000, True, rd, rn)


def fcvtps_x_d(rd, rn):
    return _fconv(0x9E680000, 0x9E680000, True, rd, rn)


def trn1_4s(rd, rn, rm):
    return _vec3(0x4E822800, rd, rn, rm)


def trn2_4s(rd, rn, rm):
    return _vec3(0x4E826800, rd, rn, rm)


def trn1_16b(rd, rn, rm):
    return _vec3(0x4E022800, rd, rn, rm)


def trn2_16b(rd, rn, rm):
    return _vec3(0x4E026800, rd, rn, rm)


def bfmmla(rd, rn, rm):
    return _vec3(0x6E42EC00, rd, rn, rm)


def scvtf_s_x(rd, rn):
    return _fconv(0x9E220000, 0x1E220000, True, rd, rn)


def ucvtf_s_x(rd, rn):
    return _fconv(0x9E230000, 0x1E230000, True, rd, rn)


def fcvtzu_x_s(rd, rn):
    return _fconv(0x9E390000, 0x1E390000, True, rd, rn)


def fcvtms_w_s(rd, rn):
    return _fconv(0x1E300000, 0x1E300000, True, rd, rn)


def fcvtas_x_d(rd, rn):
    return _fconv(0x9E640000, 0x9E640000, True, rd, rn)


def fcvtau_x_d(rd, rn):
    return _fconv(0x9E650000, 0x9E650000, True, rd, rn)


def _ldst1_post(base, rm, rt, rn):
    if rm > 31 or rt > 31 or rn > 31:
        return None
    return le(base | 0x800000 | (rm << 16) | (rn << 5) | rt)


def ld1_16b_post_x(rt, rn, rm):
    return _ldst1_post(0x4C407000, rm, rt, rn)


def ld1_4s_post_x(rt, rn, rm):
    return _ldst1_post(0x4C407800, rm, rt, rn)


def st1_16b_post_x(rt, rn, rm):
    return _ldst1_post(0x4C007000, rm, rt, rn)


def st1_4s_post_x(rt, rn, rm):
    return _ldst1_post(0x4C007800, rm, rt, rn)


def _ldst1_post_imm(base, rt, rn):
    if rt > 31 or rn > 31:
        return None
    return le(base | 0x800000 | (0x1F << 16) | (rn << 5) | rt)


def ld1_16b_post_imm(rt, rn):
    return _ldst1_post_imm(0x4C407000, rt, rn)


def st1_4s_post_imm(rt, rn):
    return _ldst1_post_imm(0x4C007800, rt, rn)


def ld1_2s_post_imm(rt, rn):
    return _ldst1_post_imm(0x0C407800, rt, rn)


def st1_2s_post_imm(rt, rn):
    return _ldst1_post_imm(0x0C007800, rt, rn)


def ld1_1d_post_x(rt, rn, rm):
    if rm > 31 or rt > 31 or rn > 31:
        return None
    return le(0x0C407C00 | 0x800000 | (rm << 16) | (rn << 5) | rt)


def ld1r_16b_post_imm(rt, rn):
    return _ldst1_post_imm(0x4DC0C000, rt, rn)


def ld1r_4s_post_imm(rt, rn):
    return _ldst1_post_imm(0x4DC0C800, rt, rn)


def ld1r_2d_post_x(rt, rn, rm):
    if rm > 31 or rt > 31 or rn > 31:
        return None
    return le(0x4DC0CC00 | 0x800000 | (rm << 16) | (rn << 5) | rt)


def _lane_post(load, base, span, lane, rt, rn, size_imm):
    if rt > 30 or rn > 31 or lane >= (1 << (span + 1)):
        return None
    top = 0x40000000 if lane >= (1 << span) else 0
    low = (lane & ((1 << span) - 1)) << (13 - span)
    return le(base | top | low | (0x1F << 16) | (rn << 5) | rt)


def ld1_lane_b_post_imm(rt, rn, lane):
    return _lane_post(1, 0x0DC00000, 3, lane, rt, rn, 1)


def st1_lane_b_post_imm(rt, rn, lane):
    return _lane_post(0, 0x0D800000, 3, lane, rt, rn, 1)


def ld1_lane_h_post_imm(rt, rn, lane):
    return _lane_post(1, 0x0DC04000, 2, lane, rt, rn, 2)


def st1_lane_d_post_imm(rt, rn, lane):
    return _lane_post(0, 0x0D808400, 0, lane, rt, rn, 8)


def ldnp_2d(rt, rt2, rn):
    return le(0x6C400000 | (rt2 << 10) | (rn << 5) | rt) if reg(rt, rt2, rn) else None


def ldnp_2q(rt, rt2, rn):
    return le(0xAC400000 | (rt2 << 10) | (rn << 5) | rt) if reg(rt, rt2, rn) else None


def stnp_2s(rt, rt2, rn):
    return le(0x2C000000 | (rt2 << 10) | (rn << 5) | rt) if reg(rt, rt2, rn) else None


def stnp_2d(rt, rt2, rn):
    return le(0x6C000000 | (rt2 << 10) | (rn << 5) | rt) if reg(rt, rt2, rn) else None


def ld2_16b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return _ldst1(0x4C408000, rt, rn)


def st2_16b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return _ldst1(0x4C008000, rt, rn)


def mla_16b(rd, rn, rm):
    return _vec3(0x4E209400, rd, rn, rm)


def mls_8h(rd, rn, rm):
    return _vec3(0x6E609400, rd, rn, rm)


def fmax_4s(rd, rn, rm):
    return _vec3(0x4E20F400, rd, rn, rm)


def fmin_2d(rd, rn, rm):
    return _vec3(0x4EE0F400, rd, rn, rm)


def fmaxnm_4s(rd, rn, rm):
    return _vec3(0x4E20C400, rd, rn, rm)


def fcmeq_4s(rd, rn, rm):
    return _vec3(0x4E20E400, rd, rn, rm)


def fcmge_4s(rd, rn, rm):
    return _vec3(0x6E20E400, rd, rn, rm)


def fcmgt_4s(rd, rn, rm):
    return _vec3(0x6EA0E400, rd, rn, rm)


def fcmle_4s_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA0D800 | (rn << 5) | rd)


def fcmlt_4s_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA0E800 | (rn << 5) | rd)


def cmge_16b(rd, rn, rm):
    return _vec3(0x4E623C00, rd, rn, rm)


def cmgt_8h(rd, rn, rm):
    return _vec3(0x4E603400, rd, rn, rm)


def cmeq_4s(rd, rn, rm):
    return _vec3(0x6EA08C00, rd, rn, rm)


def cmtst_16b(rd, rn, rm):
    return _vec3(0x6E628C00, rd, rn, rm)


def sqdmulh_4s(rd, rn, rm):
    return _vec3(0x4EA0B400, rd, rn, rm)


def sqdmull_4s_h(rd, rn, rm):
    return _vec3(0x0E60D000, rd, rn, rm)


def sqdmull2_4s_h(rd, rn, rm):
    return _vec3(0x4E60D000, rd, rn, rm)


def smlal_4s_h(rd, rn, rm):
    return _vec3(0x0E608000, rd, rn, rm)


def umlal_4s_h(rd, rn, rm):
    return _vec3(0x2E608000, rd, rn, rm)


def pmul_16b(rd, rn, rm):
    return _vec3(0x6E209C00, rd, rn, rm)


def sqxtn_8b_h(rd, rn):
    return _fconv(0x0E214800, 0x0E214800, True, rd, rn)


def sqxtn2_16b_h(rd, rn):
    return _fconv(0x4E214800, 0x4E214800, True, rd, rn)


def umull_8h_b(rd, rn, rm):
    return _vec3(0x2E20C000, rd, rn, rm)


def sqadd_4s(rd, rn, rm):
    return _vec3(0x4EA00C00, rd, rn, rm)


def faddp_4s(rd, rn, rm):
    return _vec3(0x6E20D400, rd, rn, rm)


def fmaxp_4s(rd, rn, rm):
    return _vec3(0x6E20F400, rd, rn, rm)


def smaxp_16b(rd, rn, rm):
    return _vec3(0x4E20A400, rd, rn, rm)


def sminp_4s(rd, rn, rm):
    return _vec3(0x4EA0AC00, rd, rn, rm)


def uminp_8h(rd, rn, rm):
    return _vec3(0x6E60AC00, rd, rn, rm)


def smax_4s(rd, rn, rm):
    return _vec3(0x4EA06400, rd, rn, rm)


def umin_16b(rd, rn, rm):
    return _vec3(0x6E206C00, rd, rn, rm)


def sabd_8h(rd, rn, rm):
    return _vec3(0x4E607400, rd, rn, rm)


def uabd_16b(rd, rn, rm):
    return _vec3(0x6E207400, rd, rn, rm)


def _narrow_shift(q, u, immhs, op, rd, rn):
    if rd > 31 or rn > 31 or immhs > 63:
        return None
    return le((q << 30) | (u << 29) | 0x0F000000 | (immhs << 16) | (op << 10) | (rn << 5) | rd)


def sqshrun_8b_h(rd, rn, shift):
    if shift == 0 or shift > 15:
        return None
    return _narrow_shift(0, 1, 16 - shift, 0b100001, rd, rn)


def sqrshrun_8b_h(rd, rn, shift):
    if shift == 0 or shift > 15:
        return None
    return _narrow_shift(0, 1, 16 - shift, 0b100011, rd, rn)


def sqshrn_8b_h(rd, rn, shift):
    if shift == 0 or shift > 15:
        return None
    return _narrow_shift(0, 0, 16 - shift, 0b100101, rd, rn)


def uqxtn_8b_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E000000 | (0b100001 << 16) | (0b010010 << 10) | (rn << 5) | rd)


def shrn_8b_h(rd, rn, shift):
    if shift == 0 or shift > 15:
        return None
    return _narrow_shift(0, 0, 16 - shift, 0b100001, rd, rn)


def rshrn_8b_h(rd, rn, shift):
    if shift == 0 or shift > 15:
        return None
    return _narrow_shift(0, 0, 16 - shift, 0b100011, rd, rn)


def sqshrun2_16b_h(rd, rn, shift):
    if shift == 0 or shift > 15:
        return None
    return _narrow_shift(1, 1, 16 - shift, 0b100001, rd, rn)


def saddlp_4h_b(rd, rn):
    return _fconv(0x0E202800, 0x0E202800, True, rd, rn)


def uaddlp_4s_h(rd, rn):
    return _fconv(0x6E602800, 0x6E602800, True, rd, rn)


def sadalp_4s_h(rd, rn):
    return _fconv(0x4E606800, 0x4E606800, True, rd, rn)


def suqadd_8h(rd, rn):
    return _fconv(0x4E603800, 0x4E603800, True, rd, rn)


def usqadd_8h(rd, rn):
    return _fconv(0x6E603800, 0x6E603800, True, rd, rn)


def sqabs_8h(rd, rn):
    return _fconv(0x4E607800, 0x4E607800, True, rd, rn)


def sqneg_8h(rd, rn):
    return _fconv(0x6E607800, 0x6E607800, True, rd, rn)


def cls_4s(rd, rn, rm=0):
    return _vec3(0x4EA04800, rd, rn, rm)


def clz_16b(rd, rn, rm=0):
    return _vec3(0x6E204800, rd, rn, rm)


def rbit_16b(rd, rn, rm=0):
    return _vec3(0x6E605800, rd, rn, rm)


def rev16_16b(rd, rn, rm=0):
    return _vec3(0x4E201800, rd, rn, rm)


def cnt_16b(rd, rn, rm=0):
    return _vec3(0x4E205800, rd, rn, rm)


def cmhs_16b(rd, rn, rm):
    return _vec3(0x6E203C00, rd, rn, rm)


def cmhi_4s(rd, rn, rm):
    return _vec3(0x6EA03400, rd, rn, rm)


def cmle_8h_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E609800 | (rn << 5) | rd)


def cmlt_16b_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E20A800 | (rn << 5) | rd)


def fcmeq_2d(rd, rn, rm):
    return _vec3(0x4E60E400, rd, rn, rm)


def fcmge_2d_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE0C800 | (rn << 5) | rd)


def abs_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E20B800 | (rn << 5) | rd)


def neg_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E60B800 | (rn << 5) | rd)




def faddp_s(rd, rn):
    return _fconv(0x7E30D800, 0x7E30D800, False, rd, rn)

def faddp_d(rd, rn):
    return _fconv(0x7E70D800, 0x7E70D800, False, rd, rn)

def fmaxp_s(rd, rn):
    return _fconv(0x7E30F800, 0x7E30F800, False, rd, rn)

def fmaxp_d(rd, rn):
    return _fconv(0x7E70F800, 0x7E70F800, False, rd, rn)

def fminp_s(rd, rn):
    return _fconv(0x7EB0F800, 0x7EB0F800, False, rd, rn)

def fminp_d(rd, rn):
    return _fconv(0x7EF0F800, 0x7EF0F800, False, rd, rn)

def fmaxnmp_s(rd, rn):
    return _fconv(0x7E30C800, 0x7E30C800, False, rd, rn)

def fmaxnmp_d(rd, rn):
    return _fconv(0x7E70C800, 0x7E70C800, False, rd, rn)

def fminnmp_s(rd, rn):
    return _fconv(0x7EB0C800, 0x7EB0C800, False, rd, rn)

def fminnmp_d(rd, rn):
    return _fconv(0x7EF0C800, 0x7EF0C800, False, rd, rn)

def ext_8b(rd, rn, rm, index):
    if rd > 31 or rn > 31 or rm > 31 or index > 7:
        return None
    return le(0x2E002000 | (index << 11) | (rm << 16) | (rn << 5) | rd)



def frecpe_2s(rd, rn):
    return _fconv(0x0EA1D820, 0x0EA1D820, False, rd, rn)

def frecpe_d(rd, rn):
    return _fconv(0x5EE1D820, 0x5EE1D820, False, rd, rn)

def frsqrte_2s(rd, rn):
    return _fconv(0x2EA1D820, 0x2EA1D820, False, rd, rn)

def frsqrte_s(rd, rn):
    return _fconv(0x7EA1D820, 0x7EA1D820, False, rd, rn)

def frsqrte_d(rd, rn):
    return _fconv(0x7EE1D820, 0x7EE1D820, False, rd, rn)

def frecpx_s(rd, rn):
    return _fconv(0x5EA1F820, 0x5EA1F820, False, rd, rn)

def fcvtxn_s(rd, rn):
    return _fconv(0x7E616820, 0x7E616820, False, rd, rn)

def fcvtxn2_4s(rd, rn):
    return _fconv(0x6E616820, 0x6E616820, False, rd, rn)



def sqrdmlah_4s(rd, rn, rm):
    return _vec3(0x6E808400, rd, rn, rm)

def sqrdmlah_8h(rd, rn, rm):
    return _vec3(0x6E408400, rd, rn, rm)

def sqrdmlah_2s(rd, rn, rm):
    return _vec3(0x2E808400, rd, rn, rm)

def fadd_8h(rd, rn, rm):
    return _vec3(0x4E401400, rd, rn, rm)


def fsub_8h(rd, rn, rm):
    return _vec3(0x4EC01400, rd, rn, rm)


def fmul_8h(rd, rn, rm):
    return _vec3(0x6E401C00, rd, rn, rm)


def fmla_8h(rd, rn, rm):
    return _vec3(0x4E400C00, rd, rn, rm)


def fmls_8h(rd, rn, rm):
    return _vec3(0x4EC00C00, rd, rn, rm)


def frintn_8h(rd, rn):
    return _fconv(0x4E798800, 0x4E798800, True, rd, rn)


def frintp_8h(rd, rn):
    return _fconv(0x4EF98800, 0x4EF98800, True, rd, rn)


def frintm_8h(rd, rn):
    return _fconv(0x4E799800, 0x4E799800, True, rd, rn)


def fmax_8h(rd, rn, rm):
    return _vec3(0x4E403400, rd, rn, rm)


def fmin_8h(rd, rn, rm):
    return _vec3(0x4EC03400, rd, rn, rm)


def fmaxnm_8h(rd, rn, rm):
    return _vec3(0x4E400400, rd, rn, rm)


def fminnm_8h(rd, rn, rm):
    return _vec3(0x4EC00400, rd, rn, rm)


def fdiv_8h(rd, rn, rm):
    return _vec3(0x6E403C00, rd, rn, rm)


def fabs_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EF8F800 | (rn << 5) | rd)


def fneg_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EF8F800 | (rn << 5) | rd)


def fsqrt_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EF9F800 | (rn << 5) | rd)


def fcmp_h(rn, rm):
    if rn > 31 or rm > 31:
        return None
    return le(0x1EE12000 | (rm << 16) | (rn << 5))


def fcmp_h_zero(rn):
    if rn > 31:
        return None
    return le(0x1EE02008 | (rn << 5))


def crc32b_w(rd, rn, rm):
    return le(0x1AC24000 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def crc32h_w(rd, rn, rm):
    return le(0x1AC24400 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def crc32w_w(rd, rn, rm):
    return le(0x1AC24800 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def crc32x_x(rd, rn, rm):
    return le(0x9AC24C00 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def frint32z_4s(rd, rn):
    return le(0x4E21E800 | (rn << 5) | rd) if reg(rd, rn) else None


def frint32x_4s(rd, rn):
    return le(0x6E21E800 | (rn << 5) | rd) if reg(rd, rn) else None


def frint64z_4s(rd, rn):
    return le(0x4E21F800 | (rn << 5) | rd) if reg(rd, rn) else None


def frint64z_2d(rd, rn):
    return le(0x4E61F800 | (rn << 5) | rd) if reg(rd, rn) else None


def sqrdmlah_s(rd, rn, rm):
    return le(0x7E808400 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def sqrdmlsh_s(rd, rn, rm):
    return le(0x7E808C00 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def sdot_2s(rd, rn, rm):
    return le(0x0E809400 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def sdot_4s(rd, rn, rm):
    return le(0x4E809400 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def udot_2s(rd, rn, rm):
    return le(0x2E809400 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def udot_4s(rd, rn, rm):
    return le(0x6E809400 | (rm << 16) | (rn << 5) | rd) if reg(rd, rn, rm) else None


def fcmla_4s(rd, rn, rm, rot):
    if not reg(rd, rn, rm) or rot % 90 != 0 or rot > 270:
        return None
    return le(0x6E82C400 | ((rot // 90) << 11) | (rm << 16) | (rn << 5) | rd)


def fcmla_8h(rd, rn, rm, rot):
    if not reg(rd, rn, rm) or rot % 90 != 0 or rot > 270:
        return None
    return le(0x6E42C400 | ((rot // 90) << 11) | (rm << 16) | (rn << 5) | rd)


def fcmla_2s(rd, rn, rm, rot):
    if not reg(rd, rn, rm) or rot % 90 != 0 or rot > 270:
        return None
    return le(0x2E82C400 | ((rot // 90) << 11) | (rm << 16) | (rn << 5) | rd)


def fcadd_4s(rd, rn, rm, rot):
    if not reg(rd, rn, rm) or rot not in (90, 270):
        return None
    return le(0x6E82E400 | (0x1000 if rot == 270 else 0) | (rm << 16) | (rn << 5) | rd)


def fcadd_8h(rd, rn, rm, rot):
    if not reg(rd, rn, rm) or rot not in (90, 270):
        return None
    return le(0x6E42E400 | (0x1000 if rot == 270 else 0) | (rm << 16) | (rn << 5) | rd)


def fcadd_2s(rd, rn, rm, rot):
    if not reg(rd, rn, rm) or rot not in (90, 270):
        return None
    return le(0x2E82E400 | (0x1000 if rot == 270 else 0) | (rm << 16) | (rn << 5) | rd)


def sqrdmlsh_4s(rd, rn, rm):
    return _vec3(0x6E808C00, rd, rn, rm)

def sqrdmlsh_8h(rd, rn, rm):
    return _vec3(0x6E408C00, rd, rn, rm)

def sqrdmlsh_2s(rd, rn, rm):
    return _vec3(0x2E808C00, rd, rn, rm)

def sqrdmlah_4s_elt(rd, rn, rm, lane):
    return _byelt(0x6F80D000, rd, rn, rm, lane)

def sqrdmlsh_4s_elt(rd, rn, rm, lane):
    return _byelt(0x6F80F000, rd, rn, rm, lane)

def sqrdmlah_8h_elt(rd, rn, rm, lane):
    return _byelt8h(0x6F40D000, rd, rn, rm, lane)

def sqrdmlsh_8h_elt(rd, rn, rm, lane):
    return _byelt8h(0x6F40F000, rd, rn, rm, lane)

def _sha1q(base, rd, rn, rm):
    if rd > 31 or rn > 31 or rm > 31:
        return None
    return le(base | (rm << 16) | (rn << 5) | rd)

def sha1su1_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x5E281800 | (rn << 5) | rd)

def sha1c_4s(rd, rn, rm):
    return _sha1q(0x5E000000, rd, rn, rm)

def sha1p_4s(rd, rn, rm):
    return _sha1q(0x5E001000, rd, rn, rm)

def sha1m_4s(rd, rn, rm):
    return _sha1q(0x5E002000, rd, rn, rm)

def aesimc_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E287800 | (rn << 5) | rd)

BIC_4h = 0x2f009400
BIC_8h = 0x6f009400
BIC_2s = [0x2f001400, 0x2f003400, 0x2f005400, 0x2f007400]
BIC_4s = [0x6f001400, 0x6f003400, 0x6f005400, 0x6f007400]
ORR_4h = 0xf009400
ORR_8h = 0x4f009400
ORR_2s = [0xf001400, 0xf003400, 0xf005400, 0xf007400]
ORR_4s = [0x4f001400, 0x4f003400, 0x4f005400, 0x4f007400]

def bic_imm_4h(rd, imm8):
    if rd > 31:
        return None
    return le(BIC_4h | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)

def bic_imm_8h(rd, imm8):
    if rd > 31:
        return None
    return le(BIC_8h | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)

def bic_imm_2s(rd, imm8, shift):
    if rd > 31 or imm8 > 0xFF or shift % 8 != 0 or shift > 24:
        return None
    return le(BIC_2s[shift // 8] | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)

def bic_imm_4s(rd, imm8, shift):
    if rd > 31 or imm8 > 0xFF or shift % 8 != 0 or shift > 24:
        return None
    return le(BIC_4s[shift // 8] | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)

def orr_imm_4h(rd, imm8):
    if rd > 31:
        return None
    return le(ORR_4h | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)

def orr_imm_8h(rd, imm8):
    if rd > 31:
        return None
    return le(ORR_8h | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)

def orr_imm_2s(rd, imm8, shift):
    if rd > 31 or imm8 > 0xFF or shift % 8 != 0 or shift > 24:
        return None
    return le(ORR_2s[shift // 8] | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)

def orr_imm_4s(rd, imm8, shift):
    if rd > 31 or imm8 > 0xFF or shift % 8 != 0 or shift > 24:
        return None
    return le(ORR_4s[shift // 8] | (imm8 >> 5) << 16 | (imm8 & 0x1F) << 5 | rd)



def sqneg_16b(rd, rn):
    return _fconv(0x6E207800, 0x6E207800, True, rd, rn)

def sqneg_2s(rd, rn):
    return _fconv(0x2EA07800, 0x2EA07800, True, rd, rn)

def sqxtun_2s_d(rd, rn):
    return _fconv(0x2EA12800, 0x2EA12800, True, rd, rn)

def sqxtun2_4s_d(rd, rn):
    return _fconv(0x6EA12800, 0x6EA12800, True, rd, rn)

def uqxtn2_8h_s(rd, rn):
    return _fconv(0x6E614800, 0x6E614800, True, rd, rn)

def sqxtn_d_s(rd, rn):
    return _fconv(0x5EA14800, 0x5EA14800, True, rd, rn)

def _fccmp(base, rn, rm, nzcv, cond):
    if rn > 31 or rm > 31 or nzcv > 15 or cond > 15:
        return None
    return le(base | (rm << 16) | (cond << 12) | (rn << 5) | nzcv)


def fcmpe_s(rn, rm):
    return _fcmp(0x1E602010, 0x1E202010, False, rn, rm)


def fcmpe_d(rn, rm):
    return _fcmp(0x1E602010, 0x1E602010, True, rn, rm)


def fcmpe_s_zero(rn):
    if rn > 31:
        return None
    return le(0x1E202018 | (rn << 5))


def fcmpe_d_zero(rn):
    if rn > 31:
        return None
    return le(0x1E602018 | (rn << 5))


def fcsel_s(rd, rn, rm, cond):
    if rd > 31 or rn > 31 or rm > 31 or cond > 15:
        return None
    return le(0x1E200C00 | (rm << 16) | (cond << 12) | (rn << 5) | rd)


def fccmp_s(rn, rm, nzcv, cond):
    return _fccmp(0x1E200400, rn, rm, nzcv, cond)


def fccmpe_s(rn, rm, nzcv, cond):
    return _fccmp(0x1E200410, rn, rm, nzcv, cond)


def fccmp_d(rn, rm, nzcv, cond):
    return _fccmp(0x1E600400, rn, rm, nzcv, cond)


def fccmpe_d(rn, rm, nzcv, cond):
    return _fccmp(0x1E600410, rn, rm, nzcv, cond)

def _ccw(base, rn, rm, nzcv, cond):
    if rn > 31 or rm > 31 or nzcv > 15 or cond > 15:
        return None
    return le(base | (rm << 16) | (cond << 12) | (rn << 5) | nzcv)


def _ccw_imm(base, rn, imm5, nzcv, cond):
    if rn > 31 or imm5 > 31 or nzcv > 15 or cond > 15:
        return None
    return le(base | (imm5 << 16) | (cond << 12) | (rn << 5) | nzcv)


def ccmp_w(rn, rm, nzcv, cond):
    return _ccw(0x7A400000, rn, rm, nzcv, cond)


def ccmp_w_imm(rn, imm5, nzcv, cond):
    return _ccw_imm(0x7A400800, rn, imm5, nzcv, cond)


def ccmn_x(rn, rm, nzcv, cond):
    return _ccw(0xBA400000, rn, rm, nzcv, cond)


def ccmn_x_imm(rn, imm5, nzcv, cond):
    return _ccw_imm(0xBA400800, rn, imm5, nzcv, cond)


def ccmn_w(rn, rm, nzcv, cond):
    return _ccw(0x3A400000, rn, rm, nzcv, cond)


def ccmn_w_imm(rn, imm5, nzcv, cond):
    return _ccw_imm(0x3A400800, rn, imm5, nzcv, cond)


def fabd_2s(rd, rn, rm):
    return _vec3(0x2EA2D400, rd, rn, rm)


def fabd_2d(rd, rn, rm):
    return _vec3(0x6EE2D400, rd, rn, rm)



def fmax_s(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E204800, 0x1E204800, True, rd, rn, rm)

def fmax_d(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E604800, 0x1E604800, True, rd, rn, rm)

def fmin_s(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E205800, 0x1E205800, True, rd, rn, rm)

def fmin_d(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E605800, 0x1E605800, True, rd, rn, rm)

def fmaxnm_s(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E206800, 0x1E206800, True, rd, rn, rm)

def fmaxnm_d(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E606800, 0x1E606800, True, rd, rn, rm)

def fminnm_s(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E207800, 0x1E207800, True, rd, rn, rm)

def fminnm_d(rd: u8, rn: u8, rm: u8):
    return _fp2(0x1E607800, 0x1E607800, True, rd, rn, rm)

def fmax_2s(rd: u8, rn: u8, rm: u8):
    return _vec3(0x0E20F400, rd, rn, rm)

def fmin_2s(rd: u8, rn: u8, rm: u8):
    return _vec3(0x0EA0F400, rd, rn, rm)

def fmaxnm_2s(rd: u8, rn: u8, rm: u8):
    return _vec3(0x0E20C400, rd, rn, rm)

def fminnm_2s(rd: u8, rn: u8, rm: u8):
    return _vec3(0x0EA0C400, rd, rn, rm)

def sdiv_w(rd: u8, rn: u8, rm: u8):
    return _3r(0x1AC00C00, rd, rn, rm)

def udiv_w(rd: u8, rn: u8, rm: u8):
    return _3r(0x1AC00800, rd, rn, rm)



def smax_8h(rd, rn, rm):
    return _vec3(0x4E606400, rd, rn, rm)


def umin_8h(rd, rn, rm):
    return _vec3(0x6E606C00, rd, rn, rm)



def urecpe_4s(rd, rn):
    return _fconv(0x4EA1C800, 0x4EA1C800, True, rd, rn)

def urecpe_2s(rd, rn):
    return _fconv(0x0EA1C800, 0x0EA1C800, True, rd, rn)

def ursqrte_4s(rd, rn):
    return _fconv(0x6EA1C800, 0x6EA1C800, True, rd, rn)

def ursqrte_2s(rd, rn):
    return _fconv(0x2EA1C800, 0x2EA1C800, True, rd, rn)



def smnegl_x(rd, rn, rm):
    return _lmul(0x9B20FC00, rd, rn, rm, 31)

def umnegl_x(rd, rn, rm):
    return _lmul(0x9BA0FC00, rd, rn, rm, 31)

def mneg_w(rd, rn, rm):
    return _3r(0x1B00FC00, rd, rn, rm)

def mul_w(rd, rn, rm):
    return _3r(0x1B007C00, rd, rn, rm)



def addhn_2s(rd, rn, rm):
    return _vec3(0x0EA04000, rd, rn, rm)

def addhn2_4s(rd, rn, rm):
    return _vec3(0x4EA04000, rd, rn, rm)

def subhn_4h(rd, rn, rm):
    return _vec3(0x0E606000, rd, rn, rm)

def subhn2_8h_s(rd, rn, rm):
    return _vec3(0x4E606000, rd, rn, rm)

def subhn_2s(rd, rn, rm):
    return _vec3(0x0EA06000, rd, rn, rm)

def raddhn_2s(rd, rn, rm):
    return _vec3(0x2EA04000, rd, rn, rm)

def raddhn2_4s(rd, rn, rm):
    return _vec3(0x6EA04000, rd, rn, rm)

def rsubhn_2s(rd, rn, rm):
    return _vec3(0x2EA06000, rd, rn, rm)

def rsubhn2_4s(rd, rn, rm):
    return _vec3(0x6EA06000, rd, rn, rm)



def uaddl_8h_b(rd, rn, rm):
    return _vec3(0x2E200000, rd, rn, rm)

def uaddl2_8h_b(rd, rn, rm):
    return _vec3(0x6E200000, rd, rn, rm)

def uaddl_4s_h(rd, rn, rm):
    return _vec3(0x2E600000, rd, rn, rm)

def ssubl_4s_h(rd, rn, rm):
    return _vec3(0x0E622000, rd, rn, rm)

def usubl_8h_b(rd, rn, rm):
    return _vec3(0x2E222000, rd, rn, rm)

def usubl_4s_h(rd, rn, rm):
    return _vec3(0x2E622000, rd, rn, rm)

def usubl2_8h_b(rd, rn, rm):
    return _vec3(0x6E222000, rd, rn, rm)

def _shreg_d(base, rd, rn, rm):
    if rd > 31 or rn > 31 or rm > 31:
        return None
    return le(base | (rm << 16) | (rn << 5) | rd)


def _shimm_d(base, rd, rn, imm6):
    if rd > 31 or rn > 31 or imm6 > 63:
        return None
    return le(base | (imm6 << 16) | (rn << 5) | rd)

def sshl_d(rd, rn, rm):
    return _shreg_d(0x5EE04400, rd, rn, rm)

def ushl_d(rd, rn, rm):
    return _shreg_d(0x7EE04400, rd, rn, rm)

def sqshl_d(rd, rn, rm):
    return _shreg_d(0x5EE04C00, rd, rn, rm)

def uqshl_d(rd, rn, rm):
    return _shreg_d(0x7EE04C00, rd, rn, rm)

def sshr_d(rd, rn, shift):
    return _shimm_d(0x5F400400, rd, rn, 64 - shift)

def ushr_d(rd, rn, shift):
    return _shimm_d(0x7F400400, rd, rn, 64 - shift)

def srshr_d(rd, rn, shift):
    return _shimm_d(0x5F402400, rd, rn, 64 - shift)

def urshr_d(rd, rn, shift):
    return _shimm_d(0x7F402400, rd, rn, 64 - shift)

def sqshlu_d(rd, rn, shift):
    return _shimm_d(0x7F406400, rd, rn, shift)

def sri_d(rd, rn, shift):
    return _shimm_d(0x7F404400, rd, rn, 64 - shift)

def sli_d(rd, rn, shift):
    return _shimm_d(0x7F405400, rd, rn, shift)



def fdiv_2s(rd, rn, rm):
    return _vec3(0x2E20FC00, rd, rn, rm)


def fdiv_2d(rd, rn, rm):
    return _vec3(0x6E60FC00, rd, rn, rm)


def fsqrt_2s(rd, rn):
    return _fconv(0x2EA1F800, 0x2EA1F800, True, rd, rn)



def sqneg_d(rd, rn):
    return _fconv(0x7EE07800, 0x7EE07800, True, rd, rn)


def sqabs_d(rd, rn):
    return _fconv(0x5EE07800, 0x5EE07800, True, rd, rn)



def fcvtms_x_s(rd, rn):
    return _fconv(0x9E300000, 0x9E300000, False, rd, rn)

def fcvtns_x_s(rd, rn):
    return _fconv(0x9E200000, 0x9E200000, False, rd, rn)

def fcvtmu_x_s(rd, rn):
    return _fconv(0x9E310000, 0x9E310000, False, rd, rn)

def fcvtnu_x_s(rd, rn):
    return _fconv(0x9E210000, 0x9E210000, False, rd, rn)

def fcvtps_x_s(rd, rn):
    return _fconv(0x9E280000, 0x9E280000, False, rd, rn)

def fcvtas_x_s(rd, rn):
    return _fconv(0x9E240000, 0x9E240000, False, rd, rn)

def fcvtau_x_s(rd, rn):
    return _fconv(0x9E250000, 0x9E250000, False, rd, rn)

def fcvtns_x_d(rd, rn):
    return _fconv(0x9E600000, 0x9E600000, True, rd, rn)

def fcvtnu_x_d(rd, rn):
    return _fconv(0x9E610000, 0x9E610000, True, rd, rn)

def fcvtpu_x_d(rd, rn):
    return _fconv(0x9E690000, 0x9E690000, True, rd, rn)

def scvtf_s_w(rd, rn):
    return _fconv(0x9E220000, 0x1E220000, False, rd, rn)

def ucvtf_s_w(rd, rn):
    return _fconv(0x9E230000, 0x1E230000, False, rd, rn)



def fmla_2s(rd, rn, rm):
    return _vec3(0x0E20CC00, rd, rn, rm)

def fmls_2s(rd, rn, rm):
    return _vec3(0x0EA0CC00, rd, rn, rm)

def fmls_2d(rd, rn, rm):
    return _vec3(0x4EE0CC00, rd, rn, rm)

def fadd_2s(rd, rn, rm):
    return _vec3(0x0E20D400, rd, rn, rm)

def fsub_2s(rd, rn, rm):
    return _vec3(0x0EA0D400, rd, rn, rm)

def fmulx_2s(rd, rn, rm):
    return _vec3(0x0E20DC00, rd, rn, rm)



def fcmeq_2s(rd, rn, rm):
    return _vec3(0x0E20E400, rd, rn, rm)

def fcmge_2s(rd, rn, rm):
    return _vec3(0x2E20E400, rd, rn, rm)

def fcmgt_2s(rd, rn, rm):
    return _vec3(0x2EA0E400, rd, rn, rm)

def fcmeq_2s_zero(rd, rn):
    return _fconv(0x0EA0D800, 0x0EA0D800, True, rd, rn)

def fcmlt_2s_zero(rd, rn):
    return _fconv(0x0EA0E800, 0x0EA0E800, True, rd, rn)

def fcmle_2s_zero(rd, rn):
    return _fconv(0x2EA0D800, 0x2EA0D800, True, rd, rn)

def fcmge_2s_zero(rd, rn):
    return _fconv(0x2EA0C800, 0x2EA0C800, True, rd, rn)

def fcmgt_2s_zero(rd, rn):
    return _fconv(0x0EA0C800, 0x0EA0C800, True, rd, rn)

def fcmeq_2d_zero(rd, rn):
    return _fconv(0x4EE0D800, 0x4EE0D800, True, rd, rn)



def smaxv_h_4h(rd, rn):
    return _fconv(0x0E70A800, 0x0E70A800, True, rd, rn)

def umaxv_h_4h(rd, rn):
    return _fconv(0x2E70A800, 0x2E70A800, True, rd, rn)

def sminv_h_4h(rd, rn):
    return _fconv(0x0E71A800, 0x0E71A800, True, rd, rn)

def uminv_h_4h(rd, rn):
    return _fconv(0x2E71A800, 0x2E71A800, True, rd, rn)



def sqshrn2_16b_h(rd, rn, shift):
    return _shacc2(0x4F009400, 0x08, rd, rn, shift)






def cmgt_4s_zero(rd, rn):
    return _fconv(0x4EA08800, 0x4EA08800, True, rd, rn)

def cmge_4s_zero(rd, rn):
    return _fconv(0x6EA08800, 0x6EA08800, True, rd, rn)

def cmeq_8h_zero(rd, rn):
    return _fconv(0x4E609800, 0x4E609800, True, rd, rn)

def cmgt_8h_zero(rd, rn):
    return _fconv(0x4E608800, 0x4E608800, True, rd, rn)

def cmge_8h_zero(rd, rn):
    return _fconv(0x6E608800, 0x6E608800, True, rd, rn)

def cmeq_16b_zero(rd, rn):
    return _fconv(0x4E209800, 0x4E209800, True, rd, rn)

def cmgt_16b_zero(rd, rn):
    return _fconv(0x4E208800, 0x4E208800, True, rd, rn)

def cmge_16b_zero(rd, rn):
    return _fconv(0x6E208800, 0x6E208800, True, rd, rn)

def cmgt_2s_zero(rd, rn):
    return _fconv(0x0EA08800, 0x0EA08800, True, rd, rn)

def cmge_2s_zero(rd, rn):
    return _fconv(0x2EA08800, 0x2EA08800, True, rd, rn)

def cmgt_2d_zero(rd, rn):
    return _fconv(0x4EE08800, 0x4EE08800, True, rd, rn)

def cmle_2d_zero(rd, rn):
    return _fconv(0x6EE09800, 0x6EE09800, True, rd, rn)

def cmge_2d_zero(rd, rn):
    return _fconv(0x6EE08800, 0x6EE08800, True, rd, rn)



def suqadd_b(rd, rn):
    return _fconv(0x5E203800, 0x5E203800, True, rd, rn)

def usqadd_b(rd, rn):
    return _fconv(0x7E203800, 0x7E203800, True, rd, rn)

def sqabs_b(rd, rn):
    return _fconv(0x5E207800, 0x5E207800, True, rd, rn)

def sqneg_b(rd, rn):
    return _fconv(0x7E207800, 0x7E207800, True, rd, rn)

def suqadd_h(rd, rn):
    return _fconv(0x5E603800, 0x5E603800, True, rd, rn)

def usqadd_h(rd, rn):
    return _fconv(0x7E603800, 0x7E603800, True, rd, rn)

def sqabs_h(rd, rn):
    return _fconv(0x5E607800, 0x5E607800, True, rd, rn)

def sqneg_h(rd, rn):
    return _fconv(0x7E607800, 0x7E607800, True, rd, rn)

def suqadd_s(rd, rn):
    return _fconv(0x5EA03800, 0x5EA03800, True, rd, rn)

def usqadd_s(rd, rn):
    return _fconv(0x7EA03800, 0x7EA03800, True, rd, rn)

def sqabs_s(rd, rn):
    return _fconv(0x5EA07800, 0x5EA07800, True, rd, rn)

def sqneg_s(rd, rn):
    return _fconv(0x7EA07800, 0x7EA07800, True, rd, rn)

def suqadd_d(rd, rn):
    return _fconv(0x5EE03800, 0x5EE03800, True, rd, rn)

def usqadd_d(rd, rn):
    return _fconv(0x7EE03800, 0x7EE03800, True, rd, rn)

def sqdmulh_s(rd, rn, rm):
    return _fp2(0x5EA0B400, 0x5EA0B400, True, rd, rn, rm)

def sqrdmulh_s(rd, rn, rm):
    return _fp2(0x7EA0B400, 0x7EA0B400, True, rd, rn, rm)

def sqdmull_d_s(rd, rn, rm):
    return _fp2(0x5EA0D000, 0x5EA0D000, True, rd, rn, rm)

def sqdmlal_d_s(rd, rn, rm):
    return _fp2(0x5EA09000, 0x5EA09000, True, rd, rn, rm)

def sqdmlsl_d_s(rd, rn, rm):
    return _fp2(0x5EA0B000, 0x5EA0B000, True, rd, rn, rm)



def tbl_8b_16b_1reg(rd, rn, rm):
    return _vec3(0xe000000, rd, rn, rm)


def tbl_8b_16b_2reg(rd, rn, rm):
    return _vec3(0xe002000, rd, rn, rm)


def tbl_8b_16b_3reg(rd, rn, rm):
    return _vec3(0xe004000, rd, rn, rm)


def tbl_8b_16b_4reg(rd, rn, rm):
    return _vec3(0xe006000, rd, rn, rm)


def tbx_8b_16b_1reg(rd, rn, rm):
    return _vec3(0xe001000, rd, rn, rm)


def tbx_8b_16b_2reg(rd, rn, rm):
    return _vec3(0xe003000, rd, rn, rm)


def tbx_8b_16b_3reg(rd, rn, rm):
    return _vec3(0xe005000, rd, rn, rm)


def tbx_8b_16b_4reg(rd, rn, rm):
    return _vec3(0xe007000, rd, rn, rm)



def dup_16b_w(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4e010c00 | (rn << 5) | rd)


def dup_8b_w(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0e010c00 | (rn << 5) | rd)


def dup_8h_w(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4e020c00 | (rn << 5) | rd)


def dup_4h_w(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0xe020c00 | (rn << 5) | rd)


def dup_2s_w(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0xe040c00 | (rn << 5) | rd)


def dup_2d_x(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4e080c00 | (rn << 5) | rd)

def ins_vv_1b(rd, rn, rdi, rni):
    return _ins_elt(1, rd, rn, rdi, rni)


def ins_vv_2h(rd, rn, rdi, rni):
    return _ins_elt(2, rd, rn, rdi, rni)



def addp_2d(rd, rn, rm):
    return _vec3(0x4EE2BC00, rd, rn, rm)


def addp_8h(rd, rn, rm):
    return _vec3(0x4E62BC00, rd, rn, rm)


def uaddlp_8h_16b(rd, rn):
    return le(0x6E202800 | (rn << 5) | rd)



def ld1r_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d40c400 | (rn << 5) | rt)


def ld1r_2s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0xd40c800 | (rn << 5) | rt)


def ld1r_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d40cc00 | (rn << 5) | rt)


def ld2r_16b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d60c000 | (rn << 5) | rt)


def ld2r_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d60c400 | (rn << 5) | rt)


def ld2r_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d60cc00 | (rn << 5) | rt)


def ld3r_16b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d40e000 | (rn << 5) | rt)


def ld3r_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d40e400 | (rn << 5) | rt)


def ld3r_4s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d40e800 | (rn << 5) | rt)


def ld3r_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d40ec00 | (rn << 5) | rt)


def ld4r_16b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d60e000 | (rn << 5) | rt)


def ld4r_8h(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d60e400 | (rn << 5) | rt)


def ld4r_4s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d60e800 | (rn << 5) | rt)


def ld4r_2d(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4d60ec00 | (rn << 5) | rt)



def ld2_8h(rt, rn):
    return _smult(0x4C408400, rt, rn)


def ld3_8b(rt, rn):
    return _smult(0x0C404000, rt, rn)


def ld3_16b(rt, rn):
    return _smult(0x4C404000, rt, rn)


def ld3_4h(rt, rn):
    return _smult(0x0C404400, rt, rn)


def ld3_8h(rt, rn):
    return _smult(0x4C404400, rt, rn)


def ld3_2s(rt, rn):
    return _smult(0x0C404800, rt, rn)


def ld3_4s(rt, rn):
    return _smult(0x4C404800, rt, rn)


def ld3_2d(rt, rn):
    return _smult(0x4C404C00, rt, rn)


def ld4_8b(rt, rn):
    return _smult(0x0C400000, rt, rn)


def ld4_16b(rt, rn):
    return _smult(0x4C400000, rt, rn)


def ld4_4h(rt, rn):
    return _smult(0x0C400400, rt, rn)


def ld4_8h(rt, rn):
    return _smult(0x4C400400, rt, rn)


def ld4_2s(rt, rn):
    return _smult(0x0C400800, rt, rn)


def ld4_4s(rt, rn):
    return _smult(0x4C400800, rt, rn)


def ld4_2d(rt, rn):
    return _smult(0x4C400C00, rt, rn)


def st1_8b(rt, rn):
    return _smult(0x0C007000, rt, rn)


def st1_8h(rt, rn):
    return _smult(0x4C007400, rt, rn)


def st1_2s(rt, rn):
    return _smult(0x0C007800, rt, rn)


def st1_2d(rt, rn):
    return _smult(0x4C007C00, rt, rn)


def st2_8h(rt, rn):
    return _smult(0x4C008400, rt, rn)



def fcvtxn_2s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E616800 | (rn << 5) | rd)


def fmul_4s_elt(rd, rn, rm, lane):
    return _byelt(0x4F809000, rd, rn, rm, lane)



def scvtf_v_2s(rd, rn):
    return _fconv(0x0E21D800, 0x0E21D800, True, rd, rn)


def ucvtf_v_2s(rd, rn):
    return _fconv(0x2E21D800, 0x2E21D800, True, rd, rn)



def fabd_4s(rd, rn, rm):
    return _vec3(0x6EA0D420, rd, rn, rm)


def fabs_2s(rd, rn):
    return _fconv(0x0EA0F820, 0x0EA0F820, True, rd, rn)


def fneg_2s(rd, rn):
    return _fconv(0x2EA0F820, 0x2EA0F820, True, rd, rn)



def _scn(base, dest_bits, rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > dest_bits:
        return None
    field = (dest_bits * 2) - shift
    return le(base | (field << 16) | (rn << 5) | rd)


def sqshrn_b(rd, rn, shift):
    return _scn(0x5f009400, 8, rd, rn, shift)

def sqshrn_h(rd, rn, shift):
    return _scn(0x5f009400, 16, rd, rn, shift)

def sqshrn_s(rd, rn, shift):
    return _scn(0x5f009400, 32, rd, rn, shift)

def sqshrun_b(rd, rn, shift):
    return _scn(0x7f008400, 8, rd, rn, shift)

def sqshrun_h(rd, rn, shift):
    return _scn(0x7f008400, 16, rd, rn, shift)

def sqshrun_s(rd, rn, shift):
    return _scn(0x7f008400, 32, rd, rn, shift)

def uqshrn_b(rd, rn, shift):
    return _scn(0x7f009400, 8, rd, rn, shift)

def uqshrn_h(rd, rn, shift):
    return _scn(0x7f009400, 16, rd, rn, shift)

def uqshrn_s(rd, rn, shift):
    return _scn(0x7f009400, 32, rd, rn, shift)

def uqrshrn_b(rd, rn, shift):
    return _scn(0x7f009c00, 8, rd, rn, shift)

def uqrshrn_h(rd, rn, shift):
    return _scn(0x7f009c00, 16, rd, rn, shift)

def uqrshrn_s(rd, rn, shift):
    return _scn(0x7f009c00, 32, rd, rn, shift)

def sqrshrn_b(rd, rn, shift):
    return _scn(0x5f009c00, 8, rd, rn, shift)

def sqrshrn_h(rd, rn, shift):
    return _scn(0x5f009c00, 16, rd, rn, shift)

def sqrshrn_s(rd, rn, shift):
    return _scn(0x5f009c00, 32, rd, rn, shift)

def sqrshrun_b(rd, rn, shift):
    return _scn(0x7f008c00, 8, rd, rn, shift)

def sqrshrun_h(rd, rn, shift):
    return _scn(0x7f008c00, 16, rd, rn, shift)

def sqrshrun_s(rd, rn, shift):
    return _scn(0x7f008c00, 32, rd, rn, shift)



def _ssd(base, rd, rn, field):
    if rd > 31 or rn > 31 or field == 0 or field > 127:
        return None
    return le(base | (field << 16) | (rn << 5) | rd)

def shl_d(rd, rn, shift):
    if shift > 63:
        return None
    return _ssd(0x5F005400, rd, rn, 64 + shift)

def ssra_d(rd, rn, shift):
    if shift == 0:
        return None
    return _ssd(0x5F401400, rd, rn, 128 - shift)

def usra_d(rd, rn, shift):
    if shift == 0:
        return None
    return _ssd(0x7F401400, rd, rn, 128 - shift)



def bsl_8b(rd, rn, rm):
    return _vec3(0x2E621C00, rd, rn, rm)


def bit_16b(rd, rn, rm):
    return _vec3(0x6EA21C00, rd, rn, rm)


def bit_8b(rd, rn, rm):
    return _vec3(0x2EA21C00, rd, rn, rm)


def bif_8b(rd, rn, rm):
    return _vec3(0x2EE21C00, rd, rn, rm)



def bti_c():
    return le(0xd503245f)


def bti_j():
    return le(0xd503249f)


def bti_jc():
    return le(0xd50324df)


def pacibsp():
    return le(0xd503237f)


def autibsp():
    return le(0xd50323ff)



def sqadd_b(rd, rn, rm):
    return _vec3(0x5e220c00, rd, rn, rm)


def sqadd_h(rd, rn, rm):
    return _vec3(0x5e620c00, rd, rn, rm)


def sqadd_s(rd, rn, rm):
    return _vec3(0x5ea20c00, rd, rn, rm)


def sqadd_d(rd, rn, rm):
    return _vec3(0x5ee20c00, rd, rn, rm)


def uqadd_b(rd, rn, rm):
    return _vec3(0x7e220c00, rd, rn, rm)


def uqadd_h(rd, rn, rm):
    return _vec3(0x7e620c00, rd, rn, rm)


def uqadd_s(rd, rn, rm):
    return _vec3(0x7ea20c00, rd, rn, rm)


def uqadd_d(rd, rn, rm):
    return _vec3(0x7ee20c00, rd, rn, rm)


def sqsub_b(rd, rn, rm):
    return _vec3(0x5e222c00, rd, rn, rm)


def sqsub_h(rd, rn, rm):
    return _vec3(0x5e622c00, rd, rn, rm)


def sqsub_s(rd, rn, rm):
    return _vec3(0x5ea22c00, rd, rn, rm)


def sqsub_d(rd, rn, rm):
    return _vec3(0x5ee22c00, rd, rn, rm)


def uqsub_b(rd, rn, rm):
    return _vec3(0x7e222c00, rd, rn, rm)


def uqsub_h(rd, rn, rm):
    return _vec3(0x7e622c00, rd, rn, rm)


def uqsub_s(rd, rn, rm):
    return _vec3(0x7ea22c00, rd, rn, rm)


def uqsub_d(rd, rn, rm):
    return _vec3(0x7ee22c00, rd, rn, rm)

def ext_16b(rd, rn, rm, index):
    if rd > 31 or rn > 31 or rm > 31 or index > 15:
        return None
    return le(0x6E002000 | (index << 11) | (rm << 16) | (rn << 5) | rd)


def scvtf_v_4s(rd, rn):
    return _fconv(0x4E21D800, 0x4E21D800, True, rd, rn)


def ucvtf_v_4s(rd, rn):
    return _fconv(0x6E21D800, 0x6E21D800, True, rd, rn)


def scvtf_v_2d(rd, rn):
    return _fconv(0x4E61D800, 0x4E61D800, True, rd, rn)


def fcvtzs_v_4s(rd, rn):
    return _fconv(0x4EA1B800, 0x4EA1B800, True, rd, rn)


def fcvtzu_v_4s(rd, rn):
    return _fconv(0x6EA1B800, 0x6EA1B800, True, rd, rn)


def fcvtzs_v_2d(rd, rn):
    return _fconv(0x4EE1B800, 0x4EE1B800, True, rd, rn)


def sqadd_4s(rd, rn, rm):
    return _vec3(0x4EA00C00, rd, rn, rm)


def uqsub_4s(rd, rn, rm):
    return _vec3(0x6EA02C00, rd, rn, rm)


def frintm_4s(rd, rn):
    return _fconv(0x4E219800, 0x4E219800, True, rd, rn)


def frintn_4s(rd, rn):
    return _fconv(0x4E218800, 0x4E218800, True, rd, rn)

def frintn_s(rd, rn):
    return _fconv(0x1E244020, 0x1E244020, False, rd, rn)

def frintn_d(rd, rn):
    return _fconv(0x1E644020, 0x1E644020, False, rd, rn)

def frintp_s(rd, rn):
    return _fconv(0x1E24C020, 0x1E24C020, False, rd, rn)

def frintp_d(rd, rn):
    return _fconv(0x1E64C020, 0x1E64C020, False, rd, rn)

def frintm_s(rd, rn):
    return _fconv(0x1E254020, 0x1E254020, False, rd, rn)

def frintm_d(rd, rn):
    return _fconv(0x1E654020, 0x1E654020, False, rd, rn)

def frintz_s(rd, rn):
    return _fconv(0x1E25C020, 0x1E25C020, False, rd, rn)

def frintz_d(rd, rn):
    return _fconv(0x1E65C020, 0x1E65C020, False, rd, rn)

def frinta_s(rd, rn):
    return _fconv(0x1E264020, 0x1E264020, False, rd, rn)

def frinta_d(rd, rn):
    return _fconv(0x1E664020, 0x1E664020, False, rd, rn)

def frintx_s(rd, rn):
    return _fconv(0x1E274020, 0x1E274020, False, rd, rn)

def frintx_d(rd, rn):
    return _fconv(0x1E674020, 0x1E674020, False, rd, rn)

def frinti_s(rd, rn):
    return _fconv(0x1E27C020, 0x1E27C020, False, rd, rn)

def frinti_d(rd, rn):
    return _fconv(0x1E67C020, 0x1E67C020, False, rd, rn)

def frintn_s(rd, rn):
    return _fconv(0x1E244020, 0x1E244020, False, rd, rn)

def frintn_d(rd, rn):
    return _fconv(0x1E644020, 0x1E644020, False, rd, rn)

def frintp_s(rd, rn):
    return _fconv(0x1E24C020, 0x1E24C020, False, rd, rn)

def frintp_d(rd, rn):
    return _fconv(0x1E64C020, 0x1E64C020, False, rd, rn)

def frintm_s(rd, rn):
    return _fconv(0x1E254020, 0x1E254020, False, rd, rn)

def frintm_d(rd, rn):
    return _fconv(0x1E654020, 0x1E654020, False, rd, rn)

def frintz_s(rd, rn):
    return _fconv(0x1E25C020, 0x1E25C020, False, rd, rn)

def frintz_d(rd, rn):
    return _fconv(0x1E65C020, 0x1E65C020, False, rd, rn)

def frinta_s(rd, rn):
    return _fconv(0x1E264020, 0x1E264020, False, rd, rn)

def frinta_d(rd, rn):
    return _fconv(0x1E664020, 0x1E664020, False, rd, rn)

def frintx_s(rd, rn):
    return _fconv(0x1E274020, 0x1E274020, False, rd, rn)

def frintx_d(rd, rn):
    return _fconv(0x1E674020, 0x1E674020, False, rd, rn)

def frinti_s(rd, rn):
    return _fconv(0x1E27C020, 0x1E27C020, False, rd, rn)

def frinti_d(rd, rn):
    return _fconv(0x1E67C020, 0x1E67C020, False, rd, rn)

def frintn_2s(rd, rn):
    return _fconv(0x0E218800, 0x0E218800, False, rd, rn)

def frintp_2s(rd, rn):
    return _fconv(0x0EA18800, 0x0EA18800, False, rd, rn)

def frintm_2s(rd, rn):
    return _fconv(0x0E219800, 0x0E219800, False, rd, rn)

def frintz_2s(rd, rn):
    return _fconv(0x0EA19800, 0x0EA19800, False, rd, rn)

def frinta_2s(rd, rn):
    return _fconv(0x2E218800, 0x2E218800, False, rd, rn)

def frintx_2s(rd, rn):
    return _fconv(0x2E219800, 0x2E219800, False, rd, rn)

def frinti_2s(rd, rn):
    return _fconv(0x2EA19800, 0x2EA19800, False, rd, rn)


def fmaxnm_2d(rd, rn, rm):
    return _vec3(0x4E60C400, rd, rn, rm)


def fminnm_4s(rd, rn, rm):
    return _vec3(0x4EA0C400, rd, rn, rm)


def fcmgt_2d(rd, rn, rm):
    return _vec3(0x6EE0E400, rd, rn, rm)


def sshll_8b_h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 7:
        return None
    return le(0x0F00A400 | ((0x08 | shift) << 16) | (rn << 5) | rd)


def ushll_4s_h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x2F00A400 | ((0x10 | shift) << 16) | (rn << 5) | rd)


def saddl_8h_b(rd, rn, rm):
    return _vec3(0x0E200000, rd, rn, rm)


def ssubl_8h_b(rd, rn, rm):
    return _vec3(0x0E202000, rd, rn, rm)


def fabs_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EE0F800 | (rn << 5) | rd)


def fneg_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE0F800 | (rn << 5) | rd)


def faddp_2d(rd, rn, rm):
    return _vec3(0x6E60D400, rd, rn, rm)


def saddl2_8h_b(rd, rn, rm):
    return _vec3(0x4E200000, rd, rn, rm)


def ssubl2_8h_b(rd, rn, rm):
    return _vec3(0x4E202000, rd, rn, rm)


def saddlp_4h_b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E202800 | (rn << 5) | rd)


def saddlv_h_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E303800 | (rn << 5) | rd)


def uaddlv_h_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E303800 | (rn << 5) | rd)


def smaxv_b_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E30A800 | (rn << 5) | rd)


def umaxv_b_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E30A800 | (rn << 5) | rd)


def uminv_b_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E31A800 | (rn << 5) | rd)


def sqshrn_4h_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x0F009400 | ((0x18 | shift) << 16) | (rn << 5) | rd)


def sqrshrn_8b_h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 7:
        return None
    return le(0x0F009C00 | ((0x08 | shift) << 16) | (rn << 5) | rd)


def uqrshrn_4h_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x2F009C00 | ((0x18 | shift) << 16) | (rn << 5) | rd)


def uqxtn_4h_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E614800 | (rn << 5) | rd)

def sqxtn_2s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0EA14800 | (rn << 5) | rd)


def sqxtn2_4s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA14800 | (rn << 5) | rd)


def sqxtun_4h_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E612800 | (rn << 5) | rd)


def sqxtun2_8h_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E612800 | (rn << 5) | rd)


def uqxtn_2s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2EA14800 | (rn << 5) | rd)


def uqxtn2_4s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA14800 | (rn << 5) | rd)


def sqshrn2_8h_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x4F009400 | ((0x18 | shift) << 16) | (rn << 5) | rd)


def sqshrun2_8h_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x6F008400 | ((0x18 | shift) << 16) | (rn << 5) | rd)

def _rnarrow2(base, immsel, rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift >= immsel:
        return None
    return le(base | ((immsel | shift) << 16) | (rn << 5) | rd)


def sqrshrn2_16b_h(rd, rn, shift):
    return _rnarrow2(0x4F009C00, 0x08, rd, rn, shift)


def sqrshrn2_8h_s(rd, rn, shift):
    return _rnarrow2(0x4F009C00, 0x18, rd, rn, shift)


def sqrshrun2_16b_h(rd, rn, shift):
    return _rnarrow2(0x6F008C00, 0x08, rd, rn, shift)


def sqrshrun2_8h_s(rd, rn, shift):
    return _rnarrow2(0x6F008C00, 0x18, rd, rn, shift)


def uqrshrn2_16b_h(rd, rn, shift):
    return _rnarrow2(0x6F009C00, 0x08, rd, rn, shift)


def uqrshrn2_8h_s(rd, rn, shift):
    return _rnarrow2(0x6F009C00, 0x18, rd, rn, shift)


def uqrshrn2_4s_d(rd, rn, shift):
    return _rnarrow2(0x6F009C00, 0x38, rd, rn, shift)


def uqshrn2_8h_s(rd, rn, shift):
    return _rnarrow2(0x6F009400, 0x18, rd, rn, shift)


def uqshrn2_4s_d(rd, rn, shift):
    return _rnarrow2(0x6F009400, 0x38, rd, rn, shift)

def shrn2_8h_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x4F008400 | ((0x18 | shift) << 16) | (rn << 5) | rd)


def shrn2_4s_d(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 31:
        return None
    return le(0x4F008400 | ((0x38 | shift) << 16) | (rn << 5) | rd)


def rshrn2_8h_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x4F008C00 | ((0x18 | shift) << 16) | (rn << 5) | rd)


def rshrn2_4s_d(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 31:
        return None
    return le(0x4F008C00 | ((0x38 | shift) << 16) | (rn << 5) | rd)


def fcvtl_2d_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E617800 | (rn << 5) | rd)


def fcvtl2_2d_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E617800 | (rn << 5) | rd)


def fcvtn_2s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E616800 | (rn << 5) | rd)


def fcvtn2_4s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E616800 | (rn << 5) | rd)

def sxtl_4s_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0F10A400 | (rn << 5) | rd)


def uxtl_8b_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2F08A400 | (rn << 5) | rd)


def sxtl2_8h_b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4F08A400 | (rn << 5) | rd)


def uxtl2_8h_b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6F08A400 | (rn << 5) | rd)


def sxtl2_4s_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4F10A400 | (rn << 5) | rd)


def uxtl2_4s_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6F10A400 | (rn << 5) | rd)


def ucvtf_v_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E61D800 | (rn << 5) | rd)


def suqadd_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA03800 | (rn << 5) | rd)


def suqadd_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EE03800 | (rn << 5) | rd)


def usqadd_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA03800 | (rn << 5) | rd)


def usqadd_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE03800 | (rn << 5) | rd)

def sshll_4s_h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 15:
        return None
    return le(0x0F00A400 | ((0x10 | shift) << 16) | (rn << 5) | rd)

def suqadd_4h(rd, rn):
    return le(0x0E603800 | (rn << 5) | rd)

def suqadd_2s(rd, rn):
    return le(0x0EA03800 | (rn << 5) | rd)

def usqadd_4h(rd, rn):
    return le(0x2E603800 | (rn << 5) | rd)

def usqadd_2s(rd, rn):
    return le(0x2EA03800 | (rn << 5) | rd)


def sshll2_8h_b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 7:
        return None
    return le(0x4F00A400 | ((0x08 | shift) << 16) | (rn << 5) | rd)


def ushll2_8h_b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 7:
        return None
    return le(0x6F00A400 | ((0x08 | shift) << 16) | (rn << 5) | rd)


def sshll2_4s_h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 15:
        return None
    return le(0x4F00A400 | ((0x10 | shift) << 16) | (rn << 5) | rd)


def ushll2_4s_h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 15:
        return None
    return le(0x6F00A400 | ((0x10 | shift) << 16) | (rn << 5) | rd)


def addv_b_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E31B800 | (rn << 5) | rd)


def smaxv_h_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E70A800 | (rn << 5) | rd)


def umaxv_h_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E70A800 | (rn << 5) | rd)


def sminv_h_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E71A800 | (rn << 5) | rd)


def fminv_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EB0F800 | (rn << 5) | rd)

def fmax_2d(rd, rn, rm):
    return _vec3(0x4E60F400, rd, rn, rm)


def fmin_4s(rd, rn, rm):
    return _vec3(0x4EA0F400, rd, rn, rm)


def fmaxp_2d(rd, rn, rm):
    return _vec3(0x6E60F400, rd, rn, rm)


def fminp_2d(rd, rn, rm):
    return _vec3(0x6EE0F400, rd, rn, rm)


def fmaxnmp_4s(rd, rn, rm):
    return _vec3(0x6E20C400, rd, rn, rm)


def fminnmp_4s(rd, rn, rm):
    return _vec3(0x6EA0C400, rd, rn, rm)


def fmaxnmp_2d(rd, rn, rm):
    return _vec3(0x6E60C400, rd, rn, rm)


def fminnmp_2d(rd, rn, rm):
    return _vec3(0x6EE0C400, rd, rn, rm)


def fminnm_2d(rd, rn, rm):
    return _vec3(0x4EE0C400, rd, rn, rm)


def sqabs_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E207800 | (rn << 5) | rd)


def sqabs_2s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0EA07800 | (rn << 5) | rd)


def sqabs_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EE07800 | (rn << 5) | rd)


def sqneg_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E207800 | (rn << 5) | rd)


def sqneg_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE07800 | (rn << 5) | rd)

def smaxp_8h(rd, rn, rm):
    return _vec3(0x4E60A400, rd, rn, rm)


def smaxp_4s(rd, rn, rm):
    return _vec3(0x4EA0A400, rd, rn, rm)


def sminp_8h(rd, rn, rm):
    return _vec3(0x4E60AC00, rd, rn, rm)


def sminp_16b(rd, rn, rm):
    return _vec3(0x4E20AC00, rd, rn, rm)


def umaxp_4s(rd, rn, rm):
    return _vec3(0x6EA0A400, rd, rn, rm)


def umaxp_16b(rd, rn, rm):
    return _vec3(0x6E20A400, rd, rn, rm)


def uminp_4s(rd, rn, rm):
    return _vec3(0x6EA0AC00, rd, rn, rm)


def uminp_16b(rd, rn, rm):
    return _vec3(0x6E20AC00, rd, rn, rm)


def sabd_8b(rd, rn, rm):
    return _vec3(0x0E207400, rd, rn, rm)


def sabd_16b(rd, rn, rm):
    return _vec3(0x4E207400, rd, rn, rm)


def sabd_4s(rd, rn, rm):
    return _vec3(0x4EA07400, rd, rn, rm)


def uabd_8b(rd, rn, rm):
    return _vec3(0x2E207400, rd, rn, rm)


def uabd_8h(rd, rn, rm):
    return _vec3(0x6E607400, rd, rn, rm)


def uabd_4s(rd, rn, rm):
    return _vec3(0x6EA07400, rd, rn, rm)

def sabdl_8h_b(rd, rn, rm):
    return _vec3(0x0E207000, rd, rn, rm)

def sabdl_4s_h(rd, rn, rm):
    return _vec3(0x0E607000, rd, rn, rm)

def sabdl_2d_s(rd, rn, rm):
    return _vec3(0x0EA07000, rd, rn, rm)

def sabdl2_8h_b(rd, rn, rm):
    return _vec3(0x4E207000, rd, rn, rm)

def sabdl2_4s_h(rd, rn, rm):
    return _vec3(0x4E607000, rd, rn, rm)

def sabdl2_2d_s(rd, rn, rm):
    return _vec3(0x4EA07000, rd, rn, rm)

def uabdl_8h_b(rd, rn, rm):
    return _vec3(0x2E207000, rd, rn, rm)

def uabdl_4s_h(rd, rn, rm):
    return _vec3(0x2E607000, rd, rn, rm)

def uabdl_2d_s(rd, rn, rm):
    return _vec3(0x2EA07000, rd, rn, rm)

def uabdl2_8h_b(rd, rn, rm):
    return _vec3(0x6E207000, rd, rn, rm)

def uabdl2_4s_h(rd, rn, rm):
    return _vec3(0x6E607000, rd, rn, rm)

def uabdl2_2d_s(rd, rn, rm):
    return _vec3(0x6EA07000, rd, rn, rm)

def frecps_4s(rd, rn, rm):
    return _vec3(0x4E20FC00, rd, rn, rm)


def frecps_2d(rd, rn, rm):
    return _vec3(0x4E60FC00, rd, rn, rm)


def frsqrts_4s(rd, rn, rm):
    return _vec3(0x4EA0FC00, rd, rn, rm)


def frsqrts_2d(rd, rn, rm):
    return _vec3(0x4EE0FC00, rd, rn, rm)

def mul_8b(rd, rn, rm):
    return _vec3(0x0E209C00, rd, rn, rm)

def mul_2s(rd, rn, rm):
    return _vec3(0x0EA09C00, rd, rn, rm)

def mul_16b(rd, rn, rm):
    return _vec3(0x4E209C00, rd, rn, rm)

def smlsl_4s_h(rd, rn, rm):
    return _vec3(0x0E60A000, rd, rn, rm)

def smlsl2_4s_h(rd, rn, rm):
    return _vec3(0x4E60A000, rd, rn, rm)

def umlsl_2d_s(rd, rn, rm):
    return _vec3(0x2EA0A000, rd, rn, rm)

def umlal_2d_s(rd, rn, rm):
    return _vec3(0x2EA08000, rd, rn, rm)

def umlal2_2d_s(rd, rn, rm):
    return _vec3(0x6EA08000, rd, rn, rm)

def uhadd_16b(rd, rn, rm):
    return _vec3(0x6E200400, rd, rn, rm)

def uhadd_4s(rd, rn, rm):
    return _vec3(0x6EA00400, rd, rn, rm)

def shadd_8h(rd, rn, rm):
    return _vec3(0x4E600400, rd, rn, rm)

def srhadd_4s(rd, rn, rm):
    return _vec3(0x4EA01400, rd, rn, rm)

def urhadd_16b(rd, rn, rm):
    return _vec3(0x6E201400, rd, rn, rm)

def uhsub_16b(rd, rn, rm):
    return _vec3(0x6E202400, rd, rn, rm)

def cmtst_8h(rd, rn, rm):
    return _vec3(0x4E608C00, rd, rn, rm)


def cmtst_4s(rd, rn, rm):
    return _vec3(0x4EA08C00, rd, rn, rm)


def cmtst_2d(rd, rn, rm):
    return _vec3(0x4EE08C00, rd, rn, rm)


def _shacc(base, immsel, rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift >= immsel:
        return None
    return le(base | ((immsel | shift) << 16) | (rn << 5) | rd)


def srshr_16b_h(rd, rn, shift):
    return _shacc(0x4F002400, 0x08, rd, rn, shift)


def urshr_8h_s(rd, rn, shift):
    return _shacc(0x6F002400, 0x18, rd, rn, shift)


def ssra_8h_s(rd, rn, shift):
    return _shacc(0x4F001400, 0x18, rd, rn, shift)


def usra_16b_h(rd, rn, shift):
    return _shacc(0x6F001400, 0x08, rd, rn, shift)


def srsra_16b_h(rd, rn, shift):
    return _shacc(0x4F003400, 0x08, rd, rn, shift)


def ursra_4s_d(rd, rn, shift):
    return _shacc(0x6F003400, 0x38, rd, rn, shift)

def suqadd_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E203800 | (rn << 5) | rd)


def suqadd_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E203800 | (rn << 5) | rd)


def usqadd_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E203800 | (rn << 5) | rd)


def usqadd_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E203800 | (rn << 5) | rd)


def shl_8h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 15:
        return None
    return le(0x4F005400 | ((0x10 | shift) << 16) | (rn << 5) | rd)


def shl_2d(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 63:
        return None
    return le(0x4F005400 | ((0x40 | shift) << 16) | (rn << 5) | rd)

def sshr_8h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x4F000400 | ((0x20 - shift) << 16) | (rn << 5) | rd)


def sshr_2d(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 63:
        return None
    return le(0x4F000400 | ((0x80 - shift) << 16) | (rn << 5) | rd)


def ushr_4s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 31:
        return None
    return le(0x6F000400 | ((0x40 - shift) << 16) | (rn << 5) | rd)


def ushr_2s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 31:
        return None
    return le(0x2F000400 | ((0x40 - shift) << 16) | (rn << 5) | rd)


def ushr_2d(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 63:
        return None
    return le(0x6F000400 | ((0x80 - shift) << 16) | (rn << 5) | rd)

def smaxv_s_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EB0A800 | (rn << 5) | rd)


def sminv_s_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EB1A800 | (rn << 5) | rd)


def uminv_s_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EB1A800 | (rn << 5) | rd)


def frintm_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E619800 | (rn << 5) | rd)


def frintn_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E618800 | (rn << 5) | rd)

def sqshl_4s(rd, rn, rm):
    return _vec3(0x4EA04C00, rd, rn, rm)

def sqshl_2d(rd, rn, rm):
    return _vec3(0x4EE04C00, rd, rn, rm)

def sqshl_8h(rd, rn, rm):
    return _vec3(0x4E604C00, rd, rn, rm)

def uqshl_4s(rd, rn, rm):
    return _vec3(0x6EA04C00, rd, rn, rm)

def uqshl_2d(rd, rn, rm):
    return _vec3(0x6EE04C00, rd, rn, rm)

def sqrshl_4s(rd, rn, rm):
    return _vec3(0x4EA05C00, rd, rn, rm)

def uqrshl_4s(rd, rn, rm):
    return _vec3(0x6EA05C00, rd, rn, rm)

def uqrshl_2d(rd, rn, rm):
    return _vec3(0x6EE05C00, rd, rn, rm)

def _qshl_imm(base, immsel, rd, rn, shift):
    if rd > 31 or rn > 31 or shift > immsel:
        return None
    return le(base | ((immsel | shift) << 16) | (rn << 5) | rd)


def sqshl_4s_imm(rd, rn, shift):
    return _qshl_imm(0x4F007400, 0x20, rd, rn, shift)


def sqshl_2d_imm(rd, rn, shift):
    return _qshl_imm(0x4F007400, 0x40, rd, rn, shift)


def uqshl_4s_imm(rd, rn, shift):
    return _qshl_imm(0x6F007400, 0x20, rd, rn, shift)


def uqshl_2d_imm(rd, rn, shift):
    return _qshl_imm(0x6F007400, 0x40, rd, rn, shift)


def sqshlu_4s_h(rd, rn, shift):
    return _qshl_imm(0x6F006400, 0x20, rd, rn, shift)


def sqshlu_8h_b(rd, rn, shift):
    return _qshl_imm(0x6F006400, 0x10, rd, rn, shift)

def fsqrt_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE1F800 | (rn << 5) | rd)


def fdiv_4s(rd, rn, rm):
    return _vec3(0x6E20FC00, rd, rn, rm)


def fcvtpu_x_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x9E290000 | (rn << 5) | rd)


def fcvtmu_x_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x9E710000 | (rn << 5) | rd)

def uhadd_8h(rd, rn, rm):
    return _vec3(0x6E600400, rd, rn, rm)

def uhadd_8b(rd, rn, rm):
    return _vec3(0x2E200400, rd, rn, rm)

def shadd_4s(rd, rn, rm):
    return _vec3(0x4EA00400, rd, rn, rm)

def shadd_16b(rd, rn, rm):
    return _vec3(0x4E200400, rd, rn, rm)

def uhsub_8h(rd, rn, rm):
    return _vec3(0x6E602400, rd, rn, rm)

def uhsub_4s(rd, rn, rm):
    return _vec3(0x6EA02400, rd, rn, rm)

def shsub_16b(rd, rn, rm):
    return _vec3(0x4E202400, rd, rn, rm)

def srhadd_8h(rd, rn, rm):
    return _vec3(0x4E601400, rd, rn, rm)

def urhadd_4s(rd, rn, rm):
    return _vec3(0x6EA01400, rd, rn, rm)

def _fbits(base, immsel, rd, rn, fbits):
    if rd > 31 or rn > 31 or fbits == 0 or fbits > immsel:
        return None
    return le(base | ((immsel | fbits) << 16) | (rn << 5) | rd)


def scvtf_v_4s_f(rd, rn, fbits):
    return _fbits(0x4F00E400, 0x40 - fbits, rd, rn, fbits)


def ucvtf_v_4s_f(rd, rn, fbits):
    return _fbits(0x6F00E400, 0x40 - fbits, rd, rn, fbits)


def scvtf_v_2d_f(rd, rn, fbits):
    return _fbits(0x4F00E400, 0x80 - fbits, rd, rn, fbits)


def ucvtf_v_2d_f(rd, rn, fbits):
    return _fbits(0x6F00E400, 0x80 - fbits, rd, rn, fbits)


def fcvtzs_v_4s_f(rd, rn, fbits):
    return _fbits(0x4F00FC00, 0x40 - fbits, rd, rn, fbits)


def fcvtzu_v_4s_f(rd, rn, fbits):
    return _fbits(0x6F00FC00, 0x40 - fbits, rd, rn, fbits)


def fcvtzs_v_2d_f(rd, rn, fbits):
    return _fbits(0x4F00FC00, 0x80 - fbits, rd, rn, fbits)

def fmulx_s_scalar(rd, rn, rm):
    return _vec3(0x5E20DC00, rd, rn, rm)

def fmulx_d_scalar(rd, rn, rm):
    return _vec3(0x5E60DC00, rd, rn, rm)

def facge_4s(rd, rn, rm):
    return _vec3(0x6E20EC00, rd, rn, rm)

def facgt_4s(rd, rn, rm):
    return _vec3(0x6EA0EC00, rd, rn, rm)

def facge_2d(rd, rn, rm):
    return _vec3(0x6E60EC00, rd, rn, rm)

def facgt_2d(rd, rn, rm):
    return _vec3(0x6EE0EC00, rd, rn, rm)

def fcvtas_2d_v(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E61C800 | (rn << 5) | rd)


def fcvtms_2d_v(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E61B800 | (rn << 5) | rd)


def fcvtmu_2d_v(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E61B800 | (rn << 5) | rd)


def fcvtps_4s_v(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA1A800 | (rn << 5) | rd)


def fcvtpu_4s_v(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA1A800 | (rn << 5) | rd)

def sshll_2d_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 31:
        return None
    return le(0x0F20A400 | ((0x20 | shift) << 16) | (rn << 5) | rd)


def ushll_2d_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 31:
        return None
    return le(0x2F20A400 | ((0x20 | shift) << 16) | (rn << 5) | rd)


def sshll2_2d_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 31:
        return None
    return le(0x4F20A400 | ((0x20 | shift) << 16) | (rn << 5) | rd)


def ushll2_2d_s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 31:
        return None
    return le(0x6F20A400 | ((0x20 | shift) << 16) | (rn << 5) | rd)


def smaxv_b_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E30A800 | (rn << 5) | rd)


def umaxv_b_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E30A800 | (rn << 5) | rd)


def sminv_b_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E31A800 | (rn << 5) | rd)


def uminv_b_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E31A800 | (rn << 5) | rd)


def sxtl_8b_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0F08A400 | (rn << 5) | rd)


def uxtl_4s_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2F10A400 | (rn << 5) | rd)


def smov_w_b(rd, rn, index):
    if rd > 31 or rn > 31 or index > 15:
        return None
    return le(0x0E042C00 | ((index << 1 | 1) << 16) | (rn << 5) | rd)


def smov_w_h(rd, rn, index):
    if rd > 31 or rn > 31 or index > 7:
        return None
    return le(0x0E042C00 | ((index << 2 | 2) << 16) | (rn << 5) | rd)


def smov_x_s(rd, rn, index):
    if rd > 31 or rn > 31 or index > 3:
        return None
    return le(0x4E042C00 | ((index << 3 | 4) << 16) | (rn << 5) | rd)


def shl_4h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x0F005400 | ((0x10 | shift) << 16) | (rn << 5) | rd)


def mod_imm(q, u, cmode, imm8, rd):
    if rd > 31:
        return None
    return le((q << 30) | (u << 29) | 0x0F000000 | (cmode << 12) | 0x400
              | ((imm8 >> 5) << 16) | ((imm8 & 0x1F) << 5) | rd)


def movi_4h(rd, imm8):
    return mod_imm(0, 0, 0b1000, imm8, rd)


def movi_2s(rd, imm8):
    return mod_imm(0, 0, 0b0000, imm8, rd)


def movi_4s_lsl(rd, imm8, shift):
    if shift % 8 != 0 or shift > 24:
        return None
    return mod_imm(1, 0, shift // 4, imm8, rd)


def mvni_4s_lsl(rd, imm8, shift):
    if shift % 8 != 0 or shift > 24:
        return None
    return mod_imm(1, 1, shift // 4, imm8, rd)


def movi_16b(rd, imm8):
    return mod_imm(1, 0, 0b1110, imm8, rd)


def movi_8b(rd, imm8):
    return mod_imm(0, 0, 0b1110, imm8, rd)


def movi_8h(rd, imm8):
    return mod_imm(1, 0, 0b1000, imm8, rd)


def movi_4s_msl(rd, imm8, msl):
    if msl not in (8, 16):
        return None
    return mod_imm(1, 0, 0b1100 if msl == 8 else 0b1101, imm8, rd)


def movi_2s_msl(rd, imm8, msl):
    if msl not in (8, 16):
        return None
    return mod_imm(0, 0, 0b1100 if msl == 8 else 0b1101, imm8, rd)


def tbl_16b(rd, rn, rm):
    return _vec3(0x4E020000, rd, rn, rm)


def tbx_16b(rd, rn, rm):
    return _vec3(0x4E021000, rd, rn, rm)


def uzp1_4h(rd, rn, rm):
    return _vec3(0x0E421800, rd, rn, rm)


def uzp2_8b(rd, rn, rm):
    return _vec3(0x0E025800, rd, rn, rm)


def zip1_2d(rd, rn, rm):
    return _vec3(0x4EC23800, rd, rn, rm)


def zip2_4s(rd, rn, rm):
    return _vec3(0x4E827800, rd, rn, rm)


def trn1_8b(rd, rn, rm):
    return _vec3(0x0E022800, rd, rn, rm)


def uzp1_2d(rd, rn, rm):
    return _vec3(0x4EC21800, rd, rn, rm)


def fcvtns_4s(rd, rn):
    return _fconv(0x4E21A800, 0x4E21A800, True, rd, rn)


def fcvtnu_4s(rd, rn):
    return _fconv(0x6E21A800, 0x6E21A800, True, rd, rn)


def fcvtps_2d(rd, rn):
    return _fconv(0x4EE1A800, 0x4EE1A800, True, rd, rn)


def fcvtms_4s(rd, rn):
    return _fconv(0x4E21B800, 0x4E21B800, True, rd, rn)


def fcvtas_4s(rd, rn):
    return _fconv(0x4E21C800, 0x4E21C800, True, rd, rn)


def fcvtau_2d(rd, rn):
    return _fconv(0x6E61C800, 0x6E61C800, True, rd, rn)


def frintp_4s(rd, rn):
    return _fconv(0x4EA18800, 0x4EA18800, True, rd, rn)


def frintz_4s(rd, rn):
    return _fconv(0x4EA19800, 0x4EA19800, True, rd, rn)


def smlal2_4s_h(rd, rn, rm):
    return _vec3(0x4E608000, rd, rn, rm)


def umlsl_8h_b(rd, rn, rm):
    return _vec3(0x2E20A000, rd, rn, rm)


def smlsl2_2d_s(rd, rn, rm):
    return _vec3(0x4EA0A000, rd, rn, rm)


def sqdmlal_4s_h(rd, rn, rm):
    return _vec3(0x0E609000, rd, rn, rm)

def sqdmlal2_2d_s(rd, rn, rm):
    return _vec3(0x4EA29020, rd, rn, rm)

def sqdmull2_2d_s(rd, rn, rm):
    return _vec3(0x4EA2D020, rd, rn, rm)

def sqdmlal2_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x4F403000, rd, rn, rm, lane)

def sqdmlsl2_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x4F407000, rd, rn, rm, lane)

def sqdmull2_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x4F40B000, rd, rn, rm, lane)


def sqdmlsl2_2d_s(rd, rn, rm):
    return _vec3(0x4EA0B000, rd, rn, rm)


def sqdmull_2d_s(rd, rn, rm):
    return _vec3(0x0EA0D000, rd, rn, rm)


def rev32_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E200800 | (rn << 5) | rd)


def rev64_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA00800 | (rn << 5) | rd)

def rev64_16b(rd, rn):
    return le(0x4E200800 | (rn << 5) | rd)

def rev64_8b(rd, rn):
    return le(0x0E200800 | (rn << 5) | rd)

def rev64_8h(rd, rn):
    return le(0x4E600800 | (rn << 5) | rd)

def rev64_4h(rd, rn):
    return le(0x0E600800 | (rn << 5) | rd)

def rev64_2s(rd, rn):
    return le(0x0EA00800 | (rn << 5) | rd)

def rev32_8b(rd, rn):
    return le(0x2E200800 | (rn << 5) | rd)

def rev32_4h(rd, rn):
    return le(0x2E600800 | (rn << 5) | rd)

def rev32_8h(rd, rn):
    return le(0x6E600800 | (rn << 5) | rd)

def rev16_8b(rd, rn):
    return le(0x0E201800 | (rn << 5) | rd)

def rbit_8b(rd, rn):
    return le(0x2E605800 | (rn << 5) | rd)

def cls_16b(rd, rn):
    return le(0x4E204800 | (rn << 5) | rd)

def cls_8b(rd, rn):
    return le(0x0E204800 | (rn << 5) | rd)

def cls_8h(rd, rn):
    return le(0x4E604800 | (rn << 5) | rd)

def cls_4h(rd, rn):
    return le(0x0E604800 | (rn << 5) | rd)

def cls_2s(rd, rn):
    return le(0x0EA04800 | (rn << 5) | rd)

def clz_8b(rd, rn):
    return le(0x2E204800 | (rn << 5) | rd)

def clz_4h(rd, rn):
    return le(0x2E604800 | (rn << 5) | rd)

def clz_8h(rd, rn):
    return le(0x6E604800 | (rn << 5) | rd)

def clz_2s(rd, rn):
    return le(0x2EA04800 | (rn << 5) | rd)

def clz_4s(rd, rn):
    return le(0x6EA04800 | (rn << 5) | rd)

def cnt_8b(rd, rn):
    return le(0x0E205800 | (rn << 5) | rd)

def abs_8b(rd, rn):
    return le(0x0E20B800 | (rn << 5) | rd)

def abs_4h(rd, rn):
    return le(0x0E60B800 | (rn << 5) | rd)

def abs_8h(rd, rn):
    return le(0x4E60B800 | (rn << 5) | rd)

def abs_2s(rd, rn):
    return le(0x0EA0B800 | (rn << 5) | rd)

def abs_2d(rd, rn):
    return le(0x4EE0B800 | (rn << 5) | rd)

def neg_8b(rd, rn):
    return le(0x2E20B800 | (rn << 5) | rd)

def neg_16b(rd, rn):
    return le(0x6E20B800 | (rn << 5) | rd)

def neg_4h(rd, rn):
    return le(0x2E60B800 | (rn << 5) | rd)

def neg_2s(rd, rn):
    return le(0x2EA0B800 | (rn << 5) | rd)

def neg_4s(rd, rn):
    return le(0x6EA0B800 | (rn << 5) | rd)

def saddlp_8h_16b(rd, rn):
    return le(0x4E202800 | (rn << 5) | rd)

def saddlp_4h_8b(rd, rn):
    return le(0x0E202800 | (rn << 5) | rd)

def saddlp_4s_8h(rd, rn):
    return le(0x4E602800 | (rn << 5) | rd)

def saddlp_2s_4h(rd, rn):
    return le(0x0E602800 | (rn << 5) | rd)

def saddlp_2d_4s(rd, rn):
    return le(0x4EA02800 | (rn << 5) | rd)

def uaddlp_4h_8b(rd, rn):
    return le(0x2E202800 | (rn << 5) | rd)

def uaddlp_2s_4h(rd, rn):
    return le(0x2E602800 | (rn << 5) | rd)

def uaddlp_2d_4s(rd, rn):
    return le(0x6EA02800 | (rn << 5) | rd)

def sadalp_8h_16b(rd, rn):
    return le(0x4E206800 | (rn << 5) | rd)

def sadalp_2s_4h(rd, rn):
    return le(0x0E606800 | (rn << 5) | rd)

def sadalp_2d_4s(rd, rn):
    return le(0x4EA06800 | (rn << 5) | rd)

def uadalp_4h_8b(rd, rn):
    return le(0x2E206800 | (rn << 5) | rd)

def uadalp_8h_16b(rd, rn):
    return le(0x6E206800 | (rn << 5) | rd)

def uadalp_2s_4h(rd, rn):
    return le(0x2E606800 | (rn << 5) | rd)

def uadalp_4s_8h(rd, rn):
    return le(0x6E606800 | (rn << 5) | rd)

def uadalp_2d_4s(rd, rn):
    return le(0x6EA06800 | (rn << 5) | rd)

def sabal_8h_b(rd, rn, rm):
    return _vec3(0x0E205000, rd, rn, rm)

def sabal2_8h_b(rd, rn, rm):
    return _vec3(0x4E205000, rd, rn, rm)

def sabal_4s_h(rd, rn, rm):
    return _vec3(0x0E605000, rd, rn, rm)

def sabal2_4s_h(rd, rn, rm):
    return _vec3(0x4E605000, rd, rn, rm)

def uabal_8h_b(rd, rn, rm):
    return _vec3(0x2E205000, rd, rn, rm)

def uabal2_8h_b(rd, rn, rm):
    return _vec3(0x6E205000, rd, rn, rm)

def uabal_4s_h(rd, rn, rm):
    return _vec3(0x2E605000, rd, rn, rm)

def uabal2_4s_h(rd, rn, rm):
    return _vec3(0x6E605000, rd, rn, rm)

def sqshrun_2s_d(rd, rn, shift):
    return _shacc2(0x2F008400, 0x38, rd, rn, shift)

def sqshrun2_4s_d(rd, rn, shift):
    return _shacc2(0x6F008400, 0x38, rd, rn, shift)

def sqshrn_2s_d(rd, rn, shift):
    return _shacc2(0x0F009400, 0x38, rd, rn, shift)

def uqshrn_8b_h(rd, rn, shift):
    return _shacc2(0x2F009400, 0x08, rd, rn, shift)

def uqshrn_4h_s(rd, rn, shift):
    return _shacc2(0x2F009400, 0x18, rd, rn, shift)

def uqshrn_2s_d(rd, rn, shift):
    return _shacc2(0x2F009400, 0x38, rd, rn, shift)

def uqshrn2_16b_h(rd, rn, shift):
    return _shacc2(0x6F009400, 0x08, rd, rn, shift)

def uqrshrn_2s_d(rd, rn, shift):
    return _shacc2(0x2F009C00, 0x38, rd, rn, shift)

def sqrshrn_2s_d(rd, rn, shift):
    return _shacc2(0x0F009C00, 0x38, rd, rn, shift)

def sqrshrn_4h_s(rd, rn, shift):
    return _shacc2(0x0F009C00, 0x18, rd, rn, shift)

def sqrshrun_4h_s(rd, rn, shift):
    return _shacc2(0x2F008C00, 0x18, rd, rn, shift)

def sqrshrun_2s_d(rd, rn, shift):
    return _shacc2(0x2F008C00, 0x38, rd, rn, shift)

def sqrshrun2_4s_d(rd, rn, shift):
    return _shacc2(0x6F008C00, 0x38, rd, rn, shift)


def fmls_4s(rd, rn, rm):
    return _vec3(0x4EA0CC00, rd, rn, rm)


def fmulx_4s(rd, rn, rm):
    return _vec3(0x4E20DC00, rd, rn, rm)


def fsqrt_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA1F800 | (rn << 5) | rd)


def fabs_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA0F800 | (rn << 5) | rd)


def fneg_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA0F800 | (rn << 5) | rd)


def _smult(base, rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(base | (rn << 5) | rt)


def ld3_3reg_16b(rt, rn):
    return _smult(0x4C404000, rt, rn)


def st3_3reg_16b(rt, rn):
    return _smult(0x4C004000, rt, rn)


def ld3_3reg_4s(rt, rn):
    return _smult(0x4C404800, rt, rn)


def st3_3reg_4s(rt, rn):
    return _smult(0x4C004800, rt, rn)


def ld4_4reg_16b(rt, rn):
    return _smult(0x4C400000, rt, rn)


def st4_4reg_16b(rt, rn):
    return _smult(0x4C000000, rt, rn)


def ld4_4reg_4s(rt, rn):
    return _smult(0x4C400800, rt, rn)


def st4_4reg_4s(rt, rn):
    return _smult(0x4C000800, rt, rn)


def _spost(base, rt, rn, rm):
    if rt > 30 or rn > 31 or rm > 31:
        return None
    return le(base | 0x800000 | (rm << 16) | (rn << 5) | rt)


def ld3_16b_post_imm(rt, rn):
    return _spost(0x4C404000, rt, rn, 31)


def ld4_16b_post_imm(rt, rn):
    return _spost(0x4C400000, rt, rn, 31)


def st3_4s_post_imm(rt, rn):
    return _spost(0x4C004800, rt, rn, 31)


def ld4_16b_post_x(rt, rn, rm):
    return _spost(0x4C400000, rt, rn, rm)


def st2_4s_post_imm(rt, rn):
    return _spost(0x4C008800, rt, rn, 31)


def ld2_4s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C408800 | (rn << 5) | rt)


def st2_4s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return le(0x4C008800 | (rn << 5) | rt)


def sqsub_16b(rd, rn, rm):
    return _vec3(0x4E202C00, rd, rn, rm)


def sqdmulh_8h(rd, rn, rm):
    return _vec3(0x4E62B400, rd, rn, rm)


def smlal_8h_b(rd, rn, rm):
    return _vec3(0x0E208000, rd, rn, rm)


def sri_8b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 7:
        return None
    return le(0x2F004400 | ((16 - shift) << 16) | (rn << 5) | rd)


def sli_8b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 7:
        return None
    return le(0x2F005400 | ((0x08 | shift) << 16) | (rn << 5) | rd)


def bif_16b(rd, rn, rm):
    return _vec3(0x6EE21C00, rd, rn, rm)


def bsl_16b(rd, rn, rm):
    return _vec3(0x6E601C00, rd, rn, rm)


def cmhi_8h(rd, rn, rm):
    return _vec3(0x6E623400, rd, rn, rm)


def cmhs_4s(rd, rn, rm):
    return _vec3(0x6EA03C00, rd, rn, rm)


def cmgt_16b(rd, rn, rm):
    return _vec3(0x4E203400, rd, rn, rm)


def cmge_8h(rd, rn, rm):
    return _vec3(0x4E623C00, rd, rn, rm)


def cmeq_8h(rd, rn, rm):
    return _vec3(0x6E628C00, rd, rn, rm)


def cmle_4s_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA09800 | (rn << 5) | rd)


def cmlt_4s_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA0A800 | (rn << 5) | rd)


def smin_8h(rd, rn, rm):
    return _vec3(0x4E626C00, rd, rn, rm)


def umax_8b(rd, rn, rm):
    return _vec3(0x2E206400, rd, rn, rm)


def cmge_16b(rd, rn, rm):
    return _vec3(0x4E203C00, rd, rn, rm)


def cmtst_16b(rd, rn, rm):
    return _vec3(0x4E208C00, rd, rn, rm)


def fminp_4s(rd, rn, rm):
    return _vec3(0x6EA0F400, rd, rn, rm)


def fmulx_2d(rd, rn, rm):
    return _vec3(0x4E62DC00, rd, rn, rm)


def frecpe_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA1D800 | (rn << 5) | rd)


def frsqrte_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA1D800 | (rn << 5) | rd)


def ushr_4h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 15:
        return None
    return le(0x2F000400 | ((32 - shift) << 16) | (rn << 5) | rd)


def sshr_2s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 31:
        return None
    return le(0x0F000400 | ((64 - shift) << 16) | (rn << 5) | rd)


def shl_2s(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 31:
        return None
    return le(0x0F005400 | ((0x20 | shift) << 16) | (rn << 5) | rd)


def ushll_8h_b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 7:
        return None
    return le(0x2F00A400 | ((0x08 | shift) << 16) | (rn << 5) | rd)


def addv_b_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E31B800 | (rn << 5) | rd)


def fmaxv_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E30F800 | (rn << 5) | rd)


def fmaxnmv_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E30C800 | (rn << 5) | rd)


def fminnmv_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EB0C800 | (rn << 5) | rd)


def addp_4s(rd, rn, rm):
    return _vec3(0x4EA0BC00, rd, rn, rm)


def _rep(base, rt, rn, rm):
    if rt > 30 or rn > 31 or rm > 31:
        return None
    return le(base | (rm << 16) | (rn << 5) | rt)


def ld1r_16b(rt, rn):
    return _rep(0x4D40C000, rt, rn, 0)


def ld1r_4h(rt, rn):
    return _rep(0x0D40C400, rt, rn, 0)


def ld1r_4s(rt, rn):
    return _rep(0x4D40C800, rt, rn, 0)


def ld2r_4s(rt, rn):
    return _rep(0x4D60C800, rt, rn, 0)


def ld4r_16b_post_x(rt, rn, rm):
    return _rep(0x4DE0E000, rt, rn, rm)


def _dup_elt(esize, rd, rn, index):
    if rd > 31 or rn > 31 or esize == 0:
        return None
    shift = esize.bit_length()
    if index >= 32 // esize:
        return None
    imm5 = (index << shift) | (1 << (shift - 1))
    return le(0x4E000400 | (imm5 << 16) | (rn << 5) | rd)


def dup_16b_elt(rd, rn, index):
    return _dup_elt(1, rd, rn, index)


def dup_8h_elt(rd, rn, index):
    return _dup_elt(2, rd, rn, index)


def dup_4s_elt(rd, rn, index):
    return _dup_elt(4, rd, rn, index)


def dup_2d_elt(rd, rn, index):
    return _dup_elt(8, rd, rn, index)


def _ins_elt(esize, rd, rn, rdi, rni):
    if rd > 31 or rn > 31 or esize == 0:
        return None
    shift = esize.bit_length()
    if rdi >= 32 // esize or rni >= 32 // esize:
        return None
    dst = (rdi << shift) | (1 << (shift - 1))
    src = (rni << (shift - 1)) & 0xF
    return le(0x6E000000 | (dst << 16) | (src << 11) | 0x400 | (rn << 5) | rd)


def ins_vv_4s(rd, rn, rdi, rni):
    return _ins_elt(4, rd, rn, rdi, rni)


def ins_vv_2d(rd, rn, rdi, rni):
    return _ins_elt(8, rd, rn, rdi, rni)


def st2_4h(rt, rn):
    return _smult(0x0C008400, rt, rn)


def ld2_8b_post_imm(rt, rn):
    return _spost(0x0C408000, rt, rn, 31)


def st1_8b_post_imm(rt, rn):
    return _spost(0x0C007000, rt, rn, 31)


def ld1_3reg_4h(rt, rn):
    return _smult(0x0C406400, rt, rn)


def st3_8b_post_imm(rt, rn):
    return _spost(0x0C004000, rt, rn, 31)


def uzp1_8b(rd, rn, rm):
    return _vec3(0x0E021800, rd, rn, rm)


def zip1_4s(rd, rn, rm):
    return _vec3(0x4E823800, rd, rn, rm)


def trn1_4h(rd, rn, rm):
    return _vec3(0x0E422800, rd, rn, rm)


def uzp2_2d(rd, rn, rm):
    return _vec3(0x4EC25800, rd, rn, rm)


def trn2_8b(rd, rn, rm):
    return _vec3(0x0E026800, rd, rn, rm)


def sqneg_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA07800 | (rn << 5) | rd)


def sqabs_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E207800 | (rn << 5) | rd)


def neg_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE0B800 | (rn << 5) | rd)


def abs_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA0B800 | (rn << 5) | rd)


def addv_h_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E71B800 | (rn << 5) | rd)


def sminv_b_8b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E31A800 | (rn << 5) | rd)


def uminv_h_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E71A800 | (rn << 5) | rd)


def umaxv_s_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EB0A800 | (rn << 5) | rd)


def sqdmlal_2d_s(rd, rn, rm):
    return _vec3(0x0EA09000, rd, rn, rm)


def sqdmulh_2s(rd, rn, rm):
    return _vec3(0x0EA0B400, rd, rn, rm)


def sqrdmulh_4s(rd, rn, rm):
    return _vec3(0x6EA0B400, rd, rn, rm)


def sqrdmulh_8h(rd, rn, rm):
    return _vec3(0x6E62B400, rd, rn, rm)


def sqsub_2s(rd, rn, rm):
    return _vec3(0x0EA02C00, rd, rn, rm)


def sqadd_2s(rd, rn, rm):
    return _vec3(0x0EA00C00, rd, rn, rm)


def umlal2_2d_s(rd, rn, rm):
    return _vec3(0x6EA08000, rd, rn, rm)


def umlsl_4s_h(rd, rn, rm):
    return _vec3(0x2E60A000, rd, rn, rm)


def umlsl2_2d_s(rd, rn, rm):
    return _vec3(0x6EA0A000, rd, rn, rm)


def umull_2d_s(rd, rn, rm):
    return _vec3(0x2EA0C000, rd, rn, rm)


def umull2_2d_s(rd, rn, rm):
    return _vec3(0x6EA0C000, rd, rn, rm)


def smull_2d_s(rd, rn, rm):
    return _vec3(0x0EA0C000, rd, rn, rm)


def _byelt(base, rd, rn, rm, lane):
    if rd > 31 or rn > 31 or rm > 31 or lane > 3:
        return None
    return le(base | ((lane & 1) << 21) | ((lane >> 1) << 11)
              | ((rm & 0xF) << 16) | ((rm >> 4) << 20) | (rn << 5) | rd)


def mul_4s_elt(rd, rn, rm, lane):
    return _byelt(0x4F808000, rd, rn, rm, lane)


def mla_4s_elt(rd, rn, rm, lane):
    return _byelt(0x6FA00000, rd, rn, rm, lane)


def _byelt2s(base, rd, rn, rm, lane):
    if rd > 31 or rn > 31 or rm > 31 or lane > 1:
        return None
    return le(base | ((lane & 1) << 21) | ((lane >> 1) << 11) | ((rm & 0xF) << 16)
              | ((rm >> 4) << 20) | (rn << 5) | rd)


def _byelt8h(base, rd, rn, rm, lane):
    if rd > 31 or rn > 31 or rm > 31 or lane > 7:
        return None
    return le(base | ((lane & 1) << 20) | ((lane & 2) << 20) | ((lane >> 2) << 11)
              | ((rm & 0xF) << 16) | ((rm >> 4) << 20) | (rn << 5) | rd)


def fmla_4s_elt(rd, rn, rm, lane):
    return _byelt(0x4F801000, rd, rn, rm, lane)

def mul_8h_elt(rd, rn, rm, lane):
    return _byelt8h(0x4F408000, rd, rn, rm, lane)

def mla_8h_elt(rd, rn, rm, lane):
    return _byelt8h(0x6F400000, rd, rn, rm, lane)

def mls_8h_elt(rd, rn, rm, lane):
    return _byelt8h(0x6F404000, rd, rn, rm, lane)

def sqdmulh_8h_elt(rd, rn, rm, lane):
    return _byelt8h(0x4F40C000, rd, rn, rm, lane)

def sqrdmulh_8h_elt(rd, rn, rm, lane):
    return _byelt8h(0x4F40D000, rd, rn, rm, lane)

def mls_4s_elt(rd, rn, rm, lane):
    return _byelt(0x6F804000, rd, rn, rm, lane)

def fmls_4s_elt(rd, rn, rm, lane):
    return _byelt(0x4F805000, rd, rn, rm, lane)

def fmla_2s_elt(rd, rn, rm, lane):
    return _byelt2s(0x0F801000, rd, rn, rm, lane)

def fmls_2s_elt(rd, rn, rm, lane):
    return _byelt2s(0x0F805000, rd, rn, rm, lane)

def fmul_2s_elt(rd, rn, rm, lane):
    return _byelt2s(0x0F809000, rd, rn, rm, lane)

def fmulx_2s_elt(rd, rn, rm, lane):
    return _byelt2s(0x2F809000, rd, rn, rm, lane)

def fmul_2d_elt(rd, rn, rm, lane):
    return _fpdl(0x4FC09000, rd, rn, rm, lane)

def fmla_s_lane(rd, rn, rm, lane):
    return _byelt(0x5F801000, rd, rn, rm, lane)

def fmls_s_lane(rd, rn, rm, lane):
    return _byelt(0x5F805000, rd, rn, rm, lane)

def fmul_s_lane(rd, rn, rm, lane):
    return _byelt(0x5F809000, rd, rn, rm, lane)

def fmulx_s_lane(rd, rn, rm, lane):
    return _byelt(0x7F809000, rd, rn, rm, lane)

def fmla_d_lane(rd, rn, rm, lane):
    return _fpdl(0x5FC01000, rd, rn, rm, lane)

def fmls_d_lane(rd, rn, rm, lane):
    return _fpdl(0x5FC05000, rd, rn, rm, lane)

def fmul_d_lane(rd, rn, rm, lane):
    return _fpdl(0x5FC09000, rd, rn, rm, lane)

def fmulx_d_lane(rd, rn, rm, lane):
    return _fpdl(0x7FC09000, rd, rn, rm, lane)


def fmls_2d_elt(rd, rn, rm, lane):
    return _fpdl(0x4FC05000, rd, rn, rm, lane)


def fmulx_4s_elt(rd, rn, rm, lane):
    return _byelt(0x6F809000, rd, rn, rm, lane)


def sqdmulh_4s_elt(rd, rn, rm, lane):
    return _byelt(0x4F80C000, rd, rn, rm, lane)


def sqrdmulh_4s_elt(rd, rn, rm, lane):
    return _byelt(0x4F80D000, rd, rn, rm, lane)


def _wide_elt(base, rd, rn, rm, lane):
    if rd > 31 or rn > 31 or rm > 15 or lane > 3:
        return None
    return le(base | ((lane & 1) << 20) | (((lane >> 1) & 1) << 21)
              | ((lane >> 2) << 11) | ((rm & 0xF) << 16) | (rn << 5) | rd)


def smlal_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x0F402000, rd, rn, rm, lane)

def cmeq_2d(rd, rn, rm):
    return _vec3(0x6EE08C00, rd, rn, rm)

def cmge_2d(rd, rn, rm):
    return _vec3(0x4EE03C00, rd, rn, rm)

def cmgt_2d(rd, rn, rm):
    return _vec3(0x4EE03400, rd, rn, rm)

def cmhi_2d(rd, rn, rm):
    return _vec3(0x6EE03400, rd, rn, rm)

def cmhs_2d(rd, rn, rm):
    return _vec3(0x6EE03C00, rd, rn, rm)

def cmlt_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EE0A800 | (rn << 5) | rd)

def cmle_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE09800 | (rn << 5) | rd)

def cmge_2s(rd, rn, rm):
    return _vec3(0x0EA03C00, rd, rn, rm)

def cmgt_2s(rd, rn, rm):
    return _vec3(0x0EA03400, rd, rn, rm)

def cmhi_2s(rd, rn, rm):
    return _vec3(0x2EA03400, rd, rn, rm)

def cmhs_2s(rd, rn, rm):
    return _vec3(0x2EA03C00, rd, rn, rm)

def cmlt_2s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0EA0A800 | (rn << 5) | rd)

def cmle_2s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2EA09800 | (rn << 5) | rd)

def sqabs_4h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x0E607800 | (rn << 5) | rd)

def sqneg_4h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x2E607800 | (rn << 5) | rd)

def sqadd_2s(rd, rn, rm):
    return _vec3(0x0EA00C00, rd, rn, rm)

def uqadd_2s(rd, rn, rm):
    return _vec3(0x2EA00C00, rd, rn, rm)

def sqsub_2s(rd, rn, rm):
    return _vec3(0x0EA02C00, rd, rn, rm)

def uqsub_2s(rd, rn, rm):
    return _vec3(0x2EA02C00, rd, rn, rm)

def sqrdmulh_2s(rd, rn, rm):
    return _vec3(0x2EA0B400, rd, rn, rm)

def sqshl_4h(rd, rn, rm):
    return _vec3(0x0E604C00, rd, rn, rm)

def uqshl_4h(rd, rn, rm):
    return _vec3(0x2E604C00, rd, rn, rm)

def sqrshl_4h(rd, rn, rm):
    return _vec3(0x0E605C00, rd, rn, rm)

def uqrshl_4h(rd, rn, rm):
    return _vec3(0x2E605C00, rd, rn, rm)

def mul_4h(rd, rn, rm):
    return _vec3(0x0E609C00, rd, rn, rm)

def mul_4s(rd, rn, rm):
    return _vec3(0x4EA09C00, rd, rn, rm)

def mla_8b(rd, rn, rm):
    return _vec3(0x0E209400, rd, rn, rm)

def mla_4h(rd, rn, rm):
    return _vec3(0x0E609400, rd, rn, rm)

def mla_8h(rd, rn, rm):
    return _vec3(0x4E609400, rd, rn, rm)

def mla_2s(rd, rn, rm):
    return _vec3(0x0EA09400, rd, rn, rm)

def mla_4s(rd, rn, rm):
    return _vec3(0x4EA09400, rd, rn, rm)

def mls_8b(rd, rn, rm):
    return _vec3(0x2E209400, rd, rn, rm)

def mls_16b(rd, rn, rm):
    return _vec3(0x6E209400, rd, rn, rm)

def mls_4h(rd, rn, rm):
    return _vec3(0x2E609400, rd, rn, rm)

def mls_2s(rd, rn, rm):
    return _vec3(0x2EA09400, rd, rn, rm)

def mls_4s(rd, rn, rm):
    return _vec3(0x6EA09400, rd, rn, rm)

def pmul_8b(rd, rn, rm):
    return _vec3(0x2E209C00, rd, rn, rm)


def sqshlu_4h_b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 15:
        return None
    return le(0x2F006400 | ((0x10 | shift) << 16) | (rn << 5) | rd)

def fsqrt_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E21C000 | (rn << 5) | rd)


def fsqrt_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E61C000 | (rn << 5) | rd)


def fcvtzs_w_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E380000 | (rn << 5) | rd)


def fcvtzu_w_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E390000 | (rn << 5) | rd)


def fcvtas_w_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E640000 | (rn << 5) | rd)


def fcvtms_w_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E300000 | (rn << 5) | rd)


def fcvtpu_w_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E290000 | (rn << 5) | rd)

def addhn2_8h_s(rd, rn, rm):
    return _vec3(0x4E604000, rd, rn, rm)

def raddhn2_8h_s(rd, rn, rm):
    return _vec3(0x6E604000, rd, rn, rm)

def subhn2_4s_d(rd, rn, rm):
    return _vec3(0x4EA06000, rd, rn, rm)

def rsubhn2_8h_s(rd, rn, rm):
    return _vec3(0x6E606000, rd, rn, rm)

def _sri_sli(base, immh, rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(base | (immh << 16) | (rn << 5) | rd)


def sri_2d(rd, rn, shift):
    if shift == 0 or shift > 63:
        return None
    return _sri_sli(0x6F004400, 0x80 - shift, rd, rn)


def sli_2d(rd, rn, shift):
    return _sri_sli(0x6F005400, 0x40 | shift, rd, rn)


def sri_4s(rd, rn, shift):
    if shift == 0 or shift > 31:
        return None
    return _sri_sli(0x6F004400, 0x40 - shift, rd, rn)


def sli_4s(rd, rn, shift):
    return _sri_sli(0x6F005400, 0x20 | shift, rd, rn)


def sri_8h(rd, rn, shift):
    if shift == 0 or shift > 15:
        return None
    return _sri_sli(0x6F004400, 0x20 - shift, rd, rn)


def sli_8h(rd, rn, shift):
    return _sri_sli(0x6F005400, 0x10 | shift, rd, rn)


def sshl_16b(rd, rn, rm):
    return _vec3(0x4E204400, rd, rn, rm)


def ushl_16b(rd, rn, rm):
    return _vec3(0x6E204400, rd, rn, rm)


def srshl_16b(rd, rn, rm):
    return _vec3(0x4E205400, rd, rn, rm)


def urshl_16b(rd, rn, rm):
    return _vec3(0x6E205400, rd, rn, rm)

def cmge_4s(rd, rn, rm):
    return _vec3(0x4EA03C00, rd, rn, rm)

def cmgt_4s(rd, rn, rm):
    return _vec3(0x4EA03400, rd, rn, rm)

def cmlt_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA0A800 | (rn << 5) | rd)

def cmle_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA09800 | (rn << 5) | rd)

def _shacc2(base, immsel, rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift >= immsel:
        return None
    return le(base | ((immsel | shift) << 16) | (rn << 5) | rd)


def srshr_8h(rd, rn, shift):
    return _shacc2(0x4F002400, 0x18, rd, rn, shift)


def urshr_8h(rd, rn, shift):
    return _shacc2(0x6F002400, 0x18, rd, rn, shift)


def ssra_8h(rd, rn, shift):
    return _shacc2(0x4F001400, 0x18, rd, rn, shift)


def usra_8h(rd, rn, shift):
    return _shacc2(0x6F001400, 0x18, rd, rn, shift)


def srsra_8h(rd, rn, shift):
    return _shacc2(0x4F003400, 0x18, rd, rn, shift)


def ursra_8h(rd, rn, shift):
    return _shacc2(0x6F003400, 0x18, rd, rn, shift)


def ssra_4s(rd, rn, shift):
    return _shacc2(0x4F001400, 0x38, rd, rn, shift)


def usra_4s(rd, rn, shift):
    return _shacc2(0x6F001400, 0x38, rd, rn, shift)


def ssra_2d(rd, rn, shift):
    return _shacc2(0x4F001400, 0x78, rd, rn, shift)


def usra_2d(rd, rn, shift):
    return _shacc2(0x6F001400, 0x78, rd, rn, shift)

def _fpdl(base, rd, rn, rm, lane):
    if rd > 31 or rn > 31 or rm > 31 or lane > 1:
        return None
    return le(base | ((lane & 1) << 11) | (rm << 16) | (rn << 5) | rd)


def fmla_2d_elt(rd, rn, rm, lane):
    return _fpdl(0x4FC01000, rd, rn, rm, lane)


def fmls_2d_d_elt(rd, rn, rm, lane):
    return _fpdl(0x4FC05000, rd, rn, rm, lane)


def fmulx_2d_elt(rd, rn, rm, lane):
    return _fpdl(0x6FC09000, rd, rn, rm, lane)

def smax_8b(rd, rn, rm):
    return _vec3(0x0E206400, rd, rn, rm)

def smax_16b(rd, rn, rm):
    return _vec3(0x4E206400, rd, rn, rm)

def smax_4h(rd, rn, rm):
    return _vec3(0x0E606400, rd, rn, rm)

def smax_2s(rd, rn, rm):
    return _vec3(0x0EA06400, rd, rn, rm)

def smin_8b(rd, rn, rm):
    return _vec3(0x0E206C00, rd, rn, rm)

def smin_4h(rd, rn, rm):
    return _vec3(0x0E606C00, rd, rn, rm)

def smin_2s(rd, rn, rm):
    return _vec3(0x0EA06C00, rd, rn, rm)

def smin_4s(rd, rn, rm):
    return _vec3(0x4EA06C00, rd, rn, rm)

def umax_16b(rd, rn, rm):
    return _vec3(0x6E206400, rd, rn, rm)

def umax_4h(rd, rn, rm):
    return _vec3(0x2E606400, rd, rn, rm)

def umax_2s(rd, rn, rm):
    return _vec3(0x2EA06400, rd, rn, rm)

def umax_4s(rd, rn, rm):
    return _vec3(0x6EA06400, rd, rn, rm)

def umin_8b(rd, rn, rm):
    return _vec3(0x2E206C00, rd, rn, rm)

def umin_4h(rd, rn, rm):
    return _vec3(0x2E606C00, rd, rn, rm)

def umin_2s(rd, rn, rm):
    return _vec3(0x2EA06C00, rd, rn, rm)

def sabd_2s(rd, rn, rm):
    return _vec3(0x0EA07400, rd, rn, rm)

def sabd_4h(rd, rn, rm):
    return _vec3(0x0E607400, rd, rn, rm)

def uabd_4h(rd, rn, rm):
    return _vec3(0x2E607400, rd, rn, rm)

def smlal_2d_s(rd, rn, rm):
    return _vec3(0x0EA08000, rd, rn, rm)

def smlsl_2d_s(rd, rn, rm):
    return _vec3(0x0EA0A000, rd, rn, rm)

def smlal2_2d_s(rd, rn, rm):
    return _vec3(0x4EA08000, rd, rn, rm)

def umaxp_8h(rd, rn, rm):
    return _vec3(0x6E60A400, rd, rn, rm)

def uqrshrn_8b_h(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 7:
        return None
    return le(0x2F009C00 | ((0x08 | shift) << 16) | (rn << 5) | rd)


def sqshrn2_4s_d(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 31:
        return None
    return le(0x4F009400 | ((0x38 | shift) << 16) | (rn << 5) | rd)


def sqrshrn2_4s_d(rd, rn, shift):
    if rd > 31 or rn > 31 or shift == 0 or shift > 31:
        return None
    return le(0x4F009C00 | ((0x38 | shift) << 16) | (rn << 5) | rd)

def fsub_2d(rd, rn, rm):
    return _vec3(0x4EE0D400, rd, rn, rm)

def frintx_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E619800 | (rn << 5) | rd)


def frinti_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE19800 | (rn << 5) | rd)


def frinta_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E218800 | (rn << 5) | rd)

def fmaxp_4s_pair(rd, rn, rm):
    return _vec3(0x6E20F400, rd, rn, rm)


def fminp_4s_pair(rd, rn, rm):
    return _vec3(0x6EA0F400, rd, rn, rm)

def sqadd_4h(rd, rn, rm):
    return _vec3(0x0E600C00, rd, rn, rm)

def uqadd_4h(rd, rn, rm):
    return _vec3(0x2E600C00, rd, rn, rm)

def sqsub_4h(rd, rn, rm):
    return _vec3(0x0E602C00, rd, rn, rm)

def uqsub_4h(rd, rn, rm):
    return _vec3(0x2E602C00, rd, rn, rm)

def sqadd_2d(rd, rn, rm):
    return _vec3(0x4EE00C00, rd, rn, rm)

def sqsub_2d(rd, rn, rm):
    return _vec3(0x4EE02C00, rd, rn, rm)

def uqsub_8b(rd, rn, rm):
    return _vec3(0x2E202C00, rd, rn, rm)

def fcmgt_2d_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EE0C800 | (rn << 5) | rd)


def fcmge_2d(rd, rn, rm):
    return _vec3(0x6E62E400, rd, rn, rm)


def fcmlt_2d_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EE0E800 | (rn << 5) | rd)

def sqdmlal2_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x4F803000, rd, rn, rm, lane)

def sqdmlsl2_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x4F807000, rd, rn, rm, lane)

def sqdmull2_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x4F80B000, rd, rn, rm, lane)

def saddl_2d_s(rd, rn, rm):
    return _vec3(0x0EA00000, rd, rn, rm)

def ssubl_2d_s(rd, rn, rm):
    return _vec3(0x0EA02000, rd, rn, rm)

def uaddl_2d_s(rd, rn, rm):
    return _vec3(0x2EA00000, rd, rn, rm)

def usubl_2d_s(rd, rn, rm):
    return _vec3(0x2EA02000, rd, rn, rm)

def saddl2_2d_s(rd, rn, rm):
    return _vec3(0x4EA00000, rd, rn, rm)

def ssubl2_2d_s(rd, rn, rm):
    return _vec3(0x4EA02000, rd, rn, rm)

def uaddl2_2d_s(rd, rn, rm):
    return _vec3(0x6EA00000, rd, rn, rm)

def usubl2_2d_s(rd, rn, rm):
    return _vec3(0x6EA02000, rd, rn, rm)

def ssubw_4s_h(rd, rn, rm):
    return _vec3(0x0E603000, rd, rn, rm)

def sshll_8h_b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 7:
        return None
    return le(0x0F00A400 | ((0x08 | shift) << 16) | (rn << 5) | rd)

def _perm(q, size, op, rd, rn, rm):
    if rd > 31 or rn > 31 or rm > 31:
        return None
    return le((q << 30) | 0x0E000000 | (size << 22) | (op << 11) | (rm << 16) | (rn << 5) | rd)

def sqdmlal2_4s_h(rd, rn, rm):
    return _vec3(0x4E609000, rd, rn, rm)

def sqdmlsl_4s_h(rd, rn, rm):
    return _vec3(0x0E60B000, rd, rn, rm)

def sqdmlsl2_4s_h(rd, rn, rm):
    return _vec3(0x4E60B000, rd, rn, rm)

def sqdmlsl_2d_s(rd, rn, rm):
    return _vec3(0x0EA0B000, rd, rn, rm)

def smull2_2d_s(rd, rn, rm):
    return _vec3(0x4EA0C000, rd, rn, rm)

def umull2_4s_h(rd, rn, rm):
    return _vec3(0x6E60C000, rd, rn, rm)

def umlal2_4s_h(rd, rn, rm):
    return _vec3(0x6E608000, rd, rn, rm)

def umlsl2_4s_h(rd, rn, rm):
    return _vec3(0x6E60A000, rd, rn, rm)

def tbl_16b_1reg(rd, rn, rm):
    return _vec3(0x4E000000 | 0x0000, rd, rn, rm)

def tbl_8b_1reg(rd, rn, rm):
    return _vec3(0x0E000000 | 0x0000, rd, rn, rm)

def tbl_16b_2reg(rd, rn, rm):
    return _vec3(0x4E000000 | 0x2000, rd, rn, rm)

def tbl_8b_2reg(rd, rn, rm):
    return _vec3(0x0E000000 | 0x2000, rd, rn, rm)

def tbl_16b_3reg(rd, rn, rm):
    return _vec3(0x4E000000 | 0x4000, rd, rn, rm)

def tbl_8b_3reg(rd, rn, rm):
    return _vec3(0x0E000000 | 0x4000, rd, rn, rm)

def tbl_16b_4reg(rd, rn, rm):
    return _vec3(0x4E000000 | 0x6000, rd, rn, rm)

def tbl_8b_4reg(rd, rn, rm):
    return _vec3(0x0E000000 | 0x6000, rd, rn, rm)

def tbx_16b_1reg(rd, rn, rm):
    return _vec3(0x4E001000 | 0x0000, rd, rn, rm)

def tbx_8b_1reg(rd, rn, rm):
    return _vec3(0x0E001000 | 0x0000, rd, rn, rm)

def tbx_16b_2reg(rd, rn, rm):
    return _vec3(0x4E001000 | 0x2000, rd, rn, rm)

def tbx_8b_2reg(rd, rn, rm):
    return _vec3(0x0E001000 | 0x2000, rd, rn, rm)

def tbx_16b_3reg(rd, rn, rm):
    return _vec3(0x4E001000 | 0x4000, rd, rn, rm)

def tbx_8b_3reg(rd, rn, rm):
    return _vec3(0x0E001000 | 0x4000, rd, rn, rm)

def tbx_16b_4reg(rd, rn, rm):
    return _vec3(0x4E001000 | 0x6000, rd, rn, rm)

def tbx_8b_4reg(rd, rn, rm):
    return _vec3(0x0E001000 | 0x6000, rd, rn, rm)


def uzp1_16b(rd, rn, rm):
    return _perm(1, 0, 3, rd, rn, rm)

def uzp1_8h(rd, rn, rm):
    return _perm(1, 1, 3, rd, rn, rm)

def uzp1_2s(rd, rn, rm):
    return _perm(0, 2, 3, rd, rn, rm)

def uzp2_16b(rd, rn, rm):
    return _perm(1, 0, 11, rd, rn, rm)

def uzp2_4h(rd, rn, rm):
    return _perm(0, 1, 11, rd, rn, rm)

def uzp2_8h(rd, rn, rm):
    return _perm(1, 1, 11, rd, rn, rm)

def uzp2_2s(rd, rn, rm):
    return _perm(0, 2, 11, rd, rn, rm)

def zip1_8b(rd, rn, rm):
    return _perm(0, 0, 7, rd, rn, rm)

def zip1_4h(rd, rn, rm):
    return _perm(0, 1, 7, rd, rn, rm)

def zip1_8h(rd, rn, rm):
    return _perm(1, 1, 7, rd, rn, rm)

def zip1_2s(rd, rn, rm):
    return _perm(0, 2, 7, rd, rn, rm)

def zip2_8b(rd, rn, rm):
    return _perm(0, 0, 15, rd, rn, rm)

def zip2_16b(rd, rn, rm):
    return _perm(1, 0, 15, rd, rn, rm)

def zip2_4h(rd, rn, rm):
    return _perm(0, 1, 15, rd, rn, rm)

def zip2_8h(rd, rn, rm):
    return _perm(1, 1, 15, rd, rn, rm)

def zip2_2s(rd, rn, rm):
    return _perm(0, 2, 15, rd, rn, rm)

def zip2_2d(rd, rn, rm):
    return _perm(1, 3, 15, rd, rn, rm)

def trn1_8h(rd, rn, rm):
    return _perm(1, 1, 5, rd, rn, rm)

def trn1_2s(rd, rn, rm):
    return _perm(0, 2, 5, rd, rn, rm)

def trn1_2d(rd, rn, rm):
    return _perm(1, 3, 5, rd, rn, rm)

def trn2_4h(rd, rn, rm):
    return _perm(0, 1, 13, rd, rn, rm)

def trn2_8h(rd, rn, rm):
    return _perm(1, 1, 13, rd, rn, rm)

def trn2_2s(rd, rn, rm):
    return _perm(0, 2, 13, rd, rn, rm)

def trn2_2d(rd, rn, rm):
    return _perm(1, 3, 13, rd, rn, rm)


def ushll_8h_b(rd, rn, shift):
    if rd > 31 or rn > 31 or shift > 7:
        return None
    return le(0x2F00A400 | ((0x08 | shift) << 16) | (rn << 5) | rd)

def uaddw_4s_h(rd, rn, rm):
    return _vec3(0x2E601000, rd, rn, rm)




def shsub_8h(rd, rn, rm):
    return _vec3(0x4E602400, rd, rn, rm)

def shsub_4s(rd, rn, rm):
    return _vec3(0x4EA02400, rd, rn, rm)

def shsub_8b(rd, rn, rm):
    return _vec3(0x0E202400, rd, rn, rm)

def srhadd_16b(rd, rn, rm):
    return _vec3(0x4E201400, rd, rn, rm)

def urhadd_8h(rd, rn, rm):
    return _vec3(0x6E601400, rd, rn, rm)

def sqadd_8b(rd, rn, rm):
    return _vec3(0x0E200C00, rd, rn, rm)

def uqadd_8b(rd, rn, rm):
    return _vec3(0x2E200C00, rd, rn, rm)

def smlsl_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x0F406000, rd, rn, rm, lane)

def umlal_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x2F402000, rd, rn, rm, lane)

def umlsl_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x2F406000, rd, rn, rm, lane)

def umull_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x2F40A000, rd, rn, rm, lane)

def umlal2_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x6F802000, rd, rn, rm, lane)

def umlsl2_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x6F806000, rd, rn, rm, lane)

def umull2_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x6F80A000, rd, rn, rm, lane)


def sqdmull_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x0F40B000, rd, rn, rm, lane)


def sqdmlal_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x0F403000, rd, rn, rm, lane)


def sqdmlsl_4s_h_elt(rd, rn, rm, lane):
    return _wide_elt(0x0F407000, rd, rn, rm, lane)


def addhn_8b(rd, rn, rm):
    return _vec3(0x0E204000, rd, rn, rm)


def raddhn_8b(rd, rn, rm):
    return _vec3(0x2E204000, rd, rn, rm)


def subhn_8b(rd, rn, rm):
    return _vec3(0x0E206000, rd, rn, rm)


def rsubhn_8b(rd, rn, rm):
    return _vec3(0x2E206000, rd, rn, rm)


def addhn_4h(rd, rn, rm):
    return _vec3(0x0E604000, rd, rn, rm)


def rsubhn_4h(rd, rn, rm):
    return _vec3(0x2E606000, rd, rn, rm)


def pmull_8h(rd, rn, rm):
    return _vec3(0x0E20E000, rd, rn, rm)


def pmull2_8h(rd, rn, rm):
    return _vec3(0x4E20E000, rd, rn, rm)


def ld1_4reg_16b(rt, rn):
    return _smult(0x4C402000, rt, rn)


def st1_4reg_16b(rt, rn):
    return _smult(0x4C002000, rt, rn)


def ld1_4reg_4s(rt, rn):
    return _smult(0x4C402800, rt, rn)


def st1_4reg_4s(rt, rn):
    return _smult(0x4C002800, rt, rn)


def ld1_3reg_16b(rt, rn):
    return _smult(0x4C406000, rt, rn)


def ld1_3reg_16b_post(rt, rn):
    return _spost(0x4C406000, rt, rn, 31)


def ld1_3reg_4s_post(rt, rn):
    return _spost(0x4C406800, rt, rn, 31)


def st1_3reg_4s_post(rt, rn):
    return _spost(0x4C806800, rt, rn, 31)


def st2_16b_post_imm(rt, rn):
    return _spost(0x4C008000, rt, rn, 31)


def st2_4s_post_x(rt, rn, rm):
    return _spost(0x4C008800, rt, rn, rm)


def sha1h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x5E280800 | (rn << 5) | rd)


def sha1su0_4s(rd, rn, rm):
    return _vec3(0x5E003000, rd, rn, rm)


def sha256h_4s(rd, rn, rm):
    return _vec3(0x5E004000, rd, rn, rm)


def sha256h2_4s(rd, rn, rm):
    return _vec3(0x5E005000, rd, rn, rm)


def sha256su0_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x5E282800 | (rn << 5) | rd)


def sha256su1_4s(rd, rn, rm):
    return _vec3(0x5E006000, rd, rn, rm)


def sha512h(rd, rn, rm):
    return _vec3(0xCE628000, rd, rn, rm)


def sha512h2(rd, rn, rm):
    return _vec3(0xCE628400, rd, rn, rm)


def sha512su0_2d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0xCEC08000 | (rn << 5) | rd)


def sha512su1_2d(rd, rn, rm):
    return _vec3(0xCE628800, rd, rn, rm)


def sm3tt1a(rd, rn, rm, index):
    if not reg(rd, rn, rm) or index > 3:
        return None
    return le(0xCE428000 | (rm << 16) | (index << 12) | (rn << 5) | rd)


def sm3tt1b(rd, rn, rm, index):
    if not reg(rd, rn, rm) or index > 3:
        return None
    return le(0xCE428400 | (rm << 16) | (index << 12) | (rn << 5) | rd)


def sm3tt2a(rd, rn, rm, index):
    if not reg(rd, rn, rm) or index > 3:
        return None
    return le(0xCE428800 | (rm << 16) | (index << 12) | (rn << 5) | rd)


def sm3tt2b(rd, rn, rm, index):
    if not reg(rd, rn, rm) or index > 3:
        return None
    return le(0xCE428C00 | (rm << 16) | (index << 12) | (rn << 5) | rd)


def sm3partw1_4s(rd, rn, rm):
    return _vec3(0xCE62C000, rd, rn, rm)


def sm3partw2_4s(rd, rn, rm):
    return _vec3(0xCE62C400, rd, rn, rm)


def sm4e_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0xCEC08400 | (rn << 5) | rd)


def sm4ekey_4s(rd, rn, rm):
    return _vec3(0xCE62C800, rd, rn, rm)


def pmull_1q(rd, rn, rm):
    return _vec3(0x0EE2E000, rd, rn, rm)


def pmull2_1q(rd, rn, rm):
    return _vec3(0x4EE2E000, rd, rn, rm)


def aese_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E284800 | (rn << 5) | rd)


def aesd_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E285800 | (rn << 5) | rd)


def aesmc_16b(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E286800 | (rn << 5) | rd)


def saddlv_s_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E703800 | (rn << 5) | rd)


def uaddlv_s_8h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E703800 | (rn << 5) | rd)


def saddlv_d_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EB03800 | (rn << 5) | rd)


def uaddlv_d_4s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EB03800 | (rn << 5) | rd)


def ld1_4h(rt, rn):
    return _smult(0x0C407400, rt, rn)


def st1_4h(rt, rn):
    return _smult(0x0C007400, rt, rn)


def ld1_2s(rt, rn):
    return _smult(0x0C407800, rt, rn)


def ld1_1d(rt, rn):
    return _smult(0x0C407C00, rt, rn)


def st1_1d(rt, rn):
    return _smult(0x0C007C00, rt, rn)


def ld2_4h_post_imm(rt, rn):
    return _spost(0x0C408400, rt, rn, 31)


def ld2_2s(rt, rn):
    return _smult(0x0C408800, rt, rn)


def st2_2s_post_imm(rt, rn):
    return _spost(0x0C008800, rt, rn, 31)


def sqadd_8h(rd, rn, rm):
    return _vec3(0x4E600C00, rd, rn, rm)


def uqadd_8h(rd, rn, rm):
    return _vec3(0x6E600C00, rd, rn, rm)


def sqsub_8h_wide(rd, rn, rm):
    return _vec3(0x4E602C00, rd, rn, rm)


def uqsub_16b(rd, rn, rm):
    return _vec3(0x6E202C00, rd, rn, rm)


def sqsub_8b(rd, rn, rm):
    return _vec3(0x0E202C00, rd, rn, rm)


def uqadd_2s(rd, rn, rm):
    return _vec3(0x2EA00C00, rd, rn, rm)


def uqsub_2s(rd, rn, rm):
    return _vec3(0x2EA02C00, rd, rn, rm)


def cmge_16b_wide(rd, rn, rm):
    return _vec3(0x4E203C00, rd, rn, rm)


def cmgt_8h_wide(rd, rn, rm):
    return _vec3(0x4E603400, rd, rn, rm)


def cmhi_16b(rd, rn, rm):
    return _vec3(0x6E203400, rd, rn, rm)


def cmhs_8h(rd, rn, rm):
    return _vec3(0x6E603C00, rd, rn, rm)


def cmeq_16b(rd, rn, rm):
    return _vec3(0x6E208C00, rd, rn, rm)


def cmlt_8h_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4E60A800 | (rn << 5) | rd)


def cmle_16b_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6E209800 | (rn << 5) | rd)


def smin_16b(rd, rn, rm):
    return _vec3(0x4E206C00, rd, rn, rm)


def umin_4s(rd, rn, rm):
    return _vec3(0x6EA06C00, rd, rn, rm)


def umax_8h(rd, rn, rm):
    return _vec3(0x6E606400, rd, rn, rm)


def fcmgt_4s_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA0C800 | (rn << 5) | rd)


def fcmge_4s_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EA0C800 | (rn << 5) | rd)


def fcmeq_4s_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x4EA0D800 | (rn << 5) | rd)


def fcmle_2d_zero(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x6EE0D800 | (rn << 5) | rd)


def _byelt2d(base, rd, rn, rm, lane):
    if rd > 31 or rn > 31 or rm > 31 or lane > 3:
        return None
    return le(base | ((lane & 1) << 21) | ((lane >> 1) << 11)
              | ((rm & 0xF) << 16) | ((rm >> 4) << 20) | (rn << 5) | rd)


def sqdmull_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x0F80B000, rd, rn, rm, lane)


def sqdmlal_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x0F803000, rd, rn, rm, lane)


def sqdmlsl_2d_s_elt(rd, rn, rm, lane):
    return _byelt2d(0x0F807000, rd, rn, rm, lane)


def fcvtps_2d_v(rd, rn):
    return _fconv(0x4EE1A800, 0x4EE1A800, True, rd, rn)


def fcvtpu_2d_v(rd, rn):
    return _fconv(0x6EE1A800, 0x6EE1A800, True, rd, rn)


def fcvtas_4s_v(rd, rn):
    return _fconv(0x4E21C800, 0x4E21C800, True, rd, rn)


def fcvtau_4s_v(rd, rn):
    return _fconv(0x6E21C800, 0x6E21C800, True, rd, rn)


def fcvtms_4s_v(rd, rn):
    return _fconv(0x4E21B800, 0x4E21B800, True, rd, rn)


def fcvtmu_4s_v(rd, rn):
    return _fconv(0x6E21B800, 0x6E21B800, True, rd, rn)


def fcvtns_2d_v(rd, rn):
    return _fconv(0x4E61A800, 0x4E61A800, True, rd, rn)


def fcvtnu_2d_v(rd, rn):
    return _fconv(0x6E61A800, 0x6E61A800, True, rd, rn)


def frinta_2d(rd, rn):
    return _fconv(0x6E618800, 0x6E618800, True, rd, rn)


def frinti_4s(rd, rn):
    return _fconv(0x6EA19800, 0x6EA19800, True, rd, rn)


def frintp_2d(rd, rn):
    return _fconv(0x4EE18800, 0x4EE18800, True, rd, rn)


def frintx_4s(rd, rn):
    return _fconv(0x6E219800, 0x6E219800, True, rd, rn)


def frintz_2d(rd, rn):
    return _fconv(0x4EE19800, 0x4EE19800, True, rd, rn)


def frecpe_2d(rd, rn):
    return _fconv(0x4EE1D800, 0x4EE1D800, True, rd, rn)


def frsqrte_2d(rd, rn):
    return _fconv(0x6EE1D800, 0x6EE1D800, True, rd, rn)


def addp_16b(rd, rn, rm):
    return _vec3(0x4E20BC00, rd, rn, rm)


def addp_4h(rd, rn, rm):
    return _vec3(0x0E60BC00, rd, rn, rm)


def sqsub_4s(rd, rn, rm):
    return _vec3(0x4EA02C00, rd, rn, rm)


def uqsub_8h(rd, rn, rm):
    return _vec3(0x6E602C00, rd, rn, rm)


def uqadd_4s(rd, rn, rm):
    return _vec3(0x6EA00C00, rd, rn, rm)


def saddw2_8b_h(rd, rn, rm):
    return _vec3(0x4E221000, rd, rn, rm)


def saddw2_4s_h(rd, rn, rm):
    return _vec3(0x4E621000, rd, rn, rm)


def uaddw2_4s_h(rd, rn, rm):
    return _vec3(0x6E621000, rd, rn, rm)


def saddw_8b_h(rd, rn, rm):
    return _vec3(0x0E201000, rd, rn, rm)


def ssubw_8b_h(rd, rn, rm):
    return _vec3(0x0E203000, rd, rn, rm)


def uaddw_8b_h(rd, rn, rm):
    return _vec3(0x2E201000, rd, rn, rm)


def usubw_8b_h(rd, rn, rm):
    return _vec3(0x2E203000, rd, rn, rm)


def saddw_4s_h(rd, rn, rm):
    return _vec3(0x0E601000, rd, rn, rm)


def usubw_4s_h(rd, rn, rm):
    return _vec3(0x2E603000, rd, rn, rm)


def ssubw2_4s_h(rd, rn, rm):
    return _vec3(0x4E603000, rd, rn, rm)


def usubw2_4s_h(rd, rn, rm):
    return _vec3(0x6E603000, rd, rn, rm)


def fp_imm8_d_bits(imm8):
    sign = (imm8 >> 7 & 1) << 63
    e = imm8 >> 4 & 7
    m = imm8 & 15
    biased = e + 1016 if imm8 & 0x40 else e + 1024
    return sign | (biased << 52) | (m << 48)


def fp_imm8_d(bits):
    for imm8 in range(256):
        if fp_imm8_d_bits(imm8) == bits:
            return imm8
    return None


def fp_imm8_s_bits(imm8):
    sign = (imm8 >> 7 & 1) << 31
    e = imm8 >> 4 & 7
    m = imm8 & 15
    biased = e + 120 if imm8 & 0x40 else e + 128
    return sign | (biased << 23) | (m << 19)


def fp_imm8_s(bits):
    for imm8 in range(256):
        if fp_imm8_s_bits(imm8) == bits:
            return imm8
    return None


def _ldst1(base, rt, rn):
    if rt > 31 or rn > 31:
        return None
    return le(base | (rn << 5) | rt)


def ld1_16b(rt, rn):
    return _ldst1(0x4C407000, rt, rn)


def ld1_4s(rt, rn):
    return _ldst1(0x4C407800, rt, rn)


def ld1_2reg_16b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return _ldst1(0x4C40A000, rt, rn)


def ld1_2reg_4s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return _ldst1(0x4C40A800, rt, rn)


def st1_16b(rt, rn):
    return _ldst1(0x4C007000, rt, rn)


def st1_4s(rt, rn):
    return _ldst1(0x4C007800, rt, rn)


def st1_2reg_16b(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return _ldst1(0x4C00A000, rt, rn)


def st1_2reg_4s(rt, rn):
    if rt > 30 or rn > 31:
        return None
    return _ldst1(0x4C00A800, rt, rn)


def _fma(base, rd, rn, rm, ra):
    if rd > 31 or rn > 31 or rm > 31 or ra > 31:
        return None
    return le(base | (rm << 16) | (ra << 10) | (rn << 5) | rd)


def fmadd_d(rd, rn, rm, ra):
    return _fma(0x1F420000, rd, rn, rm, ra)


def fmsub_d(rd, rn, rm, ra):
    return _fma(0x1F428000, rd, rn, rm, ra)


def fnmadd_d(rd, rn, rm, ra):
    return _fma(0x1F620000, rd, rn, rm, ra)


def fnmsub_d(rd, rn, rm, ra):
    return _fma(0x1F628000, rd, rn, rm, ra)


def fmadd_s(rd, rn, rm, ra):
    return _fma(0x1F020000, rd, rn, rm, ra)


def fmsub_s(rd, rn, rm, ra):
    return _fma(0x1F028000, rd, rn, rm, ra)


def fnmadd_s(rd, rn, rm, ra):
    return _fma(0x1F220000, rd, rn, rm, ra)


def fnmsub_s(rd, rn, rm, ra):
    return _fma(0x1F228000, rd, rn, rm, ra)


def fabs_d(rd, rn):
    return _fconv(0x1E60C000, 0x1E20C000, True, rd, rn)


def fabs_s(rd, rn):
    return _fconv(0x1E60C000, 0x1E20C000, False, rd, rn)


def fneg_d(rd, rn):
    return _fconv(0x1E614000, 0x1E214000, True, rd, rn)


def fneg_s(rd, rn):
    return _fconv(0x1E614000, 0x1E214000, False, rd, rn)


def fmov_d_x(rd, rn):
    return _fconv(0x9E670000, 0x1E270000, True, rd, rn)


def fmov_x_d(rd, rn):
    return _fconv(0x9E660000, 0x1E260000, True, rd, rn)


def fmov_s_w(rd, rn):
    return _fconv(0x9E670000, 0x1E270000, False, rd, rn)


def fmov_w_s(rd, rn):
    return _fconv(0x9E660000, 0x1E260000, False, rd, rn)


def fcvt_d_h(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1EE2C000 | (rn << 5) | rd)


def fcvt_h_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E63C000 | (rn << 5) | rd)


def _fcmp(base_d, base_s, double, rn, rm):
    if rn > 31 or rm > 31:
        return None
    return le((base_d if double else base_s) | (rm << 16) | (rn << 5))


def fcmp_d(rn, rm):
    return _fcmp(0x1E602000, 0x1E202000, True, rn, rm)


def fcmp_s(rn, rm):
    return _fcmp(0x1E602000, 0x1E202000, False, rn, rm)


def fcmp_d_zero(rn):
    if rn > 31:
        return None
    return le(0x1E602008 | (rn << 5))


def fcmp_s_zero(rn):
    if rn > 31:
        return None
    return le(0x1E202008 | (rn << 5))


def fcsel_d(rd, rn, rm, cond):
    if rd > 31 or rn > 31 or rm > 31 or cond > 15:
        return None
    return le(0x1E600C00 | (rm << 16) | (cond << 12) | (rn << 5) | rd)


def _fconv(base_d, base_s, double, rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le((base_d if double else base_s) | (rn << 5) | rd)


def scvtf_d(rd, rn):
    return _fconv(0x9E620000, 0x1E620000, True, rd, rn)


def ucvtf_d(rd, rn):
    return _fconv(0x9E630000, 0x1E630000, True, rd, rn)


def fcvtzs_x(rd, rn):
    return _fconv(0x9E780000, 0x1E780000, True, rd, rn)


def fcvtzu_x(rd, rn):
    return _fconv(0x9E790000, 0x1E790000, True, rd, rn)


def fcvt_d_s(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E22C000 | (rn << 5) | rd)


def fcvt_s_d(rd, rn):
    if rd > 31 or rn > 31:
        return None
    return le(0x1E624000 | (rn << 5) | rd)


def fmov_d(rd, rn):
    return _fconv(0x1E604000, 0x1E204000, True, rd, rn)


def fmov_s(rd, rn):
    return _fconv(0x1E604000, 0x1E204000, False, rd, rn)


def ldr_d_uimm(rt, rn, byte_offset):
    if rt > 31 or rn > 31 or byte_offset % 8 or byte_offset > 32760:
        return None
    return le(0xFD400000 | ((byte_offset // 8) << 10) | (rn << 5) | rt)


def str_d_uimm(rt, rn, byte_offset):
    if rt > 31 or rn > 31 or byte_offset % 8 or byte_offset > 32760:
        return None
    return le(0xFD000000 | ((byte_offset // 8) << 10) | (rn << 5) | rt)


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


def ldr_w_pre(rt, rn, imm9):
    return _idx(0xB8400C00, rt, rn, imm9, False)


def str_w_pre(rt, rn, imm9):
    return _idx(0xB8000C00, rt, rn, imm9, False)


def ldr_w_post(rt, rn, imm9):
    return _idx(0xB8400400, rt, rn, imm9, True)


def str_w_post(rt, rn, imm9):
    return _idx(0xB8000400, rt, rn, imm9, True)


def _excl(base, rs, rt, rn):
    if rs > 31 or rt > 31 or rn > 31:
        return None
    return le(base | (rs << 16) | (rn << 5) | rt)


def ldxr_x(rt, rn):
    return _excl(0xC85F7C00, 31, rt, rn)


def stxr_x(rs, rt, rn):
    return _excl(0xC8007C00, rs, rt, rn)


def ldxr_w(rt, rn):
    return _excl(0x885F7C00, 31, rt, rn)


def stxr_w(rs, rt, rn):
    return _excl(0x88007C00, rs, rt, rn)


def ldaxr_x(rt, rn):
    return _excl(0xC85FFC00, 31, rt, rn)


def stlxr_x(rs, rt, rn):
    return _excl(0xC800FC00, rs, rt, rn)


def ldaxr_w(rt, rn):
    return _excl(0x885FFC00, 31, rt, rn)


def stlxr_w(rs, rt, rn):
    return _excl(0x8800FC00, rs, rt, rn)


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
    return le(0xD5033F9F)


def dmb_sy():
    return le(0xD5033FBF)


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
    ldr_w_pre, str_w_pre, ldr_w_post, str_w_post, ldxr_x, stxr_x, ldxr_w, stxr_w,
    ldaxr_x, stlxr_x, ldaxr_w, stlxr_w,
    fadd_d, fadd_s, fsub_d, fsub_s, fmul_d, fmul_s, fdiv_d, fdiv_s,
    fabd_s, fabd_d, fnmul_s, fnmul_d,
    ld2_8b, ld2_4h, ld2_2d, st2_8b, st2_2s, st2_2d,
    ld3_3reg_8b, ld3_3reg_4h, ld3_3reg_8h, ld3_3reg_2s, ld3_3reg_2d, st3_3reg_8b, st3_3reg_4h, st3_3reg_8h, st3_3reg_2s, st3_3reg_2d, ld4_4reg_8b, ld4_4reg_4h, ld4_4reg_8h, ld4_4reg_2s, ld4_4reg_2d, st4_4reg_8b, st4_4reg_4h, st4_4reg_8h, st4_4reg_2s, st4_4reg_2d,
    ld1_8b, ld1_8h, ld1r_8b, ld1r_1d, ld2r_8b, ld2r_4h, ld2r_2s, ld2r_1d, ld3r_8b, ld3r_4h, ld3r_2s, ld3r_1d, ld4r_8b, ld4r_4h, ld4r_2s, ld4r_1d,
    ld1_2reg_8b, ld1_2reg_4h, ld1_2reg_8h, ld1_2reg_2s, ld1_2reg_2d, ld1_3reg_8b, ld1_3reg_8h, ld1_3reg_2s, ld1_3reg_2d, ld1_4reg_8b, ld1_4reg_4h, ld1_4reg_8h, ld1_4reg_2s, ld1_4reg_2d, st1_2reg_4h, st1_2reg_2d, st1_3reg_8b, st1_3reg_2d, st1_4reg_2s,
    ld1_lane_b, ld1_lane_h, ld1_lane_s, ld1_lane_d, st1_lane_b, st1_lane_h, st1_lane_s, st1_lane_d,
    ld2_lane_s, ld2_lane_d, ld3_lane_s, ld3_lane_d, ld4_lane_s, ld4_lane_d, st2_lane_s, st2_lane_d, st3_lane_s, st3_lane_d, st4_lane_s, st4_lane_d,
    ld2_lane_b, ld2_lane_h, ld3_lane_b, ld3_lane_h, ld4_lane_b, ld4_lane_h, st2_lane_b, st2_lane_h, st3_lane_b, st3_lane_h, st4_lane_b, st4_lane_h,
    dup_8b_elt, dup_4h_elt, dup_2s_elt,
    sqshlu_8b, sqshlu_16b, sqshlu_4h, sqshlu_8h, sqshlu_2s, sqshlu_4s, sqshlu_2d,
    sqshl_8b_imm, sqshl_16b_imm, sqshl_8h_imm, sqshl_2s_imm, sqshl_4s_imm_dup, sqshl_2d_imm_dup, uqshl_8b_imm, uqshl_16b_imm, uqshl_4h_imm, uqshl_8h_imm, uqshl_2s_imm, uqshl_2d_imm_dup,
    scvtf_v_2s_f, ucvtf_v_2s_f, fcvtzs_v_2s_f, fcvtzu_v_2s_f,
    fcvtps_w_s, fcvtau_w_s, fcvtns_w_s, fcvtnu_w_s, fcvtmu_w_s, fcvtps_w_d, fcvtau_w_d, fcvtns_w_d, fcvtnu_w_d, fcvtmu_w_d, fcvtms_w_d, fcvtpu_w_d,
    fcvtzs_w_s_f, fcvtzu_w_s_f, fcvtzs_w_d_f, fcvtzu_w_d_f,
    fcvtps_s, fcvtpu_s, fcvtms_s, fcvtmu_s, fcvtas_s, fcvtau_s, fcvtns_s, fcvtnu_s,
    scvtf_v_2s_f, ucvtf_v_2s_f, fcvtzs_v_2s_f, fcvtzu_v_2s_f,
    shl_8b, shl_16b, sli_2s, sli_4h, sri_2s, sri_4h,
    sqshrun_4h_s, sqshrun2_4s_d,
    smlal2_8h_b, smlsl_8h_b, smlsl2_8h_b, smull_8h_b, smull2_8h_b, umlal_8h_b, umlal2_8h_b, umull2_8h_b,
    sqdmulh_2s, sqrdmulh_2s, sqdmulh_8h, sqrdmulh_8h,
    smlal_8h_b, smlal2_8h_b, smlsl_8h_b, smlsl2_8h_b, smull_8h_b, smull2_8h_b, umlal_8h_b, umlal2_8h_b, umull2_8h_b,
    dup_8b_elt, dup_4h_elt, dup_2s_elt,
    cmeq_4h_zero, cmeq_2s_zero, cmeq_8b_zero, cmeq_2d_zero, cmlt_4h_zero, cmlt_2s_zero, cmlt_2d_zero, cmle_4h_zero, cmle_2s_zero, cmge_4h_zero, cmgt_4h_zero, movi_8b_zero, movi_4h_zero, movi_8h_zero, movi_2s_zero,
    sqshl_8b, sqshl_16b, sqshl_8h_r, uqshl_8b, uqshl_16b, uqshl_8h, uqshl_2s, sqrshl_8b, sqrshl_16b, sqrshl_8h, sqrshl_2s, sqrshl_2d, uqrshl_8b, uqrshl_16b, uqrshl_8h, uqrshl_2s,
    sshl_8b, sshl_4h, sshl_2s, sshl_2d, sshl_8h, ushl_8b, ushl_4h, ushl_8h, ushl_2s, ushl_2d,
    urhadd_8b, urhadd_4h, urhadd_2s, srhadd_8b, srhadd_4h, srhadd_2s, shadd_8b, shadd_4h, shadd_2s, uhadd_4h, uhadd_2s, uhsub_8b, uhsub_4h, uhsub_2s, shsub_4h, shsub_2s,
    addp_2s, addp_8b, faddp_2s,
    addp_2s, addp_8b, addp_4h, faddp_2s,
    sshl_8b, sshl_4h, sshl_2s, sshl_2d, sshl_8h, ushl_8b, ushl_16b, ushl_4h, ushl_8h, ushl_2s, ushl_2d,
    sqshl_8b, sqshl_16b, sqshl_8h_r, uqshl_8b, uqshl_16b, uqshl_8h, uqshl_2s, sqrshl_8b, sqrshl_16b, sqrshl_8h, sqrshl_2s, sqrshl_4s, sqrshl_2d, uqrshl_8b, uqrshl_16b, uqrshl_8h, uqrshl_2s, uqrshl_4s,
    sqshl_8b, sqshl_16b, sqshl_8h_r, uqshl_8b, uqshl_16b, uqshl_8h, uqshl_4h, uqshl_2s, sqrshl_8b, sqrshl_16b, sqrshl_8h, sqrshl_2s, sqrshl_4s, sqrshl_2d, uqrshl_8b, uqrshl_16b, uqrshl_8h, uqrshl_4h, uqrshl_2s, uqrshl_4s,
    cmtst_4h, cmtst_2s,
    saddw2_2d_s, ssubw2_2d_s, uaddw2_2d_s, usubw2_2d_s,
    ld2_8b, ld2_4h, ld2_2s, ld2_2d, st2_8b, st2_4h, st2_2s, st2_2d,
    fmadd_d, fmsub_d, fnmadd_d, fnmsub_d, fmadd_s, fmsub_s, fnmadd_s, fnmsub_s,
    fabs_d, fabs_s, fneg_d, fneg_s,
    fmov_d_x, fmov_x_d, fmov_s_w, fmov_w_s, fcvt_d_h, fcvt_h_d,
    fmov_d_imm, fmov_s_imm, scvtf_d_w, ucvtf_d_w, fcvtzs_w_d, fcvtzu_w_d,
    fcvtzs_x_s, fcvt_s_h, fcvt_h_s, add_16b, sub_16b, mul_8h, and_16b,
    orr_16b, eor_16b, fadd_4s, fadd_2d, fsub_4s, fmul_4s, fmul_2d, fdiv_2d,
    ldr_q_uimm, str_q_uimm, movi_16b_zero, movi_4s_zero, movi_2d_zero, fmla_4s,
    fmla_2d, dup_4s_w, umov_w_b, umov_w_h, umov_w_s, ins_b_w, ins_h_w, ins_s_w,
    sqdmulh_4h, sqrdmulh_4h, umov_x_d, ins_d_x, sshr_16b, ushr_16b, ushr_8h,
    sshr_4s, shl_4s, smull_4s_h, smull2_4s_h, umull_4s_h, addv_h_4h, addv_s_4s,
    frinta_2d, frinti_4s, frintp_2d, frintx_4s, frintz_2d, frecpe_2d, frsqrte_2d,
    frintn_s, frintn_d, frintp_s, frintp_d, frintm_s, frintm_d, frintz_s, frintz_d, frinta_s, frinta_d, frintx_s, frintx_d, frinti_s, frinti_d,
    frintn_s, frintn_d, frintp_s, frintp_d, frintm_s, frintm_d, frintz_s, frintz_d, frinta_s, frinta_d, frintx_s, frintx_d, frinti_s, frinti_d,
    fcvtps_2d_v, fcvtpu_2d_v, fcvtas_4s_v, fcvtau_4s_v, fcvtms_4s_v, fcvtmu_4s_v,
    fcvtns_2d_v, fcvtnu_2d_v,
    fcmgt_4s_zero, fcmge_4s_zero, fcmeq_4s_zero, fcmle_2d_zero,
    cmge_16b_wide, cmgt_8h_wide, cmhi_16b, cmhs_8h, cmeq_16b, cmlt_8h_zero,
    cmle_16b_zero, smin_16b, umin_4s, umax_8h,
    saddw_8b_h, ssubw_8b_h, uaddw_8b_h, usubw_8b_h, saddw_4s_h, usubw_4s_h, ssubw2_4s_h, usubw2_4s_h,
    addp_16b, addp_4h, sqsub_4s, uqsub_8h, uqadd_4s, saddw2_8b_h, saddw2_4s_h, uaddw2_4s_h,
    sqadd_8h, uqadd_8h, sqsub_8h_wide, uqsub_16b, sqsub_8b, uqadd_2s, uqsub_2s,
    addv_s_4s_pair, addp_d_2d, saddlv_h_8b, saddlv_s_8h, uaddlv_s_8h, saddlv_d_4s, uaddlv_d_4s, sqadd_16b, uqadd_16b, sqsub_8h,
    sqxtn_4h_s, sqxtn2_8h_s, addhn_4h, raddhn_4h, mla_16b, mls_8h, fmax_4s,
    fmin_2d, fmaxnm_4s, fcmeq_4s, fcmge_4s, fcmgt_4s, fcmle_4s_zero,
    fcmlt_4s_zero, cmge_16b, cmgt_8h, cmeq_4s, cmtst_16b, fcvtl_4s_h, fcvtl2_4s_h,
    fcvtn_4h_s, fcvtn2_8h_s, zip1_4s, zip2_4s, zip1_16b, uzp1_4s, uzp2_4s,
    fcvtas_w_s, fcvtms_x_d, fcvtps_x_d, trn1_4s, trn2_4s, trn1_16b, trn2_16b,
    sqdmulh_4s, sqdmull_4s_h, sqdmull2_4s_h, smlal_4s_h, umlal_4s_h, pmul_16b,
    cmhs_16b, cmhi_4s, cmle_8h_zero, cmlt_16b_zero, fcmeq_2d, fcmge_2d_zero,
    saddlp_4h_b, uaddlp_4s_h, sadalp_4s_h, suqadd_8h, usqadd_8h, sqabs_8h,
    sqneg_8h, cls_4s, clz_16b, rbit_16b, rev16_16b, cnt_16b,
    rev64_16b, rev64_8b, rev64_8h, rev64_4h, rev64_2s, rev32_8b,
    rev32_4h, rev32_8h, rev16_8b, rbit_8b,
    cls_16b, cls_8b, cls_8h, cls_4h, cls_2s, clz_8b, clz_4h, clz_8h, clz_2s, clz_4s, cnt_8b, abs_8b, abs_4h, abs_8h, abs_2s, abs_2d,
    neg_8b, neg_16b, neg_4h, neg_2s, neg_4s, saddlp_8h_16b, saddlp_4h_8b, saddlp_4s_8h, saddlp_2s_4h, saddlp_2d_4s, uaddlp_4h_8b, uaddlp_2s_4h, uaddlp_2d_4s, sadalp_8h_16b, sadalp_2s_4h, sadalp_2d_4s, uadalp_4h_8b, uadalp_8h_16b, uadalp_2s_4h, uadalp_4s_8h, uadalp_2d_4s,
    sqshrun_8b_h, sqrshrun_8b_h, sqshrn_8b_h, uqxtn_8b_h, shrn_8b_h, rshrn_8b_h,
    sqshrun2_16b_h, sqshrun2_8h_s, sqshrn2_8h_s, sqrshrn2_16b_h, sqrshrn2_8h_s,
    sqrshrun2_16b_h, sqrshrun2_8h_s, uqrshrn2_16b_h, uqrshrn2_8h_s, uqrshrn2_4s_d,
    uqshrn2_8h_s, uqshrn2_4s_d, shrn2_8h_s, shrn2_4s_d, rshrn2_8h_s, rshrn2_4s_d,
    fcvtl_2d_s, fcvtl2_2d_s, fcvtn_2s_d, fcvtn2_4s_d, sxtl_4s_h, uxtl_8b_h,
    sxtl2_8h_b, uxtl2_8h_b, sxtl2_4s_h, uxtl2_4s_h, ucvtf_v_2d, suqadd_4s,
    suqadd_2d, usqadd_4s, usqadd_2d, suqadd_4h, suqadd_2s, usqadd_4h, usqadd_2s, sshll_4s_h, sshll2_8h_b, ushll2_8h_b,
    sshll2_4s_h, ushll2_4s_h, addv_b_8b, smaxv_h_8h, umaxv_h_8h, sminv_h_8h, fminv_4s,
    fmax_2d, fmin_4s, fmaxp_2d, fminp_2d, fmaxnmp_4s, fminnmp_4s, fmaxnmp_2d,
    fminnmp_2d, fminnm_2d, sqabs_8b, sqabs_2s, sqabs_2d, sqneg_8b, sqneg_2d,
    smaxp_8h, smaxp_4s, sminp_8h, sminp_16b, umaxp_4s, umaxp_16b, uminp_4s,
    uminp_16b, sabd_8b, sabd_16b, sabd_4s, uabd_8b, uabd_8h, uabd_4s,
    sabdl_8h_b, sabdl_4s_h, sabdl_2d_s, sabdl2_8h_b, sabdl2_4s_h, sabdl2_2d_s,
    uabdl_8h_b, uabdl_4s_h, uabdl_2d_s, uabdl2_8h_b, uabdl2_4s_h, uabdl2_2d_s,
    frecps_4s, frecps_2d, frsqrts_4s, frsqrts_2d,
    fcvtas_2d_v, fcvtms_2d_v, fcvtmu_2d_v, fcvtps_4s_v, fcvtpu_4s_v,
    sshll_2d_s, ushll_2d_s, sshll2_2d_s, ushll2_2d_s, smaxv_b_16b, umaxv_b_16b,
    sminv_b_16b, uminv_b_16b, mul_8b, mul_2s, mul_16b, smlsl_4s_h, smlsl2_4s_h,
    umlsl_2d_s, umlal_2d_s, umlal2_2d_s,
    uhadd_16b, uhadd_4s, shadd_8h, srhadd_4s, urhadd_16b, uhsub_16b,
    cmtst_8h, cmtst_4s, cmtst_2d, srshr_16b_h, urshr_8h_s, ssra_8h_s, usra_16b_h,
    srsra_16b_h, ursra_4s_d,
    suqadd_16b, suqadd_8b, usqadd_16b, usqadd_8b, shl_8h, shl_2d,
    sshr_8h, sshr_2d, ushr_4s, ushr_2s, ushr_2d,
    smaxv_s_4s, sminv_s_4s, uminv_s_4s, frintm_2d, frintn_2d,
    sqshl_4s, sqshl_2d, sqshl_8h, uqshl_4s, uqshl_2d, sqrshl_4s, uqrshl_4s,
    uqrshl_2d,
    sqshl_4s_imm, sqshl_2d_imm, uqshl_4s_imm, uqshl_2d_imm, sqshlu_4s_h, sqshlu_8h_b,
    fsqrt_2d, fdiv_4s, fcvtpu_x_s, fcvtmu_x_d,
    uhadd_8h, uhadd_8b, shadd_4s, shadd_16b, uhsub_8h, uhsub_4s, shsub_16b,
    srhadd_8h, urhadd_4s,
    scvtf_v_4s_f, ucvtf_v_4s_f, scvtf_v_2d_f, ucvtf_v_2d_f, fcvtzs_v_4s_f,
    fcvtzu_v_4s_f, fcvtzs_v_2d_f,
    fmulx_s_scalar, fmulx_d_scalar, facge_4s, facgt_4s, facge_2d, facgt_2d,
    sqxtn_8b_h, sqxtn2_16b_h, umull_8h_b, sqadd_4s, abs_16b, neg_8h, ext_16b,
    faddp_s, faddp_d, fmaxp_s, fmaxp_d, fminp_s, fminp_d, fmaxnmp_s, fmaxnmp_d, fminnmp_s, fminnmp_d, ext_8b,
    frecpe_2s, frecpe_d, frsqrte_2s, frsqrte_s, frsqrte_d, frecpx_s, fcvtxn_s, fcvtxn2_4s,
    sqrdmlah_4s, sqrdmlah_8h, sqrdmlah_2s, sqrdmlsh_4s, sqrdmlsh_8h, sqrdmlsh_2s, sqrdmlah_4s_elt, sqrdmlsh_4s_elt, sqrdmlah_8h_elt, sqrdmlsh_8h_elt, aesimc_16b,
    sha1su1_4s, sha1c_4s, sha1p_4s, sha1m_4s,
    bic_imm_4h, bic_imm_8h, bic_imm_2s, bic_imm_4s, orr_imm_4h, orr_imm_8h, orr_imm_2s, orr_imm_4s,
    fcmpe_s, fcmpe_d, fcmpe_s_zero, fcmpe_d_zero, fcsel_s, fccmp_s, fccmpe_s, fccmp_d, fccmpe_d,
    ccmp_w, ccmp_w_imm, ccmn_x, ccmn_x_imm, ccmn_w, ccmn_w_imm, fabd_2s, fabd_2d,
    fmax_s, fmax_d, fmin_s, fmin_d, fmaxnm_s, fmaxnm_d, fminnm_s, fminnm_d, fmax_2s, fmin_2s, fmaxnm_2s, fminnm_2s, sdiv_w, udiv_w,
    sqneg_d, sqabs_d,
    urecpe_4s, urecpe_2s, ursqrte_4s, ursqrte_2s,
    smnegl_x, umnegl_x, mneg_w, mul_w,
    addhn_2s, addhn2_4s, subhn_4h, subhn2_8h_s, subhn_2s, raddhn_2s, raddhn2_4s, rsubhn_2s, rsubhn2_4s,
    sshl_d, ushl_d, sqshl_d, uqshl_d, sshr_d, ushr_d, srshr_d, urshr_d, sqshlu_d, sri_d, sli_d,
    fmla_2s, fmls_2s, fmls_2d, fadd_2s, fsub_2s, fmulx_2s,
    cmgt_4s_zero, cmge_4s_zero, cmeq_8h_zero, cmgt_8h_zero, cmge_8h_zero, cmeq_16b_zero, cmgt_16b_zero, cmge_16b_zero, cmgt_2s_zero, cmge_2s_zero, cmgt_2d_zero, cmle_2d_zero, cmge_2d_zero,
    suqadd_b, usqadd_b, sqabs_b, sqneg_b, suqadd_h, usqadd_h, sqabs_h, sqneg_h, suqadd_s, usqadd_s, sqabs_s, sqneg_s, suqadd_d, usqadd_d, sqdmulh_s, sqrdmulh_s, sqdmull_d_s, sqdmlal_d_s, sqdmlsl_d_s,
    smaxv_h_4h, umaxv_h_4h, sminv_h_4h, uminv_h_4h,
    sqshrn2_16b_h,
    fcmeq_2s, fcmge_2s, fcmgt_2s, fcmeq_2s_zero, fcmlt_2s_zero, fcmle_2s_zero, fcmge_2s_zero, fcmgt_2s_zero, fcmeq_2d_zero,
    uaddl_8h_b, uaddl2_8h_b, uaddl_4s_h, ssubl_4s_h, usubl_8h_b, usubl_4s_h, usubl2_8h_b,
    smax_8h, umin_8h,
    sqneg_16b, sqneg_2s, sqxtun_2s_d, sqxtun2_4s_d, uqxtn2_8h_s, sqxtn_d_s,
    sha1h, sha1su0_4s, sha256h_4s, sha256h2_4s, sha256su0_4s,
    sha256su1_4s, aese_16b, aesd_16b, aesmc_16b,
    ld1_4h, st1_4h, ld1_2s, ld1_1d, st1_1d, ld2_4h_post_imm, ld2_2s, st2_2s_post_imm,
    ld1_4reg_16b, st1_4reg_16b, ld1_4reg_4s, st1_4reg_4s, ld1_3reg_16b,
    ld1_3reg_16b_post, ld1_3reg_4s_post, st1_3reg_4s_post, st2_16b_post_imm, st2_4s_post_x,
    addhn_8b, raddhn_8b, subhn_8b, rsubhn_8b, addhn_4h, rsubhn_4h,
    pmull_8h, pmull2_8h,
    sqdmull_2d_s_elt, sqdmlal_2d_s_elt, sqdmlsl_2d_s_elt,
    smlal_4s_h_elt, sqdmull_4s_h_elt, sqdmlal_4s_h_elt, sqdmlsl_4s_h_elt,
    smlsl_4s_h_elt, umlal_4s_h_elt, umlsl_4s_h_elt, umull_4s_h_elt, umlal2_2d_s_elt,
    umlsl2_2d_s_elt, umull2_2d_s_elt,
    cmeq_2d, cmge_2d, cmgt_2d, cmhi_2d, cmhs_2d, cmlt_2d, cmle_2d, cmge_2s,
    cmgt_2s, cmhi_2s, cmhs_2s, cmlt_2s, cmle_2s,
    sqabs_4h, sqneg_4h, sqadd_2s, uqadd_2s, sqsub_2s, uqsub_2s, sqrdmulh_2s,
    mul_4h, mul_4s, mla_8b, mla_4h, mla_8h, mla_2s, mla_4s,
    mls_8b, mls_16b, mls_4h, mls_2s, mls_4s, pmul_8b,
    sabal_8h_b, sabal2_8h_b, sabal_4s_h, sabal2_4s_h, uabal_8h_b, uabal2_8h_b, uabal_4s_h, uabal2_4s_h,
    sqdmlal2_4s_h, sqdmlsl_4s_h, sqdmlsl2_4s_h, sqdmlsl_2d_s, smull2_2d_s, umull2_4s_h, umlal2_4s_h, umlsl2_4s_h,
    tbl_16b_1reg, tbl_8b_1reg, tbl_16b_2reg, tbl_8b_2reg, tbl_16b_3reg, tbl_8b_3reg, tbl_16b_4reg, tbl_8b_4reg, tbx_16b_1reg, tbx_8b_1reg, tbx_16b_2reg, tbx_8b_2reg, tbx_16b_3reg, tbx_8b_3reg, tbx_16b_4reg, tbx_8b_4reg,
    sqshrun_2s_d, sqshrun2_4s_d, sqshrn_2s_d, uqshrn_8b_h, uqshrn_4h_s, uqshrn_2s_d, uqshrn2_16b_h, uqrshrn_2s_d, sqrshrn_2s_d, sqrshrn_4h_s, sqrshrun_4h_s, sqrshrun_2s_d, sqrshrun2_4s_d,
    sqshl_4h, uqshl_4h, sqrshl_4h, uqrshl_4h, sqshlu_4h_b,
    fsqrt_s, fsqrt_d, fcvtzs_w_s, fcvtzu_w_s, fcvtas_w_d, fcvtms_w_s, fcvtpu_w_s,
    fdiv_2s, fdiv_2d, fsqrt_2s, addhn2_8h_s, raddhn2_8h_s, subhn2_4s_d, rsubhn2_8h_s,
    fcvtms_x_s, fcvtns_x_s, fcvtmu_x_s, fcvtnu_x_s, fcvtps_x_s, fcvtas_x_s, fcvtau_x_s, fcvtns_x_d, fcvtnu_x_d, fcvtpu_x_d, scvtf_s_w, ucvtf_s_w,
    sri_2d, sli_2d, sri_4s, sli_4s, sri_8h, sli_8h, sshl_16b, ushl_16b, srshl_16b,
    urshl_16b,
    umaxp_8h,
    shsub_8h, shsub_4s, shsub_8b, srhadd_16b, urhadd_8h,
    sqadd_8b, uqadd_8b,
    sqdmlal2_2d_s_elt, sqdmlsl2_2d_s_elt, sqdmull2_2d_s_elt,
    sqdmlal2_2d_s, sqdmull2_2d_s, sqdmlal2_4s_h_elt, sqdmlsl2_4s_h_elt, sqdmull2_4s_h_elt,
    saddl_2d_s, ssubl_2d_s, uaddl_2d_s, usubl_2d_s, saddl2_2d_s, ssubl2_2d_s,
    uaddl2_2d_s, usubl2_2d_s,
    ssubw_4s_h, uaddw_4s_h,
    sshll_8h_b, ushll_8h_b,
    uzp1_16b, uzp1_8h, uzp1_2s, uzp2_16b, uzp2_4h, uzp2_8h, uzp2_2s,
    tbl_8b_16b_1reg, tbl_8b_16b_2reg, tbl_8b_16b_3reg, tbl_8b_16b_4reg, tbx_8b_16b_1reg, tbx_8b_16b_2reg, tbx_8b_16b_3reg, tbx_8b_16b_4reg,
    dup_16b_w, dup_8h_w, dup_4h_w, dup_2s_w, dup_8b_w, dup_2d_x, ins_vv_1b, ins_vv_2h,
    crc32b_w, crc32h_w, crc32w_w, crc32x_x,
    frint32z_4s, frint32x_4s, frint64z_4s, frint64z_2d,
    sqrdmlah_s, sqrdmlsh_s, sdot_2s, sdot_4s, udot_2s, udot_4s,
    fadd_8h, fsub_8h, fmul_8h, fmla_8h, fmls_8h,
    frintn_8h, frintp_8h, frintm_8h,
    fmax_8h, fmin_8h, fmaxnm_8h, fminnm_8h, fdiv_8h,
    fabs_8h, fneg_8h, fsqrt_8h, fcmp_h, fcmp_h_zero,
    fcmla_4s, fcmla_8h, fcmla_2s, fcadd_4s, fcadd_8h, fcadd_2s,
    sha512h, sha512h2, sha512su0_2d, sha512su1_2d,
    sm3tt1a, sm3tt1b, sm3tt2a, sm3tt2b, sm3partw1_4s, sm3partw2_4s,
    sm4e_4s, sm4ekey_4s, pmull_1q, pmull2_1q,
    ld1_2s_post_imm, st1_2s_post_imm, ld1_1d_post_x,
    ld1r_16b_post_imm, ld1r_4s_post_imm, ld1r_2d_post_x,
    ld1_lane_b_post_imm, st1_lane_b_post_imm, ld1_lane_h_post_imm, st1_lane_d_post_imm,
    ldnp_2d, ldnp_2q, stnp_2s, stnp_2d,
    addp_2d, addp_8h, uaddlp_8h_16b,
    ld1r_8h, ld1r_2s, ld1r_2d, ld2r_16b, ld2r_8h, ld2r_2d, ld3r_16b, ld3r_8h, ld3r_4s, ld3r_2d, ld4r_16b, ld4r_8h, ld4r_4s, ld4r_2d,
    ld2_8h, ld3_8b, ld3_16b, ld3_4h, ld3_8h, ld3_2s, ld3_4s, ld3_2d, ld4_8b, ld4_16b, ld4_4h, ld4_8h, ld4_2s, ld4_4s, ld4_2d, st1_8b, st1_8h, st1_2s, st1_2d, st2_8h,
    fcvtxn_2s_d, fmul_4s_elt,
    scvtf_v_2s, ucvtf_v_2s,
    fabd_4s, fabs_2s, fneg_2s,
    sqshrn_b, sqshrn_h, sqshrn_s, sqshrun_b, sqshrun_h, sqshrun_s, uqshrn_b, uqshrn_h, uqshrn_s, uqrshrn_b, uqrshrn_h, uqrshrn_s, sqrshrn_b, sqrshrn_h, sqrshrn_s, sqrshrun_b, sqrshrun_h, sqrshrun_s,
    shl_d, ssra_d, usra_d,
    bsl_8b, bit_16b, bit_8b, bif_8b,
    bti_c, bti_j, bti_jc, pacibsp, autibsp,
    sqadd_b, sqadd_h, sqadd_s, sqadd_d, uqadd_b, uqadd_h, uqadd_s, uqadd_d, sqsub_b, sqsub_h, sqsub_s, sqsub_d, uqsub_b, uqsub_h, uqsub_s, uqsub_d,
    zip1_8b, zip1_4h, zip1_8h, zip1_2s, zip2_8b, zip2_16b, zip2_4h, zip2_8h,
    zip2_2s, zip2_2d, trn1_8h, trn1_2s, trn1_2d, trn2_4h, trn2_8h, trn2_2s, trn2_2d,
    uqrshrn_8b_h, sqshrn2_4s_d, sqrshrn2_4s_d,
    fsub_2d,
    frintx_2d, frinti_2d, frinta_4s,
    frintn_2s, frintp_2s, frintm_2s, frintz_2s, frinta_2s, frintx_2s, frinti_2s,
    fmaxp_4s_pair, fminp_4s_pair,
    sqadd_4h, uqadd_4h, sqsub_4h, uqsub_4h, sqadd_2d, sqsub_2d,
    fcmgt_2d_zero, fcmge_2d, fcmlt_2d_zero,
    cmge_4s, cmgt_4s, cmlt_4s, cmle_4s,
    srshr_8h, urshr_8h, ssra_8h, usra_8h, srsra_8h, ursra_8h, ssra_4s, usra_4s,
    ssra_2d, usra_2d,
    fmla_2d_elt, fmls_2d_d_elt, fmulx_2d_elt,
    uqsub_8b,
    smax_8b, smax_16b, smax_4h, smax_2s, smin_8b, smin_4h, smin_2s, smin_4s,
    umax_16b, umax_4h, umax_2s, umax_4s, umin_8b, umin_4h, umin_2s,
    sabd_2s, sabd_4h, uabd_4h, sabdl_2d_s, sabdl2_2d_s, uabdl2_2d_s,
    smlal_2d_s, smlsl_2d_s, smlal2_2d_s,
    mul_4s_elt, mla_4s_elt, fmla_4s_elt, fmls_2d_elt, fmulx_4s_elt,
    fmls_4s_elt, fmla_2s_elt, fmls_2s_elt, fmul_2s_elt, fmulx_2s_elt, fmul_2d_elt, fmla_s_lane, fmls_s_lane, fmul_s_lane, fmulx_s_lane, fmla_d_lane, fmls_d_lane, fmul_d_lane, fmulx_d_lane,
    mul_8h_elt, mla_8h_elt, mls_8h_elt, sqdmulh_8h_elt, sqrdmulh_8h_elt, mls_4s_elt,
    sqdmulh_4s_elt, sqrdmulh_4s_elt,
    umlal2_2d_s, umlsl_4s_h, umlsl2_2d_s, umull_2d_s, umull2_2d_s, smull_2d_s,
    sqdmlal_2d_s, sqdmulh_2s, sqrdmulh_4s, sqrdmulh_8h, sqsub_2s, sqadd_2s,
    sqneg_4s, sqabs_16b, neg_2d, abs_4s, addv_h_8h, sminv_b_8b, uminv_h_8h, umaxv_s_4s,
    uzp1_8b, zip1_4s, trn1_4h, uzp2_2d, trn2_8b,
    st2_4h, ld2_8b_post_imm, st1_8b_post_imm, ld1_3reg_4h, st3_8b_post_imm,
    dup_16b_elt, dup_8h_elt, dup_4s_elt, dup_2d_elt, ins_vv_4s, ins_vv_2d,
    ld1r_16b, ld1r_4h, ld1r_4s, ld2r_4s, ld4r_16b_post_x,
    addv_b_16b, fmaxv_4s, fmaxnmv_4s, fminnmv_4s, addp_4s,
    ushr_4h, sshr_2s, shl_2s, ushll_8h_b,
    fminp_4s, fmulx_2d, frecpe_4s, frsqrte_4s,
    cmhi_8h, cmhs_4s, cmgt_16b, cmge_8h, cmge_16b, cmeq_8h, cmtst_16b, cmle_4s_zero, cmlt_4s_zero,
    smin_8h, umax_8b,
    sqsub_16b, sqdmulh_8h, smlal_8h_b, sri_8b, sli_8b, bif_16b, bsl_16b,
    ld3_16b_post_imm, ld4_16b_post_imm, st3_4s_post_imm, ld4_16b_post_x,
    st2_4s_post_imm, ld2_4s, st2_4s,
    ld3_3reg_16b, st3_3reg_16b, ld3_3reg_4s, st3_3reg_4s,
    ld4_4reg_16b, st4_4reg_16b, ld4_4reg_4s, st4_4reg_4s,
    rev32_16b, rev64_4s, fmls_4s, fmulx_4s, fsqrt_4s, fabs_4s, fneg_4s,
    smlal2_4s_h, umlsl_8h_b, smlsl2_2d_s, sqdmlal_4s_h, sqdmlsl2_2d_s, sqdmull_2d_s,
    fcvtns_4s, fcvtnu_4s, fcvtps_2d, fcvtms_4s, fcvtas_4s, fcvtau_2d, frintp_4s, frintz_4s,
    uzp1_4h, uzp2_8b, zip1_2d, zip2_4s, trn1_8b, uzp1_2d,
    movi_4h, movi_2s, movi_4s_lsl, mvni_4s_lsl, movi_16b, movi_8b, movi_8h,
    movi_4s_msl, movi_2s_msl, tbl_16b, tbx_16b,
    sxtl_8b_h, uxtl_4s_h, smov_w_b, smov_w_h, smov_x_s, shl_4h,
    sqshrn_4h_s, sqrshrn_8b_h, uqrshrn_4h_s, uqxtn_4h_s, sqxtn_2s_d, sqxtn2_4s_d,
    sqxtun_4h_s, sqxtun2_8h_s, uqxtn_2s_d, uqxtn2_4s_d,
    saddl2_8h_b, ssubl2_8h_b, saddlp_4h_b, saddlv_h_8b, uaddlv_h_8b,
    smaxv_b_8b, umaxv_b_8b, uminv_b_8b,
    sshll_8b_h, ushll_4s_h, saddl_8h_b, ssubl_8h_b, fabs_2d, fneg_2d, faddp_2d,
    fmaxnm_2d, fminnm_4s, fcmgt_2d,
    scvtf_v_4s, ucvtf_v_4s, scvtf_v_2d, fcvtzs_v_4s, fcvtzu_v_4s, fcvtzs_v_2d,
    sqadd_4s, uqsub_4s, frintm_4s, frintn_4s, faddp_4s, fmaxp_4s,
    smaxp_16b, sminp_4s, uminp_8h, smax_4s, umin_16b, sabd_8h, uabd_16b,
    bfmmla, scvtf_s_x, ucvtf_s_x, fcvtzu_x_s, fcvtms_w_s, fcvtas_x_d, fcvtau_x_d,
    fp_imm8_d, fp_imm8_s, ld1_16b, ld1_4s, ld1_2reg_16b, ld1_2reg_4s,
    st1_16b, st1_4s, st1_2reg_16b, st1_2reg_4s, ld1_16b_post_x, ld1_4s_post_x,
    st1_16b_post_x, st1_4s_post_x, ld1_16b_post_imm, st1_4s_post_imm, ld2_16b, st2_16b,
    fcmp_d, fcmp_s, fcmp_d_zero, fcmp_s_zero, fcsel_d, scvtf_d, ucvtf_d,
    fcvtzs_x, fcvtzu_x, fcvt_d_s, fcvt_s_d, fmov_d, fmov_s, ldr_d_uimm, str_d_uimm,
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
    if not reg(rd, rm):
        return None
    return le(0x93400000 | (31 << 10) | (rm << 5) | rd)


def uxtw_x(rd, rm):
    if not reg(rd, rm):
        return None
    return le(0xD3400000 | (31 << 10) | (rm << 5) | rd)


def orn_x(rd, rn, rm, shift, amount):
    return _logical(0xAA200000, rd, rn, rm, shift, amount)


def bic_x(rd, rn, rm, shift, amount):
    return _logical(0x8A200000, rd, rn, rm, shift, amount)


def eon_x(rd, rn, rm, shift, amount):
    return _logical(0xCA200000, rd, rn, rm, shift, amount)


def bics_x(rd, rn, rm, shift, amount):
    return _logical(0xEA200000, rd, rn, rm, shift, amount)


def sbfm_x(rd, rn, immr, imms):
    if not reg(rd, rn) or immr > 63 or imms > 63:
        return None
    return le(0x93400000 | (immr << 16) | (imms << 10) | (rn << 5) | rd)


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
    return le(0xFA400000 | (rm << 16) | (cond << 12) | (rn << 5) | nzcv)


def ccmp_x_imm(rn, imm5, nzcv, cond):
    if rn > 31 or imm5 > 31 or nzcv > 15 or cond > 15:
        return None
    return le(0xFA400800 | (imm5 << 16) | (cond << 12) | (rn << 5) | nzcv)

MODEL.update({f.__name__: f for f in (
    adr_x, adrp_x, add_x_ext, adds_x_ext, sub_x_ext, subs_x_ext, cmp_x_ext, sxtw_x, uxtw_x,
    orn_x, bic_x, eon_x, bics_x, and_x_imm, orr_x_imm, eor_x_imm, ands_x_imm, smaddl_x, smsubl_x,
    umaddl_x, umsubl_x, smull_x, umull_x, smulh_x, umulh_x, ldur_x, stur_x, ldr_x_literal, ccmp_x,
    ccmp_x_imm, sbfm_x,
    ccmp_x_imm, sbfm_x,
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
    if name in ("ldr_d_uimm", "str_d_uimm"):
        return f"{name[:3]} d{a[0]}, [{sp(a[1])}, #{a[2]}]"
    if name in ("ldr_q_uimm", "str_q_uimm"):
        return f"{name[:3]} q{a[0]}, [{sp(a[1])}, #{a[2]}]"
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
        return f"b.{COND_NAMES[a[1]]} #{a[0] * 4}"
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
        return f"{name[:-2]} #{a[0] * 4}"
    if name in ("br_x", "blr_x"):
        return f"{name[:-2]} {g(a[0])}"
    if name in ("cbz_x", "cbnz_x"):
        return f"{name[:-2]} {g(a[0])}, #{a[1] * 4}"
    if name in ("tbz_x", "tbnz_x"):
        return f"{name[:-2]} {g(a[0])}, #{a[1]}, #{a[2] * 4}"
    if name.endswith("_reg"):
        mn, scale = {"ldr_x_reg": ("ldr x", 3), "str_x_reg": ("str x", 3), "ldr_w_reg": ("ldr w", 2),
                     "str_w_reg": ("str w", 2), "ldr_b_reg": ("ldrb w", 0), "ldr_h_reg": ("ldrh w", 1),
                     "ldrsw_reg": ("ldrsw x", 2)}[name]
        rt = w(a[0]) if mn.endswith(" w") else g(a[0])
        tail = f", lsl #{scale}" if len(a) == 4 and a[3] else ""
        return f"{mn[:-2]} {rt}, [{sp(a[1])}, {g(a[2])}{tail}]"
    if name in ("ldr_x_pre", "str_x_pre", "ldr_w_pre", "str_w_pre"):
        mn = {"ldr": "ldr", "str": "str"}[name[:3]]
        reg = w(a[0]) if "_w_" in name else g(a[0])
        return f"{mn} {reg}, [{sp(a[1])}, #{a[2]}]!"
    if name in ("ldr_x_post", "str_x_post", "ldr_w_post", "str_w_post"):
        mn = name[:3]
        reg = w(a[0]) if "_w_" in name else g(a[0])
        return f"{mn} {reg}, [{sp(a[1])}], #{a[2]}"
    if name == "ld2_8b":
        return "ld2 {v%d.8b, v%d.8b}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2_4h":
        return "ld2 {v%d.4h, v%d.4h}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2_2s":
        return "ld2 {v%d.2s, v%d.2s}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2_2d":
        return "ld2 {v%d.2d, v%d.2d}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "st2_8b":
        return "st2 {v%d.8b, v%d.8b}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "st2_4h":
        return "st2 {v%d.4h, v%d.4h}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "st2_2s":
        return "st2 {v%d.2s, v%d.2s}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "st2_2d":
        return "st2 {v%d.2d, v%d.2d}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2_8b":
        return "ld2 {v%d.8b, v%d.8b}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2_4h":
        return "ld2 {v%d.4h, v%d.4h}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2_2d":
        return "ld2 {v%d.2d, v%d.2d}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "st2_8b":
        return "st2 {v%d.8b, v%d.8b}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "st2_2s":
        return "st2 {v%d.2s, v%d.2s}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "st2_2d":
        return "st2 {v%d.2d, v%d.2d}, [%s]" % (a[0], (a[0] + 1) % 32, sp(a[1]))
    if name == "ld3_3reg_8b":
        return "ld3 {v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_3reg_4h":
        return "ld3 {v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_3reg_8h":
        return "ld3 {v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_3reg_2s":
        return "ld3 {v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_3reg_2d":
        return "ld3 {v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "st3_3reg_8b":
        return "st3 {v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "st3_3reg_4h":
        return "st3 {v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "st3_3reg_8h":
        return "st3 {v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "st3_3reg_2s":
        return "st3 {v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "st3_3reg_2d":
        return "st3 {v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld4_4reg_8b":
        return "ld4 {v%d.8b, v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_4reg_4h":
        return "ld4 {v%d.4h, v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_4reg_8h":
        return "ld4 {v%d.8h, v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_4reg_2s":
        return "ld4 {v%d.2s, v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_4reg_2d":
        return "ld4 {v%d.2d, v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "st4_4reg_8b":
        return "st4 {v%d.8b, v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "st4_4reg_4h":
        return "st4 {v%d.4h, v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "st4_4reg_8h":
        return "st4 {v%d.8h, v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "st4_4reg_2s":
        return "st4 {v%d.2s, v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "st4_4reg_2d":
        return "st4 {v%d.2d, v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld1_8b":
        return "ld1 {v%d.8b}, [%s]" % (a[0], sp(a[1]))
    if name == "ld1_8h":
        return "ld1 {v%d.8h}, [%s]" % (a[0], sp(a[1]))
    if name == "ld1r_8b":
        return "ld1r {v%d.8b}, [%s]" % (a[0], sp(a[1]))
    if name == "ld1r_1d":
        return "ld1r {v%d.1d}, [%s]" % (a[0], sp(a[1]))
    if name == "ld2r_8b":
        return "ld2r {v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2r_4h":
        return "ld2r {v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2r_2s":
        return "ld2r {v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2r_1d":
        return "ld2r {v%d.1d, v%d.1d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld3r_8b":
        return "ld3r {v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3r_4h":
        return "ld3r {v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3r_2s":
        return "ld3r {v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3r_1d":
        return "ld3r {v%d.1d, v%d.1d, v%d.1d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld4r_8b":
        return "ld4r {v%d.8b, v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4r_4h":
        return "ld4r {v%d.4h, v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4r_2s":
        return "ld4r {v%d.2s, v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld1r_8h":
        return "ld1r {v%d.8h}, [%s]" % ((a[0] + 0) % 32, sp(a[1]))
    if name == "ld1r_2s":
        return "ld1r {v%d.2s}, [%s]" % ((a[0] + 0) % 32, sp(a[1]))
    if name == "ld1r_2d":
        return "ld1r {v%d.2d}, [%s]" % ((a[0] + 0) % 32, sp(a[1]))
    if name == "ld2r_16b":
        return "ld2r {v%d.16b, v%d.16b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2r_8h":
        return "ld2r {v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld2r_2d":
        return "ld2r {v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld3r_16b":
        return "ld3r {v%d.16b, v%d.16b, v%d.16b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3r_8h":
        return "ld3r {v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3r_4s":
        return "ld3r {v%d.4s, v%d.4s, v%d.4s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3r_2d":
        return "ld3r {v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld4r_16b":
        return "ld4r {v%d.16b, v%d.16b, v%d.16b, v%d.16b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4r_8h":
        return "ld4r {v%d.8h, v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4r_4s":
        return "ld4r {v%d.4s, v%d.4s, v%d.4s, v%d.4s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4r_2d":
        return "ld4r {v%d.2d, v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4r_1d":
        return "ld4r {v%d.1d, v%d.1d, v%d.1d, v%d.1d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld1_2reg_8b":
        return "ld1 {v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld1_2reg_4h":
        return "ld1 {v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld1_2reg_8h":
        return "ld1 {v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld1_2reg_2s":
        return "ld1 {v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld1_2reg_2d":
        return "ld1 {v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld1_3reg_8b":
        return "ld1 {v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld1_3reg_8h":
        return "ld1 {v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld1_3reg_2s":
        return "ld1 {v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld1_3reg_2d":
        return "ld1 {v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld1_4reg_8b":
        return "ld1 {v%d.8b, v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld1_4reg_4h":
        return "ld1 {v%d.4h, v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld1_4reg_8h":
        return "ld1 {v%d.8h, v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld1_4reg_2s":
        return "ld1 {v%d.2s, v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld1_4reg_2d":
        return "ld1 {v%d.2d, v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "st1_2reg_4h":
        return "st1 {v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "st1_2reg_2d":
        return "st1 {v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "st1_3reg_8b":
        return "st1 {v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "st1_3reg_2d":
        return "st1 {v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "st1_4reg_2s":
        return "st1 {v%d.2s, v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "saddw2_2d_s":
        return f"saddw2 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.4s"
    if name == "ssubw2_2d_s":
        return f"ssubw2 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.4s"
    if name == "uaddw2_2d_s":
        return f"uaddw2 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.4s"
    if name == "usubw2_2d_s":
        return f"usubw2 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.4s"
    if name == "ld1_lane_b":
        return "ld1 {v%d.b}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "ld1_lane_h":
        return "ld1 {v%d.h}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "ld1_lane_s":
        return "ld1 {v%d.s}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "ld1_lane_d":
        return "ld1 {v%d.d}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "st1_lane_b":
        return "st1 {v%d.b}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "st1_lane_h":
        return "st1 {v%d.h}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "st1_lane_s":
        return "st1 {v%d.s}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "st1_lane_d":
        return "st1 {v%d.d}[%d], [%s]" % (a[0], a[2], sp(a[1]))
    if name == "ld2_lane_s":
        return "ld2 {v%d.s, v%d.s}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "ld2_lane_d":
        return "ld2 {v%d.d, v%d.d}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "ld3_lane_s":
        return "ld3 {v%d.s, v%d.s, v%d.s}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "ld3_lane_d":
        return "ld3 {v%d.d, v%d.d, v%d.d}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "ld4_lane_s":
        return "ld4 {v%d.s, v%d.s, v%d.s, v%d.s}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "ld4_lane_d":
        return "ld4 {v%d.d, v%d.d, v%d.d, v%d.d}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "st2_lane_s":
        return "st2 {v%d.s, v%d.s}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "st2_lane_d":
        return "st2 {v%d.d, v%d.d}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "st3_lane_s":
        return "st3 {v%d.s, v%d.s, v%d.s}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "st3_lane_d":
        return "st3 {v%d.d, v%d.d, v%d.d}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "st4_lane_s":
        return "st4 {v%d.s, v%d.s, v%d.s, v%d.s}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "st4_lane_d":
        return "st4 {v%d.d, v%d.d, v%d.d, v%d.d}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "ld2_lane_b":
        return "ld2 {v%d.b, v%d.b}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "ld2_lane_h":
        return "ld2 {v%d.h, v%d.h}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "ld3_lane_b":
        return "ld3 {v%d.b, v%d.b, v%d.b}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "ld3_lane_h":
        return "ld3 {v%d.h, v%d.h, v%d.h}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "ld4_lane_b":
        return "ld4 {v%d.b, v%d.b, v%d.b, v%d.b}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "ld4_lane_h":
        return "ld4 {v%d.h, v%d.h, v%d.h, v%d.h}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "st2_lane_b":
        return "st2 {v%d.b, v%d.b}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "st2_lane_h":
        return "st2 {v%d.h, v%d.h}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, a[2], sp(a[1]))
    if name == "st3_lane_b":
        return "st3 {v%d.b, v%d.b, v%d.b}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "st3_lane_h":
        return "st3 {v%d.h, v%d.h, v%d.h}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, a[2], sp(a[1]))
    if name == "st4_lane_b":
        return "st4 {v%d.b, v%d.b, v%d.b, v%d.b}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "st4_lane_h":
        return "st4 {v%d.h, v%d.h, v%d.h, v%d.h}[%d], [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, a[2], sp(a[1]))
    if name == "cmeq_4h_zero":
        return "cmeq v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmeq_2s_zero":
        return "cmeq v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmeq_8b_zero":
        return "cmeq v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmeq_2d_zero":
        return "cmeq v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmlt_4h_zero":
        return "cmlt v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmlt_2s_zero":
        return "cmlt v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmlt_2d_zero":
        return "cmlt v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmle_4h_zero":
        return "cmle v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmle_2s_zero":
        return "cmle v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmge_4h_zero":
        return "cmge v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "cmgt_4h_zero":
        return "cmgt v%d.%s, v%d.%s, #0" % (a[0], ZERO_ARR[name], a[1], ZERO_ARR[name])
    if name == "movi_8b_zero":
        return "movi v%d.8b, #0" % (a[0])
    if name == "movi_4h_zero":
        return "movi v%d.4h, #0" % (a[0])
    if name == "movi_8h_zero":
        return "movi v%d.8h, #0" % (a[0])
    if name == "movi_2s_zero":
        return "movi v%d.2s, #0" % (a[0])
    if name == "cmtst_4h":
        return f"cmtst v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "cmtst_2s":
        return f"cmtst v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqshl_8b":
        return f"sqshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqshl_16b":
        return f"sqshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqshl_8h_r":
        return f"sqshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqshl_8b":
        return f"uqshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uqshl_16b":
        return f"uqshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uqshl_8h":
        return f"uqshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqshl_4h":
        return f"uqshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uqshl_2s":
        return f"uqshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrshl_8b":
        return f"sqrshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqrshl_16b":
        return f"sqrshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqrshl_8h":
        return f"sqrshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqrshl_2s":
        return f"sqrshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrshl_4s":
        return f"sqrshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqrshl_2d":
        return f"sqrshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "uqrshl_8b":
        return f"uqrshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uqrshl_16b":
        return f"uqrshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uqrshl_8h":
        return f"uqrshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqrshl_4h":
        return f"uqrshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uqrshl_2s":
        return f"uqrshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uqrshl_4s":
        return f"uqrshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqshl_8b":
        return f"sqshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqshl_16b":
        return f"sqshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqshl_8h_r":
        return f"sqshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqshl_8b":
        return f"uqshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uqshl_16b":
        return f"uqshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uqshl_8h":
        return f"uqshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqshl_2s":
        return f"uqshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrshl_8b":
        return f"sqrshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqrshl_16b":
        return f"sqrshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqrshl_8h":
        return f"sqrshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqrshl_2s":
        return f"sqrshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrshl_4s":
        return f"sqrshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqrshl_2d":
        return f"sqrshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "uqrshl_8b":
        return f"uqrshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uqrshl_16b":
        return f"uqrshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uqrshl_8h":
        return f"uqrshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqrshl_2s":
        return f"uqrshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uqrshl_4s":
        return f"uqrshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqshl_8b":
        return f"sqshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqshl_16b":
        return f"sqshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqshl_8h_r":
        return f"sqshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqshl_8b":
        return f"uqshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uqshl_16b":
        return f"uqshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uqshl_8h":
        return f"uqshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqshl_2s":
        return f"uqshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrshl_8b":
        return f"sqrshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqrshl_16b":
        return f"sqrshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqrshl_8h":
        return f"sqrshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqrshl_2s":
        return f"sqrshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrshl_2d":
        return f"sqrshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "uqrshl_8b":
        return f"uqrshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uqrshl_16b":
        return f"uqrshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uqrshl_8h":
        return f"uqrshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqrshl_2s":
        return f"uqrshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sshl_8b":
        return f"sshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sshl_4h":
        return f"sshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sshl_2s":
        return f"sshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sshl_2d":
        return f"sshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sshl_8h":
        return f"sshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "ushl_8b":
        return f"ushl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "ushl_16b":
        return f"ushl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "ushl_4h":
        return f"ushl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "ushl_8h":
        return f"ushl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "ushl_2s":
        return f"ushl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "ushl_2d":
        return f"ushl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sshl_8b":
        return f"sshl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sshl_4h":
        return f"sshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sshl_2s":
        return f"sshl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sshl_2d":
        return f"sshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sshl_8h":
        return f"sshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "ushl_8b":
        return f"ushl v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "ushl_4h":
        return f"ushl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "ushl_8h":
        return f"ushl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "ushl_2s":
        return f"ushl v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "ushl_2d":
        return f"ushl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "urhadd_8b":
        return f"urhadd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "urhadd_4h":
        return f"urhadd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "urhadd_2s":
        return f"urhadd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "srhadd_8b":
        return f"srhadd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "srhadd_4h":
        return f"srhadd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "srhadd_2s":
        return f"srhadd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "shadd_8b":
        return f"shadd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "shadd_4h":
        return f"shadd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "shadd_2s":
        return f"shadd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uhadd_4h":
        return f"uhadd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uhadd_2s":
        return f"uhadd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uhsub_8b":
        return f"uhsub v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uhsub_4h":
        return f"uhsub v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uhsub_2s":
        return f"uhsub v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "shsub_4h":
        return f"shsub v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "shsub_2s":
        return f"shsub v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "addp_2s":
        return f"addp v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "addp_8b":
        return f"addp v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "addp_4h":
        return f"addp v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "faddp_2s":
        return f"faddp v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "addp_2s":
        return f"addp v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "addp_8b":
        return f"addp v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "faddp_2s":
        return f"faddp v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
        return "dup v%d.8b, v%d.b[%d]" % (a[0], a[1], a[2])
    if name == "dup_8b_elt":
        return "dup v%d.8b, v%d.b[%d]" % (a[0], a[1], a[2])
    if name == "dup_4h_elt":
        return "dup v%d.4h, v%d.h[%d]" % (a[0], a[1], a[2])
    if name == "dup_2s_elt":
        return "dup v%d.2s, v%d.s[%d]" % (a[0], a[1], a[2])
    if name == "sqshlu_8b":
        return f"sqshlu v{a[0]}.8b, v{a[1]}.8b, #{a[2]}"
    if name == "sqshlu_16b":
        return f"sqshlu v{a[0]}.16b, v{a[1]}.16b, #{a[2]}"
    if name == "sqshlu_4h":
        return f"sqshlu v{a[0]}.4h, v{a[1]}.4h, #{a[2]}"
    if name == "sqshlu_8h":
        return f"sqshlu v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "sqshlu_2s":
        return f"sqshlu v{a[0]}.2s, v{a[1]}.2s, #{a[2]}"
    if name == "sqshlu_4s":
        return f"sqshlu v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "sqshlu_2d":
        return f"sqshlu v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "sqshl_8b_imm":
        return f"sqshl v{a[0]}.8b, v{a[1]}.8b, #{a[2]}"
    if name == "sqshl_16b_imm":
        return f"sqshl v{a[0]}.16b, v{a[1]}.16b, #{a[2]}"
    if name == "sqshl_8h_imm":
        return f"sqshl v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "sqshl_2s_imm":
        return f"sqshl v{a[0]}.2s, v{a[1]}.2s, #{a[2]}"
    if name == "sqshl_4s_imm_dup":
        return f"sqshl v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "sqshl_2d_imm_dup":
        return f"sqshl v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "uqshl_8b_imm":
        return f"uqshl v{a[0]}.8b, v{a[1]}.8b, #{a[2]}"
    if name == "uqshl_16b_imm":
        return f"uqshl v{a[0]}.16b, v{a[1]}.16b, #{a[2]}"
    if name == "uqshl_4h_imm":
        return f"uqshl v{a[0]}.4h, v{a[1]}.4h, #{a[2]}"
    if name == "uqshl_8h_imm":
        return f"uqshl v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "uqshl_2s_imm":
        return f"uqshl v{a[0]}.2s, v{a[1]}.2s, #{a[2]}"
    if name == "uqshl_2d_imm_dup":
        return f"uqshl v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "shl_8b":
        return f"shl v{a[0]}.8b, v{a[1]}.8b, #{a[2]}"
    if name == "shl_16b":
        return f"shl v{a[0]}.16b, v{a[1]}.16b, #{a[2]}"
    if name == "sli_2s":
        return f"sli v{a[0]}.2s, v{a[1]}.2s, #{a[2]}"
    if name == "sli_4h":
        return f"sli v{a[0]}.4h, v{a[1]}.4h, #{a[2]}"
    if name == "sri_2s":
        return f"sri v{a[0]}.2s, v{a[1]}.2s, #{a[2]}"
    if name == "sri_4h":
        return f"sri v{a[0]}.4h, v{a[1]}.4h, #{a[2]}"
    if name == "sqshrun_4h_s":
        return f"sqshrun v{a[0]}.4h, v{a[1]}.4s, #{a[2]}"
    if name == "sqshrun_4h_s":
        return f"sqshrun v{a[0]}.4h, v{a[1]}.4s, #{a[2]}"
    if name == "sqshrun2_4s_d":
        return f"sqshrun2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "smlal_8h_b":
        return f"smlal v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smlal2_8h_b":
        return f"smlal2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "smlsl_8h_b":
        return f"smlsl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smlsl2_8h_b":
        return f"smlsl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "smull_8h_b":
        return f"smull v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smull2_8h_b":
        return f"smull2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "umlal_8h_b":
        return f"umlal v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "umlal2_8h_b":
        return f"umlal2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "umull2_8h_b":
        return f"umull2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "smlal2_8h_b":
        return f"smlal2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "smlsl_8h_b":
        return f"smlsl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smlsl2_8h_b":
        return f"smlsl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "smull_8h_b":
        return f"smull v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smull2_8h_b":
        return f"smull2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "umlal_8h_b":
        return f"umlal v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "umlal2_8h_b":
        return f"umlal2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "umull2_8h_b":
        return f"umull2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqdmulh_2s":
        return f"sqdmulh v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrdmulh_2s":
        return f"sqrdmulh v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqdmulh_8h":
        return f"sqdmulh v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqrdmulh_8h":
        return f"sqrdmulh v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqdmlal2_2d_s":
        return f"sqdmlal2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqdmull2_2d_s":
        return f"sqdmull2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name in ("sqdmlal2_4s_h_elt", "sqdmlsl2_4s_h_elt", "sqdmull2_4s_h_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.h[{a[3]}]"
    if name == "scvtf_v_2s_f":
        return "scvtf v%d.2s, v%d.2s, #%d" % (a[0], a[1], a[2])
    if name == "ucvtf_v_2s_f":
        return "ucvtf v%d.2s, v%d.2s, #%d" % (a[0], a[1], a[2])
    if name == "fcvtzs_v_2s_f":
        return "fcvtzs v%d.2s, v%d.2s, #%d" % (a[0], a[1], a[2])
    if name == "fcvtzu_v_2s_f":
        return "fcvtzu v%d.2s, v%d.2s, #%d" % (a[0], a[1], a[2])
    if name == "fcvtps_s":
        return f"fcvtps s{a[0]}, s{a[1]}"
    if name == "fcvtpu_s":
        return f"fcvtpu s{a[0]}, s{a[1]}"
    if name == "fcvtms_s":
        return f"fcvtms s{a[0]}, s{a[1]}"
    if name == "fcvtmu_s":
        return f"fcvtmu s{a[0]}, s{a[1]}"
    if name == "fcvtas_s":
        return f"fcvtas s{a[0]}, s{a[1]}"
    if name == "fcvtau_s":
        return f"fcvtau s{a[0]}, s{a[1]}"
    if name == "fcvtns_s":
        return f"fcvtns s{a[0]}, s{a[1]}"
    if name == "sqadd_b":
        return f"sqadd b{a[0]}, b{a[1]}, b{a[2]}"
    if name == "sqadd_h":
        return f"sqadd h{a[0]}, h{a[1]}, h{a[2]}"
    if name == "sqadd_s":
        return f"sqadd s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sqadd_d":
        return f"sqadd d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "uqadd_b":
        return f"uqadd b{a[0]}, b{a[1]}, b{a[2]}"
    if name == "uqadd_h":
        return f"uqadd h{a[0]}, h{a[1]}, h{a[2]}"
    if name == "uqadd_s":
        return f"uqadd s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "uqadd_d":
        return f"uqadd d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "sqsub_b":
        return f"sqsub b{a[0]}, b{a[1]}, b{a[2]}"
    if name == "sqsub_h":
        return f"sqsub h{a[0]}, h{a[1]}, h{a[2]}"
    if name == "sqsub_s":
        return f"sqsub s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sqsub_d":
        return f"sqsub d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "uqsub_b":
        return f"uqsub b{a[0]}, b{a[1]}, b{a[2]}"
    if name == "uqsub_h":
        return f"uqsub h{a[0]}, h{a[1]}, h{a[2]}"
    if name == "uqsub_s":
        return f"uqsub s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "uqsub_d":
        return f"uqsub d{a[0]}, d{a[1]}, d{a[2]}"

    if name == "bti_c":
        return "BTI C"
    if name == "bti_j":
        return "BTI J"
    if name == "bti_jc":
        return "BTI JC"
    if name == "pacibsp":
        return "PACIBSP"
    if name == "autibsp":
        return "AUTIBSP"

    if name == "bsl_8b":
        return f"bsl v{a[0]}.8B, v{a[1]}.8B, v{a[2]}.8B"
    if name == "bit_16b":
        return f"bit v{a[0]}.16B, v{a[1]}.16B, v{a[2]}.16B"
    if name == "bit_8b":
        return f"bit v{a[0]}.8B, v{a[1]}.8B, v{a[2]}.8B"
    if name == "bif_8b":
        return f"bif v{a[0]}.8B, v{a[1]}.8B, v{a[2]}.8B"

    if name == "shl_d":
        return f"shl d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "ssra_d":
        return f"ssra d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "usra_d":
        return f"usra d{a[0]}, d{a[1]}, #{a[2]}"

    if name == "sqshrn_b":
        return f"sqshrn b{a[0]}, h{a[1]}, #{a[2]}"
    if name == "sqshrn_h":
        return f"sqshrn h{a[0]}, s{a[1]}, #{a[2]}"
    if name == "sqshrn_s":
        return f"sqshrn s{a[0]}, d{a[1]}, #{a[2]}"
    if name == "sqshrun_b":
        return f"sqshrun b{a[0]}, h{a[1]}, #{a[2]}"
    if name == "sqshrun_h":
        return f"sqshrun h{a[0]}, s{a[1]}, #{a[2]}"
    if name == "sqshrun_s":
        return f"sqshrun s{a[0]}, d{a[1]}, #{a[2]}"
    if name == "uqshrn_b":
        return f"uqshrn b{a[0]}, h{a[1]}, #{a[2]}"
    if name == "uqshrn_h":
        return f"uqshrn h{a[0]}, s{a[1]}, #{a[2]}"
    if name == "uqshrn_s":
        return f"uqshrn s{a[0]}, d{a[1]}, #{a[2]}"
    if name == "uqrshrn_b":
        return f"uqrshrn b{a[0]}, h{a[1]}, #{a[2]}"
    if name == "uqrshrn_h":
        return f"uqrshrn h{a[0]}, s{a[1]}, #{a[2]}"
    if name == "uqrshrn_s":
        return f"uqrshrn s{a[0]}, d{a[1]}, #{a[2]}"
    if name == "sqrshrn_b":
        return f"sqrshrn b{a[0]}, h{a[1]}, #{a[2]}"
    if name == "sqrshrn_h":
        return f"sqrshrn h{a[0]}, s{a[1]}, #{a[2]}"
    if name == "sqrshrn_s":
        return f"sqrshrn s{a[0]}, d{a[1]}, #{a[2]}"
    if name == "sqrshrun_b":
        return f"sqrshrun b{a[0]}, h{a[1]}, #{a[2]}"
    if name == "sqrshrun_h":
        return f"sqrshrun h{a[0]}, s{a[1]}, #{a[2]}"
    if name == "sqrshrun_s":
        return f"sqrshrun s{a[0]}, d{a[1]}, #{a[2]}"



    if name == "fabd_4s":
        return f"fabd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "fabs_2s":
        return f"fabs v{a[0]}.2s, v{a[1]}.2s"
    if name == "fneg_2s":
        return f"fneg v{a[0]}.2s, v{a[1]}.2s"

    if name == "scvtf_v_2s":
        return f"scvtf v{a[0]}.2s, v{a[1]}.2s"
    if name == "ucvtf_v_2s":
        return f"ucvtf v{a[0]}.2s, v{a[1]}.2s"

    if name == "fcvtxn_2s_d":
        return f"fcvtxn v{a[0]}.2s, v{a[1]}.2d"
    if name == "fmul_4s_elt":
        return f"fmul v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"

    if name == "ld2_8h":
        return "ld2 {v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))
    if name == "ld3_8b":
        return "ld3 {v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_16b":
        return "ld3 {v%d.16b, v%d.16b, v%d.16b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_4h":
        return "ld3 {v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_8h":
        return "ld3 {v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_2s":
        return "ld3 {v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_4s":
        return "ld3 {v%d.4s, v%d.4s, v%d.4s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld3_2d":
        return "ld3 {v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, sp(a[1]))
    if name == "ld4_8b":
        return "ld4 {v%d.8b, v%d.8b, v%d.8b, v%d.8b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_16b":
        return "ld4 {v%d.16b, v%d.16b, v%d.16b, v%d.16b}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_4h":
        return "ld4 {v%d.4h, v%d.4h, v%d.4h, v%d.4h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_8h":
        return "ld4 {v%d.8h, v%d.8h, v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_2s":
        return "ld4 {v%d.2s, v%d.2s, v%d.2s, v%d.2s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_4s":
        return "ld4 {v%d.4s, v%d.4s, v%d.4s, v%d.4s}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "ld4_2d":
        return "ld4 {v%d.2d, v%d.2d, v%d.2d, v%d.2d}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, (a[0] + 2) % 32, (a[0] + 3) % 32, sp(a[1]))
    if name == "st1_8b":
        return "st1 {v%d.8b}, [%s]" % ((a[0] + 0) % 32, sp(a[1]))
    if name == "st1_8h":
        return "st1 {v%d.8h}, [%s]" % ((a[0] + 0) % 32, sp(a[1]))
    if name == "st1_2s":
        return "st1 {v%d.2s}, [%s]" % ((a[0] + 0) % 32, sp(a[1]))
    if name == "st1_2d":
        return "st1 {v%d.2d}, [%s]" % ((a[0] + 0) % 32, sp(a[1]))
    if name == "st2_8h":
        return "st2 {v%d.8h, v%d.8h}, [%s]" % ((a[0] + 0) % 32, (a[0] + 1) % 32, sp(a[1]))


    if name == "addp_2d":
        return f"addp v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "addp_8h":
        return f"addp v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uaddlp_8h_16b":
        return f"uaddlp v{a[0]}.8h, v{a[1]}.16b"

    if name == "dup_16b_w":
        return f"dup v{a[0]}.16B, w{a[1]}"
    if name == "dup_8h_w":
        return f"dup v{a[0]}.8H, w{a[1]}"
    if name == "dup_4h_w":
        return f"dup v{a[0]}.4H, w{a[1]}"
    if name == "dup_2s_w":
        return f"dup v{a[0]}.2S, w{a[1]}"
    if name == "dup_8b_w":
        return f"dup v{a[0]}.8b, w{a[1]}"
    if name == "dup_2d_x":
        return f"dup v{a[0]}.2D, x{a[1]}"
    if name == "ins_vv_1b":
        return f"ins v{a[0]}.b[{a[2]}], v{a[1]}.b[{a[3]}]"
    if name == "crc32b_w":
        return f"crc32b w{a[0]}, w{a[1]}, w{a[2]}"
    if name == "crc32h_w":
        return f"crc32h w{a[0]}, w{a[1]}, w{a[2]}"
    if name == "crc32w_w":
        return f"crc32w w{a[0]}, w{a[1]}, w{a[2]}"
    if name == "crc32x_x":
        return f"crc32x w{a[0]}, w{a[1]}, x{a[2]}"
    if name == "frint32z_4s":
        return f"frint32z v{a[0]}.4s, v{a[1]}.4s"
    if name == "frint32x_4s":
        return f"frint32x v{a[0]}.4s, v{a[1]}.4s"
    if name == "frint64z_4s":
        return f"frint64z v{a[0]}.4s, v{a[1]}.4s"
    if name == "frint64z_2d":
        return f"frint64z v{a[0]}.2d, v{a[1]}.2d"
    if name == "sqrdmlah_s":
        return f"sqrdmlah s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sqrdmlsh_s":
        return f"sqrdmlsh s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sdot_2s":
        return f"sdot v{a[0]}.2s, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sdot_4s":
        return f"sdot v{a[0]}.4s, v{a[1]}.16b, v{a[2]}.16b"
    if name == "udot_2s":
        return f"udot v{a[0]}.2s, v{a[1]}.8b, v{a[2]}.8b"
    if name == "udot_4s":
        return f"udot v{a[0]}.4s, v{a[1]}.16b, v{a[2]}.16b"
    if name in ("fadd_8h", "fsub_8h", "fmul_8h", "fmla_8h", "fmls_8h"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("fmax_8h", "fmin_8h", "fmaxnm_8h", "fminnm_8h", "fdiv_8h"):
        mn = name.rsplit("_", 1)[0]
        return f"{mn} v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("frintn_8h", "frintp_8h", "frintm_8h"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("fabs_8h", "fneg_8h", "fsqrt_8h"):
        mn = name.rsplit("_", 1)[0]
        return f"{mn} v{a[0]}.8h, v{a[1]}.8h"
    if name == "fcmp_h":
        return f"fcmp h{a[0]}, h{a[1]}"
    if name == "fcmp_h_zero":
        return f"fcmp h{a[0]}, #0.0"
    if name in ("fcmla_4s", "fcmla_8h", "fcmla_2s", "fcadd_4s", "fcadd_8h", "fcadd_2s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}, #{a[3]}"
    if name in ("sha512h", "sha512h2"):
        return f"{name} q{a[0]}, q{a[1]}, v{a[2]}.2d"
    if name == "sha512su0_2d":
        return f"sha512su0 v{a[0]}.2d, v{a[1]}.2d"
    if name == "sha512su1_2d":
        return f"sha512su1 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name in ("sm3tt1a", "sm3tt1b", "sm3tt2a", "sm3tt2b"):
        return f"{name} v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name in ("sm3partw1_4s", "sm3partw2_4s", "sm4ekey_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name == "sm4e_4s":
        return f"sm4e v{a[0]}.4s, v{a[1]}.4s"
    if name == "pmull_1q":
        return f"pmull v{a[0]}.1q, v{a[1]}.1d, v{a[2]}.1d"
    if name == "pmull2_1q":
        return f"pmull2 v{a[0]}.1q, v{a[1]}.2d, v{a[2]}.2d"
    if name == "ld1_2s_post_imm":
        return f"ld1 {{v{a[0]}.2s}}, [x{a[1]}], #8"
    if name == "st1_2s_post_imm":
        return f"st1 {{v{a[0]}.2s}}, [x{a[1]}], #8"
    if name == "ld1_1d_post_x":
        return f"ld1 {{v{a[0]}.1d}}, [x{a[1]}], x{a[2]}"
    if name == "ld1r_16b_post_imm":
        return f"ld1r {{v{a[0]}.16b}}, [x{a[1]}], #1"
    if name == "ld1r_4s_post_imm":
        return f"ld1r {{v{a[0]}.4s}}, [x{a[1]}], #4"
    if name == "ld1r_2d_post_x":
        return f"ld1r {{v{a[0]}.2d}}, [x{a[1]}], x{a[2]}"
    if name == "ld1_lane_b_post_imm":
        return f"ld1 {{ v{a[0]}.b }}[{a[2]}], [x{a[1]}], #1"
    if name == "st1_lane_b_post_imm":
        return f"st1 {{ v{a[0]}.b }}[{a[2]}], [x{a[1]}], #1"
    if name == "ld1_lane_h_post_imm":
        return f"ld1 {{ v{a[0]}.h }}[{a[2]}], [x{a[1]}], #2"
    if name == "st1_lane_d_post_imm":
        return f"st1 {{ v{a[0]}.d }}[{a[2]}], [x{a[1]}], #8"
    if name == "ldnp_2d":
        return f"ldnp d{a[0]}, d{a[1]}, [x{a[2]}]"
    if name == "ldnp_2q":
        return f"ldnp q{a[0]}, q{a[1]}, [x{a[2]}]"
    if name == "stnp_2s":
        return f"stnp s{a[0]}, s{a[1]}, [x{a[2]}]"
    if name == "stnp_2d":
        return f"stnp d{a[0]}, d{a[1]}, [x{a[2]}]"
    if name == "ins_vv_2h":
        return f"ins v{a[0]}.h[{a[2]}], v{a[1]}.h[{a[3]}]"
    if name == "suqadd_b":
        return f"suqadd b{a[0]}, b{a[1]}"
    if name == "usqadd_b":
        return f"usqadd b{a[0]}, b{a[1]}"
    if name == "sqabs_b":
        return f"sqabs b{a[0]}, b{a[1]}"
    if name == "sqneg_b":
        return f"sqneg b{a[0]}, b{a[1]}"
    if name == "suqadd_h":
        return f"suqadd h{a[0]}, h{a[1]}"
    if name == "usqadd_h":
        return f"usqadd h{a[0]}, h{a[1]}"
    if name == "sqabs_h":
        return f"sqabs h{a[0]}, h{a[1]}"
    if name == "sqneg_h":
        return f"sqneg h{a[0]}, h{a[1]}"
    if name == "suqadd_s":
        return f"suqadd s{a[0]}, s{a[1]}"
    if name == "usqadd_s":
        return f"usqadd s{a[0]}, s{a[1]}"
    if name == "sqabs_s":
        return f"sqabs s{a[0]}, s{a[1]}"
    if name == "sqneg_s":
        return f"sqneg s{a[0]}, s{a[1]}"
    if name == "suqadd_d":
        return f"suqadd d{a[0]}, d{a[1]}"
    if name == "usqadd_d":
        return f"usqadd d{a[0]}, d{a[1]}"
    if name == "sqdmulh_s":
        return f"sqdmulh s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sqrdmulh_s":
        return f"sqrdmulh s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sqdmull_d_s":
        return f"sqdmull d{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sqdmlal_d_s":
        return f"sqdmlal d{a[0]}, s{a[1]}, s{a[2]}"
    if name == "sqdmlsl_d_s":
        return f"sqdmlsl d{a[0]}, s{a[1]}, s{a[2]}"
    if name == "tbl_8b_16b_1reg":
        return f"tbl v{a[0]}.8b, {{v{a[1]}.16b}}, v{a[2]}.8b"
    if name == "tbl_8b_16b_2reg":
        return f"tbl v{a[0]}.8b, {{v{a[1]}.16b, v{a[1]+1}.16b}}, v{a[2]}.8b"
    if name == "tbl_8b_16b_3reg":
        return f"tbl v{a[0]}.8b, {{v{a[1]}.16b, v{a[1]+1}.16b, v{a[1]+2}.16b}}, v{a[2]}.8b"
    if name == "tbl_8b_16b_4reg":
        return f"tbl v{a[0]}.8b, {{v{a[1]}.16b, v{a[1]+1}.16b, v{a[1]+2}.16b, v{a[1]+3}.16b}}, v{a[2]}.8b"
    if name == "tbx_8b_16b_1reg":
        return f"tbx v{a[0]}.8b, {{v{a[1]}.16b}}, v{a[2]}.8b"
    if name == "tbx_8b_16b_2reg":
        return f"tbx v{a[0]}.8b, {{v{a[1]}.16b, v{a[1]+1}.16b}}, v{a[2]}.8b"
    if name == "tbx_8b_16b_3reg":
        return f"tbx v{a[0]}.8b, {{v{a[1]}.16b, v{a[1]+1}.16b, v{a[1]+2}.16b}}, v{a[2]}.8b"
    if name == "tbx_8b_16b_4reg":
        return f"tbx v{a[0]}.8b, {{v{a[1]}.16b, v{a[1]+1}.16b, v{a[1]+2}.16b, v{a[1]+3}.16b}}, v{a[2]}.8b"
    if name == "cmgt_4s_zero":
        return f"cmgt v{a[0]}.4s, v{a[1]}.4s, #0"
    if name == "cmge_4s_zero":
        return f"cmge v{a[0]}.4s, v{a[1]}.4s, #0"
    if name == "cmeq_8h_zero":
        return f"cmeq v{a[0]}.8h, v{a[1]}.8h, #0"
    if name == "cmgt_8h_zero":
        return f"cmgt v{a[0]}.8h, v{a[1]}.8h, #0"
    if name == "cmge_8h_zero":
        return f"cmge v{a[0]}.8h, v{a[1]}.8h, #0"
    if name == "cmeq_16b_zero":
        return f"cmeq v{a[0]}.16b, v{a[1]}.16b, #0"
    if name == "cmgt_16b_zero":
        return f"cmgt v{a[0]}.16b, v{a[1]}.16b, #0"
    if name == "cmge_16b_zero":
        return f"cmge v{a[0]}.16b, v{a[1]}.16b, #0"
    if name == "cmgt_2s_zero":
        return f"cmgt v{a[0]}.2s, v{a[1]}.2s, #0"
    if name == "cmge_2s_zero":
        return f"cmge v{a[0]}.2s, v{a[1]}.2s, #0"
    if name == "cmgt_2d_zero":
        return f"cmgt v{a[0]}.2d, v{a[1]}.2d, #0"
    if name == "cmle_2d_zero":
        return f"cmle v{a[0]}.2d, v{a[1]}.2d, #0"
    if name == "cmge_2d_zero":
        return f"cmge v{a[0]}.2d, v{a[1]}.2d, #0"
    if name == "sqshrn2_16b_h":
        return f"sqshrn2 v{a[0]}.16b, v{a[1]}.8h, #{a[2]}"

    if name == "smaxv_h_4h":
        return f"smaxv h{a[0]}, v{a[1]}.4h"
    if name == "umaxv_h_4h":
        return f"umaxv h{a[0]}, v{a[1]}.4h"
    if name == "sminv_h_4h":
        return f"sminv h{a[0]}, v{a[1]}.4h"
    if name == "uminv_h_4h":
        return f"uminv h{a[0]}, v{a[1]}.4h"
    if name == "fcmeq_2s":
        return f"fcmeq v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fcmge_2s":
        return f"fcmge v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fcmgt_2s":
        return f"fcmgt v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fcmeq_2s_zero":
        return f"fcmeq v{a[0]}.2s, v{a[1]}.2s, #0.0"
    if name == "fcmlt_2s_zero":
        return f"fcmlt v{a[0]}.2s, v{a[1]}.2s, #0.0"
    if name == "fcmle_2s_zero":
        return f"fcmle v{a[0]}.2s, v{a[1]}.2s, #0.0"
    if name == "fcmge_2s_zero":
        return f"fcmge v{a[0]}.2s, v{a[1]}.2s, #0.0"
    if name == "fcmgt_2s_zero":
        return f"fcmgt v{a[0]}.2s, v{a[1]}.2s, #0.0"
    if name == "fcmeq_2d_zero":
        return f"fcmeq v{a[0]}.2d, v{a[1]}.2d, #0.0"
    if name == "fmla_2s":
        return f"fmla v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fmls_2s":
        return f"fmls v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fmls_2d":
        return f"fmls v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fadd_2s":
        return f"fadd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fsub_2s":
        return f"fsub v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fmulx_2s":
        return f"fmulx v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fcvtms_x_s":
        return f"fcvtms x{a[0]}, s{a[1]}"
    if name == "fcvtns_x_s":
        return f"fcvtns x{a[0]}, s{a[1]}"
    if name == "fcvtmu_x_s":
        return f"fcvtmu x{a[0]}, s{a[1]}"
    if name == "fcvtnu_x_s":
        return f"fcvtnu x{a[0]}, s{a[1]}"
    if name == "fcvtps_x_s":
        return f"fcvtps x{a[0]}, s{a[1]}"
    if name == "fcvtas_x_s":
        return f"fcvtas x{a[0]}, s{a[1]}"
    if name == "fcvtau_x_s":
        return f"fcvtau x{a[0]}, s{a[1]}"
    if name == "fcvtns_x_d":
        return f"fcvtns x{a[0]}, d{a[1]}"
    if name == "fcvtnu_x_d":
        return f"fcvtnu x{a[0]}, d{a[1]}"
    if name == "fcvtpu_x_d":
        return f"fcvtpu x{a[0]}, d{a[1]}"
    if name == "scvtf_s_w":
        return f"scvtf s{a[0]}, w{a[1]}"
    if name == "ucvtf_s_w":
        return f"ucvtf s{a[0]}, w{a[1]}"
    if name == "sqneg_d":
        return f"sqneg d{a[0]}, d{a[1]}"
    if name == "sqabs_d":
        return f"sqabs d{a[0]}, d{a[1]}"

    if name == "fdiv_2s":
        return f"fdiv v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fdiv_2d":
        return f"fdiv v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fsqrt_2s":
        return f"fsqrt v{a[0]}.2s, v{a[1]}.2s"

    if name == "sshl_d":
        return f"sshl d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "ushl_d":
        return f"ushl d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "sqshl_d":
        return f"sqshl d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "uqshl_d":
        return f"uqshl d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "sshr_d":
        return f"sshr d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "ushr_d":
        return f"ushr d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "srshr_d":
        return f"srshr d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "urshr_d":
        return f"urshr d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "sqshlu_d":
        return f"sqshlu d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "sri_d":
        return f"sri d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "sli_d":
        return f"sli d{a[0]}, d{a[1]}, #{a[2]}"
    if name == "uaddl_8h_b":
        return f"uaddl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uaddl2_8h_b":
        return f"uaddl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uaddl_4s_h":
        return f"uaddl v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "ssubl_4s_h":
        return f"ssubl v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "usubl_8h_b":
        return f"usubl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "usubl_4s_h":
        return f"usubl v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "usubl2_8h_b":
        return f"usubl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "addhn_2s":
        return f"addhn v{a[0]}.2s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "addhn2_4s":
        return f"addhn2 v{a[0]}.4s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "subhn_4h":
        return f"subhn v{a[0]}.4h, v{a[1]}.4s, v{a[2]}.4s"
    if name == "subhn2_8h_s":
        return f"subhn2 v{a[0]}.8h, v{a[1]}.4s, v{a[2]}.4s"
    if name == "subhn_2s":
        return f"subhn v{a[0]}.2s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "raddhn_2s":
        return f"raddhn v{a[0]}.2s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "raddhn2_4s":
        return f"raddhn2 v{a[0]}.4s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "rsubhn_2s":
        return f"rsubhn v{a[0]}.2s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "rsubhn2_4s":
        return f"rsubhn2 v{a[0]}.4s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "smnegl_x":
        return f"smnegl x{a[0]}, w{a[1]}, w{a[2]}"
    if name == "umnegl_x":
        return f"umnegl x{a[0]}, w{a[1]}, w{a[2]}"
    if name == "mneg_w":
        return f"mneg w{a[0]}, w{a[1]}, w{a[2]}"
    if name == "mul_w":
        return f"mul w{a[0]}, w{a[1]}, w{a[2]}"
    if name == "urecpe_4s":
        return f"urecpe v{a[0]}.4s, v{a[1]}.4s"
    if name == "urecpe_2s":
        return f"urecpe v{a[0]}.2s, v{a[1]}.2s"
    if name == "ursqrte_4s":
        return f"ursqrte v{a[0]}.4s, v{a[1]}.4s"
    if name == "ursqrte_2s":
        return f"ursqrte v{a[0]}.2s, v{a[1]}.2s"
    if name == "smax_8h":
        return f"smax v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "umin_8h":
        return f"umin v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"

    if name == "fmax_s":
        return f"fmax s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "fmax_d":
        return f"fmax d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "fmin_s":
        return f"fmin s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "fmin_d":
        return f"fmin d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "fmaxnm_s":
        return f"fmaxnm s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "fmaxnm_d":
        return f"fmaxnm d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "fminnm_s":
        return f"fminnm s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "fminnm_d":
        return f"fminnm d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "fmax_2s":
        return f"fmax v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fmin_2s":
        return f"fmin v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fmaxnm_2s":
        return f"fmaxnm v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fminnm_2s":
        return f"fminnm v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sdiv_w":
        return f"sdiv w{a[0]}, w{a[1]}, w{a[2]}"
    if name == "udiv_w":
        return f"udiv w{a[0]}, w{a[1]}, w{a[2]}"
    if name == "ccmp_w":
        return f"ccmp w{a[0]}, w{a[1]}, #{a[2]}, {COND[a[3]]}"
    if name == "ccmp_w_imm":
        return f"ccmp w{a[0]}, #{a[1]}, #{a[2]}, {COND[a[3]]}"
    if name == "ccmn_x":
        return f"ccmn x{a[0]}, x{a[1]}, #{a[2]}, {COND[a[3]]}"
    if name == "ccmn_x_imm":
        return f"ccmn x{a[0]}, #{a[1]}, #{a[2]}, {COND[a[3]]}"
    if name == "ccmn_w":
        return f"ccmn w{a[0]}, w{a[1]}, #{a[2]}, {COND[a[3]]}"
    if name == "ccmn_w_imm":
        return f"ccmn w{a[0]}, #{a[1]}, #{a[2]}, {COND[a[3]]}"
    if name == "fabd_2s":
        return f"fabd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "fabd_2d":
        return f"fabd v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"

    if name == "fcmpe_s":
        return f"fcmpe s{a[0]}, s{a[1]}"
    if name == "fcmpe_d":
        return f"fcmpe d{a[0]}, d{a[1]}"
    if name == "fcmpe_s_zero":
        return f"fcmpe s{a[0]}, #0.0"
    if name == "fcmpe_d_zero":
        return f"fcmpe d{a[0]}, #0.0"
    if name == "fcsel_s":
        return f"fcsel s{a[0]}, s{a[1]}, s{a[2]}, {COND[a[3]]}"
    if name in ("fccmp_s", "fccmpe_s"):
        mn = name.split("_")[0]
        return f"{mn} s{a[0]}, s{a[1]}, #{a[2]}, {COND[a[3]]}"
    if name in ("fccmp_d", "fccmpe_d"):
        mn = name.split("_")[0]
        return f"{mn} d{a[0]}, d{a[1]}, #{a[2]}, {COND[a[3]]}"

    if name == "sqneg_16b":
        return f"sqneg v{a[0]}.16b, v{a[1]}.16b"
    if name == "sqneg_2s":
        return f"sqneg v{a[0]}.2s, v{a[1]}.2s"
    if name == "sqxtun_2s_d":
        return f"sqxtun v{a[0]}.2s, v{a[1]}.2d"
    if name == "sqxtun2_4s_d":
        return f"sqxtun2 v{a[0]}.4s, v{a[1]}.2d"
    if name == "uqxtn2_8h_s":
        return f"uqxtn2 v{a[0]}.8h, v{a[1]}.4s"
    if name == "sqxtn_d_s":
        return f"sqxtn s{a[0]}, d{a[1]}"
    if name == "sqrdmlah_4s":
        return f"sqrdmlah v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqrdmlah_8h":
        return f"sqrdmlah v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqrdmlah_2s":
        return f"sqrdmlah v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqrdmlsh_4s":
        return f"sqrdmlsh v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqrdmlsh_8h":
        return f"sqrdmlsh v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqrdmlsh_2s":
        return f"sqrdmlsh v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name in ("sqrdmlah_4s_elt", "sqrdmlsh_4s_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name in ("sqrdmlah_8h_elt", "sqrdmlsh_8h_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.h[{a[3]}]"
    if name == "aesimc_16b":
        return f"aesimc v{a[0]}.16b, v{a[1]}.16b"
    if name == "bic_imm_4h":
        return f"bic v{a[0]}.4h, #{a[1]}"
    if name == "bic_imm_8h":
        return f"bic v{a[0]}.8h, #{a[1]}"
    if name == "bic_imm_2s":
        return f"bic v{a[0]}.2s, #{a[1]}, lsl #{a[2]}"
    if name == "bic_imm_4s":
        return f"bic v{a[0]}.4s, #{a[1]}, lsl #{a[2]}"
    if name == "orr_imm_4h":
        return f"orr v{a[0]}.4h, #{a[1]}"
    if name == "orr_imm_8h":
        return f"orr v{a[0]}.8h, #{a[1]}"
    if name == "orr_imm_2s":
        return f"orr v{a[0]}.2s, #{a[1]}, lsl #{a[2]}"
    if name == "orr_imm_4s":
        return f"orr v{a[0]}.4s, #{a[1]}, lsl #{a[2]}"
    if name == "sha1su1_4s":
        return f"sha1su1 v{a[0]}.4s, v{a[1]}.4s"
    if name in ("sha1c_4s", "sha1p_4s", "sha1m_4s"):
        mn = name.split("_")[0]
        return f"{mn} q{a[0]}, s{a[1]}, v{a[2]}.4s"
    if name == "frecpe_2s":
        return f"frecpe v{a[0]}.2s, v{a[1]}.2s"
    if name == "frecpe_d":
        return f"frecpe d{a[0]}, d{a[1]}"
    if name == "frsqrte_2s":
        return f"frsqrte v{a[0]}.2s, v{a[1]}.2s"
    if name == "frsqrte_s":
        return f"frsqrte s{a[0]}, s{a[1]}"
    if name == "frsqrte_d":
        return f"frsqrte d{a[0]}, d{a[1]}"
    if name == "frecpx_s":
        return f"frecpx s{a[0]}, s{a[1]}"
    if name == "fcvtxn_s":
        return f"fcvtxn s{a[0]}, d{a[1]}"
    if name == "fcvtxn2_4s":
        return f"fcvtxn2 v{a[0]}.4s, v{a[1]}.2d"
    if name == "faddp_s":
        return f"faddp s{a[0]}, v{a[1]}.2s"
    if name == "faddp_d":
        return f"faddp d{a[0]}, v{a[1]}.2d"
    if name == "fmaxp_s":
        return f"fmaxp s{a[0]}, v{a[1]}.2s"
    if name == "fmaxp_d":
        return f"fmaxp d{a[0]}, v{a[1]}.2d"
    if name == "fminp_s":
        return f"fminp s{a[0]}, v{a[1]}.2s"
    if name == "fminp_d":
        return f"fminp d{a[0]}, v{a[1]}.2d"
    if name == "fmaxnmp_s":
        return f"fmaxnmp s{a[0]}, v{a[1]}.2s"
    if name == "fmaxnmp_d":
        return f"fmaxnmp d{a[0]}, v{a[1]}.2d"
    if name == "fminnmp_s":
        return f"fminnmp s{a[0]}, v{a[1]}.2s"
    if name == "fminnmp_d":
        return f"fminnmp d{a[0]}, v{a[1]}.2d"
    if name == "ext_8b":
        return f"ext v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b, #{a[3]}"
    if name == "mul_8h_elt":
        return f"mul v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.h[{a[3]}]"
    if name == "mla_8h_elt":
        return f"mla v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.h[{a[3]}]"
    if name == "mls_8h_elt":
        return f"mls v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.h[{a[3]}]"
    if name == "sqdmulh_8h_elt":
        return f"sqdmulh v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.h[{a[3]}]"
    if name == "sqrdmulh_8h_elt":
        return f"sqrdmulh v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.h[{a[3]}]"
    if name == "mls_4s_elt":
        return f"mls v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name == "fmls_4s_elt":
        return f"fmls v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name == "fmla_2s_elt":
        return f"fmla v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.s[{a[3]}]"
    if name == "fmls_2s_elt":
        return f"fmls v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.s[{a[3]}]"
    if name == "fmul_2s_elt":
        return f"fmul v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.s[{a[3]}]"
    if name == "fmulx_2s_elt":
        return f"fmulx v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.s[{a[3]}]"
    if name == "fmul_2d_elt":
        return f"fmul v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.d[{a[3]}]"
    if name == "fmla_s_lane":
        return f"fmla s{a[0]}, s{a[1]}, v{a[2]}.s[{a[3]}]"
    if name == "fmls_s_lane":
        return f"fmls s{a[0]}, s{a[1]}, v{a[2]}.s[{a[3]}]"
    if name == "fmul_s_lane":
        return f"fmul s{a[0]}, s{a[1]}, v{a[2]}.s[{a[3]}]"
    if name == "fmulx_s_lane":
        return f"fmulx s{a[0]}, s{a[1]}, v{a[2]}.s[{a[3]}]"
    if name == "fmla_d_lane":
        return f"fmla d{a[0]}, d{a[1]}, v{a[2]}.d[{a[3]}]"
    if name == "fmls_d_lane":
        return f"fmls d{a[0]}, d{a[1]}, v{a[2]}.d[{a[3]}]"
    if name == "fmul_d_lane":
        return f"fmul d{a[0]}, d{a[1]}, v{a[2]}.d[{a[3]}]"
    if name == "fmulx_d_lane":
        return f"fmulx d{a[0]}, d{a[1]}, v{a[2]}.d[{a[3]}]"
    if name == "frintn_s":
        return f"frintn s{a[0]}, s{a[1]}"
    if name == "frintn_d":
        return f"frintn d{a[0]}, d{a[1]}"
    if name == "frintp_s":
        return f"frintp s{a[0]}, s{a[1]}"
    if name == "frintp_d":
        return f"frintp d{a[0]}, d{a[1]}"
    if name == "frintm_s":
        return f"frintm s{a[0]}, s{a[1]}"
    if name == "frintm_d":
        return f"frintm d{a[0]}, d{a[1]}"
    if name == "frintz_s":
        return f"frintz s{a[0]}, s{a[1]}"
    if name == "frintz_d":
        return f"frintz d{a[0]}, d{a[1]}"
    if name == "frinta_s":
        return f"frinta s{a[0]}, s{a[1]}"
    if name == "frinta_d":
        return f"frinta d{a[0]}, d{a[1]}"
    if name == "frintx_s":
        return f"frintx s{a[0]}, s{a[1]}"
    if name == "frintx_d":
        return f"frintx d{a[0]}, d{a[1]}"
    if name == "frinti_s":
        return f"frinti s{a[0]}, s{a[1]}"
    if name == "frinti_d":
        return f"frinti d{a[0]}, d{a[1]}"
    if name == "fcvtnu_s":
        return f"fcvtnu s{a[0]}, s{a[1]}"
    if name == "fcvtps_w_s":
        return f"fcvtps w{a[0]}, s{a[1]}"
    if name == "fcvtau_w_s":
        return f"fcvtau w{a[0]}, s{a[1]}"
    if name == "fcvtns_w_s":
        return f"fcvtns w{a[0]}, s{a[1]}"
    if name == "fcvtnu_w_s":
        return f"fcvtnu w{a[0]}, s{a[1]}"
    if name == "fcvtmu_w_s":
        return f"fcvtmu w{a[0]}, s{a[1]}"
    if name == "fcvtps_w_d":
        return f"fcvtps w{a[0]}, d{a[1]}"
    if name == "fcvtau_w_d":
        return f"fcvtau w{a[0]}, d{a[1]}"
    if name == "fcvtns_w_d":
        return f"fcvtns w{a[0]}, d{a[1]}"
    if name == "fcvtnu_w_d":
        return f"fcvtnu w{a[0]}, d{a[1]}"
    if name == "fcvtmu_w_d":
        return f"fcvtmu w{a[0]}, d{a[1]}"
    if name == "fcvtms_w_d":
        return f"fcvtms w{a[0]}, d{a[1]}"
    if name == "fcvtpu_w_d":
        return f"fcvtpu w{a[0]}, d{a[1]}"
    if name == "fcvtzs_w_s_f":
        return f"fcvtzs w{a[0]}, s{a[1]}, #{a[2]}"
    if name == "fcvtzu_w_s_f":
        return f"fcvtzu w{a[0]}, s{a[1]}, #{a[2]}"
    if name == "fcvtzs_w_d_f":
        return f"fcvtzs w{a[0]}, d{a[1]}, #{a[2]}"
    if name == "fcvtzu_w_d_f":
        return f"fcvtzu w{a[0]}, d{a[1]}, #{a[2]}"
    if name in ("fadd_d", "fsub_d", "fmul_d", "fdiv_d", "fadd_s", "fsub_s", "fmul_s", "fdiv_s", "fabd_d", "fabd_s", "fnmul_d", "fnmul_s"):
        mn, reg = name[:-2], "d" if name.endswith("_d") else "s"
        return f"{mn} {reg}{a[0]}, {reg}{a[1]}, {reg}{a[2]}"
    if name in ("fcmp_d", "fcmp_s"):
        reg = "d" if name.endswith("_d") else "s"
        return f"fcmp {reg}{a[0]}, {reg}{a[1]}"
    if name == "fcmp_d_zero":
        return f"fcmp d{a[0]}, #0.0"
    if name == "fcmp_s_zero":
        return f"fcmp s{a[0]}, #0.0"
    if name == "fcsel_d":
        return f"fcsel d{a[0]}, d{a[1]}, d{a[2]}, {COND_NAMES[a[3]]}"
    if name in ("fmadd_d", "fmsub_d", "fnmadd_d", "fnmsub_d"):
        mn = name[:-2]
        return f"{mn} d{a[0]}, d{a[1]}, d{a[2]}, d{a[3]}"
    if name in ("fmadd_s", "fmsub_s", "fnmadd_s", "fnmsub_s"):
        mn = name[:-2]
        return f"{mn} s{a[0]}, s{a[1]}, s{a[2]}, s{a[3]}"
    if name in ("fabs_d", "fneg_d"):
        return f"{name[:-2]} d{a[0]}, d{a[1]}"
    if name in ("fabs_s", "fneg_s"):
        return f"{name[:-2]} s{a[0]}, s{a[1]}"
    if name == "fmov_d_x":
        return f"fmov d{a[0]}, x{a[1]}"
    if name == "fmov_x_d":
        return f"fmov x{a[0]}, d{a[1]}"
    if name == "fmov_s_w":
        return f"fmov s{a[0]}, w{a[1]}"
    if name == "fmov_w_s":
        return f"fmov w{a[0]}, s{a[1]}"
    if name in ("add_16b", "sub_16b", "and_16b", "orr_16b", "eor_16b"):
        return f"{name[:-4]} v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "mul_8h":
        return f"mul v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("fadd_4s", "fsub_4s", "fmul_4s", "fadd_2d", "fmul_2d", "fdiv_2d"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("ldr_q_uimm", "str_q_uimm"):
        return f"{name[:3]} q{a[0]}, [{sp(a[1])}, #{a[2]}]"
    if name == "movi_16b_zero":
        return f"movi v{a[0]}.16b, #0"
    if name == "movi_4s_zero":
        return f"movi v{a[0]}.4s, #0"
    if name == "movi_2d_zero":
        return f"movi v{a[0]}.2d, #0"
    if name in ("fmla_4s", "fmla_2d"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name == "dup_4s_w":
        return f"dup v{a[0]}.4s, w{a[1]}"
    if name in ("umov_w_b", "umov_w_h", "umov_w_s"):
        arr, shift = {"b": ("b", 4), "h": ("h", 3), "s": ("s", 2)}[name[-1]]
        return f"umov w{a[0]}, v{a[1]}.{arr}[{a[2]}]"
    if name in ("ins_b_w", "ins_h_w", "ins_s_w"):
        arr = name[4]
        return f"ins v{a[0]}.{arr}[{a[2]}], w{a[1]}"
    if name == "sqdmulh_4h":
        return f"sqdmulh v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sqrdmulh_4h":
        return f"sqrdmulh v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name in ("smull_4s_h", "smull2_4s_h", "umull_4s_h"):
        mn = {"smull": "smull", "smull2": "smull2", "umull": "umull"}[name.split("_")[0]]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h" if "2" not in name.split("_")[0] else f"{mn} v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "addv_h_4h":
        return f"addv h{a[0]}, v{a[1]}.4h"
    if name == "addv_s_4s":
        return f"addv s{a[0]}, v{a[1]}.4s"
    if name == "addv_s_4s_pair":
        return f"addv s{a[0]}, v{a[1]}.4s"
    if name == "addp_d_2d":
        return f"addp d{a[0]}, v{a[1]}.2d"
    if name == "saddlv_h_8b":
        return f"saddlv h{a[0]}, v{a[1]}.8b"
    if name in ("sqadd_16b", "uqadd_16b"):
        mn = "sqadd" if name.startswith("sqadd") else "uqadd"
        return f"{mn} v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqsub_8h":
        return f"sqsub v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqxtn_4h_s":
        return f"sqxtn v{a[0]}.4h, v{a[1]}.4s"
    if name == "sqxtn2_8h_s":
        return f"sqxtn2 v{a[0]}.8h, v{a[1]}.4s"
    if name == "sqxtn_2s_d":
        return f"sqxtn v{a[0]}.2s, v{a[1]}.2d"
    if name == "sqxtn2_4s_d":
        return f"sqxtn2 v{a[0]}.4s, v{a[1]}.2d"
    if name == "sqxtun_4h_s":
        return f"sqxtun v{a[0]}.4h, v{a[1]}.4s"
    if name == "sqxtun2_8h_s":
        return f"sqxtun2 v{a[0]}.8h, v{a[1]}.4s"
    if name == "uqxtn_2s_d":
        return f"uqxtn v{a[0]}.2s, v{a[1]}.2d"
    if name == "uqxtn2_4s_d":
        return f"uqxtn2 v{a[0]}.4s, v{a[1]}.2d"
    if name in ("addhn_4h", "raddhn_4h"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.4h, v{a[1]}.4s, v{a[2]}.4s"
    if name == "umov_x_d":
        return f"umov x{a[0]}, v{a[1]}.d[{a[2]}]"
    if name == "ins_d_x":
        return f"ins v{a[0]}.d[{a[2]}], x{a[1]}"
    if name in ("sshr_16b", "ushr_16b"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, #{a[2]}"
    if name in ("ushr_8h", "sshr_4s", "shl_4s"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, #{a[2]}"
    if name == "fcvtl_4s_h":
        return f"fcvtl v{a[0]}.4s, v{a[1]}.4h"
    if name == "fcvtl2_4s_h":
        return f"fcvtl2 v{a[0]}.4s, v{a[1]}.8h"
    if name == "fcvtn_4h_s":
        return f"fcvtn v{a[0]}.4h, v{a[1]}.4s"
    if name == "fcvtn2_8h_s":
        return f"fcvtn2 v{a[0]}.8h, v{a[1]}.4s"
    if name in ("zip1_4s", "zip2_4s"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name == "zip1_16b":
        return f"zip1 v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name in ("uzp1_4s", "uzp2_4s"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name == "scvtf_s_x":
        return f"scvtf s{a[0]}, x{a[1]}"
    if name == "ucvtf_s_x":
        return f"ucvtf s{a[0]}, x{a[1]}"
    if name == "fcvtzu_x_s":
        return f"fcvtzu x{a[0]}, s{a[1]}"
    if name == "fcvtms_w_s":
        return f"fcvtms w{a[0]}, s{a[1]}"
    if name == "fcvtas_x_d":
        return f"fcvtas x{a[0]}, d{a[1]}"
    if name == "fcvtau_x_d":
        return f"fcvtau x{a[0]}, d{a[1]}"
    if name in ("faddp_4s", "fmaxp_4s", "smaxp_16b", "sminp_4s", "uminp_8h",
                "smax_4s", "umin_16b", "sabd_8h", "uabd_16b"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("tbl_16b", "tbx_16b"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.16b, {{v{a[1]}.16b}}, v{a[2]}.16b"
    if name in ("uzp1_4h", "uzp1_2d"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name == "uzp2_8b":
        return f"uzp2 v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "zip1_2d":
        return f"zip1 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "zip2_4s":
        return f"zip2 v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "trn1_8b":
        return f"trn1 v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "movi_4h":
        return f"movi v{a[0]}.4h, #{a[1]}"
    if name == "movi_2s":
        return f"movi v{a[0]}.2s, #{a[1]}"
    if name == "movi_4s_lsl":
        return f"movi v{a[0]}.4s, #{a[1]}, lsl #{a[2]}"
    if name == "mvni_4s_lsl":
        return f"mvni v{a[0]}.4s, #{a[1]}, lsl #{a[2]}"
    if name == "movi_16b":
        return f"movi v{a[0]}.16b, #{a[1]}"
    if name == "movi_8b":
        return f"movi v{a[0]}.8b, #{a[1]}"
    if name == "movi_8h":
        return f"movi v{a[0]}.8h, #{a[1]}"
    if name == "movi_4s_msl":
        return f"movi v{a[0]}.4s, #{a[1]}, msl #{a[2]}"
    if name == "movi_2s_msl":
        return f"movi v{a[0]}.2s, #{a[1]}, msl #{a[2]}"
    if name == "movi_d":
        return f"movi d{a[0]}, #{a[1]}"
    if name == "sxtl_8b_h":
        return f"sxtl v{a[0]}.8h, v{a[1]}.8b"
    if name == "uxtl_4s_h":
        return f"uxtl v{a[0]}.4s, v{a[1]}.4h"
    if name == "smov_w_b":
        return f"smov w{a[0]}, v{a[1]}.b[{a[2]}]"
    if name == "smov_w_h":
        return f"smov w{a[0]}, v{a[1]}.h[{a[2]}]"
    if name == "smov_x_s":
        return f"smov x{a[0]}, v{a[1]}.s[{a[2]}]"
    if name == "shl_4h":
        return f"shl v{a[0]}.4h, v{a[1]}.4h, #{a[2]}"
    if name == "sqshrn_4h_s":
        return f"sqshrn v{a[0]}.4h, v{a[1]}.4s, #{a[2]}"
    if name == "sqrshrn_8b_h":
        return f"sqrshrn v{a[0]}.8b, v{a[1]}.8h, #{a[2]}"
    if name == "uqrshrn_4h_s":
        return f"uqrshrn v{a[0]}.4h, v{a[1]}.4s, #{a[2]}"
    if name == "uqxtn_4h_s":
        return f"uqxtn v{a[0]}.4h, v{a[1]}.4s"
    if name == "sqshrn2_8h_s":
        return f"sqshrn2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "sqshrun2_8h_s":
        return f"sqshrun2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "sqrshrn2_16b_h":
        return f"sqrshrn2 v{a[0]}.16b, v{a[1]}.8h, #{a[2]}"
    if name == "sqrshrn2_8h_s":
        return f"sqrshrn2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "sqrshrun2_16b_h":
        return f"sqrshrun2 v{a[0]}.16b, v{a[1]}.8h, #{a[2]}"
    if name == "sqrshrun2_8h_s":
        return f"sqrshrun2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "uqrshrn2_16b_h":
        return f"uqrshrn2 v{a[0]}.16b, v{a[1]}.8h, #{a[2]}"
    if name == "uqrshrn2_8h_s":
        return f"uqrshrn2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "uqrshrn2_4s_d":
        return f"uqrshrn2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "uqshrn2_8h_s":
        return f"uqshrn2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "uqshrn2_4s_d":
        return f"uqshrn2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "shrn2_8h_s":
        return f"shrn2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "shrn2_4s_d":
        return f"shrn2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "rshrn2_8h_s":
        return f"rshrn2 v{a[0]}.8h, v{a[1]}.4s, #{a[2]}"
    if name == "rshrn2_4s_d":
        return f"rshrn2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "fcvtl_2d_s":
        return f"fcvtl v{a[0]}.2d, v{a[1]}.2s"
    if name == "fcvtl2_2d_s":
        return f"fcvtl2 v{a[0]}.2d, v{a[1]}.4s"
    if name == "fcvtn_2s_d":
        return f"fcvtn v{a[0]}.2s, v{a[1]}.2d"
    if name == "fcvtn2_4s_d":
        return f"fcvtn2 v{a[0]}.4s, v{a[1]}.2d"
    if name == "sxtl_4s_h":
        return f"sxtl v{a[0]}.4s, v{a[1]}.4h"
    if name == "uxtl_8b_h":
        return f"uxtl v{a[0]}.8h, v{a[1]}.8b"
    if name == "sxtl2_8h_b":
        return f"sxtl2 v{a[0]}.8h, v{a[1]}.16b"
    if name == "uxtl2_8h_b":
        return f"uxtl2 v{a[0]}.8h, v{a[1]}.16b"
    if name == "sxtl2_4s_h":
        return f"sxtl2 v{a[0]}.4s, v{a[1]}.8h"
    if name == "uxtl2_4s_h":
        return f"uxtl2 v{a[0]}.4s, v{a[1]}.8h"
    if name == "ucvtf_v_2d":
        return f"ucvtf v{a[0]}.2d, v{a[1]}.2d"
    if name == "suqadd_4h":
        return f"suqadd v{a[0]}.4h, v{a[1]}.4h"
    if name == "suqadd_2s":
        return f"suqadd v{a[0]}.2s, v{a[1]}.2s"
    if name == "usqadd_4h":
        return f"usqadd v{a[0]}.4h, v{a[1]}.4h"
    if name == "usqadd_2s":
        return f"usqadd v{a[0]}.2s, v{a[1]}.2s"
    if name == "suqadd_4s":
        return f"suqadd v{a[0]}.4s, v{a[1]}.4s"
    if name == "suqadd_2d":
        return f"suqadd v{a[0]}.2d, v{a[1]}.2d"
    if name == "usqadd_4s":
        return f"usqadd v{a[0]}.4s, v{a[1]}.4s"
    if name == "usqadd_2d":
        return f"usqadd v{a[0]}.2d, v{a[1]}.2d"
    if name == "sshll_4s_h":
        return f"sshll v{a[0]}.4s, v{a[1]}.4h, #{a[2]}"
    if name == "sshll2_8h_b":
        return f"sshll2 v{a[0]}.8h, v{a[1]}.16b, #{a[2]}"
    if name == "ushll2_8h_b":
        return f"ushll2 v{a[0]}.8h, v{a[1]}.16b, #{a[2]}"
    if name == "sshll2_4s_h":
        return f"sshll2 v{a[0]}.4s, v{a[1]}.8h, #{a[2]}"
    if name == "ushll2_4s_h":
        return f"ushll2 v{a[0]}.4s, v{a[1]}.8h, #{a[2]}"
    if name == "addv_b_8b":
        return f"addv b{a[0]}, v{a[1]}.8b"
    if name == "smaxv_h_8h":
        return f"smaxv h{a[0]}, v{a[1]}.8h"
    if name == "umaxv_h_8h":
        return f"umaxv h{a[0]}, v{a[1]}.8h"
    if name == "sminv_h_8h":
        return f"sminv h{a[0]}, v{a[1]}.8h"
    if name == "fminv_4s":
        return f"fminv s{a[0]}, v{a[1]}.4s"
    if name == "fmax_2d":
        return f"fmax v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fmin_4s":
        return f"fmin v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "fmaxp_2d":
        return f"fmaxp v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fminp_2d":
        return f"fminp v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fmaxnmp_4s":
        return f"fmaxnmp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "fminnmp_4s":
        return f"fminnmp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "fmaxnmp_2d":
        return f"fmaxnmp v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fminnmp_2d":
        return f"fminnmp v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fminnm_2d":
        return f"fminnm v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sqabs_8b":
        return f"sqabs v{a[0]}.8b, v{a[1]}.8b"
    if name == "sqabs_2s":
        return f"sqabs v{a[0]}.2s, v{a[1]}.2s"
    if name == "sqabs_2d":
        return f"sqabs v{a[0]}.2d, v{a[1]}.2d"
    if name == "sqneg_8b":
        return f"sqneg v{a[0]}.8b, v{a[1]}.8b"
    if name == "sqneg_2d":
        return f"sqneg v{a[0]}.2d, v{a[1]}.2d"
    if name == "smaxp_8h":
        return f"smaxp v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "smaxp_4s":
        return f"smaxp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sminp_8h":
        return f"sminp v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sminp_16b":
        return f"sminp v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "umaxp_4s":
        return f"umaxp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "umaxp_16b":
        return f"umaxp v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uminp_4s":
        return f"uminp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uminp_16b":
        return f"uminp v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sabd_8b":
        return f"sabd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sabd_16b":
        return f"sabd v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sabd_4s":
        return f"sabd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uabd_8b":
        return f"uabd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uabd_8h":
        return f"uabd v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uabd_4s":
        return f"uabd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sabdl_8h_b":
        return f"sabdl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sabdl_4s_h":
        return f"sabdl v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sabdl_2d_s":
        return f"sabdl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sabdl2_8h_b":
        return f"sabdl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sabdl2_4s_h":
        return f"sabdl2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sabdl2_2d_s":
        return f"sabdl2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uabdl_8h_b":
        return f"uabdl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uabdl_4s_h":
        return f"uabdl v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uabdl_2d_s":
        return f"uabdl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uabdl2_8h_b":
        return f"uabdl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uabdl2_4s_h":
        return f"uabdl2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uabdl2_2d_s":
        return f"uabdl2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "frecps_4s":
        return f"frecps v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "frecps_2d":
        return f"frecps v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "frsqrts_4s":
        return f"frsqrts v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "frsqrts_2d":
        return f"frsqrts v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fcvtas_2d_v":
        return f"fcvtas v{a[0]}.2d, v{a[1]}.2d"
    if name == "fcvtms_2d_v":
        return f"fcvtms v{a[0]}.2d, v{a[1]}.2d"
    if name == "fcvtmu_2d_v":
        return f"fcvtmu v{a[0]}.2d, v{a[1]}.2d"
    if name == "fcvtps_4s_v":
        return f"fcvtps v{a[0]}.4s, v{a[1]}.4s"
    if name == "fcvtpu_4s_v":
        return f"fcvtpu v{a[0]}.4s, v{a[1]}.4s"
    if name == "mul_8b":
        return f"mul v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "mul_2s":
        return f"mul v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "mul_16b":
        return f"mul v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "smlsl_4s_h":
        return f"smlsl v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "smlsl2_4s_h":
        return f"smlsl2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "umlsl_2d_s":
        return f"umlsl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "umlal_2d_s":
        return f"umlal v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "umlal2_2d_s":
        return f"umlal2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uhadd_16b":
        return f"uhadd v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uhadd_4s":
        return f"uhadd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "shadd_8h":
        return f"shadd v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "srhadd_4s":
        return f"srhadd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "urhadd_16b":
        return f"urhadd v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uhsub_16b":
        return f"uhsub v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "cmtst_8h":
        return f"cmtst v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "cmtst_4s":
        return f"cmtst v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "cmtst_2d":
        return f"cmtst v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "srshr_16b_h":
        return f"srshr v{a[0]}.16b, v{a[1]}.16b, #{a[2]}"
    if name == "urshr_8h_s":
        return f"urshr v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "ssra_8h_s":
        return f"ssra v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "usra_16b_h":
        return f"usra v{a[0]}.16b, v{a[1]}.16b, #{a[2]}"
    if name == "srsra_16b_h":
        return f"srsra v{a[0]}.16b, v{a[1]}.16b, #{a[2]}"
    if name == "ursra_4s_d":
        return f"ursra v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "suqadd_16b":
        return f"suqadd v{a[0]}.16b, v{a[1]}.16b"
    if name == "suqadd_8b":
        return f"suqadd v{a[0]}.8b, v{a[1]}.8b"
    if name == "usqadd_16b":
        return f"usqadd v{a[0]}.16b, v{a[1]}.16b"
    if name == "usqadd_8b":
        return f"usqadd v{a[0]}.8b, v{a[1]}.8b"
    if name == "shl_8h":
        return f"shl v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "shl_2d":
        return f"shl v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "sshr_8h":
        return f"sshr v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "sshr_2d":
        return f"sshr v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "ushr_4s":
        return f"ushr v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "ushr_2s":
        return f"ushr v{a[0]}.2s, v{a[1]}.2s, #{a[2]}"
    if name == "ushr_2d":
        return f"ushr v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "smaxv_s_4s":
        return f"smaxv s{a[0]}, v{a[1]}.4s"
    if name == "sminv_s_4s":
        return f"sminv s{a[0]}, v{a[1]}.4s"
    if name == "uminv_s_4s":
        return f"uminv s{a[0]}, v{a[1]}.4s"
    if name == "frintm_2d":
        return f"frintm v{a[0]}.2d, v{a[1]}.2d"
    if name == "frintn_2d":
        return f"frintn v{a[0]}.2d, v{a[1]}.2d"
    if name == "sqshl_4s":
        return f"sqshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqshl_2d":
        return f"sqshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sqshl_8h":
        return f"sqshl v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uqshl_4s":
        return f"uqshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uqshl_2d":
        return f"uqshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sqrshl_4s":
        return f"sqrshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uqrshl_4s":
        return f"uqrshl v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uqrshl_2d":
        return f"uqrshl v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sqshl_4s_imm":
        return f"sqshl v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "sqshl_2d_imm":
        return f"sqshl v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "uqshl_4s_imm":
        return f"uqshl v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "uqshl_2d_imm":
        return f"uqshl v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "sqshlu_4s_h":
        return f"sqshlu v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "sqshlu_8h_b":
        return f"sqshlu v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "fsqrt_2d":
        return f"fsqrt v{a[0]}.2d, v{a[1]}.2d"
    if name == "fdiv_4s":
        return f"fdiv v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "fcvtpu_x_s":
        return f"fcvtpu x{a[0]}, s{a[1]}"
    if name == "fcvtmu_x_d":
        return f"fcvtmu x{a[0]}, d{a[1]}"
    if name == "uhadd_8h":
        return f"uhadd v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uhadd_8b":
        return f"uhadd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "shadd_4s":
        return f"shadd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "shadd_16b":
        return f"shadd v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uhsub_8h":
        return f"uhsub v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uhsub_4s":
        return f"uhsub v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "shsub_16b":
        return f"shsub v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "srhadd_8h":
        return f"srhadd v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "urhadd_4s":
        return f"urhadd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "scvtf_v_4s_f":
        return f"scvtf v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "ucvtf_v_4s_f":
        return f"ucvtf v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "scvtf_v_2d_f":
        return f"scvtf v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "ucvtf_v_2d_f":
        return f"ucvtf v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "fcvtzs_v_4s_f":
        return f"fcvtzs v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "fcvtzu_v_4s_f":
        return f"fcvtzu v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "fcvtzs_v_2d_f":
        return f"fcvtzs v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "fmulx_s_scalar":
        return f"fmulx s{a[0]}, s{a[1]}, s{a[2]}"
    if name == "fmulx_d_scalar":
        return f"fmulx d{a[0]}, d{a[1]}, d{a[2]}"
    if name == "facge_4s":
        return f"facge v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "facgt_4s":
        return f"facgt v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "facge_2d":
        return f"facge v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "facgt_2d":
        return f"facgt v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "sshll_2d_s":
        return f"sshll v{a[0]}.2d, v{a[1]}.2s, #{a[2]}"
    if name == "ushll_2d_s":
        return f"ushll v{a[0]}.2d, v{a[1]}.2s, #{a[2]}"
    if name == "sshll2_2d_s":
        return f"sshll2 v{a[0]}.2d, v{a[1]}.4s, #{a[2]}"
    if name == "ushll2_2d_s":
        return f"ushll2 v{a[0]}.2d, v{a[1]}.4s, #{a[2]}"
    if name == "smaxv_b_16b":
        return f"smaxv b{a[0]}, v{a[1]}.16b"
    if name == "umaxv_b_16b":
        return f"umaxv b{a[0]}, v{a[1]}.16b"
    if name == "sminv_b_16b":
        return f"sminv b{a[0]}, v{a[1]}.16b"
    if name == "uminv_b_16b":
        return f"uminv b{a[0]}, v{a[1]}.16b"
    if name == "saddl2_8h_b":
        return f"saddl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "ssubl2_8h_b":
        return f"ssubl2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "saddlp_4h_b":
        return f"saddlp v{a[0]}.4h, v{a[1]}.8b"
    if name in ("saddlv_h_8b", "uaddlv_h_8b"):
        mn = name.split("_")[0]
        return f"{mn} h{a[0]}, v{a[1]}.8b"
    if name in ("saddlv_s_8h", "uaddlv_s_8h"):
        mn = name.split("_")[0]
        return f"{mn} s{a[0]}, v{a[1]}.8h"
    if name in ("saddlv_d_4s", "uaddlv_d_4s"):
        mn = name.split("_")[0]
        return f"{mn} d{a[0]}, v{a[1]}.4s"
    if name in ("smaxv_b_8b", "umaxv_b_8b", "uminv_b_8b"):
        mn = name.rsplit("_", 2)[0]
        return f"{mn} b{a[0]}, v{a[1]}.8b"
    if name in ("fabs_2d", "fneg_2d"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.2d, v{a[1]}.2d"
    if name == "faddp_2d":
        return f"faddp v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "saddl_8h_b":
        return f"saddl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "ssubl_8h_b":
        return f"ssubl v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "ushll_4s_h":
        return f"ushll v{a[0]}.4s, v{a[1]}.4h, #{a[2]}"
    if name in ("addhn_8b", "raddhn_8b", "subhn_8b", "rsubhn_8b"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.8h, v{a[2]}.8h"
    if name == "pmull_8h":
        return f"pmull v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "pmull2_8h":
        return f"pmull2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name in ("addhn_4h", "rsubhn_4h"):
        mn, arr = name.rsplit("_", 1)
        src = "4s"
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{src}, v{a[2]}.{src}"
    if name == "sha1h":
        return f"sha1h s{a[0]}, s{a[1]}"
    if name in ("sha256su0_4s",):
        return f"sha256su0 v{a[0]}.4s, v{a[1]}.4s"
    if name in ("aese_16b", "aesd_16b", "aesmc_16b"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("sha1su0_4s", "sha256su1_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name in ("sha256h_4s", "sha256h2_4s"):
        mn = name.split("_")[0]
        return f"{mn} q{a[0]}, q{a[1]}, v{a[2]}.4s"
    if name == "ld1_3reg_16b_post":
        return f"ld1 {{v{a[0]}.16b, v{a[0]+1}.16b, v{a[0]+2}.16b}}, [x{a[1]}], #48"
    if name == "cmge_16b_wide":
        return f"cmge v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "cmgt_8h_wide":
        return f"cmgt v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("cmhi_16b", "cmhs_8h", "cmeq_16b", "smin_16b", "umin_4s", "umax_8h"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("cmlt_8h_zero", "cmle_16b_zero"):
        mn, arr = name.split("_")[0], name.split("_")[1]
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, #0"
    if name in ("frinta_2d", "frinti_4s", "frintp_2d", "frintx_4s", "frintz_2d",
                "frecpe_2d", "frsqrte_2d"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name.endswith(("_2d_v", "_4s_v")):
        mn, arr = name.rsplit("_", 2)[:2]
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("fcmgt_4s_zero", "fcmge_4s_zero", "fcmeq_4s_zero"):
        mn, arr = name.rsplit("_", 2)[:2]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4s, #0.0"
    if name == "fcmle_2d_zero":
        return f"fcmle v{a[0]}.2d, v{a[1]}.2d, #0.0"
    if name in ("addp_16b", "addp_4h", "sqsub_4s", "uqsub_8h", "uqadd_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name.startswith(("saddw2_", "ssubw2_", "uaddw2_", "usubw2_")):
        mn, dst, src = name.rsplit("_", 2)
        dst_arr = "8h" if dst == "8b" else "4s"
        src_arr = "16b" if dst == "8b" else "8h"
        return f"{mn} v{a[0]}.{dst_arr}, v{a[1]}.{dst_arr}, v{a[2]}.{src_arr}"
    if name.startswith(("saddw_", "ssubw_", "uaddw_", "usubw_")):
        mn, dst, src = name.rsplit("_", 2)
        dst_arr = "8h" if dst == "8b" else "4s"
        src_arr = "8b" if dst == "8b" else "4h"
        return f"{mn} v{a[0]}.{dst_arr}, v{a[1]}.{dst_arr}, v{a[2]}.{src_arr}"
    if name == "sqsub_8h_wide":
        return f"sqsub v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("sqadd_8h", "uqadd_8h", "uqsub_16b", "sqsub_8b", "uqadd_2s", "uqsub_2s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("ld1_4h", "st1_4h", "ld1_2s", "ld1_1d", "st1_1d"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} {{v{a[0]}.{arr}}}, [x{a[1]}]"
    if name == "ld2_4h_post_imm":
        return f"ld2 {{v{a[0]}.4h, v{a[0]+1}.4h}}, [x{a[1]}], #16"
    if name == "st2_2s_post_imm":
        return f"st2 {{v{a[0]}.2s, v{a[0]+1}.2s}}, [x{a[1]}], #16"
    if name == "ld2_2s":
        return f"ld2 {{v{a[0]}.2s, v{a[0]+1}.2s}}, [x{a[1]}]"
    if name in ("ld1_4reg_16b", "ld1_4reg_4s", "st1_4reg_16b", "st1_4reg_4s",
                "ld1_3reg_16b", "ld1_3reg_4s_post", "st1_3reg_4s_post",
                "st2_16b_post_imm", "st2_4s_post_x"):
        mn, rest = name.split("_", 1)
        arr = "16b" if "16b" in name else "4h" if "4h" in name else "4s"
        n = 4 if "4reg" in name else (3 if "3reg" in name else 2)
        step = n * 16
        regs = ", ".join(f"v{a[0] + i}.{arr}" for i in range(n))
        if name.endswith("_post_x"):
            return f"{mn} {{{regs}}}, [x{a[1]}], x{a[2]}"
        if "post" in name:
            return f"{mn} {{{regs}}}, [x{a[1]}], #{step}"
        return f"{mn} {{{regs}}}, [x{a[1]}]"
    if name in ("sqdmull_2d_s_elt", "sqdmlal_2d_s_elt", "sqdmlsl_2d_s_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.s[{a[3]}]"
    if name in ("smlal_4s_h_elt", "sqdmull_4s_h_elt", "sqdmlal_4s_h_elt", "sqdmlsl_4s_h_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.h[{a[3]}]"
    if name in ("smlsl_4s_h_elt", "umlal_4s_h_elt", "umlsl_4s_h_elt", "umull_4s_h_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.h[{a[3]}]"
    if name in ("cmlt_2d", "cmlt_2s", "cmle_2d", "cmle_2s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, #0"
    if name == "sqabs_4h":
        return f"sqabs v{a[0]}.4h, v{a[1]}.4h"
    if name == "sqneg_4h":
        return f"sqneg v{a[0]}.4h, v{a[1]}.4h"
    if name == "sqadd_2s":
        return f"sqadd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uqadd_2s":
        return f"uqadd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqsub_2s":
        return f"sqsub v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uqsub_2s":
        return f"uqsub v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "mul_4h":
        return f"mul v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "mul_4s":
        return f"mul v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "mla_8b":
        return f"mla v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "mla_4h":
        return f"mla v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "mla_8h":
        return f"mla v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "mla_2s":
        return f"mla v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "mla_4s":
        return f"mla v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "mls_8b":
        return f"mls v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "mls_16b":
        return f"mls v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "mls_4h":
        return f"mls v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "mls_2s":
        return f"mls v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "mls_4s":
        return f"mls v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "pmul_8b":
        return f"pmul v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sabal_8h_b":
        return f"sabal v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sabal2_8h_b":
        return f"sabal2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sabal_4s_h":
        return f"sabal v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sabal2_4s_h":
        return f"sabal2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uabal_8h_b":
        return f"uabal v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uabal2_8h_b":
        return f"uabal2 v{a[0]}.8h, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uabal_4s_h":
        return f"uabal v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uabal2_4s_h":
        return f"uabal2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqshrun_2s_d":
        return f"sqshrun v{a[0]}.2s, v{a[1]}.2d, #{a[2]}"
    if name == "sqshrun2_4s_d":
        return f"sqshrun2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "sqshrn_2s_d":
        return f"sqshrn v{a[0]}.2s, v{a[1]}.2d, #{a[2]}"
    if name == "uqshrn_8b_h":
        return f"uqshrn v{a[0]}.8b, v{a[1]}.8h, #{a[2]}"
    if name == "uqshrn_4h_s":
        return f"uqshrn v{a[0]}.4h, v{a[1]}.4s, #{a[2]}"
    if name == "uqshrn_2s_d":
        return f"uqshrn v{a[0]}.2s, v{a[1]}.2d, #{a[2]}"
    if name == "uqshrn2_16b_h":
        return f"uqshrn2 v{a[0]}.16b, v{a[1]}.8h, #{a[2]}"
    if name == "uqrshrn_2s_d":
        return f"uqrshrn v{a[0]}.2s, v{a[1]}.2d, #{a[2]}"
    if name == "sqrshrn_2s_d":
        return f"sqrshrn v{a[0]}.2s, v{a[1]}.2d, #{a[2]}"
    if name == "sqrshrn_4h_s":
        return f"sqrshrn v{a[0]}.4h, v{a[1]}.4s, #{a[2]}"
    if name == "sqrshrun_4h_s":
        return f"sqrshrun v{a[0]}.4h, v{a[1]}.4s, #{a[2]}"
    if name == "sqrshrun_2s_d":
        return f"sqrshrun v{a[0]}.2s, v{a[1]}.2d, #{a[2]}"
    if name == "sqrshrun2_4s_d":
        return f"sqrshrun2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "sqdmlal2_4s_h":
        return f"sqdmlal2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqdmlsl_4s_h":
        return f"sqdmlsl v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sqdmlsl2_4s_h":
        return f"sqdmlsl2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "sqdmlsl_2d_s":
        return f"sqdmlsl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "smull2_2d_s":
        return f"smull2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "umull2_4s_h":
        return f"umull2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "umlal2_4s_h":
        return f"umlal2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "umlsl2_4s_h":
        return f"umlsl2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "tbl_16b_1reg":
        return "tbl v%d.16b, {v1.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbl_8b_1reg":
        return "tbl v%d.8b, {v1.16b}, v%d.8b" % (a[0], a[2])
    if name == "tbl_16b_2reg":
        return "tbl v%d.16b, {v1.16b, v2.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbl_8b_2reg":
        return "tbl v%d.8b, {v1.16b, v2.16b}, v%d.8b" % (a[0], a[2])
    if name == "tbl_16b_3reg":
        return "tbl v%d.16b, {v1.16b, v2.16b, v3.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbl_8b_3reg":
        return "tbl v%d.8b, {v1.16b, v2.16b, v3.16b}, v%d.8b" % (a[0], a[2])
    if name == "tbl_16b_4reg":
        return "tbl v%d.16b, {v1.16b, v2.16b, v3.16b, v4.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbl_8b_4reg":
        return "tbl v%d.8b, {v1.16b, v2.16b, v3.16b, v4.16b}, v%d.8b" % (a[0], a[2])
    if name == "tbx_16b_1reg":
        return "tbx v%d.16b, {v1.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbx_8b_1reg":
        return "tbx v%d.8b, {v1.16b}, v%d.8b" % (a[0], a[2])
    if name == "tbx_16b_2reg":
        return "tbx v%d.16b, {v1.16b, v2.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbx_8b_2reg":
        return "tbx v%d.8b, {v1.16b, v2.16b}, v%d.8b" % (a[0], a[2])
    if name == "tbx_16b_3reg":
        return "tbx v%d.16b, {v1.16b, v2.16b, v3.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbx_8b_3reg":
        return "tbx v%d.8b, {v1.16b, v2.16b, v3.16b}, v%d.8b" % (a[0], a[2])
    if name == "tbx_16b_4reg":
        return "tbx v%d.16b, {v1.16b, v2.16b, v3.16b, v4.16b}, v%d.16b" % (a[0], a[2])
    if name == "tbx_8b_4reg":
        return "tbx v%d.8b, {v1.16b, v2.16b, v3.16b, v4.16b}, v%d.8b" % (a[0], a[2])
    if name == "sqrdmulh_2s":
        return f"sqrdmulh v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sqshl_4h":
        return f"sqshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uqshl_4h":
        return f"uqshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sqrshl_4h":
        return f"sqrshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uqrshl_4h":
        return f"uqrshl v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sqshlu_4h_b":
        return f"sqshlu v{a[0]}.4h, v{a[1]}.4h, #{a[2]}"
    if name == "fsqrt_s":
        return f"fsqrt s{a[0]}, s{a[1]}"
    if name == "fsqrt_d":
        return f"fsqrt d{a[0]}, d{a[1]}"
    if name == "fcvtzs_w_s":
        return f"fcvtzs w{a[0]}, s{a[1]}"
    if name == "fcvtzu_w_s":
        return f"fcvtzu w{a[0]}, s{a[1]}"
    if name == "fcvtas_w_d":
        return f"fcvtas w{a[0]}, d{a[1]}"
    if name == "fcvtms_w_s":
        return f"fcvtms w{a[0]}, s{a[1]}"
    if name == "fcvtpu_w_s":
        return f"fcvtpu w{a[0]}, s{a[1]}"
    if name == "addhn2_8h_s":
        return f"addhn2 v{a[0]}.8h, v{a[1]}.4s, v{a[2]}.4s"
    if name == "raddhn2_8h_s":
        return f"raddhn2 v{a[0]}.8h, v{a[1]}.4s, v{a[2]}.4s"
    if name == "subhn2_4s_d":
        return f"subhn2 v{a[0]}.4s, v{a[1]}.2d, v{a[2]}.2d"
    if name == "rsubhn2_8h_s":
        return f"rsubhn2 v{a[0]}.8h, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sri_2d":
        return f"sri v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "sli_2d":
        return f"sli v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "sri_4s":
        return f"sri v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "sli_4s":
        return f"sli v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "sri_8h":
        return f"sri v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "sli_8h":
        return f"sli v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "sshl_16b":
        return f"sshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "ushl_16b":
        return f"ushl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "srshl_16b":
        return f"srshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "urshl_16b":
        return f"urshl v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "umaxp_8h":
        return f"umaxp v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "saddl_2d_s":
        return f"saddl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "ssubl_2d_s":
        return f"ssubl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uaddl_2d_s":
        return f"uaddl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "usubl_2d_s":
        return f"usubl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "saddl2_2d_s":
        return f"saddl2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "ssubl2_2d_s":
        return f"ssubl2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uaddl2_2d_s":
        return f"uaddl2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "usubl2_2d_s":
        return f"usubl2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "ssubw_4s_h":
        return f"ssubw v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4h"
    if name == "uaddw_4s_h":
        return f"uaddw v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4h"
    if name == "sshll_8h_b":
        return f"sshll v{a[0]}.8h, v{a[1]}.8b, #{a[2]}"
    if name == "ushll_8h_b":
        return f"ushll v{a[0]}.8h, v{a[1]}.8b, #{a[2]}"
    if name == "uzp1_16b":
        return f"uzp1 v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uzp1_8h":
        return f"uzp1 v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uzp1_2s":
        return f"uzp1 v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "uzp2_16b":
        return f"uzp2 v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "uzp2_4h":
        return f"uzp2 v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uzp2_8h":
        return f"uzp2 v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "uzp2_2s":
        return f"uzp2 v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "zip1_8b":
        return f"zip1 v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "zip1_4h":
        return f"zip1 v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "zip1_8h":
        return f"zip1 v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "zip1_2s":
        return f"zip1 v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "zip2_8b":
        return f"zip2 v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "zip2_16b":
        return f"zip2 v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "zip2_4h":
        return f"zip2 v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "zip2_8h":
        return f"zip2 v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "zip2_2s":
        return f"zip2 v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "zip2_2d":
        return f"zip2 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "trn1_8h":
        return f"trn1 v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "trn1_2s":
        return f"trn1 v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "trn1_2d":
        return f"trn1 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "trn2_4h":
        return f"trn2 v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "trn2_8h":
        return f"trn2 v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "trn2_2s":
        return f"trn2 v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "trn2_2d":
        return f"trn2 v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name in ("sqdmlal2_2d_s_elt", "sqdmlsl2_2d_s_elt", "sqdmull2_2d_s_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name == "shsub_8h":
        return f"shsub v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name == "shsub_4s":
        return f"shsub v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "shsub_8b":
        return f"shsub v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "srhadd_16b":
        return f"srhadd v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "sqadd_8b":
        return f"sqadd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "uqadd_8b":
        return f"uqadd v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "urhadd_8h":
        return f"urhadd v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("umlal2_2d_s_elt", "umlsl2_2d_s_elt", "umull2_2d_s_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name == "cmeq_2d":
        return f"cmeq v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "cmge_2d":
        return f"cmge v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "cmgt_2d":
        return f"cmgt v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "cmhi_2d":
        return f"cmhi v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "cmhs_2d":
        return f"cmhs v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "cmge_2s":
        return f"cmge v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "cmgt_2s":
        return f"cmgt v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "cmhi_2s":
        return f"cmhi v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "cmhs_2s":
        return f"cmhs v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name in ("mul_4s_elt", "mla_4s_elt", "fmla_4s_elt", "fmulx_4s_elt",
                "sqdmulh_4s_elt", "sqrdmulh_4s_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name == "fmls_2d_elt":
        return f"fmls v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.d[{a[3]}]"
    if name in ("mul_4s_elt", "mla_4s_elt"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.s[{a[3]}]"
    if name in ("sqdmulh_2s", "sqadd_2s", "sqsub_2s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("umlal2_2d_s", "umlsl_4s_h", "umlsl2_2d_s", "umull_2d_s",
                "umull2_2d_s", "smull_2d_s"):
        mn, dst, src = name.rsplit("_", 2)
        if mn.endswith("2"):
            src_arr = "4s"
        else:
            src_arr = {"2d": "2s", "4s": "4h"}[dst]
        return f"{mn} v{a[0]}.{dst}, v{a[1]}.{src_arr}, v{a[2]}.{src_arr}"
    if name == "sqdmlal_2d_s":
        return f"sqdmlal v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name in ("sqrdmulh_4s", "sqrdmulh_8h", "sqdmulh_2s", "sqsub_2s", "sqadd_2s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("sqneg_4s", "sqabs_16b", "neg_2d", "abs_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("addv_h_8h", "sminv_b_8b", "uminv_h_8h", "umaxv_s_4s"):
        mn, dest, arr = name.rsplit("_", 2)
        return f"{mn} {dest}{a[0]}, v{a[1]}.{arr}"
    if name == "frintn_2s":
        return f"frintn v{a[0]}.2s, v{a[1]}.2s"
    if name == "frintp_2s":
        return f"frintp v{a[0]}.2s, v{a[1]}.2s"
    if name == "frintm_2s":
        return f"frintm v{a[0]}.2s, v{a[1]}.2s"
    if name == "frintz_2s":
        return f"frintz v{a[0]}.2s, v{a[1]}.2s"
    if name == "frinta_2s":
        return f"frinta v{a[0]}.2s, v{a[1]}.2s"
    if name == "frintx_2s":
        return f"frintx v{a[0]}.2s, v{a[1]}.2s"
    if name == "frinti_2s":
        return f"frinti v{a[0]}.2s, v{a[1]}.2s"
    if name == "frintx_2d":
        return f"frintx v{a[0]}.2d, v{a[1]}.2d"
    if name == "frinti_2d":
        return f"frinti v{a[0]}.2d, v{a[1]}.2d"
    if name == "fmaxp_4s_pair":
        return f"fmaxp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqadd_4h":
        return f"sqadd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uqadd_4h":
        return f"uqadd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sqsub_4h":
        return f"sqsub v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uqsub_4h":
        return f"uqsub v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sqadd_2d":
        return f"sqadd v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "cmge_4s":
        return f"cmge v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "cmgt_4s":
        return f"cmgt v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "srshr_8h":
        return f"srshr v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "urshr_8h":
        return f"urshr v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "ssra_8h":
        return f"ssra v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "usra_8h":
        return f"usra v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "srsra_8h":
        return f"srsra v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "ursra_8h":
        return f"ursra v{a[0]}.8h, v{a[1]}.8h, #{a[2]}"
    if name == "ssra_4s":
        return f"ssra v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "usra_4s":
        return f"usra v{a[0]}.4s, v{a[1]}.4s, #{a[2]}"
    if name == "ssra_2d":
        return f"ssra v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "fmla_2d_elt":
        return f"fmla v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.d[{a[3]}]"
    if name == "fmls_2d_d_elt":
        return f"fmls v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.d[{a[3]}]"
    if name == "fmulx_2d_elt":
        return f"fmulx v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.d[{a[3]}]"
    if name == "usra_2d":
        return f"usra v{a[0]}.2d, v{a[1]}.2d, #{a[2]}"
    if name == "cmlt_4s":
        return f"cmlt v{a[0]}.4s, v{a[1]}.4s, #0"
    if name == "uqsub_8b":
        return f"uqsub v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smax_8b":
        return f"smax v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smax_16b":
        return f"smax v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "smax_4h":
        return f"smax v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "smax_2s":
        return f"smax v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "smin_8b":
        return f"smin v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "smin_4h":
        return f"smin v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "smin_2s":
        return f"smin v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "smin_4s":
        return f"smin v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "umax_16b":
        return f"umax v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "umax_4h":
        return f"umax v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "umax_2s":
        return f"umax v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "umax_4s":
        return f"umax v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "umin_8b":
        return f"umin v{a[0]}.8b, v{a[1]}.8b, v{a[2]}.8b"
    if name == "umin_4h":
        return f"umin v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "umin_2s":
        return f"umin v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sabd_2s":
        return f"sabd v{a[0]}.2s, v{a[1]}.2s, v{a[2]}.2s"
    if name == "sabd_4h":
        return f"sabd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "uabd_4h":
        return f"uabd v{a[0]}.4h, v{a[1]}.4h, v{a[2]}.4h"
    if name == "smlal_2d_s":
        return f"smlal v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "smlsl_2d_s":
        return f"smlsl v{a[0]}.2d, v{a[1]}.2s, v{a[2]}.2s"
    if name == "smlal2_2d_s":
        return f"smlal2 v{a[0]}.2d, v{a[1]}.4s, v{a[2]}.4s"
    if name == "cmle_4s":
        return f"cmle v{a[0]}.4s, v{a[1]}.4s, #0"
    if name == "fcmgt_2d_zero":
        return f"fcmgt v{a[0]}.2d, v{a[1]}.2d, #0.0"
    if name == "fcmge_2d":
        return f"fcmge v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fcmlt_2d_zero":
        return f"fcmlt v{a[0]}.2d, v{a[1]}.2d, #0.0"
    if name == "sqsub_2d":
        return f"sqsub v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fminp_4s_pair":
        return f"fminp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "frinta_4s":
        return f"frinta v{a[0]}.4s, v{a[1]}.4s"
    if name == "fsub_2d":
        return f"fsub v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "uqrshrn_8b_h":
        return f"uqrshrn v{a[0]}.8b, v{a[1]}.8h, #{a[2]}"
    if name == "sqshrn2_4s_d":
        return f"sqshrn2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name == "sqrshrn2_4s_d":
        return f"sqrshrn2 v{a[0]}.4s, v{a[1]}.2d, #{a[2]}"
    if name in ("uzp1_8b", "zip1_4s", "trn1_4h", "uzp2_2d", "trn2_8b"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("st2_4h", "ld1_3reg_4h"):
        mn, rest = name.split("_", 1)
        arr = "16b" if "16b" in name else "4h" if "4h" in name else "4s"
        n = 2 if mn == "st2" else 3
        regs = ", ".join(f"v{a[0] + i}.{arr}" for i in range(n))
        return f"{mn} {{{regs}}}, [x{a[1]}]"
    if name in ("ld2_8b_post_imm", "st1_8b_post_imm", "st3_8b_post_imm"):
        mn, rest = name.split("_", 1)
        arr = "4s" if "4s" in name else "8b"
        n = 1 if mn == "st1" else 2 if mn == "ld2" else 3
        step = 8 * n
        regs = ", ".join(f"v{a[0] + i}.{arr}" for i in range(n))
        return f"{mn} {{{regs}}}, [x{a[1]}], #{step}"
    if name in ("dup_16b_elt", "dup_8h_elt", "dup_4s_elt", "dup_2d_elt"):
        mn, arr = name.split("_")[0], name.split("_")[1]
        return f"{mn} v{a[0]}.{arr}, v{a[1]}." + arr[-1].lower() + f"[{a[2]}]"
    if name in ("ins_vv_4s", "ins_vv_2d"):
        arr = name.rsplit("_", 1)[1][-1].lower()
        return f"ins v{a[0]}.{arr}[{a[2]}], v{a[1]}.{arr}[{a[3]}]"
    if name in ("ld1r_16b", "ld1r_4h", "ld1r_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} {{v{a[0]}.{arr}}}, [x{a[1]}]"
    if name == "ld2r_4s":
        return f"ld2r {{v{a[0]}.4s, v{a[0]+1}.4s}}, [x{a[1]}]"
    if name == "ld4r_16b_post_x":
        regs = ", ".join(f"v{a[0] + i}.16b" for i in range(4))
        return f"ld4r {{{regs}}}, [x{a[1]}], x{a[2]}"
    if name == "addv_b_16b":
        return f"addv b{a[0]}, v{a[1]}.16b"
    if name in ("fmaxv_4s", "fmaxnmv_4s", "fminnmv_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} s{a[0]}, v{a[1]}.{arr}"
    if name == "addp_4s":
        return f"addp v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name in ("ushr_4h", "sshr_2s", "shl_2s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, #{a[2]}"
    if name == "ushll_8h_b":
        return f"ushll v{a[0]}.8h, v{a[1]}.8b, #{a[2]}"
    if name in ("fminp_4s", "fmulx_2d"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("frecpe_4s", "frsqrte_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("cmhi_8h", "cmhs_4s", "cmgt_16b", "cmge_8h", "cmeq_8h",
                "smin_8h", "umax_8b"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("cmle_4s_zero", "cmlt_4s_zero"):
        mn = name.rsplit("_", 2)[0]
        return f"{mn} v{a[0]}.4s, v{a[1]}.4s, #0"
    if name == "smlal_8h_b":
        return f"smlal v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqdmulh_8h":
        return f"sqdmulh v{a[0]}.8h, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("bif_16b", "bsl_16b", "sqsub_16b"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name == "sri_8b":
        return f"sri v{a[0]}.8b, v{a[1]}.8b, #{a[2]}"
    if name == "sli_8b":
        return f"sli v{a[0]}.8b, v{a[1]}.8b, #{a[2]}"
    if name in ("ld3_16b_post_imm", "ld4_16b_post_imm", "st3_4s_post_imm", "st2_4s_post_imm"):
        mn, rest = name.split("_", 1)
        arr = "4s" if "4s" in name else "16b"
        n = 3 if mn in ("ld3", "st3") else 2 if mn == "st2" else 4
        regs = ", ".join(f"v{a[0] + i}.{arr}" for i in range(n))
        return f"{mn} {{{regs}}}, [x{a[1]}], #{a[2] if False else (48 if n == 3 else 32 if n == 2 else 64)}"
    if name == "ld4_16b_post_x":
        return f"ld4 {{v{a[0]}.16b, v{a[0]+1}.16b, v{a[0]+2}.16b, v{a[0]+3}.16b}}, [x{a[1]}], x{a[2]}"
    if name in ("ld2_4s", "st2_4s"):
        mn = name.split("_")[0]
        return f"{mn} {{v{a[0]}.4s, v{a[0]+1}.4s}}, [x{a[1]}]"
    if name in ("ld3_3reg_16b", "ld3_3reg_4s", "ld4_4reg_16b", "ld4_4reg_4s",
                "st3_3reg_16b", "st3_3reg_4s", "st4_4reg_16b", "st4_4reg_4s"):
        mn, rest = name.split("_", 1)
        arr = rest.rsplit("_", 1)[1]
        arrstr = f"16b" if arr == "16b" else "4s"
        n = 3 if mn in ("ld3", "st3") else 4
        regs = ", ".join(f"v{a[0] + i}.{arrstr}" for i in range(n))
        return f"{mn} {{{regs}}}, [x{a[1]}]"
    if name in ("rev32_16b", "rev64_4s", "fsqrt_4s", "fabs_4s", "fneg_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("fmls_4s", "fmulx_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("smlal2_4s_h", "umlsl_8h_b", "smlsl2_2d_s", "sqdmlal_4s_h",
                "sqdmlsl2_2d_s", "sqdmull_2d_s"):
        mn, dst, src = name.rsplit("_", 2)
        if "2" in mn.split("l")[-1] or mn.endswith("l2"):
            src_arr = {"4s": "8h", "2d": "4s"}[dst]
        else:
            src_arr = {"4s": "4h", "2d": "2s", "8h": "8b"}[dst]
        return f"{mn} v{a[0]}.{dst}, v{a[1]}.{src_arr}, v{a[2]}.{src_arr}"
    if name in ("fcvtns_4s", "fcvtnu_4s", "fcvtps_2d", "fcvtms_4s", "fcvtas_4s",
                "fcvtau_2d", "frintp_4s", "frintz_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("fmaxnm_2d", "fminnm_4s", "fcmgt_2d"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("scvtf_v_4s", "ucvtf_v_4s", "scvtf_v_2d"):
        mn, arr = name.rsplit("_v_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name in ("fcvtzs_v_4s", "fcvtzu_v_4s", "fcvtzs_v_2d"):
        mn, arr = name.rsplit("_v_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name == "sqadd_4s":
        return f"sqadd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uqsub_4s":
        return f"uqsub v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name in ("frintm_4s", "frintn_4s"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}"
    if name == "abs_16b":
        return f"abs v{a[0]}.16b, v{a[1]}.16b"
    if name == "neg_8h":
        return f"neg v{a[0]}.8h, v{a[1]}.8h"
    if name == "ext_16b":
        return f"ext v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b, #{a[3]}"
    if name == "sqxtn_8b_h":
        return f"sqxtn v{a[0]}.8b, v{a[1]}.8h"
    if name == "sqxtn2_16b_h":
        return f"sqxtn2 v{a[0]}.16b, v{a[1]}.8h"
    if name == "umull_8h_b":
        return f"umull v{a[0]}.8h, v{a[1]}.8b, v{a[2]}.8b"
    if name == "sqadd_4s":
        return f"sqadd v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "uqxtn_8b_h":
        return f"uqxtn v{a[0]}.8b, v{a[1]}.8h"
    if name == "sshll_8b_h":
        return f"sshll v{a[0]}.8h, v{a[1]}.8b, #{a[2]}"
    if name in ("sqshrun_8b_h", "sqrshrun_8b_h", "sqshrn_8b_h",
                "shrn_8b_h", "rshrn_8b_h"):
        mn = name.split("_")[0]
        return f"{mn} v{a[0]}.8b, v{a[1]}.8h, #{a[2]}"
    if name == "sqshrun2_16b_h":
        return f"sqshrun2 v{a[0]}.16b, v{a[1]}.8h, #{a[2]}"
    if name == "saddlp_4h_b":
        return f"saddlp v{a[0]}.4h, v{a[1]}.8b"
    if name == "uaddlp_4s_h":
        return f"uaddlp v{a[0]}.4s, v{a[1]}.8h"
    if name == "sadalp_4s_h":
        return f"sadalp v{a[0]}.4s, v{a[1]}.8h"
    if name == "suqadd_8h":
        return f"suqadd v{a[0]}.8h, v{a[1]}.8h"
    if name == "usqadd_8h":
        return f"usqadd v{a[0]}.8h, v{a[1]}.8h"
    if name == "sqabs_8h":
        return f"sqabs v{a[0]}.8h, v{a[1]}.8h"
    if name == "sqneg_8h":
        return f"sqneg v{a[0]}.8h, v{a[1]}.8h"
    if name == "cls_4s":
        return f"cls v{a[0]}.4s, v{a[1]}.4s"
    if name == "clz_16b":
        return f"clz v{a[0]}.16b, v{a[1]}.16b"
    if name == "rev64_16b":
        return f"rev64 v{a[0]}.16b, v{a[1]}.16b"
    if name == "rev64_8b":
        return f"rev64 v{a[0]}.8b, v{a[1]}.8b"
    if name == "rev64_8h":
        return f"rev64 v{a[0]}.8h, v{a[1]}.8h"
    if name == "rev64_4h":
        return f"rev64 v{a[0]}.4h, v{a[1]}.4h"
    if name == "rev64_2s":
        return f"rev64 v{a[0]}.2s, v{a[1]}.2s"
    if name == "rev32_8b":
        return f"rev32 v{a[0]}.8b, v{a[1]}.8b"
    if name == "rev32_4h":
        return f"rev32 v{a[0]}.4h, v{a[1]}.4h"
    if name == "rev32_8h":
        return f"rev32 v{a[0]}.8h, v{a[1]}.8h"
    if name == "rev16_8b":
        return f"rev16 v{a[0]}.8b, v{a[1]}.8b"
    if name == "rbit_8b":
        return f"rbit v{a[0]}.8b, v{a[1]}.8b"
    if name == "cls_16b":
        return f"cls v{a[0]}.16b, v{a[1]}.16b"
    if name == "cls_8b":
        return f"cls v{a[0]}.8b, v{a[1]}.8b"
    if name == "cls_8h":
        return f"cls v{a[0]}.8h, v{a[1]}.8h"
    if name == "cls_4h":
        return f"cls v{a[0]}.4h, v{a[1]}.4h"
    if name == "cls_2s":
        return f"cls v{a[0]}.2s, v{a[1]}.2s"
    if name == "clz_8b":
        return f"clz v{a[0]}.8b, v{a[1]}.8b"
    if name == "clz_4h":
        return f"clz v{a[0]}.4h, v{a[1]}.4h"
    if name == "clz_8h":
        return f"clz v{a[0]}.8h, v{a[1]}.8h"
    if name == "clz_2s":
        return f"clz v{a[0]}.2s, v{a[1]}.2s"
    if name == "clz_4s":
        return f"clz v{a[0]}.4s, v{a[1]}.4s"
    if name == "cnt_8b":
        return f"cnt v{a[0]}.8b, v{a[1]}.8b"
    if name == "abs_8b":
        return f"abs v{a[0]}.8b, v{a[1]}.8b"
    if name == "abs_4h":
        return f"abs v{a[0]}.4h, v{a[1]}.4h"
    if name == "abs_8h":
        return f"abs v{a[0]}.8h, v{a[1]}.8h"
    if name == "abs_2s":
        return f"abs v{a[0]}.2s, v{a[1]}.2s"
    if name == "abs_2d":
        return f"abs v{a[0]}.2d, v{a[1]}.2d"
    if name == "neg_8b":
        return f"neg v{a[0]}.8b, v{a[1]}.8b"
    if name == "neg_16b":
        return f"neg v{a[0]}.16b, v{a[1]}.16b"
    if name == "neg_4h":
        return f"neg v{a[0]}.4h, v{a[1]}.4h"
    if name == "neg_2s":
        return f"neg v{a[0]}.2s, v{a[1]}.2s"
    if name == "neg_4s":
        return f"neg v{a[0]}.4s, v{a[1]}.4s"
    if name == "saddlp_8h_16b":
        return f"saddlp v{a[0]}.8h, v{a[1]}.16b"
    if name == "saddlp_4h_8b":
        return f"saddlp v{a[0]}.4h, v{a[1]}.8b"
    if name == "saddlp_4s_8h":
        return f"saddlp v{a[0]}.4s, v{a[1]}.8h"
    if name == "saddlp_2s_4h":
        return f"saddlp v{a[0]}.2s, v{a[1]}.4h"
    if name == "saddlp_2d_4s":
        return f"saddlp v{a[0]}.2d, v{a[1]}.4s"
    if name == "uaddlp_4h_8b":
        return f"uaddlp v{a[0]}.4h, v{a[1]}.8b"
    if name == "uaddlp_2s_4h":
        return f"uaddlp v{a[0]}.2s, v{a[1]}.4h"
    if name == "uaddlp_2d_4s":
        return f"uaddlp v{a[0]}.2d, v{a[1]}.4s"
    if name == "sadalp_8h_16b":
        return f"sadalp v{a[0]}.8h, v{a[1]}.16b"
    if name == "sadalp_2s_4h":
        return f"sadalp v{a[0]}.2s, v{a[1]}.4h"
    if name == "sadalp_2d_4s":
        return f"sadalp v{a[0]}.2d, v{a[1]}.4s"
    if name == "uadalp_4h_8b":
        return f"uadalp v{a[0]}.4h, v{a[1]}.8b"
    if name == "uadalp_8h_16b":
        return f"uadalp v{a[0]}.8h, v{a[1]}.16b"
    if name == "uadalp_2s_4h":
        return f"uadalp v{a[0]}.2s, v{a[1]}.4h"
    if name == "uadalp_4s_8h":
        return f"uadalp v{a[0]}.4s, v{a[1]}.8h"
    if name == "uadalp_2d_4s":
        return f"uadalp v{a[0]}.2d, v{a[1]}.4s"
    if name == "rbit_16b":
        return f"rbit v{a[0]}.16b, v{a[1]}.16b"
    if name == "rev16_16b":
        return f"rev16 v{a[0]}.16b, v{a[1]}.16b"
    if name == "cnt_16b":
        return f"cnt v{a[0]}.16b, v{a[1]}.16b"
    if name == "cmhs_16b":
        return f"cmhs v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "cmhi_4s":
        return f"cmhi v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "cmle_8h_zero":
        return f"cmle v{a[0]}.8h, v{a[1]}.8h, #0"
    if name == "cmlt_16b_zero":
        return f"cmlt v{a[0]}.16b, v{a[1]}.16b, #0"
    if name == "fcmeq_2d":
        return f"fcmeq v{a[0]}.2d, v{a[1]}.2d, v{a[2]}.2d"
    if name == "fcmge_2d_zero":
        return f"fcmge v{a[0]}.2d, v{a[1]}.2d, #0.0"
    if name == "sqdmulh_4s":
        return f"sqdmulh v{a[0]}.4s, v{a[1]}.4s, v{a[2]}.4s"
    if name == "sqdmull_4s_h":
        return f"sqdmull v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "sqdmull2_4s_h":
        return f"sqdmull2 v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name == "smlal_4s_h":
        return f"smlal v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "umlal_4s_h":
        return f"umlal v{a[0]}.4s, v{a[1]}.4h, v{a[2]}.4h"
    if name == "pmul_16b":
        return f"pmul v{a[0]}.16b, v{a[1]}.16b, v{a[2]}.16b"
    if name == "fcvtas_w_s":
        return f"fcvtas w{a[0]}, s{a[1]}"
    if name == "fcvtms_x_d":
        return f"fcvtms x{a[0]}, d{a[1]}"
    if name == "fcvtps_x_d":
        return f"fcvtps x{a[0]}, d{a[1]}"
    if name in ("trn1_4s", "trn2_4s"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("trn1_16b", "trn2_16b"):
        mn, arr = name.split("_")
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name in ("fp_imm8_d", "fp_imm8_s"):
        reg = "d" if name.endswith("_d") else "s"
        bits = a[0]
        got = (fp_imm8_d_bits if reg == "d" else fp_imm8_s_bits)(bits)
        fmt, size = ("<d", "<Q") if reg == "d" else ("<f", "<I")
        lit = struct.unpack(fmt, struct.pack(size, bits))[0]
        return (f"fmov {reg}0, #{lit:.8f}" if got is not None else f"fmov {reg}0, #{bits:#x}")
    if name == "bfmmla":
        return f"bfmmla v{a[0]}.4s, v{a[1]}.8h, v{a[2]}.8h"
    if name in ("ld1_16b_post_x", "ld1_4s_post_x", "st1_16b_post_x", "st1_4s_post_x"):
        mn, arr = name.split("_", 1)
        arr = arr.split("_post")[0]
        rm = "x" + str(a[2]) if "x" in name else "#16"
        return f"{mn} {{v{a[0]}.{arr}}}, [x{a[1]}], x{a[2]}"
    if name in ("ld1_16b_post_imm", "st1_4s_post_imm"):
        mn, arr = name.split("_", 1)
        arr = arr.split("_post")[0]
        return f"{mn} {{v{a[0]}.{arr}}}, [x{a[1]}], #16"
    if name == "ld2_16b":
        return f"ld2 {{v{a[0]}.16b, v{a[1] + 1 if False else a[1]}.16b}}, [x{a[1]}]" if False else f"ld2 {{v{a[0]}.16b, v{a[0] + 1}.16b}}, [x{a[1]}]"
    if name == "st2_16b":
        return f"st2 {{v{a[0]}.16b, v{a[0] + 1}.16b}}, [x{a[1]}]"
    if name in ("mla_16b", "mls_8h", "fmax_4s", "fmin_2d", "fmaxnm_4s", "fcmeq_4s",
                "fcmge_4s", "fcmgt_4s", "cmge_16b", "cmgt_8h", "cmeq_4s", "cmtst_16b"):
        mn, arr = name.rsplit("_", 1)
        return f"{mn} v{a[0]}.{arr}, v{a[1]}.{arr}, v{a[2]}.{arr}"
    if name == "fcmle_4s_zero":
        return f"fcmle v{a[0]}.4s, v{a[1]}.4s, #0.0"
    if name == "fcmlt_4s_zero":
        return f"fcmlt v{a[0]}.4s, v{a[1]}.4s, #0.0"
    if name in ("ld1_16b", "ld1_4s"):
        arr = name.split("_")[1]
        return f"ld1 {{v{a[0]}.{arr}}}, [x{a[1]}]"
    if name in ("ld1_2reg_16b", "ld1_2reg_4s"):
        arr = name.split("_")[2]
        return f"ld1 {{v{a[0]}.{arr}, v{a[0] + 1}.{arr}}}, [x{a[1]}]"
    if name in ("st1_16b", "st1_4s"):
        arr = name.split("_")[1]
        return f"st1 {{v{a[0]}.{arr}}}, [x{a[1]}]"
    if name in ("st1_2reg_16b", "st1_2reg_4s"):
        arr = name.split("_")[2]
        return f"st1 {{v{a[0]}.{arr}, v{a[0] + 1}.{arr}}}, [x{a[1]}]"
    if name in ("fmov_d_imm", "fmov_s_imm"):
        reg = "d" if name.endswith("_d_imm") else "s"
        return f"fmov {reg}{a[0]}, #{a[1] & 0xFF:#x}"
    if name in ("scvtf_d_w", "ucvtf_d_w"):
        mn = "scvtf" if name.startswith("scvtf") else "ucvtf"
        return f"{mn} d{a[0]}, w{a[1]}"
    if name in ("fcvtzs_w_d", "fcvtzu_w_d"):
        mn = "fcvtzs" if name.startswith("fcvtzs") else "fcvtzu"
        return f"{mn} w{a[0]}, d{a[1]}"
    if name == "fcvtzs_x_s":
        return f"fcvtzs x{a[0]}, s{a[1]}"
    if name == "fcvt_s_h":
        return f"fcvt s{a[0]}, h{a[1]}"
    if name == "fcvt_h_s":
        return f"fcvt h{a[0]}, s{a[1]}"
    if name == "fcvt_d_h":
        return f"fcvt d{a[0]}, h{a[1]}"
    if name == "fcvt_h_d":
        return f"fcvt h{a[0]}, d{a[1]}"
    if name in ("scvtf_d", "ucvtf_d"):
        return f"{name[:-2]} d{a[0]}, x{a[1]}"
    if name in ("fcvtzs_x", "fcvtzu_x"):
        return f"{name[:-2]} x{a[0]}, d{a[1]}"
    if name == "fcvt_d_s":
        return f"fcvt d{a[0]}, s{a[1]}"
    if name == "fcvt_s_d":
        return f"fcvt s{a[0]}, d{a[1]}"
    if name == "fmov_d":
        return f"fmov d{a[0]}, d{a[1]}"
    if name == "fmov_s":
        return f"fmov s{a[0]}, s{a[1]}"
    if name in ("ldr_d_uimm", "str_d_uimm"):
        return f"{name[:3]} d{a[0]}, [{sp(a[1])}, #{a[2]}]"
    if name in ("ldr_q_uimm", "str_q_uimm"):
        return f"{name[:3]} q{a[0]}, [{sp(a[1])}, #{a[2]}]"
    if name in ("ldxr_x", "ldaxr_x"):
        return f"{'ldaxr' if name.startswith('ldaxr') else 'ldxr'} {g(a[0])}, [{sp(a[1])}]"
    if name in ("ldxr_w", "ldaxr_w"):
        return f"{'ldaxr' if name.startswith('ldaxr') else 'ldxr'} {w(a[0])}, [{sp(a[1])}]"
    if name in ("stxr_x", "stlxr_x"):
        mn = "stlxr" if name.startswith("stlxr") else "stxr"
        return f"{mn} {w(a[0])}, {g(a[1])}, [{sp(a[2])}]"
    if name in ("stxr_w", "stlxr_w"):
        mn = "stlxr" if name.startswith("stlxr") else "stxr"
        return f"{mn} {w(a[0])}, {w(a[1])}, [{sp(a[2])}]"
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
           16: "pstl1keep", 17: "pstl1strm", 18: "pstl2keep", 19: "pstl2strm", 20: "pstl3keep", 21: "pstl3strm"}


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

COND = COND_NAMES

def asm2(name, a):
    if name == "adr_x":
        return f"adr {g(a[0])}, #{a[1]}"
    if name == "adrp_x":
        return f"adrp {g(a[0])}, #{a[1]}"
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
        return f"{LIMM[name]} {sp(a[0])}, {('xzr' if a[1] == 31 else sp(a[1]))}, #{a[2]:#x}"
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
        return f"ldr {g(a[0])}, #{a[1] * 4}"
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
            "nop\nb.vs #8\nb #-8\n",
        ),
        "literal_adr": (
            [ldr_x_literal(0, 3), adr_x(1, 8), ret_x(30), nop()],
            "ldr x0, #12\nadr x1, #8\nret x30\nnop\n",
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
            "mov x0, #1\nadr x1, #28\nmov x2, #20\nmov x16, #4\nsvc #0x80\nmov x0, #0\nmov x16, #1\n"
            "svc #0x80\n",
        ),
        "windows_hello_code": (
            [le(0xD10083FF), movn_x(0, 0, 10), adr_x(9, 84), ldr_x_uimm(9, 9, 0), blr_x(9), mov_x(19, 0), adr_x(1, 48),
             mov_x(0, 19), movz_x(2, 0, 20), le(0x910003E3), movz_x(4, 0, 0), adr_x(9, 48), ldr_x_uimm(9, 9, 8), blr_x(9),
             movz_x(0, 0, 0), adr_x(9, 32), ldr_x_uimm(9, 9, 16), blr_x(9)],
            "sub sp, sp, #32\nmov x0, #-11\nadr x9, #84\nldr x9, [x9]\nblr x9\nmov x19, x0\nadr x1, #48\nmov x0, x19\n"
            "mov x2, #20\nadd x3, sp, #0\nmov x4, #0\nadr x9, #48\nldr x9, [x9, #8]\nblr x9\nmov x0, #0\nadr x9, #32\n"
            "ldr x9, [x9, #16]\nblr x9\n",
        ),
        "hello_start": (
            [movz_x(0, 0, 1), adr_x(1, 7 * 4), movz_x(2, 0, len(RUNTIME_MESSAGE)), movz_x(8, 0, 64), svc(),
             movz_x(0, 0, 0), movz_x(8, 0, 94), svc()],
            "mov x0, #1\nadr x1, #28\nmov x2, #20\nmov x8, #64\nsvc #0\nmov x0, #0\nmov x8, #94\n"
            "svc #0\n",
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
    instruction's bytes and listing text, labels resolved to `#N` byte
    offsets in the text (llvm-mc cannot resolve label fixups under
    -show-encoding). Every local is a slot at sp + 8*i; the link register is
    saved at sp + frame - 8; operands go through x9-x13."""
    items = []            # (word or None, listing line)
    labels = {}           # label -> instruction index (label items don't count)
    refs = []             # (instruction index, encoder, label)
    nw = [0]              # instruction words so far

    def emit(w, line):
        items.append((w, line))
        nw[0] += 1

    def constant(value, reg=9):
        first = True
        for k in range(4):
            piece = (value >> (16 * k)) & 0xFFFF
            if piece == 0 and not (first and k == 3):
                continue
            if first:
                emit(movz_x(reg, k, piece), f"{'movz' if piece == 0 else 'mov'} x{reg}, #{piece:#x}, lsl #{16 * k}" if k else f"mov x{reg}, #{piece:#x}")
                first = False
            else:
                emit(movk_x(reg, k, piece), f"movk x{reg}, #{piece:#x}, lsl #{16 * k}")
        if first:
            emit(movz_x(reg, 0, 0), f"mov x{reg}, #0")

    def operand(op):
        if op[0] == "copy":
            emit(ldr_x_uimm(9, 31, 8 * op[1]), f"ldr x9, [sp, #{8 * op[1]}]")
        else:
            first = True
            for k in range(4):
                piece = (op[1] >> (16 * k)) & 0xFFFF
                if piece == 0 and not (first and k == 3):
                    continue
                if first:
                    emit(movz_x(9, k, piece), f"{'movz' if piece == 0 else 'mov'} x9, #{piece:#x}, lsl #{16 * k}" if k else f"mov x9, #{piece:#x}")
                    first = False
                else:
                    emit(movk_x(9, k, piece), f"movk x9, #{piece:#x}, lsl #{16 * k}")
            if first:
                emit(movz_x(9, 0, 0), "mov x9, #0")

    def narrow(width, signed):
        if width == 32 and not signed:
            emit(and_x_imm(9, 9, 0xFFFFFFFF), "and x9, x9, #0xffffffff")
        else:
            base = 0xD3400000 if not signed else 0x93400000
            imms = {8: 7, 16: 15, 32: 31}[width]
            emit(le(base | (imms << 10) | (9 << 5) | 9), f"{'ubfm' if not signed else 'sbfm'} x9, x9, #0, #{imms}")

    def rvalue(rv):
        if rv[0] == "operand":
            operand(rv[1]); return
        if rv[0] == "address":
            emit(le(0x91000000 | ((8 * rv[1]) << 10) | (31 << 5) | 9), f"add x9, sp, #{8 * rv[1]}"); return
        if rv[0] == "load":
            operand(rv[1]); emit(ldr_x_uimm(9, 9, 0), "ldr x9, [x9]"); return
        if rv[0] == "narrow":
            operand(rv[3]); narrow(rv[1], rv[2]); return
        if rv[0] == "offset":
            operand(rv[1]); emit(mov_x(11, 9), "mov x11, x9"); operand(rv[2]); emit(add_x(9, 11, 9), "add x9, x11, x9"); return
        if rv[0] == "loadsized":
            width, signed = rv[1], rv[2]; operand(rv[3])
            if width == 64:
                emit(ldr_x_uimm(9, 9, 0), "ldr x9, [x9]"); return
            if width == 32 and signed:
                emit(ldrsw_x(9, 9, 0), "ldrsw x9, [x9]"); return
            emit({8: ldr_b_uimm, 16: ldr_h_uimm, 32: ldr_w_uimm}[width](9, 9, 0),
                 {8: "ldrb w9, [x9]", 16: "ldrh w9, [x9]", 32: "ldr w9, [x9]"}[width])
            if width != 32:
                narrow(width, signed)
            return
        if rv[0] == "checked":
            checked(rv[1], rv[2], rv[3]); return
        if rv[0] == "unary":
            operand(rv[2])
            emit(sub_x(9, 31, 9) if rv[1] == "neg" else orn_x(9, 31, 9, 0, 0),
                 "neg x9, x9" if rv[1] == "neg" else "mvn x9, x9")
            return
        operand(rv[2]); emit(mov_x(10, 9), "mov x10, x9"); operand(rv[3])
        arith = {"add": (add_x, "add"), "sub": (sub_x, "sub"), "mul": (mul_x, "mul"), "bitand": (and_x, "and"),
                 "bitor": (orr_x, "orr"), "bitxor": (eor_x, "eor"), "shl": (lslv_x, "lsl"), "lshr": (lsrv_x, "lsr"),
                 "ashr": (asrv_x, "asr"), "udiv": (udiv_x, "udiv"), "sdiv": (sdiv_x, "sdiv")}
        if rv[1] in arith:
            f, name = arith[rv[1]]; emit(f(9, 9, 10), f"{name} x9, x9, x10"); return
        if rv[1] in ("urem", "srem"):
            div = udiv_x if rv[1] == "urem" else sdiv_x
            emit(div(11, 9, 10), f"{'udiv' if rv[1] == 'urem' else 'sdiv'} x11, x9, x10")
            emit(msub_x(9, 11, 10, 9), "msub x9, x11, x10, x9"); return
        emit(le(0xEB00001F | (10 << 16) | (9 << 5)), "cmp x9, x10")
        emit(csinc_x(9, 31, 31, CSET_INVERT[rv[1]]), f"cset x9, {rv[1]}")

    def checked(op, left, right):
        operand(left); emit(mov_x(10, 9), "mov x10, x9"); operand(right)
        if op in ("add", "sub"):
            emit(adds_x(9, 9, 10) if op == "add" else subs_x(9, 9, 10), f"{op}s x9, x9, x10")
            emit(b_cond(1, 7), "b.vc #4")
            emit(brk0(), "brk #0")
        else:
            emit(smulh_x(11, 9, 10), "smulh x11, x9, x10"); emit(mul_x(12, 9, 10), "mul x12, x9, x10")
            emit(asr_x(13, 12, 63), "asr x13, x12, #63")
            emit(le(0xEB00001F | (13 << 16) | (11 << 5)), "cmp x11, x13")
            emit(b_cond(1, 0), "b.eq #4"); emit(brk0(), "brk #0"); emit(mov_x(9, 12), "mov x9, x12")

    def block(stmts, entries):
        for st in stmts:
            if st[0] == "assign":
                rvalue(st[2]); emit(str_x_uimm(9, 31, 8 * st[1]), f"str x9, [sp, #{8 * st[1]}]")
            elif st[0] == "store":
                operand(st[1]); emit(mov_x(11, 9), "mov x11, x9"); operand(st[2])
                emit(str_x_uimm(9, 11, 0), "str x9, [x11]")
            elif st[0] == "storesized":
                width = st[1]; operand(st[2]); emit(mov_x(11, 9), "mov x11, x9"); operand(st[3])
                emit({8: str_b_uimm, 16: str_h_uimm, 32: str_w_uimm, 64: str_x_uimm}[width](9, 11, 0),
                     {8: "strb w9, [x11]", 16: "strh w9, [x11]", 32: "str w9, [x11]", 64: "str x9, [x11]"}[width])
            elif st[0] == "switch":
                end = len(labels); labels[end] = None
                for value, arm_body in st[2]:
                    operand(st[1]); constant(value, 10)
                    emit(le(0xEB00001F | (10 << 16) | (9 << 5)), "cmp x9, x10")
                    emit(csinc_x(9, 31, 31, 1), "cset x9, eq")
                    nxt = len(labels); labels[nxt] = None
                    refs.append((len(items), nw[0], lambda off, rt=9: cbz_x(rt, off), nxt))
                    emit([0] * 4, f"cbz x9, L{nxt}")
                    block(arm_body, entries)
                    refs.append((len(items), nw[0], b_x, end)); emit([0] * 4, f"b L{end}")
                    labels[nxt] = nw[0]; items.append((None, f"L{nxt}:"))
                block(st[3], entries)
                labels[end] = nw[0]; items.append((None, f"L{end}:"))
            elif st[0] == "call":
                for i, arg in enumerate(st[3]):
                    operand(arg); emit(mov_x(i, 9), f"mov x{i}, x9")
                refs.append((len(items), nw[0], bl_x, entries[st[2]])); emit([0] * 4, f"bl F{st[2]}")
                emit(str_x_uimm(0, 31, 8 * st[1]), f"str x0, [sp, #{8 * st[1]}]")
            else:
                operand(st[1])
                other, end = len(labels), len(labels) + 1
                labels[other] = labels[end] = None
                refs.append((len(items), nw[0], lambda off, rt=9: cbz_x(rt, off), other))
                emit([0] * 4, f"cbz x9, L{other}")
                block(st[2], entries)
                refs.append((len(items), nw[0], b_x, end)); emit([0] * 4, f"b L{end}")
                labels[other] = nw[0]; items.append((None, f"L{other}:"))
                block(st[3], entries)
                labels[end] = nw[0]; items.append((None, f"L{end}:"))

    for index, (params, locals_, body) in enumerate(functions):
        labels[index] = nw[0]; items.append((None, f"F{index}:"))
        frame = (8 * locals_ + 8 + 15) // 16 * 16
        emit(le(0xD10003FF | (frame << 10)), f"sub sp, sp, #{frame}")
        emit(str_x_uimm(30, 31, frame - 8), f"str x30, [sp, #{frame - 8}]")
        for i in range(params):
            emit(str_x_uimm(i, 31, 8 * i), f"str x{i}, [sp, #{8 * i}]")
        block(body, list(range(len(functions))))
        emit(ldr_x_uimm(0, 31, 0), "ldr x0, [sp]")
        emit(ldr_x_uimm(30, 31, frame - 8), f"ldr x30, [sp, #{frame - 8}]")
        emit(le(0x910003FF | (frame << 10)), f"add sp, sp, #{frame}")
        emit(ret_x(30), "ret x30")

    for ii, at, enc, i in refs:
        off = labels[i] - at
        items[ii] = (enc(off), re.sub(r"[LF]\d+", f"#{off * 4}", items[ii][1]))
    words = [w for w, _ in items if w is not None]
    return [b for w in words for b in w], "\n".join(line for _, line in items) + "\n"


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
    """The model of `link::macho_executable`: `__PAGEZERO`, a one-page `__TEXT`,
    a `__LINKEDIT` with a 12-byte placeholder SuperBlob, `LC_LOAD_DYLINKER`,
    `LC_MAIN`, `LC_BUILD_VERSION` and `LC_CODE_SIGNATURE`. Run it through
    `codesign -s -` on an Apple silicon Mac before executing."""
    dylinker_path = b"/usr/lib/dyld\x00" + b"\x00" * 2
    cmds = (struct.pack("<II16sQQQQiiII", 0x19, 72, b"__PAGEZERO", 0, MACHO_LOAD_ADDRESS, 0, 0, 0, 0, 0, 0)
            + struct.pack("<II16sQQQQiiII", 0x19, 72, b"__TEXT", MACHO_LOAD_ADDRESS, 0x4000, 0, 0x4000, 5, 5, 0, 0)
            + struct.pack("<II16sQQQQiiII", 0x19, 72, b"__LINKEDIT", MACHO_LOAD_ADDRESS + 0x4000, 0x4000, 0x4000, 12, 1, 1, 0, 0)
            + struct.pack("<III", 0xE, 28, 12) + dylinker_path
            + struct.pack("<IIQQ", 0x80000028, 24, 340, 0)
            + struct.pack("<IIIIII", 0x32, 24, 1, 11 << 16, 11 << 16, 0)
            + struct.pack("<IIII", 0x1D, 16, 0x4000, 12))
    header = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 7, len(cmds), 0x200085, 0)
    assert 32 + len(cmds) == 340
    out = header + cmds + code
    out += b"\x00" * (0x4000 - len(out))
    return out + struct.pack(">III", 0xFADE0CC0, 12, 0)


def macos_hello_code() -> bytes:
    words = [movz_x(0, 0, 1), adr_x(1, 7 * 4), movz_x(2, 0, len(RUNTIME_MESSAGE)), movz_x(16, 0, 4), SVC_0X80,
             movz_x(0, 0, 0), movz_x(16, 0, 1), SVC_0X80]
    return bytes(b for w in words for b in w) + RUNTIME_MESSAGE


def check_macho(path: Path) -> int:
    """Builds the macOS hello executable, reads it back with `struct`, and shows
    it to otool when at hand. Running it is left to the reader: on an Apple
    silicon Mac, `codesign -s - path && path` prints the message and exits 0."""
    image = build_macho(macos_hello_code())
    path.write_bytes(image)
    path.chmod(0o755)
    image = path.read_bytes()
    magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, _ = struct.unpack_from("<IiiIIIII", image, 0)
    cmd, cmdsize = struct.unpack_from("<II", image, 32)
    segname, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, segflags = struct.unpack_from("<16sQQQQiiII", image, 40)
    text_cmd, text_size, entryoff, stack = struct.unpack_from("<IIQQ", image, 32 + 72*3 + 28)
    sig_cmd, sig_size, sig_off, sig_datasize = struct.unpack_from("<IIII", image, 32 + 72*3 + 28 + 24 + 24)
    checks = [
        ("header", (magic, cputype, filetype, ncmds, sizeofcmds, flags)
         == (0xFEEDFACF, 0x0100000C, 2, 7, 308, 0x200085)),
        ("pagezero", (cmd, cmdsize, segname.rstrip(b"\x00"), vmaddr, fileoff, filesize) == (0x19, 72, b"__PAGEZERO", 0, 0, 0)),
        ("text", tuple(f.rstrip(b"\x00") if isinstance(f, bytes) else f for f in
                       struct.unpack_from("<16sQQQQiiII", image, 104 + 8)[0:8])
         == (b"__TEXT", MACHO_LOAD_ADDRESS, 0x4000, 0, 0x4000, 5, 5, 0)),
        ("linkedit", tuple(f.rstrip(b"\x00") if isinstance(f, bytes) else f for f in
                           struct.unpack_from("<16sQQQQiiII", image, 176 + 8)[0:8])
         == (b"__LINKEDIT", MACHO_LOAD_ADDRESS + 0x4000, 0x4000, 0x4000, 12, 1, 1, 0)),
        ("dylinker", image[32 + 72*3:32 + 72*3 + 28] == struct.pack("<III", 0xE, 28, 12) + b"/usr/lib/dyld\x00\x00\x00"),
        ("main", (text_cmd, text_size, entryoff, stack) == (0x80000028, 24, 340, 0)),
        ("build version", image[32 + 72*3 + 28 + 24:32 + 72*3 + 28 + 24 + 24]
         == struct.pack("<IIIIII", 0x32, 24, 1, 11 << 16, 11 << 16, 0)),
        ("signature", (sig_cmd, sig_size, sig_off, sig_datasize) == (0x1D, 16, 0x4000, 12)),
        ("code and placeholder", image[340:340 + len(macos_hello_code())] == macos_hello_code()
         and len(image) == 0x4000 + 12
         and image[0x4000:] == struct.pack(">III", 0xFADE0CC0, 12, 0)),
    ]
    bad = 0
    for name, ok in checks:
        if not ok:
            print(f"MACH-O CHECK FAILED: {name}")
            bad += 1
    print(f"{path}: {len(image)} bytes, entryoff {entryoff:#x}; failed checks {bad}")
    # The same for a compiled program: after `codesign -s -`, the process
    # exits with the program's result.
    program, _ = codegen_programs()["codegen_return42"]
    trampoline = b"".join(bytes(w) for w in [bl_x(3), movz_x(16, 0, 1), SVC_0X80])
    returning = path.with_name("rattle-macos-return")
    returning.write_bytes(build_macho(trampoline + bytes(program)))
    returning.chmod(0o755)
    print(f"{returning}: after `codesign -s -` prints nothing and exits with status 42")


PE_IMAGE_BASE = 0x140000000  # link::PE_IMAGE_BASE, the PE image base
PE_SECTION_RVA = 0x1000      # link::PE_SECTION_RVA
PE_FILE_ALIGNMENT = 0x200    # link::PE_FILE_ALIGNMENT
LC_DYLD_CHAINED_FIXUPS = 0x80000034  # link::LC_DYLD_CHAINED_FIXUPS
LC_DYLD_EXPORTS_TRIE = 0x80000033    # link::LC_DYLD_EXPORTS_TRIE
PROVEN_TOOL_VERSION = 0x6A400003     # link::macho_executable_proven's clang tool version

# baseline::CheckedOp::Div: CMP X9, #0 / CMN X9, #1 / NEG$ X12, X10, the two
# tests before SDIV (a zero divisor and MIN / -1).
SHIFT_IMM6_MASK = 0x3F  # inst::vector_shift_r masks the immediate field

CHECKED_DIV_ZERO = 0xF100013F
CHECKED_DIV_MINUS_ONE = 0xB100053F
CHECKED_DIV_NEGATE = 0xEB0A03EC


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


WINDOWS_DLL = b"KERNEL32.dll"
WINDOWS_IMPORTS = [b"GetStdHandle", b"WriteFile", b"ExitProcess"]

def check_pe(path: Path) -> int:
    """Builds the Windows hello executable and shows it to llvm-readobj and
    llvm-objdump. It cannot run here: Windows on ARM64 would."""
    words, text = model_words()["windows_hello_code"]
    # The block is the code, then the message, then the six IAT words as
    # zeros: `runtime::hello_windows_block`'s layout, IAT at byte 92.
    block = bytes(b for w in words for b in w) + RUNTIME_MESSAGE + b"\x00" * 24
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
    # Comments may cite example encodings, which are not the encoder's own constants.
    no_comments = re.sub(r"//[^\n]*", "", rust)
    rust_functions = {}
    for match in re.finditer(r"^(?:pub )?fn ([a-z_0-9]+)\([^)]*\)[^{]*\{(.*?)^\}", no_comments, re.S | re.M):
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
        "vector_shift_r": ["sshr_16b"], "ldst1_post": ["ld1_16b_post_x"],
        "ldst1_post_imm": ["ld1_16b_post_imm"], "vector_narrow_shift": ["sshr_16b"],
        "vector_narrow_shift_r": ["sqrshrun_8b_h"],
        "mod_imm": ["movi_4h", "movi_2s", "movi_4s_lsl", "mvni_4s_lsl", "movi_16b",
                    "movi_8b", "movi_8h", "movi_4s_msl", "movi_2s_msl"],
        "by_element_4s": ["mul_4s_elt", "mla_4s_elt"],
        "by_element_2s": ["fmla_2s_elt", "fmls_2s_elt"],
        "by_element_8h": ["mul_8h_elt", "mla_8h_elt"],
        "shifted_imm_8": ["bic_imm_4h", "orr_imm_4h"],
        "shifted_imm_s": ["bic_imm_2s", "orr_imm_4s"],
        "widening_by_element": ["smlal_4s_h_elt", "sqdmull_4s_h_elt", "sqdmlal_4s_h_elt", "sqdmlsl_4s_h_elt",
        "smlsl_4s_h_elt", "umlal_4s_h_elt", "umlsl_4s_h_elt", "umull_4s_h_elt",
        "umlal2_2d_s_elt", "umlsl2_2d_s_elt", "umull2_2d_s_elt"],
        "by_element_2d": ["sqdmull_2d_s_elt", "sqdmlal_2d_s_elt", "sqdmlsl_2d_s_elt", "fmla_2d_elt", "fmls_2d_d_elt", "fmulx_2d_elt"],
        "struct_post": ["ld3_16b_post_imm", "ld4_16b_post_imm", "st3_4s_post_imm", "ld4_16b_post_x", "st2_4s_post_imm"],
        "permutation": ["_perm"],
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
        big = {c for c in constants(re.sub(r"//[^\n]*", "", path.read_text())) if c >= 0x10000000}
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
    # -mattr=+lse is required to assemble the LSE atomic instructions, and
    # -mattr=+bf16 the BF16 matrix multiply.
    proc = subprocess.run([llvm_mc, f"-triple={triple}", "-show-encoding",
                           "-mattr=+lse,+bf16,+crypto,+rdm,+crc,+dotprod,+fptoint,"
                           "+fullfp16,+complxnum,+sha3,+sm4,+aes"],
                          input=line + "\n", capture_output=True, text=True)
    found = re.findall(r"encoding[:=] ?\[(0x[0-9a-f]+), ?(0x[0-9a-f]+), ?(0x[0-9a-f]+), ?(0x[0-9a-f]+)\]", proc.stdout)
    if proc.returncode != 0 or not found:
        return None
    words = [[int(b, 16) for b in group] for group in found]
    return [b for word in words for b in word] if many else words[0]


if __name__ == "__main__":
    sys.exit(main())
