#!/usr/bin/env python3
"""maya_dp4a_patch.py MAYA_DIR: faster exact int8 dot products on the Tesla P100 (sm_60, no __dp4a) for Project Maya.

1. llama.cpp's ggml_cuda_dp4a (third_party/llama.cpp/ggml/src/ggml-cuda/common.cuh), which Maya's prompt experts run
   on (MMQ), falls back below sm_61 to a C byte loop (~12 instructions and 4 more per sum). It becomes the four PTX
   vmad with byte selectors that Maya's own include/maya/kernels/dp4a.hpp uses (exact: four byte products, the same
   int32), or with -DMAYA_DP4A_XMAD the PRMT + mad.wide.s16 form from Scream-P100's p100_compat.h (8 instructions that
   GP100 issues at about twice the vmad rate; bit-exact, 1.07e9 cases checked there).
2. Maya's own signed __dp4a fallback takes the same XMAD form under -DMAYA_DP4A_XMAD (the unsigned one stays vmad).
The vmad accumulator is "+&r" (early clobber): Strata's PR #4274 found a plain "+r" alias gave wrong sums.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])

XMAD = r'''    int a01, a23, b01, b23;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(a01) : "r"(a));   // byte 0, its sign, byte 1, its sign
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(a23) : "r"(a));   // bytes 2 and 3 the same way
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(b01) : "r"(b));
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(b23) : "r"(b));
    asm("{ .reg .s16 al,ah,bl,bh;\n\t"
        "mov.b32 {al,ah}, %1;\n\t"
        "mov.b32 {bl,bh}, %2;\n\t"
        "mad.wide.s16 %0, al, bl, %0;\n\t"
        "mad.wide.s16 %0, ah, bh, %0;\n\t}"
        : "+&r"(c) : "r"(a01), "r"(b01));
    asm("{ .reg .s16 al,ah,bl,bh;\n\t"
        "mov.b32 {al,ah}, %1;\n\t"
        "mov.b32 {bl,bh}, %2;\n\t"
        "mad.wide.s16 %0, al, bl, %0;\n\t"
        "mad.wide.s16 %0, ah, bh, %0;\n\t}"
        : "+&r"(c) : "r"(a23), "r"(b23));
    return c;
'''
VMAD = r'''    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;" : "+&r"(c) : "r"(a), "r"(b));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;" : "+&r"(c) : "r"(a), "r"(b));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;" : "+&r"(c) : "r"(a), "r"(b));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;" : "+&r"(c) : "r"(a), "r"(b));
    return c;
'''


def patch(rel, a, b):
    p = root / rel
    s = p.read_text(encoding="utf-8")
    if "MAYA_DP4A_PATCHED" in s:
        print("already patched", rel)
        return
    if s.count(a) != 1:
        sys.exit(f"{rel}: expected one {a[:60]!r}, found {s.count(a)}")
    p.write_text(s.replace(a, b), encoding="utf-8", newline="\n")
    print("patched", rel)


patch("third_party/llama.cpp/ggml/src/ggml-cuda/common.cuh",
      r'''    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
''',
      "    // MAYA_DP4A_PATCHED (maya_dp4a_patch.py): sm_60 has no __dp4a; exact PTX forms instead of the C byte loop\n"
      "#if defined(MAYA_DP4A_XMAD)\n" + XMAD + "#else\n" + VMAD + "#endif\n")

patch("include/maya/kernels/dp4a.hpp",
      r'''__device__ __forceinline__ int maya_dp4a_sm60(const int a, const int b, const int c) {
    int r = c;''',
      "// MAYA_DP4A_PATCHED (maya_dp4a_patch.py): -DMAYA_DP4A_XMAD takes Scream-P100's PRMT + mad.wide.s16 form (signed)\n"
      "#if defined(MAYA_DP4A_XMAD)\n"
      "__device__ __forceinline__ int maya_dp4a_sm60(const int a, const int b, int c) {\n" + XMAD + "}\n"
      "__device__ __forceinline__ int maya_dp4a_sm60_vmad(const int a, const int b, const int c) {\n"
      "#else\n"
      "__device__ __forceinline__ int maya_dp4a_sm60(const int a, const int b, const int c) {\n"
      "#endif\n"
      "    int r = c;")
