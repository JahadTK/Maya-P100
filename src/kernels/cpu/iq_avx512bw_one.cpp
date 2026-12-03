// src/kernels/cpu/iq_avx512bw_one.cpp - (Maya-P100 step 8a) iq_avx512_one.cpp's one-token IQ2_XXS rows without VBMI.
//
// iq_avx512_one.cpp needs VBMI for one instruction: the multishift that spreads a chunk's eight 2-bit grid codes (a
// u16, repeated in the four words of each qword) to the qword's eight bytes.  Skylake-X / Skylake-SP / Cascade Lake
// have AVX-512BW and BMI2 but no VBMI, so there the decode's CPU lane fell back to ggml-cpu's AVX2 dot.  Here the
// spread is AVX-512BW only: word w of a qword shifted right by 4w (vpsrlvw) holds byte 2w's code in its low bits and
// byte 2w+1's two bits above; the high byte takes them from the same word shifted left by 6, one ternary-logic select
// joins the two, and the existing AND with 3 keeps the code.  Everything else is iq_avx512_one.cpp's: exact integer
// sums folded to ggml's 8 lanes, then ggml's float steps in ggml's order, so the rows are bit-identical to ggml-cpu's
// dot - native_expert.cpp checks that against ggml before it uses them (306 results).  Built without -mavx512vbmi so the
// compiler cannot pick a VBMI instruction; run only where AVX-512BW and BMI2 are present and MAYA_IQ512_BW=1.
#include "maya/kernels/cpu/iq_avx512_one.hpp"
#include "maya/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER)
#define MAYA_ALWAYS_INLINE __forceinline
#else
#define MAYA_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

namespace maya::kernels::cpu {
namespace {

MAYA_ALWAYS_INLINE float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
MAYA_ALWAYS_INLINE uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
MAYA_ALWAYS_INLINE uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

MAYA_ALWAYS_INLINE float hsum_ggml(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

MAYA_ALWAYS_INLINE __m256i fold(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

MAYA_ALWAYS_INLINE __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

MAYA_ALWAYS_INLINE uint32_t signs4(uint32_t w) {
    const uint64_t s = _pdep_u64(w & 0x0FFFFFFFu, 0x7F7F7F7Full);
    uint64_t p = s ^ ((s >> 4) & 0x0F0F0F0Full);
    p ^= (p >> 2) & 0x03030303ull;
    p ^= (p >> 1) & 0x01010101ull;
    return (uint32_t) (s | ((p & 0x01010101ull) << 7));
}

alignas(64) uint16_t g_code16[256];
bool build_codes() {
    for (int i = 0; i < 256; ++i) {
        uint16_t c = 0;
        for (int k = 0; k < 8; ++k) {
            const int b = (int) ((iq2xxs_grid[i] >> (8 * k)) & 255);
            const int cc = b == 0x08 ? 0 : b == 0x19 ? 1 : b == 0x2b ? 2 : -1;
            if (cc < 0) return false;
            c |= (uint16_t) (cc << (2 * k));
        }
        g_code16[i] = c;
    }
    for (int i = 0; i < 128; ++i)
        if ((signs4((uint32_t) i) & 255u) != ksigns_iq2xs[i]) return false;
    return true;
}

bool bmi2_ok() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 0, 0);
    if (x[0] < 7) return false;
    __cpuidex(x, 7, 0);
    r[1] = (unsigned) x[1];
#else
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
    return (r[1] >> 8) & 1u;
}

MAYA_ALWAYS_INLINE float row_iq2xxs_bw(const uint8_t* row, int nblocks, const block_q8_K* y, const __m512i* T,
                                         const __m512i* pidx) {
    const __m512i lut = _mm512_set4_epi32(0, 0, 0, 0x002b1908);   // code -> grid byte, in every 128-bit lane
    // word w of each qword shifted right by 4w (iq_avx512_one.cpp's multishift, by words)
    const __m512i cnt = _mm512_set4_epi32((12 << 16) | 8, (4 << 16) | 0, (12 << 16) | 8, (4 << 16) | 0);
    const __m512i lo_byte = _mm512_set1_epi16(0x00FF);
    const __m512i three = _mm512_set1_epi8(3), b64 = _mm512_set1_epi16(64), b128 = _mm512_set1_epi16(128);
    const __m512i zero = _mm512_setzero_si512();
    __m256 accf = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 66;
        _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
        _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
        const __m512i q = _mm512_loadu_si512((const void*) (blk + 2));
        const __m512i idx = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi32(0x5555, q)));
        const __m512i r0 = _mm512_permutex2var_epi16(T[0], idx, T[1]), r1 = _mm512_permutex2var_epi16(T[2], idx, T[3]);
        const __m512i r2 = _mm512_permutex2var_epi16(T[4], idx, T[5]), r3 = _mm512_permutex2var_epi16(T[6], idx, T[7]);
        const __mmask32 m6 = _mm512_test_epi16_mask(idx, b64), m7 = _mm512_test_epi16_mask(idx, b128);
        const __m512i codes =
            _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r0, r1), _mm512_mask_blend_epi16(m6, r2, r3));
        __m512i acc = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            const __m512i rep = _mm512_permutexvar_epi16(pidx[j], codes);
            const __m512i t = _mm512_srlv_epi16(rep, cnt);
            // low byte <- t (byte 2w's code in bits 0-1), high byte <- t << 6 (byte 2w+1's code, bits 2-3 of t)
            const __m512i spread = _mm512_ternarylogic_epi64(lo_byte, t, _mm512_slli_epi16(t, 6), 0xCA);
            const __m512i g = _mm512_shuffle_epi8(lut, _mm512_and_si512(spread, three));
            const uint8_t* qq = blk + 2 + 16 * j;
            const uint32_t a1 = u32(qq + 4), b1 = u32(qq + 12);
            const __mmask64 m = _cvtu64_mask64((uint64_t) signs4(a1) | ((uint64_t) signs4(b1) << 32));
            const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
            const __m512i yv = _mm512_loadu_si512((const void*) (y[i].qs + 64 * j));
            const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), scales4(sa, sa, sb, sb)));
        }
        accf = _mm256_fmadd_ps(_mm256_set1_ps(h2f(u16(blk)) * y[i].d), _mm256_cvtepi32_ps(fold(acc)), accf);
    }
    return 0.125f * hsum_ggml(accf);
}

}  // namespace

bool iq512bw_one_supported(int type) noexcept {
    static const bool ok = [] {
        const char* v = std::getenv("MAYA_IQ512_BW");
        return v != nullptr && std::atoi(v) != 0 && cpu_avx512bw_ok() && bmi2_ok() && build_codes();
    }();
    return ok && type == 16;
}

void iq512bw_one_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                      float* const* out, int r0, int r1) {
    if (type != 16) return;
    __m512i T[8], pidx[4];
    for (int k = 0; k < 8; ++k) T[k] = _mm512_load_si512((const void*) (g_code16 + 32 * k));
    for (int j = 0; j < 4; ++j) {
        alignas(64) uint16_t p[32];
        for (int wd = 0; wd < 32; ++wd) p[wd] = (uint16_t) (8 * j + wd / 4);
        pidx[j] = _mm512_load_si512((const void*) p);
    }
    const int nb = n / QK_K;
    for (int t = 0; t < nt; ++t) {
        const block_q8_K* y = (const block_q8_K*) act[t];
        for (int r = r0; r < r1; ++r) out[t][r] = row_iq2xxs_bw(w + (size_t) r * row_bytes, nb, y, T, pidx);
    }
}

}  // namespace maya::kernels::cpu
