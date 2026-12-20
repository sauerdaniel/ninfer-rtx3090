#include "models/mistral5/cpu_rows_x86.h"

namespace ninfer::models::mistral5 {
namespace {

// For one input, decode both signs with a byte shuffle before widening. Each E2M1 value
// fits in the high byte of an IEEE half. F16C converts the codes only: the E8M0 scale
// still multiplies in FP32, even when the weight is outside the half range.
void single(const CpuRowsCall& call) {
    const __m128i values = _mm_setr_epi8(0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, -128, -72,
                                         -68, -66, -64, -62, -60, -58);
    const __m128i mask   = _mm_set1_epi8(15);
    rows<1>(call, [&](const std::uint8_t* w, float* sums) {
        __m256 acc[4] = {};
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m256 scale  = _mm256_set1_ps(block_scale(w[0]));
            const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
            const __m128i lo    = _mm_shuffle_epi8(values, _mm_and_si128(codes, mask));
            const __m128i hi =
                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
            for (int h = 0; h < 2; ++h) {
                const auto expand = [&](const __m128i bytes) {
                    const __m128i zero = _mm_setzero_si128();
                    const __m128i halves =
                        h ? _mm_unpackhi_epi8(zero, bytes) : _mm_unpacklo_epi8(zero, bytes);
                    return _mm256_mul_ps(_mm256_cvtph_ps(halves), scale);
                };
                const float* x = call.x[0] + at + 8 * h;
                acc[h]         = _mm256_fmadd_ps(expand(lo), _mm256_loadu_ps(x), acc[h]);
                acc[2 + h]     = _mm256_fmadd_ps(expand(hi), _mm256_loadu_ps(x + 16), acc[2 + h]);
            }
        }
        sums[0] = tree(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
    });
}

template <int C>
void run(const CpuRowsCall& call) {
    // Signed integer LUT of 2x MXFP4 E2M1 values: {-12,-8,-6,-4,-3,-2,-1,0,0,1,2,3,4,6,8,12}.
    const __m128i lut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0F);
    const std::int64_t stride         = std::int64_t(call.k / 32) * kMxfp4Block;
    const std::uint8_t* const end_ptr = call.weights + std::int64_t(call.end) * stride;
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        if (w + 2 * stride < end_ptr) {
            _mm_prefetch(reinterpret_cast<const char*>(w + 2 * stride), _MM_HINT_T0);
        } else if (w + stride < end_ptr) {
            _mm_prefetch(reinterpret_cast<const char*>(w + stride), _MM_HINT_T0);
        }
        // Keep the four 8-lane accumulators and exact tree reduction order of the GPU kernel
        // so BF16 pre-square rounding in expert_relu2() stays bit-identical to GPU.
        __m256 acc[C][4];
        for (auto& lanes : acc) {
            for (auto& lane : lanes) { lane = _mm256_setzero_ps(); }
        }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            if ((at & 127) == 0 && at + 512 < call.k) {
                _mm_prefetch(reinterpret_cast<const char*>(w + 272), _MM_HINT_T0);
            }
            const __m256 s    = _mm256_set1_ps(0.5F * block_scale(w[0]));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
            const __m128i lo  = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
            const __m128i hi  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
            const __m256 w0   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), s);
            const __m256 w1   = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), s);
            const __m256 w2   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), s);
            const __m256 w3   = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), s);
            for (int c = 0; c < C; ++c) {
                const float* x = call.x[c] + at;
                acc[c][0]      = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc[c][0]);
                acc[c][1]      = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), acc[c][1]);
                acc[c][2]      = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), acc[c][2]);
                acc[c][3]      = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), acc[c][3]);
            }
        }
        for (int c = 0; c < C; ++c) {
            sums[c] =
                tree(_mm256_add_ps(acc[c][0], acc[c][2]), _mm256_add_ps(acc[c][1], acc[c][3]));
        }
    });
}

} // namespace

void cpu_rows_avx2(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1: return single(call);
    case 2: return run<2>(call);
    case 3: return run<3>(call);
    default: return run<4>(call);
    }
}

} // namespace ninfer::models::mistral5
