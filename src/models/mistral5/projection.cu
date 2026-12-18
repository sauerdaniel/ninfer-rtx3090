// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 32, kWarpRows = 4, kChunk = 256; // a block's rows, a warp's, a load's columns

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// Eight columns of four rows, in the matrix's stored form: BF16 words (mode 0), their 12-bit
// form (mode 1, ops/hyper_connection/coded_bf16.cuh), or load-requantized codes at 8 (mode 2)
// or 6 (mode 3) bits with an FP16 scale a 32-value block.
template <int Mode>
struct Columns;

template <>
struct Columns<0> {
    uint4 w[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short*, int r,
                                         int cols, int c, int lane) {
        w[r] = *reinterpret_cast<const uint4*>(at + std::int64_t(r) * cols * 2 + 512 * c +
                                               16 * lane);
    }

    __device__ __forceinline__ void values(int r, int, float (&out)[8]) const {
        const float2 a = pair_of(w[r].x), b = pair_of(w[r].y), d = pair_of(w[r].z),
                     e = pair_of(w[r].w);
        out[0] = a.x, out[1] = a.y, out[2] = b.x, out[3] = b.y;
        out[4] = d.x, out[5] = d.y, out[6] = e.x, out[7] = e.y;
    }
};

template <>
struct Columns<1> {
    uint2 low[kWarpRows];
    unsigned codes[kWarpRows];
    uint4 tail[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short*, int r,
                                         int cols, int c, int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = *reinterpret_cast<const uint2*>(p + 8 * lane);
        codes[r]      = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
        tail[r]       = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
    }

    __device__ __forceinline__ void values(int r, int lane, float (&out)[8]) const {
        uint4 w = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                           ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? w.x : w.y) : (index < 6 ? w.z : w.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        const float2 a = pair_of(w.x), b = pair_of(w.y), d = pair_of(w.z), e = pair_of(w.w);
        out[0] = a.x, out[1] = a.y, out[2] = b.x, out[3] = b.y;
        out[4] = d.x, out[5] = d.y, out[6] = e.x, out[7] = e.y;
    }
};

// Modes 2 and 3 share the scales' addressing: a lane's eight values sit in one 32-value block
// (lane / 4), at values (lane % 4) * 8 of it.
template <int Bits>
struct RowColumns {
    float scale[kWarpRows] = {};

    __device__ __forceinline__ void load_scales(const unsigned short* scales, int r, int cols,
                                                int c, int lane) {
        scale[r] = __half2float(
            __ushort_as_half(scales[std::int64_t(r) * (cols / 32) + 8 * c + lane / 4]));
    }
};

template <>
struct Columns<2> : RowColumns<8> {
    uint2 code[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short* scales,
                                         int r, int cols, int c, int lane) {
        code[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + 256 * c +
                                                  8 * lane);
        load_scales(scales, r, cols, c, lane);
    }

    __device__ __forceinline__ void values(int r, int, float (&out)[8]) const {
        const auto* bytes = reinterpret_cast<const signed char*>(&code[r]);
#pragma unroll
        for (int k = 0; k < 8; ++k) { out[k] = float(bytes[k]) * scale[r]; }
    }
};

template <>
struct Columns<3> : RowColumns<6> {
    uint2 word[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned short* scales,
                                         int r, int cols, int c, int lane) {
        // Eight codes occupy six bytes. The aligned words enclosing them start at byte
        // 0, 4, 12 or 16 within a block. Neither load crosses the end of that block.
        const auto* p = reinterpret_cast<const unsigned*>(at) +
                        std::int64_t(r) * (cols / 32) * 6 + 48 * c + (3 * lane) / 2;
        word[r] = make_uint2(p[0], p[1]);
        load_scales(scales, r, cols, c, lane);
    }

    __device__ __forceinline__ void values(int r, int lane, float (&out)[8]) const {
        const unsigned a = word[r].x, b = word[r].y;
        const unsigned lo = __funnelshift_r(a, b, (lane & 1) * 16);
        const unsigned hi = (lane & 1) ? b >> 8 : __funnelshift_r(a, b, 24);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k] = float(int((lo >> (6 * k)) & 63u) - 31) * scale[r];
            out[4 + k] = float(int((hi >> (6 * k)) & 63u) - 31) * scale[r];
        }
    }
};

// Warp w of a block holds four rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way.
template <int N, int Mode>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = Mode == 1   ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : Mode == 2 ? std::int64_t(cols)
                                   : Mode == 3 ? std::int64_t(cols / 32) * 24
                                               : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* scales =
        part.weights.scales
            ? static_cast<const unsigned short*>(part.weights.scales) + std::int64_t(first) * (cols / 32)
            : nullptr;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    struct Chunk {
        Columns<Mode> w;
        uint4 x[N];
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r < part.rows) { z.w.load(w, scales, r, cols, c, lane); }
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            float weight[8];
            z.w.values(r, lane, weight);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y), s = pair_of(z.x[t].z),
                             u = pair_of(z.x[t].w);
                const float xv[8] = {p.x, p.y, q.x, q.y, s.x, s.y, u.x, u.y};
                float f           = sum[r][t];
#pragma unroll
                for (int k = 0; k < 8; ++k) { f = fmaf(weight[k], xv[k], f); }
                sum[r][t] = f;
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// Block b: 32 rows of one matrix.
template <int N>
__global__ void __launch_bounds__(256, N == 1 ? 2 : 1)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if (part.weights.bits == 8) {
        project_rows<N, 2>(part, first, x, cols, n);
    } else if (part.weights.bits == 6) {
        project_rows<N, 3>(part, first, x, cols, n);
    } else if (part.weights.coded) {
        project_rows<N, 1>(part, first, x, cols, n);
    } else {
        project_rows<N, 0>(part, first, x, cols, n);
    }
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    int blocks  = 0;
    bool coded  = false;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        blocks += (list[i].rows + kRows - 1) / kRows;
        coded |= list[i].weights.coded;
    }
    if (n == 1) {
        project_kernel<1><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else if (n == 2 && !coded) { // on Blackwell the kernel for four reads 12-bit words faster
        project_kernel<2><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else if (n <= 4) {
        project_kernel<4><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    } else {
        project_kernel<8><<<blocks, 256, 0, stream>>>(parts, x, cols, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int Bits>
__global__ void __launch_bounds__(256)
    rows_decode_kernel(const unsigned char* __restrict__ codes,
                       const unsigned short* __restrict__ scales, int cols,
                       B* __restrict__ out, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const std::int64_t block = i / 32;
    const float scale        = __half2float(__ushort_as_half(scales[block]));
    int code;
    if constexpr (Bits == 8) {
        code = int(static_cast<signed char>(codes[i]));
    } else {
        const auto* words =
            reinterpret_cast<const unsigned long long*>(codes + block * 24);
        const int e = int(i & 31), bit = 6 * e, at = bit >> 6, shift = bit & 63;
        unsigned long long bits = words[at] >> shift;
        if (shift > 58) { bits |= words[at + 1] << (64 - shift); }
        code = int(unsigned(bits) & 63u) - 31;
    }
    out[i] = __float2bfloat16_rn(scale * float(code));
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    if (matrix.bits == 8 || matrix.bits == 6) {
        const auto* codes = static_cast<const unsigned char*>(matrix.data) +
                            rows_code_bytes(matrix.bits, first, cols);
        const auto* scales = static_cast<const unsigned short*>(matrix.scales) +
                             std::int64_t(first) * (cols / 32);
        const std::int64_t count = std::int64_t(rows) * cols;
        const auto grid          = static_cast<unsigned>((count + 255) / 256);
        if (matrix.bits == 8) {
            rows_decode_kernel<8><<<grid, 256, 0, stream>>>(codes, scales, cols, out, count);
        } else {
            rows_decode_kernel<6><<<grid, 256, 0, stream>>>(codes, scales, cols, out, count);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ops::detail::launch_coded_decode(
        kChunk, static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols),
        std::int64_t(rows) * cols, out, stream);
}

__global__ void __launch_bounds__(256)
    quantize_rows_kernel(const B* __restrict__ in, int bits, unsigned char* __restrict__ codes,
                         unsigned short* __restrict__ scales, std::int64_t blocks) {
    const std::int64_t block = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block >= blocks) { return; }
    const B* source   = in + block * 32;
    const float level = bits == 6 ? 31.0F : 127.0F;
    float amax        = 0.0F;
#pragma unroll
    for (int j = 0; j < 32; ++j) { amax = fmaxf(amax, fabsf(__bfloat162float(source[j]))); }
    const float scale = amax / level;
    scales[block]     = __half_as_ushort(__float2half(scale));
    int q[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = scale > 0.0F ? __bfloat162float(source[j]) / scale : 0.0F;
        q[j]          = min(max(int(lroundf(v)), -int(level)), int(level));
    }
    if (bits == 8) {
        auto* out = reinterpret_cast<signed char*>(codes + block * 32);
#pragma unroll
        for (int j = 0; j < 32; ++j) { out[j] = static_cast<signed char>(q[j]); }
    } else {
        unsigned long long word[3] = {0, 0, 0};
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const auto code = static_cast<unsigned long long>(q[j] + 31);
            const int bit = 6 * j, at = bit >> 6, shift = bit & 63;
            word[at] |= code << shift;
            if (shift > 58) { word[at + 1] |= code >> (64 - shift); }
        }
        auto* out = reinterpret_cast<unsigned long long*>(codes + block * 24);
#pragma unroll
        for (int k = 0; k < 3; ++k) { out[k] = word[k]; }
    }
}

void quantize_rows(const B* in, int rows, int cols, int bits, void* packed,
                   cudaStream_t stream) {
    if (cols % 32 || (bits != 6 && bits != 8)) {
        throw std::invalid_argument("Mistral 5 row quantization: bad shape or width");
    }
    auto* codes  = static_cast<unsigned char*>(packed);
    auto* scales = reinterpret_cast<unsigned short*>(codes + rows_scale_offset(bits, rows, cols));
    const std::int64_t blocks = std::int64_t(rows) * (cols / 32);
    quantize_rows_kernel<<<static_cast<unsigned>((blocks + 255) / 256), 256, 0, stream>>>(
        in, bits, codes, scales, blocks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
