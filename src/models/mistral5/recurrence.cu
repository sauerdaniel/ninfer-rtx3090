// The recurrent mixer over a prompt chunk: its causal convolutions in time segments, then its
// three Householder updates a token as one scan through the tokens.
//
// A token turns a head's state S [value][key] into S <- g S, then three times
// S <- S + b (v - S k') k'^T with k' = k / |k|. Keep decode's FP32 reduction tree
// and apply each correction before taking the next dot product. Expanding the dots using
// precomputed key inner products changes rounding, including which BF16 output is stored.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/device_multiprocessors.h"

#include <algorithm>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kSegment = 64;

// The raw rows before each segment of [history | x], and the last three of it: what a segment's
// first tokens convolve with, taken before the segments overwrite x.
template <int Dim>
__global__ void boundary_kernel(const B* x, const B* past, B* edges, int n) {
    const int begin = min(int(blockIdx.x) * kSegment, n), row = begin - 3 + int(blockIdx.y);
    const auto* from =
        reinterpret_cast<const unsigned*>(row < 0 ? past + (row + 3) * Dim : x + row * Dim);
    auto* to = reinterpret_cast<unsigned*>(edges + (3 * blockIdx.x + blockIdx.y) * Dim);
    for (int i = threadIdx.x; i < Dim / 2; i += blockDim.x) { to[i] = from[i]; }
}

// Block (c, s): 512 channels of segment s, eight tokens of raw rows read ahead of their outputs.
template <int Dim>
__global__ void segment_kernel(B* x, Weight weights, const B* edges, B* past, int n) {
    constexpr int kAhead = 8;
    const int pair = blockIdx.x * 256 + threadIdx.x, segment = blockIdx.y;
    if (pair >= Dim / 2) { return; }
    const int first = segment * kSegment, last = min(n, first + kSegment);
    const auto* edge = reinterpret_cast<const unsigned*>(edges) + pair;
    float2 w[4], u[3];
    const uint4 bits = static_cast<const uint4*>(weights)[pair]; // channel 2 pair, then 2 pair + 1
    const float2 a = pair_of(bits.x), b = pair_of(bits.y), c = pair_of(bits.z), d = pair_of(bits.w);
    w[0] = {a.x, c.x}, w[1] = {a.y, c.y}, w[2] = {b.x, d.x}, w[3] = {b.y, d.y};
#pragma unroll
    for (int i = 0; i < 3; ++i) { u[i] = pair_of(edge[(3 * segment + i) * (Dim / 2)]); }
    auto* rows = reinterpret_cast<unsigned*>(x) + pair;
    for (int t = first; t < last; t += kAhead) {
        unsigned raw[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            raw[i] = t + i < last ? rows[std::int64_t(t + i) * (Dim / 2)] : 0;
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const float2 z = pair_of(raw[i]);
            const float p  = w[0].x * u[0].x + w[1].x * u[1].x + w[2].x * u[2].x + w[3].x * z.x;
            const float q  = w[0].y * u[0].y + w[1].y * u[1].y + w[2].y * u[2].y + w[3].y * z.y;
            if (t + i < last) {
                rows[std::int64_t(t + i) * (Dim / 2)] = pack(p * sigmoid(p), q * sigmoid(q));
            }
            u[0] = u[1], u[1] = u[2], u[2] = z;
        }
    }
    if (last == n) {
        const int end = (n + kSegment - 1) / kSegment;
        auto* out     = reinterpret_cast<unsigned*>(past) + pair;
#pragma unroll
        for (int i = 0; i < 3; ++i) { out[i * (Dim / 2)] = edge[(3 * end + i) * (Dim / 2)]; }
    }
}

// Decay, gates, inverse key norms and query factor: one warp per (token, head).
struct Record {
    float decay, b0, b1, b2, i0, i1, i2, qn;
};
static_assert(sizeof(Record) == 32);

__global__ void record_kernel(Delta d, Weight a_log, Weight dt, Record* records, int n) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (w >= n * heads) { return; }
    const int h = w % heads;
    float sums[4] = {};
#pragma unroll
    for (int i = 0; i < key / 32; ++i) {
        const int c = 32 * i + lane;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float k = get(d.k, (3 * w + r) * key + c);
            sums[r] += k * k;
        }
        const float q = get(d.q, w * key + c);
        sums[3] += q * q;
    }
#pragma unroll
    for (float& s : sums) { s = warp_sum(s); }
    if (lane) { return; }
    Record r;
    r.decay = decay_of(get(d.decay, w), get(a_log, h), get(dt, h));
    r.b0 = sigmoid(get(d.beta, 3 * w)), r.b1 = sigmoid(get(d.beta, 3 * w + 1));
    r.b2 = sigmoid(get(d.beta, 3 * w + 2));
    r.i0 = rsqrtf(sums[0] + 1e-6f), r.i1 = rsqrtf(sums[1] + 1e-6f), r.i2 = rsqrtf(sums[2] + 1e-6f);
    r.qn = rsqrtf(key * (sums[3] + 1e-6f));
    records[w] = r;
}

// Block (head, Rows rows of its state): kLanes lanes a row, lane l keeping keys l + kLanes j.
// kStage tokens at a time wait in shared memory as FP32 (their keys, query, the block's
// targets and their record) while the next kStage arrive in registers.
constexpr int kLanes = 8, kStage = 8, kKeys = key / kLanes;

template <int Rows>
struct Stage {
    float k[kStage][3][key], q[kStage][key], v[kStage][3][Rows];
    Record record[kStage];
};

template <int Rows>
__global__ void __launch_bounds__(Rows* kLanes)
    scan_kernel(Delta d, const Record* records, float* state, int n) {
    constexpr int kThreads = Rows * kLanes, kTargets = Rows / 8;
    constexpr int kUnits = 3 * key / 8 + key / 8 + 3 * kTargets + sizeof(Record) / 16; // 16 bytes
    constexpr int kLoads = (kStage * kUnits + kThreads - 1) / kThreads;
    static_assert(Rows % 8 == 0 && sizeof(Stage<Rows>) * 2 <= 48 * 1024);
    __shared__ __align__(16) Stage<Rows> stages[2];
    const int h = blockIdx.x, first = blockIdx.y * Rows, tid = threadIdx.x;
    const int l = tid % kLanes, at = tid / kLanes, row = first + at;
    float s[kKeys];
    float* own = state + (std::int64_t(h) * value + row) * key + l;
#pragma unroll
    for (int i = 0; i < kKeys; ++i) { s[i] = own[i * kLanes]; }
    uint4 loads[kLoads];
    const auto fetch = [&](int stage) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            const int t    = stage * kStage + j;
            loads[i]       = make_uint4(0, 0, 0, 0);
            if (unit >= kStage * kUnits || t >= n) { continue; }
            const std::int64_t th = std::int64_t(t) * heads + h;
            const uint4* from;
            if (u < 3 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.k + th * 3 * key) + u;
            } else if (u < 4 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.q + th * key) + (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                const B* targets = d.v + (3 * th + x / kTargets) * value + first;
                from = reinterpret_cast<const uint4*>(targets) + x % kTargets;
            } else {
                from = reinterpret_cast<const uint4*>(records + th) + (x - 3 * kTargets);
            }
            loads[i] = *from;
        }
    };
    const auto put = [&](Stage<Rows>& z) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            if (unit >= kStage * kUnits) { continue; }
            const uint4 w = loads[i];
            float* to;
            if (u < 3 * key / 8) {
                to = &z.k[j][0][0] + 8 * u;
            } else if (u < 4 * key / 8) {
                to = &z.q[j][0] + 8 * (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                to = &z.v[j][x / kTargets][0] + 8 * (x % kTargets);
            } else {
                reinterpret_cast<uint4*>(&z.record[j])[x - 3 * kTargets] = w;
                continue;
            }
            const float2 a = pair_of(w.x), b = pair_of(w.y), c = pair_of(w.z), e = pair_of(w.w);
            reinterpret_cast<float4*>(to)[0] = make_float4(a.x, a.y, b.x, b.y);
            reinterpret_cast<float4*>(to)[1] = make_float4(c.x, c.y, e.x, e.y);
        }
    };
    // Each lane owns four of delta_kernel's 32 partial sums. The first two
    // butterfly steps are local, the other three stay within the eight-lane row.
    const auto dot = [&](const float* x) {
        float a[4] = {};
#pragma unroll
        for (int i = 0; i < kKeys; ++i) { a[i % 4] = fmaf(x[l + kLanes * i], s[i], a[i % 4]); }
        float sum = (a[0] + a[2]) + (a[1] + a[3]);
#pragma unroll
        for (int m = kLanes / 2; m; m >>= 1) { sum += __shfl_xor_sync(0xffffffff, sum, m); }
        return sum;
    };
    const auto step = [&](const Stage<Rows>& z, int j, int t) {
        const Record& r = z.record[j];
#pragma unroll
        for (float& x : s) { x *= r.decay; }
        const auto& k = z.k[j];
        const float inv[3] = {r.i0, r.i1, r.i2}, beta[3] = {r.b0, r.b1, r.b2};
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float err = z.v[j][u][at] - dot(k[u]) * inv[u];
            const float scale = beta[u] * err * inv[u];
#pragma unroll
            for (int i = 0; i < kKeys; ++i) { s[i] = fmaf(scale, k[u][l + kLanes * i], s[i]); }
        }
        const float out = dot(z.q[j]) * r.qn;
        if (l == 0) {
            d.out[(std::int64_t(t) * heads + h) * value + row] = __float2bfloat16_rn(out);
        }
    };
    fetch(0);
    put(stages[0]);
    __syncthreads();
    for (int stage = 0; stage * kStage < n; ++stage) {
        fetch(stage + 1);
        const auto& z = stages[stage & 1];
#pragma unroll 1
        for (int j = 0, t = stage * kStage; j < kStage && t < n; ++j, ++t) { step(z, j, t); }
        put(stages[(stage + 1) & 1]); // read by the stage before, which every warp has left
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kKeys; ++i) { own[i * kLanes] = s[i]; }
}

template <int Dim>
B* convolve(B* x, Weight weights, B* past, B* edges, int n, cudaStream_t stream) {
    const int segments = (n + kSegment - 1) / kSegment;
    boundary_kernel<Dim><<<dim3(segments + 1, 3), 256, 0, stream>>>(x, past, edges, n);
    segment_kernel<Dim>
        <<<dim3((Dim / 2 + 255) / 256, segments), 256, 0, stream>>>(x, weights, edges, past, n);
    return edges + std::int64_t(3 * (segments + 1)) * Dim;
}

} // namespace

std::size_t span_workspace_bytes(int n) {
    const std::size_t segments = (n + kSegment - 1) / kSegment;
    return 256 + std::max(3 * (segments + 1) * (3072 + 9216 + 4608) * sizeof(B),
                          std::size_t(n) * heads * sizeof(Record));
}

void delta_spans(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream) {
    const auto base = (reinterpret_cast<std::uintptr_t>(workspace) + 255) / 256 * 256;
    B* edges        = reinterpret_cast<B*>(base);
    edges           = convolve<3072>(d.q, l.q_conv, conv, edges, n, stream);
    edges           = convolve<9216>(d.k, l.k_conv, conv + 3 * 3072, edges, n, stream);
    (void)convolve<4608>(d.v, l.v_conv, conv + 3 * (3072 + 9216), edges, n, stream);
    auto* records = reinterpret_cast<Record*>(base);
    record_kernel<<<(n * heads + 7) / 8, 256, 0, stream>>>(d, l.a_log, l.dt, records, n);
    // 16 rows a block while those blocks fit on the SMs at once; 32 when they would not, which
    // halves what the blocks stage.
    const int sms = ops::detail::current_device_multiprocessors(80);
    if (heads * (value / 16) <= sms) {
        scan_kernel<16>
            <<<dim3(heads, value / 16), 16 * kLanes, 0, stream>>>(d, records, state, n);
    } else {
        scan_kernel<32>
            <<<dim3(heads, value / 32), 32 * kLanes, 0, stream>>>(d, records, state, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
