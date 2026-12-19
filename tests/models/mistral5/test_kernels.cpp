// FP64 references over the actual BF16 inputs, at the Nano release's head and expert sizes.
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"
#include "core/cpu_spin_pool.h"
#include "core/device_buffer.h"
#include "cuda_availability.h"
#include "ops/coded_bf16.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "../../ops/kv_cache_e8_root_host.h"
#include "../../ops/kv_cache_lloyd4_oracle.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace k = kernels;
using k::B;

std::mt19937 rng(31);

template <class T>
struct Array {
    std::vector<T> host;
    DeviceBuffer device;

    explicit Array(std::size_t n) : host(n), device(sizeof(T) * n) {}

    T* p() { return static_cast<T*>(device.p); }

    T& operator[](int i) { return host.at(i); }

    void upload() { device.copy_from_host(host.data(), device.bytes); }

    void load() { device.copy_to_host(host.data(), device.bytes); }

    void random(float scale = 1.f, std::mt19937& from = rng) {
        for (auto& x : host) { x = T(std::uniform_real_distribution<float>(-scale, scale)(from)); }
        upload();
    }
};

double rounded(double x) { return float(B(float(x))); }

double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

void expect(bool ok, const std::string& msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

void close(double actual, double expected, double abs, const char* item, double rel = 0) {
    if (!(std::abs(actual - expected) <= abs + rel * std::abs(expected))) {
        throw std::runtime_error(std::string(item) + " got " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected));
    }
}

// A layer's write of n tokens' wide residual and two reads after it: in one connect() pass
// (fused) or a write and then the reads. Its inputs come from a generator of its own.
void wide(int n, bool fused) {
    std::mt19937 own(n);
    Array<B> logit(3), logit2(3), write(3), keep(3), norm(hidden), norm2(hidden), x(n * hidden),
        y(n * hidden), out(n * hidden), out2(n * hidden);
    Array<float> streams(n * 3 * hidden);
    for (Array<B>* a : {&logit, &logit2, &write, &keep, &norm, &norm2, &x, &y}) {
        a->random(1.f, own);
    }
    streams.random(1.f, own);
    const std::vector<float> before = streams.host;
    Connection c{logit.p(), write.p(), keep.p(), norm.p()};
    const k::Write w{&c, x.p(), y.p()};
    const k::Read first{logit.p(), norm.p(), out.p()}, second{logit2.p(), norm2.p(), out2.p()};
    if (fused) {
        k::connect(streams.p(), w, {first, second}, n, nullptr);
    } else {
        k::connect(streams.p(), w, {}, n, nullptr);
        k::connect(streams.p(), {}, {first, second}, n, nullptr);
    }
    out.load();
    out2.load();
    streams.load();
    for (int t = 0; t < n; ++t) {
        std::vector<double> v(3 * hidden);
        for (int s = 0; s < 3; ++s) {
            for (int i = 0; i < hidden; ++i) {
                const int at        = t * 3 * hidden + s * hidden + i;
                const double update = double(x[t * hidden + i]) + double(y[t * hidden + i]);
                v[s * hidden + i]   = before[at] * (1 - .1 * sigmoid(-float(keep[s]))) +
                                    2 * sigmoid(write[s]) * update;
                close(streams.host[at], v[s * hidden + i], 1e-5, "wide write", 1e-6);
            }
        }
        for (auto [l, g, o] : {std::tuple{&logit, &norm, &out}, std::tuple{&logit2, &norm2, &out2}}) {
            std::vector<double> sum(hidden);
            for (int s = 0; s < 3; ++s) {
                for (int i = 0; i < hidden; ++i) { sum[i] += sigmoid((*l)[s]) * v[s * hidden + i]; }
            }
            const double rms = std::sqrt(
                std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / hidden + 1e-5);
            for (int i = 0; i < hidden; ++i) {
                close((*o)[t * hidden + i], sum[i] / rms * float((*g)[i]), 1e-5, "wide read", .004);
            }
        }
    }
}

void recurrent(const std::vector<int>& chunks, bool compare_decode = false) {
    constexpr int Q = heads * key, K = 3 * Q, V = 3 * heads * value;
    const int n      = std::accumulate(chunks.begin(), chunks.end(), 0);
    const int widest = *std::max_element(chunks.begin(), chunks.end());
    DeviceBuffer workspace(k::span_workspace_bytes(widest));
    constexpr std::size_t kStride = k::state_values * sizeof(float) + k::history * sizeof(B);
    Array<std::byte> kept(1);
    Array<B> q(n * Q), keys(n * K), v(n * V), b(n * heads * 3), decay(n * heads),
        gate(n * heads * value), out(n * heads * value), a(heads), dt(heads), norm(heads * value),
        hist(k::history), qc(4 * Q), kc(4 * K), vc(4 * V);
    Array<float> s(k::state_values);
    q.random();
    keys.random();
    v.random();
    b.random();
    decay.random();
    gate.random();
    a.random();
    dt.random();
    norm.random();
    hist.random();
    qc.random();
    kc.random();
    vc.random();
    s.random(.01f);
    Layer l{};
    l.q_conv  = qc.p();
    l.k_conv  = kc.p();
    l.v_conv  = vc.p();
    l.dt      = dt.p();
    l.a_log   = a.p();
    l.o_norm  = norm.p();
    int start = 0;
    for (int m : chunks) {
        k::Delta d{q.p() + start * Q,
                   keys.p() + start * K,
                   v.p() + start * V,
                   b.p() + start * heads * 3,
                   decay.p() + start * heads,
                   gate.p() + start * heads * value,
                   out.p() + start * heads * value};
        // The last narrow chunk also keeps the state after each of its tokens but the last.
        const bool keeps = m > 1 && m < k::span_tokens && start + m == n;
        if (keeps) { kept = Array<std::byte>(std::size_t(m - 1) * kStride); }
        k::delta(l, d, hist.p(), s.p(), workspace.p, m,
                 keeps ? k::Trail{kept.p(), kStride} : k::Trail{}, nullptr);
        start += m;
    }
    out.load();
    if (compare_decode) {
        // Replay the same raw projections, nonzero history and state through delta_kernel.
        // FP64 tolerances below allow small differences on either side of a BF16 midpoint.
        const auto wide_out = out.host;
        out.device.fill();
        const auto initial = s.host;
        s.load();
        const auto wide_state = s.host;
        s.host = initial;
        s.upload();
        for (auto* x : {&hist, &q, &keys, &v}) { x->upload(); }
        for (int t = 0; t < n; t += 64) {
            k::Delta d{q.p() + t * Q, keys.p() + t * K, v.p() + t * V,
                       b.p() + t * heads * 3, decay.p() + t * heads,
                       gate.p() + t * heads * value, out.p() + t * heads * value};
            static_assert(64 < k::span_tokens);
            k::delta(l, d, hist.p(), s.p(), workspace.p, std::min(64, n - t), {}, nullptr);
        }
        out.load();
        s.load();
        expect(std::memcmp(out.host.data(), wide_out.data(), out.device.bytes) == 0,
               "GDP wide/decode BF16 window outputs");
        expect(std::memcmp(s.host.data(), wide_state.data(), s.device.bytes) == 0,
               "GDP wide/decode FP32 window carry");
        return;
    }
    kept.load();
    const int kept_from = n - int(kept.host.size() / kStride) - 1; // token of the first kept state
    auto conv           = [&](Array<B>& x, Array<B>& w, int dim, int offset, int t, int c) {
        double z = 0;
        for (int j = 0; j < 4; ++j) {
            int at = t - 3 + j;
            z += double(w[4 * c + j]) *
                 double(at < 0 ? hist[offset + (at + 3) * dim + c] : x[at * dim + c]);
        }
        return rounded(z * sigmoid(z));
    };
    auto unit = [](double* x) {
        double l2 = std::sqrt(std::inner_product(x, x + key, x, 0.) + 1e-6);
        for (int i = 0; i < key; ++i) { x[i] /= l2; }
    };
    std::vector<double> state(s.host.begin(), s.host.end());
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < heads; ++h) {
            int th        = t * heads + h;
            double f      = std::exp(-std::exp(double(a[h])) *
                                     std::log1p(std::exp(double(decay[th]) + double(dt[h]))));
            double* block = state.data() + h * key * value;
            for (int j = 0; j < key * value; ++j) { block[j] *= f; }
            for (int r = 0; r < 3; ++r) {
                double kvec[key];
                int sub = h * 3 + r;
                for (int i = 0; i < key; ++i) {
                    kvec[i] = conv(keys, kc, K, 3 * Q, t, sub * key + i);
                }
                unit(kvec);
                for (int j = 0; j < value; ++j) {
                    double* row  = block + j * key;
                    double error = conv(v, vc, V, 3 * (Q + K), t, sub * value + j) -
                                   std::inner_product(row, row + key, kvec, 0.);
                    double update = error * sigmoid(b[3 * th + r]);
                    for (int i = 0; i < key; ++i) { row[i] += update * kvec[i]; }
                }
            }
            double qvec[key], z[value];
            for (int i = 0; i < key; ++i) { qvec[i] = conv(q, qc, Q, 0, t, h * key + i); }
            unit(qvec);
            for (int j = 0; j < value; ++j) {
                double dot = std::inner_product(qvec, qvec + key, block + j * key, 0.);
                double g   = gate[th * value + j];
                z[j]       = rounded(dot / std::sqrt(double(key))) * g * sigmoid(g);
            }
            double rms = std::sqrt(std::inner_product(z, z + value, z, 0.) / value + 1e-5);
            for (int j = 0; j < value; ++j) {
                close(out[th * value + j], z[j] / rms * float(norm[h * value + j]), .002,
                      "GDP gate", .005);
            }
        }
        if (kept.host.size() < kStride || t < kept_from || t + 1 == n) { continue; }
        const auto* at    = kept.host.data() + (t - kept_from) * kStride;
        const auto* after = reinterpret_cast<const float*>(at);
        for (int i = 0; i < k::state_values; ++i) { close(after[i], state[i], 2e-5, "GDP trail"); }
        const auto* rows = reinterpret_cast<const B*>(after + k::state_values);
        for (auto [x, dim] : {std::pair{&q, Q}, {&keys, K}, {&v, V}}) {
            const int offset = x == &q ? 0 : x == &keys ? 3 * Q : 3 * (Q + K);
            for (int i = 0; i < 3 * dim; ++i) {
                const int row = t - 2 + i / dim;
                expect(rows[offset + i] == (row < 0 ? hist[offset + (row + 3) * dim + i % dim]
                                                    : (*x)[row * dim + i % dim]),
                       "GDP trail history");
            }
        }
    }
    s.load();
    for (int i = 0; i < k::state_values; ++i) { close(s[i], state[i], 2e-5, "GDP state"); }
}

// A matrix's 12-bit form on the device. A few small values of each block lie below its base's range.
struct Coded {
    std::vector<std::uint16_t> words;
    std::unique_ptr<DeviceBuffer> device;

    explicit Coded(Array<B>& m) : words(m.host.size()) {
        for (std::size_t i = 0; i < m.host.size(); i += 256) {
            for (int j = 0, count = int(rng() % 5); j < count; ++j) {
                m.host[i + rng() % 256] = B(j % 3 ? (j % 2 ? 1e-9f : -3e-12f) : 0.f);
            }
        }
        m.upload();
        std::memcpy(words.data(), m.host.data(), words.size() * 2);
        const auto bytes = ninfer::test::encode_coded_bf16(words, 256);
        device           = std::make_unique<DeviceBuffer>(bytes.size());
        device->copy_from_host(bytes.data(), bytes.size());
    }
};

// A matrix as MXFP8 rows on the device: codes over all of E4M3 but NaN (zeros, subnormals and
// +-448 included) and exponents in [low, low + span); `m` takes their values, each exact in BF16.
struct Mxfp8 {
    std::unique_ptr<DeviceBuffer> device;
    std::size_t values = 0;

    Mxfp8(Array<B>& m, int low, int span) : values(m.host.size()) {
        std::vector<unsigned char> bytes(values + values / 32);
        for (std::size_t g = 0; g < values / 32; ++g) {
            const int e           = low + int(rng() % unsigned(span));
            bytes[values + g]     = static_cast<unsigned char>(e);
            for (std::size_t j = g * 32; j < g * 32 + 32; ++j) {
                auto c = static_cast<unsigned char>(rng() % 256);
                if ((c & 0x7f) == 0x7f) { c ^= 1; }
                bytes[j]       = c;
                const int E    = c >> 3 & 15, M = c & 7;
                const double v = (E ? (8 + M) * std::ldexp(1.0, E - 10) : M * std::ldexp(1.0, -9)) *
                                 (c & 0x80 ? -1 : 1);
                const auto f   = float(std::ldexp(v, e - 127));
                m.host[j]      = B(f);
                expect(float(m.host[j]) == f, "MXFP8 test value outside BF16");
            }
        }
        m.upload();
        device = std::make_unique<DeviceBuffer>(bytes.size());
        device->copy_from_host(bytes.data(), bytes.size());
    }

    Matrix matrix() const {
        const auto* p = static_cast<const unsigned char*>(device->p);
        return {p, false, std::int64_t(values), p + values};
    }
};

// MXFP8 rows as BF16 words, in two calls.
void decoded8(int rows, int cols) {
    Array<B> m(std::size_t(rows) * cols), out(std::size_t(rows) * cols);
    const Mxfp8 rows8(m, 96, 60);
    const int first = rows / 3;
    k::decode(rows8.matrix(), 0, first, cols, out.p(), nullptr);
    k::decode(rows8.matrix(), first, rows - first, cols, out.p() + std::size_t(first) * cols,
              nullptr);
    out.load();
    expect(std::memcmp(out.host.data(), m.host.data(), m.device.bytes) == 0,
           "decoded MXFP8 rows differ from their BF16 values");
}

// Rows of a coded matrix as the words a wide call's products read.
void decoded(int rows, int cols) {
    Array<B> m(std::size_t(rows) * cols), out(std::size_t(rows) * cols);
    m.random(.1f);
    const Coded coded(m);
    const int first = rows / 3;
    k::decode({coded.device->p, true}, 0, first, cols, out.p(), nullptr);
    k::decode({coded.device->p, true}, first, rows - first, cols,
              out.p() + std::size_t(first) * cols, nullptr);
    out.load();
    expect(std::memcmp(out.host.data(), m.host.data(), m.device.bytes) == 0,
           "decoded 12-bit rows differ from the BF16 words");
}

// Exact dyadic scales and inputs keep every partial sum representable in FP32.
// Generate each integer first, independently of the kernels' packed-word readers.
void mixed_rows(int cols, int bits) {
    constexpr int rows = 37;
    const int count = rows * cols;
    Array<unsigned char> codes(count * bits / 8);
    Array<unsigned short> scales(count / 32);
    Array<B> words(count), input(4 * cols);
    Array<float> output(4 * rows);
    std::mt19937 gen(42);
    for (int i = 0; i < count; ++i) {
        const unsigned code = gen() & ((1u << bits) - 1);
        const int value = bits == 6 ? int(code) - 31 : (code < 128 ? int(code) : int(code) - 256);
        const int shift = (i / 32) % 4;
        scales[i / 32] = (15 - shift) << 10;
        for (int j = 0; j < bits; ++j) {
            const int at = i * bits + j;
            codes[at / 8] |= ((code >> j) & 1) << (at % 8);
        }
        words[i] = B(float(value) / (1 << shift));
    }
    for (auto& x : input.host) { x = B(float(int(gen() % 9) - 4) / 8); }
    codes.upload();
    scales.upload();
    input.upload();
    const Matrix m{codes.p(), false, count, scales.p(), bits};
    k::decode(m, 0, 5, cols, words.p(), nullptr);
    k::decode(m, 5, rows - 5, cols, words.p() + 5 * cols, nullptr);
    const auto expected = words.host;
    words.load();
    expect(std::memcmp(expected.data(), words.host.data(), words.device.bytes) == 0,
           "mixed rows differ from decoded values");
    const k::Projection p{m, output.p(), rows, true};
    for (int n : {2, 3, 4}) {
        k::project(&p, 1, input.p(), cols, n, nullptr);
        output.load();
        for (int i = 0; i < n * rows; ++i) {
            double dot = 0;
            for (int j = 0; j < cols; ++j) {
                dot += double(expected[(i % rows) * cols + j]) * double(input[(i / rows) * cols + j]);
            }
            expect(double(output[i]) == dot, "mixed verification projection differs from FP64");
        }
    }
}

// BF16 rows as ggml Q8_0 blocks for --fast-prefill, byte for byte as ggml's reference rounds them
// (a zero block's scale is zero), against the codes the bridge's dequantizer reads back.
void q8_rows(int values) {
    Array<B> x(values);
    x.random(3.f);
    for (int i = 64; i < 96; ++i) { x[i] = B(0.f); }
    x[100] = B(-1e-30f);
    x.upload();
    Array<unsigned char> out(std::size_t(values) / 32 * 34);
    k::round_q8_0(x.p(), values, out.p(), nullptr);
    out.load();
    for (int b = 0; b < values / 32; ++b) {
        float most = 0;
        for (int j = 0; j < 32; ++j) { most = std::max(most, std::abs(float(x[b * 32 + j]))); }
        const float d = most / 127.F, inv = d != 0.F ? 1.F / d : 0.F;
        unsigned char want[34];
        const __half scale = __float2half_rn(d);
        std::memcpy(want, &scale, 2);
        for (int j = 0; j < 32; ++j) {
            want[2 + j] = static_cast<unsigned char>(
                static_cast<signed char>(std::round(float(x[b * 32 + j]) * inv)));
        }
        expect(std::memcmp(want, out.host.data() + std::size_t(b) * 34, 34) == 0,
               "Q8_0 block " + std::to_string(b) + " differs from ggml's rounding");
    }
}

// A few tokens' projections: matrices of several heights in one launch, every second one encoded
// (`form` 1: in 12 bits, 2: as MXFP8 rows), whose sums are those of their BF16 words bit for bit.
// With `tall` the third matrix has that many rows, for a grid of more blocks than the GPU has SMs.
void projections(int n, int cols, int form, int tall = 0) {
    const int rows[] = {40, 4, tall ? tall : 512, 33};
    Array<B> x(std::size_t(n) * cols);
    x.random();
    std::vector<std::unique_ptr<Array<B>>> weights, outs, plain;
    std::vector<Coded> coded;
    std::vector<Mxfp8> rows8;
    Array<float> wide(std::size_t(n) * rows[2]), wide_plain(std::size_t(n) * rows[2]);
    std::vector<k::Projection> list, words;
    for (int r : rows) {
        weights.push_back(std::make_unique<Array<B>>(std::size_t(r) * cols));
        outs.push_back(std::make_unique<Array<B>>(std::size_t(n) * r));
        plain.push_back(std::make_unique<Array<B>>(std::size_t(n) * r));
        weights.back()->random(.1f);
        const bool fp32 = list.size() == 2;
        Matrix matrix{weights.back()->p()};
        if (form == 1 && list.size() % 2 == 0) {
            coded.emplace_back(*weights.back());
            matrix = {coded.back().device->p, true};
        } else if (form == 2 && list.size() % 2 == 0) {
            rows8.emplace_back(*weights.back(), 112, 5);
            matrix = rows8.back().matrix();
        }
        list.push_back({matrix, fp32 ? static_cast<void*>(wide.p()) : outs.back()->p(), r, fp32});
        words.push_back({Matrix{weights.back()->p()},
                         fp32 ? static_cast<void*>(wide_plain.p()) : plain.back()->p(), r, fp32});
    }
    k::project(list.data(), int(list.size()), x.p(), cols, n, nullptr);
    if (form == 2 && n >= 2 && n <= 4) {
        k::project(&list[2], 1, x.p(), cols, n, nullptr);
    }
    k::project(words.data(), int(words.size()), x.p(), cols, n, nullptr);
    wide.load();
    wide_plain.load();
    expect(std::memcmp(wide.host.data(), wide_plain.host.data(), wide.device.bytes) == 0,
           "encoded FP32 projections differ from their words'");
    for (std::size_t i = 0; i < list.size(); ++i) {
        outs[i]->load();
        plain[i]->load();
        expect(std::memcmp(outs[i]->host.data(), plain[i]->host.data(), outs[i]->device.bytes) == 0,
               "encoded projections differ from their words'");
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < rows[i]; ++r) {
                double z = 0;
                for (int c = 0; c < cols; ++c) {
                    z += double((*weights[i])[r * cols + c]) * double(x[t * cols + c]);
                }
                const int at = t * rows[i] + r;
                close(list[i].fp32 ? double(wide[at]) : double((*outs[i])[at]), z, 1e-5,
                      "projection", list[i].fp32 ? 1e-5 : .005);
            }
        }
    }
}

// --dense-bits rows: quantized at load, decoded for wide calls, read in place by project().
void rows_quantized(int rows, int cols) {
    Array<B> m(std::size_t(rows) * cols), back(std::size_t(rows) * cols);
    m.random(.1f);
    for (int bits : {8, 6}) {
        DeviceBuffer packed(std::size_t(k::rows_bytes(bits, rows, cols)));
        k::quantize_rows(m.p(), rows, cols, bits, packed.p, nullptr);

        Matrix matrix;
        matrix.data   = packed.p;
        matrix.scales = static_cast<const std::byte*>(packed.p) +
                        k::rows_scale_offset(bits, rows, cols);
        matrix.bits   = bits;
        matrix.values = std::int64_t(rows) * cols;
        k::decode(matrix, 0, rows, cols, back.p(), nullptr);
        back.load();
        double worst = 0;
        for (std::size_t i = 0; i < m.host.size(); ++i) {
            worst = std::max(worst, std::abs(double(back[i]) - double(m[i])));
        }
        expect(worst <= (bits == 8 ? .004 : .02), "row-quantized decode drifts");
        const int n = 3;
        Array<B> x(std::size_t(n) * cols), out(std::size_t(n) * rows);
        x.random();
        const k::Projection one{matrix, out.p(), rows, false};
        k::project(&one, 1, x.p(), cols, n, nullptr);
        out.load();
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < rows; ++r) {
                double z = 0;
                for (int c = 0; c < cols; ++c) {
                    z += double(back[std::size_t(r) * cols + c]) *
                         double(x[std::size_t(t) * cols + c]);
                }
                // The projection's BF16 output rounds at ~2e-3 here; the decoded words
                // above are the tighter check.
                close(double(out[std::size_t(t) * rows + r]), z, 2e-2, "row projection", 1e-2);
            }
        }
    }
}

void routing() {
    Array<float> logits(2 * experts), bias(experts), w(2 * selected);
    Array<int> ids(2 * selected);
    for (int i = 0; i < experts; ++i) {
        logits[i] = float(i % 23 - 11) / 8;
        bias[i]   = i % 51 == 0 ? 1.f : 0.f;
    }
    logits.upload();
    bias.upload();
    k::route(logits.p(), bias.p(), ids.p(), w.p(), 2, nullptr);
    ids.load();
    w.load();
    for (int t = 0; t < 2; ++t) {
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        auto p = [&](int i) { return sigmoid(logits[t * experts + i]); };
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return p(a) + bias[a] > p(b) + bias[b]; });
        double sum = 0;
        for (int j = 0; j < selected; ++j) { sum += p(order[j]); }
        for (int j = 0; j < selected; ++j) {
            expect(ids[t * selected + j] == order[j], "router index");
            close(w[t * selected + j], 3.16 * p(order[j]) / sum, 2e-6, "router weight");
        }
    }
}

// One token runs the pair-at-a-time products, many tokens the ones grouped by expert.
// The CPU's products of every pair, of every backend this machine has, are the GPU's bit for bit.
void cpu_rows(Array<unsigned char>& up, Array<unsigned char>& down, Array<int>& ids, Array<B>& x,
              const Array<B>& rows) {
    constexpr int bytes = latent * width / 32 * 17;
    std::vector<int> used(ids.host);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    std::vector<std::vector<const std::byte*>> blobs;
    for (int e : used) {
        blobs.push_back({reinterpret_cast<const std::byte*>(&up.host[std::size_t(e) * bytes]),
                         reinterpret_cast<const std::byte*>(&down.host[std::size_t(e) * bytes])});
    }
    using Backend = ops::GgufCpuBackend;
    for (auto backend : {Backend::Scalar, Backend::Avx2, Backend::Avx512Vnni}) {
        if (!ops::gguf_cpu_backend_available(backend)) { continue; }
        for (unsigned threads : {1U, 5U}) {
            CpuSpinPool pool(threads, false);
            CpuExperts cpu(backend);
            std::vector<B> out(rows.host.size());
            const auto done = cpu.compute({0, used, blobs, ids.host,
                                           reinterpret_cast<const std::byte*>(x.host.data()),
                                           reinterpret_cast<std::byte*>(out.data()), &pool});
            expect(done.bytes == out.size() * sizeof(B), "CPU expert product bytes");
            expect(std::memcmp(out.data(), rows.host.data(), done.bytes) == 0,
                   std::string("CPU expert rows differ from the GPU's, ") +
                       ops::gguf_cpu_backend_name(backend));
        }
    }
}

// The wide product without BF16 tensor cores, past a tile of the weights or of the inputs: in
// FP32, or on FP16 tensor cores (`half`) with inputs beyond FP16's range.
void wide_products(int rows, int cols, int n, bool fp32, bool half = false) {
    Array<B> w(std::size_t(rows) * cols), x(std::size_t(n) * cols), y(std::size_t(n) * rows);
    Array<float> z(std::size_t(n) * rows);
    w.random();
    x.random();
    if (half) {
        for (int i = 0; i < 6; ++i) {
            x.host[rng() % x.host.size()] = B((i % 2 ? -1.f : 1.f) * float(1 << 18));
        }
        x.host[std::size_t(n - 1) * cols] = B(float(1 << 20));
        x.upload();
    }
    DeviceBuffer space(k::product_space * sizeof(float));
    cublasHandle_t blas = nullptr;
    expect(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "no cuBLAS handle");
    // Two bands of rows, as the products of a matrix decoded a band at a time.
    const int band = rows / 3;
    for (int first : {0, band}) {
        const int count = first ? rows - band : band;
        void* out = fp32 ? static_cast<void*>(z.p() + first) : static_cast<void*>(y.p() + first);
        if (half) {
            k::linear_fp16(w.p() + std::size_t(first) * cols, x.p(), out, rows, count, cols, n,
                           fp32, space.p, nullptr);
        } else {
            k::linear_fp32(w.p() + std::size_t(first) * cols, x.p(), out, rows, count, cols, n,
                           fp32, static_cast<float*>(space.p), blas, nullptr);
        }
    }
    y.load();
    z.load();
    cublasDestroy(blas);
    const auto check = [&](int t, int r) {
        double sum = 0, size = 0;
        for (int i = 0; i < cols; ++i) {
            const double v = double(float(w[r * cols + i])) * double(float(x[t * cols + i]));
            sum += v;
            size += std::abs(v);
        }
        const int at = t * rows + r;
        // FP16 keeps values below its normal range to 2^-25.
        const double tiny = half ? 6e-8 * cols : 0;
        close(fp32 ? z[at] : float(y[at]), fp32 ? sum : rounded(sum), 1e-6 * size + tiny,
              half ? "FP16 wide product" : "wide product", fp32 ? 0 : .008);
    };
    for (int i = 0; i < 400; ++i) { check(int(rng() % n), int(rng() % rows)); }
    for (int t : {0, n - 1}) {
        for (int r : {0, rows - 1}) { check(t, r); }
    }
}

// The routed experts of n tokens over the first `used` experts, from one bank or (`tabled`) through
// a table of expert pointers, as host and disk placements reach them (on Volta, the GGUF matrix
// kernel's FP16 products).
void products(int n, int used, bool tabled = false) {
    constexpr int bytes = latent * width / 32 * 17;
    const int pairs     = n * selected;
    // A tail past the last expert, as the banks keep: the GGUF decoder reads up to three bytes past
    // a row's last block.
    Array<unsigned char> up(std::size_t(used) * bytes + 64), down(std::size_t(used) * bytes + 64);
    Array<int> ids(pairs);
    Array<float> w(pairs);
    Array<B> x(n * latent), norm(latent), mid(pairs * width), y(pairs * latent), out(n * latent);
    for (auto* u : {&up, &down}) {
        for (std::size_t i = 0; i < u->host.size(); ++i) {
            u->host[i] = static_cast<unsigned char>(i % 17 ? rng() % 256 : 119 + rng() % 3);
        }
        u->upload();
    }
    for (int t = 0; t < n; ++t) { // the first experts take more pairs than the last
        for (int j = 0, e = 0; j < selected; ++j, ++e) {
            const int spare = used - selected - (e - j);
            if (spare > 0 && rng() % 4 == 0) { ++e; }
            ids[t * selected + j] = e;
        }
    }
    x.random();
    norm.random();
    ids.upload();
    w.random();
    Layer layer{};
    layer.w1          = up.p();
    layer.w2          = down.p();
    layer.latent_norm = norm.p();
    DeviceBuffer workspace(k::expert_workspace_bytes(n));
    Array<const void*> table(4 * experts);
    if (tabled) {
        for (int e = 0; e < used; ++e) {
            table[e]               = up.p() + std::size_t(e) * bytes;
            table[3 * experts + e] = down.p() + std::size_t(e) * bytes;
        }
        table.upload();
    }
    k::moe(layer, tabled ? table.p() : nullptr, ids.p(), w.p(), x.p(), mid.p(), y.p(), out.p(),
           workspace.p, n, nullptr);
    mid.load();
    y.load();
    out.load();
    if (tabled) {
        // Expert parallelism: two devices' shares of the experts, each through a table of its own
        // experts that its local IDs number, give the rows of the whole table bit for bit.
        const int half = used / 2;
        Array<int> local(pairs);
        Array<B> held(pairs * latent), other(pairs * latent);
        for (const auto [first, last] : {std::pair{0, half}, std::pair{half, used}}) {
            Array<const void*> share(4 * (last - first));
            for (int e = first; e < last; ++e) {
                share[e - first]                     = table[e];
                share[3 * (last - first) + e - first] = table[3 * experts + e];
            }
            share.upload();
            ops::gguf::moe_local_experts(ids.p(), pairs, first, last, local.p(), nullptr);
            k::expert_products(layer, share.p(), last - first, local.p(), x.p(), mid.p(),
                               first ? other.p() : held.p(), workspace.p, n, nullptr);
        }
        k::gather_rows(other.p(), held.p(), ids.p(), half, used, n, nullptr);
        held.load();
        expect(std::memcmp(held.host.data(), y.host.data(), held.host.size() * sizeof(B)) == 0,
               "expert-parallel rows differ from one table's");
    }
    const double mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    auto dot = [&](Array<unsigned char>& a, int expert, int row, int cols, const B* input,
                   double* size = nullptr) {
        double z = 0;
        for (int i = 0; i < cols; ++i) {
            auto* p  = a.host.data() + std::size_t(expert) * bytes + 17 * ((row * cols + i) / 32);
            int code = (p[1 + i % 16] >> (i % 32 >= 16 ? 4 : 0)) & 15;
            const double term = std::ldexp(mag[code % 8], int(p[0]) - 127) * double(input[i]);
            z += code >= 8 ? -term : term;
            if (size) { *size += std::abs(term); }
        }
        return z;
    };
    // The release's activation of an up product s (vLLM's clamped_relu2): s rounded to BF16, the
    // clamp 16 tanh(s / 16) rounded to BF16, its square rounded. FP32 sums within `slack` of s, and
    // FP32's tanh within 1e-6 of the exact one, bound the value: an exact one away from rounding
    // midpoints.
    auto activated = [](double s, double slack, double side) {
        const double t = 16 * std::tanh(std::max(0., rounded(s + side * slack)) / 16);
        const double c = rounded(t * (1 + side * 1e-6));
        return rounded(c * c);
    };
    if (n * selected < k::grouped_pairs) { cpu_rows(up, down, ids, x, y); }
    // Many pairs: a few rows of each, the down products from the stored up products.
    const int stride = n == 1 ? 1 : 61;
    for (int p = 0; p < pairs; ++p) {
        for (int i = p % stride; i < width; i += stride) {
            double size    = 0;
            const double s = dot(up, ids[p], i, latent, &x[p / selected * latent], &size);
            const double v = float(mid[p * width + i]);
            if (!(v >= activated(s, 1e-5 * size, -1) && v <= activated(s, 1e-5 * size, 1))) {
                close(v, activated(s, 0, 0), 0, "expert up");
            }
        }
        for (int i = p % stride; i < latent; i += stride) {
            close(y[p * latent + i], rounded(dot(down, ids[p], i, width, &mid[p * width])), 1e-4,
                  "expert down", .008);
        }
    }
    for (int t = 0; t < n; ++t) {
        std::vector<double> sum(latent);
        for (int j = 0; j < selected; ++j) {
            for (int i = 0; i < latent; ++i) {
                sum[i] += double(y[(t * selected + j) * latent + i]) * w[t * selected + j];
            }
        }
        double rms =
            std::sqrt(std::inner_product(sum.begin(), sum.end(), sum.begin(), 0.) / latent + 1e-5);
        for (int i = 0; i < latent; ++i) {
            close(out[t * latent + i], sum[i] / rms * float(norm[i]), .002, "latent RMS", .01);
        }
    }
}

// The power of two at or above a 128's largest magnitude over 448, in FP32; 0 for zeros.
float fp8_power(const float* x) {
    float most = 0;
    for (int i = 0; i < 128; ++i) { most = std::max(most, std::abs(x[i])); }
    const float q = most / 448.f;
    std::uint32_t bits;
    std::memcpy(&bits, &q, 4);
    bits = (bits + 0x7fffffU) & 0x7f800000U;
    float s;
    std::memcpy(&s, &bits, 4);
    return s;
}

// Each 128 rounded to E4M3 times its power of two, as BF16 values.
void round_fp8(float* x, int count) {
    for (int j = 0; j < count; j += 128) {
        const double s = fp8_power(x + j);
        for (int i = 0; i < 128; ++i) {
            if (!s) {
                x[j + i] = 0.f;
                continue;
            }
            const double z    = std::min(448., std::abs(double(x[j + i])) / s);
            int e;
            std::frexp(z, &e); // z in [2^(e - 1), 2^e)
            const double step = std::exp2(std::max(-9, e - 4));
            x[j + i] = float(B(float(std::copysign(std::nearbyint(z / step) * step * s, x[j + i]))));
        }
    }
}

// The E4M3 code of z, which E4M3 represents exactly.
unsigned char e4m3(double z) {
    const unsigned char sign = std::signbit(z) ? 0x80 : 0;
    z                        = std::abs(z);
    if (z < 0x1p-6) { return sign | static_cast<unsigned char>(z * 512); }
    const int e = int(std::floor(std::log2(z)));
    return sign | static_cast<unsigned char>((e + 7) << 3 | int((z / std::exp2(e) - 1) * 8));
}

// A target layer's cache row (kernels.h fp8_row) of 640 values rounded (x) from `raw`, whose 128s
// set the powers of two.
void fp8_row(const float* raw, const float* x, unsigned char* row) {
    std::fill_n(row, k::fp8_row, 0);
    for (int part = 0; part < 5; ++part) {
        const float s = fp8_power(raw + 128 * part);
        std::uint32_t bits;
        std::memcpy(&bits, &s, 4);
        row[640 + part] = static_cast<unsigned char>(bits >> 23);
        for (int i = 0; s && i < 128; ++i) { row[128 * part + i] = e4m3(x[128 * part + i] / s); }
    }
}

// The DSA selection of each token's 2048 positions and the MQA over them in FP64, from the values
// the cache holds (`cached`, cache_width a position) and the rounded index queries.
void check_attention(const std::vector<float>& cached, const std::vector<float>& query,
                     const std::vector<double>& q, Array<B>& iw, Array<int>& top, Array<B>& y,
                     int base, int n, double abs, double rel) {
    constexpr int C = k::cache_width;
    for (int t = 0; t < n; ++t) {
        int p = base + t;
        std::vector<int> order(p + 1);
        std::iota(order.begin(), order.end(), 0);
        if (p >= index_top) {
            std::vector<double> score(p + 1);
            for (int i = 0; i <= p; ++i) {
                for (int h = 0; h < 4; ++h) {
                    double dot = 0;
                    for (int j = 0; j < 128; ++j) {
                        dot += double(query[(t * 4 + h) * 128 + j]) *
                               double(cached[std::size_t(i) * C + 512 + j]);
                    }
                    score[i] += std::max(0., dot) * float(iw[t * 4 + h]);
                }
            }
            std::stable_sort(order.begin(), order.end(),
                             [&](int i, int j) { return score[i] > score[j]; });
            // Scores that FP32 cannot tell apart may trade places at the bound.
            const double bound = score[order[index_top - 1]];
            std::vector<int> actual(&top[t * index_top], &top[t * index_top] + index_top);
            expect(std::adjacent_find(actual.begin(), actual.end(), std::greater_equal<>()) ==
                           actual.end() &&
                       actual.front() >= 0 && actual.back() <= p,
                   "DSA order at row " + std::to_string(t));
            order.resize(index_top);
            std::sort(order.begin(), order.end());
            std::vector<int> differ;
            std::set_symmetric_difference(order.begin(), order.end(), actual.begin(), actual.end(),
                                          std::back_inserter(differ));
            for (int i : differ) {
                close(score[i], bound, 2e-5, ("DSA top 2048 at row " + std::to_string(t)).c_str());
            }
            expect(t != 1 || differ.empty(), "DSA ties keep the earliest positions");
            order = actual;
        }
        for (int h = 0; h < 16; ++h) {
            double z[256] = {}, sum = 0;
            for (int i : order) {
                double dot = 0;
                for (int j = 0; j < 256; ++j) {
                    dot += double(q[(16 * t + h) * 256 + j]) *
                           double(cached[std::size_t(i) * C + j]);
                }
                double weight = std::exp(dot / 16);
                sum += weight;
                for (int j = 0; j < 256; ++j) {
                    z[j] += weight * double(cached[std::size_t(i) * C + 256 + j]);
                }
            }
            for (int j = 0; j < 256; ++j) {
                close(y[(16 * t + h) * 256 + j], z[j] / sum, abs, "MQA", rel);
            }
        }
    }
}

// `fp8`: a target layer's E4M3 rows, else BF16 rows: a target layer's under --kv-dtype bf16
// (`round_kv`), whose keys and values are rounded to E4M3, or the MTP layer's, whose are not.
void attention(int base, int n, bool fp8, bool round_kv) {
    constexpr int C = k::cache_width;
    const int end = base + n, rows = n < 16 ? n : 32, row = fp8 ? k::fp8_row : k::bf16_row;
    Array<int> pos(1), top(n * index_top);
    Array<unsigned> scores(std::size_t(rows) * k::index_stride(end));
    Array<float> parts(std::size_t(n) * k::attention_parts);
    Array<unsigned char> cache(std::size_t(end) * row);
    Array<B> q(n * 4096), keys(n * 256), v(n * 256), iq(n * 512), ik(n * 128), iw(n * 4),
        y(n * 4096);
    pos[0] = base;
    pos.upload();
    q.random(.25f);
    keys.random();
    v.random();
    iq.random();
    ik.random();
    iw.random();
    // A zero 128, magnitudes below E4M3's normal range, and one that rounds to zero.
    for (int i = 128; i < 256; ++i) { keys[i] = B(0.f); }
    v[3] = B(3e-5f), v[4] = B(-1e-5f), v[5] = B(-1e-7f);
    keys.upload();
    v.upload();
    for (int i = 0; n > 1 && i < 4; ++i) { iw[4 + i] = B(0.f); }
    iw.upload();
    // The values each position holds: earlier positions random, rounded as their layer stores them.
    std::vector<float> cached(std::size_t(end) * C);
    for (int p = 0; p < base; ++p) {
        float* x = &cached[std::size_t(p) * C];
        for (int i = 0; i < C; ++i) {
            x[i] = float(B(std::uniform_real_distribution<float>(-1.f, 1.f)(rng)));
        }
        if (p % 97 == 5) { std::fill_n(x + 512, 128, 0.f); }
        const std::vector<float> raw(x, x + C);
        round_fp8(round_kv ? x : x + 512, round_kv ? C : 128);
        if (fp8) {
            fp8_row(raw.data(), x, &cache[std::size_t(p) * row]);
        } else {
            for (int i = 0; i < C; ++i) {
                const B b(x[i]);
                std::memcpy(&cache[std::size_t(p) * row + 2 * i], &b, 2);
            }
        }
    }
    cache.upload();
    k::Attention a{q.p(), keys.p(), v.p(), iq.p(), ik.p(), iw.p(), y.p(), scores.p(), top.p()};
    a.form     = fp8 ? KvForm::Exact : KvForm::Bf16;
    a.round_kv = round_kv;
    k::attend(a, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
    top.load();
    y.load();
    cache.load();
    std::vector<float> query(iq.host.begin(), iq.host.end());
    round_fp8(query.data(), int(query.size()));
    for (int t = 0; t < n; ++t) {
        float* x = &cached[std::size_t(base + t) * C];
        for (int i = 0; i < 256; ++i) { x[i] = float(keys[t * 256 + i]); }
        for (int i = 0; i < 256; ++i) { x[256 + i] = float(v[t * 256 + i]); }
        for (int i = 0; i < 128; ++i) { x[512 + i] = float(ik[t * 128 + i]); }
        const std::vector<float> raw(x, x + C);
        round_fp8(round_kv ? x : x + 512, round_kv ? C : 128);
        std::vector<unsigned char> expected(row);
        if (fp8) {
            fp8_row(raw.data(), x, expected.data());
        } else {
            for (int i = 0; i < C; ++i) {
                const B b(x[i]);
                std::memcpy(&expected[2 * i], &b, 2);
            }
        }
        expect(std::equal(expected.begin(), expected.end(),
                          &cache[std::size_t(base + t) * row]),
               std::string(fp8 ? "E4M3" : round_kv ? "rounded BF16" : "BF16") + " cache row of token " +
                   std::to_string(t));
    }
    check_attention(cached, query, std::vector<double>(q.host.begin(), q.host.end()), iw, top, y,
                    base, n, 2e-6, .004);
}

double half_at(const unsigned char* scales, int group) {
    std::uint16_t bits;
    std::memcpy(&bits, scales + 2 * group, 2);
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

// An E4M3 code's value.
double e4m3_value(unsigned char code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const double magnitude =
        e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return code & 0x80 ? -magnitude : magnitude;
}

// Value d of 256 values of coding c (kv_rows.h) from their codes and scales, decoded as each
// coding specifies.
double coded_value(Coding c, const unsigned char* codes, const unsigned char* scales, int d) {
    const int nibble = d % 2 ? codes[d / 2] >> 4 : codes[d / 2] & 15;
    switch (c) {
    case Coding::Exact: return e4m3_value(codes[d]) * std::ldexp(1.0, int(scales[d / 128]) - 127);
    case Coding::Int8G64: return double(std::int8_t(codes[d])) * half_at(scales, d / 64);
    case Coding::Int4G32: return double((nibble ^ 8) - 8) * half_at(scales, d / 32);
    case Coding::Int4E8: return double((nibble ^ 8) - 8) * half_at(scales, d / 64);
    case Coding::Lloyd4:
        return double(test::lloyd4_code(std::uint8_t(nibble))) * half_at(scales, d / 64);
    case Coding::Nvfp4G16: {
        static constexpr double e2m1[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        return (nibble & 8 ? -1 : 1) * e2m1[nibble & 7] * e4m3_value(scales[d / 16]);
    }
    case Coding::RootE8: {
        const test::e8_root::Code code{codes[2 * (d / 8)], codes[2 * (d / 8) + 1]};
        return double(test::e8_root::decode(code)[d % 8]) * half_at(scales, d / 64);
    }
    }
    return 0;
}

// x = H x / 16 for each 128: the keys of an rk row, which stores H k / 8.
void unrotate(std::vector<double>& x) {
    for (int b = 0; b < int(x.size()); b += 128) {
        for (int span = 1; span < 128; span *= 2) {
            for (int i = b; i < b + 128; i += 2 * span) {
                for (int j = i; j < i + span; ++j) {
                    const double u = x[j], w = x[j + span];
                    x[j] = u + w, x[j + span] = u - w;
                }
            }
        }
        for (int i = b; i < b + 128; ++i) { x[i] /= 16; }
    }
}

// The RMS of the errors over the RMS of the reference.
struct RowError {
    double num = 0, den = 0;
    void add(double got, double want) {
        num += (got - want) * (got - want);
        den += want * want;
    }
    [[nodiscard]] double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

// A target layer's coded rows (kv_rows.h): the earlier positions' rows stored by draft_cache, the
// call's by attend. Decoded on the host, each row's keys and values stay within the coding's
// bounds of the E4M3-rounded originals, its index keys are their exact E4M3 codes, and the
// attention over the decoded values matches the FP64 oracle.
void coded_attention(KvForm form, const char* name, int base, int n, double key_bound,
                     double value_bound) {
    constexpr int C        = k::cache_width;
    const RowLayout layout = row_layout(form);
    const int end = base + n, rows = n < 16 ? n : 32;
    Array<int> pos(1), first(1), top(n * index_top);
    Array<unsigned> scores(std::size_t(rows) * k::index_stride(end));
    Array<float> parts(std::size_t(n) * k::attention_parts);
    Array<unsigned char> cache(std::size_t(end) * layout.bytes);
    Array<B> q(n * 4096), iq(n * 512), iw(n * 4), y(n * 4096), keys(std::size_t(end) * 256),
        v(std::size_t(end) * 256), ik(std::size_t(end) * 128);
    q.random(.25f);
    iq.random();
    iw.random();
    keys.random();
    v.random();
    ik.random();
    // A zero 128, magnitudes below E4M3's normal range, a zero index 128.
    for (int i = 128; n > 1 && i < 256; ++i) { keys[(base + 1) * 256 + i] = B(0.f); }
    v[3] = B(3e-5f), v[4] = B(-1e-5f), v[5] = B(-1e-7f);
    for (int i = 0; i < 128; ++i) { ik[5 * 128 + i] = B(0.f); }
    keys.upload();
    v.upload();
    ik.upload();
    first[0] = 1;
    first.upload();
    k::Attention early{};
    early.k = keys.p(), early.v = v.p(), early.idx_k = ik.p(), early.form = form;
    k::draft_cache(early, cache.p(), first.p(), base, nullptr);
    pos[0] = base;
    pos.upload();
    k::Attention a{q.p(),
                   keys.p() + std::size_t(base) * 256,
                   v.p() + std::size_t(base) * 256,
                   iq.p(),
                   ik.p() + std::size_t(base) * 128,
                   iw.p(),
                   y.p(),
                   scores.p(),
                   top.p()};
    a.form = form;
    k::attend(a, cache.p(), pos.p(), end, rows, parts.p(), n, nullptr);
    top.load();
    y.load();
    cache.load();
    // The tensor-core kernel rounds the values it decodes, turned keys and turned query to BF16.
    const auto tier  = ninfer::ops::current_device_tier();
    const bool tiles =
        tier == ninfer::ops::DeviceTier::Ampere || tier == ninfer::ops::DeviceTier::Blackwell;
    const auto read  = [&](std::vector<double>& x) {
        if (tiles) {
            for (double& z : x) { z = double(float(B(float(z)))); }
        }
    };
    std::vector<float> cached(std::size_t(end) * C);
    RowError ek, ev;
    for (int p = 0; p < end; ++p) {
        std::vector<float> x(C);
        for (int i = 0; i < 256; ++i) { x[i] = float(keys[p * 256 + i]); }
        for (int i = 0; i < 256; ++i) { x[256 + i] = float(v[p * 256 + i]); }
        for (int i = 0; i < 128; ++i) { x[512 + i] = float(ik[p * 128 + i]); }
        const float s = fp8_power(&x[512]); // of the values before rounding, as the release's rule
        round_fp8(x.data(), C);
        unsigned char* row = &cache[std::size_t(p) * layout.bytes];
        std::vector<double> kd(256), vd(256);
        for (int d = 0; d < 256; ++d) {
            kd[d] = coded_value(key_coding(form), row, row + layout.key_scales, d);
            vd[d] = coded_value(value_coding(form), row + layout.values,
                                row + layout.value_scales, d);
        }
        std::vector<double> kr = kd, vr = vd; // as the attention reads them
        read(kr);
        read(vr);
        if (rotated(form)) { unrotate(kd), unrotate(kr); }
        float* to = &cached[std::size_t(p) * C];
        for (int d = 0; d < 256; ++d) {
            ek.add(kd[d], x[d]);
            ev.add(vd[d], x[256 + d]);
            to[d] = float(kr[d]), to[256 + d] = float(vr[d]);
        }
        std::uint32_t bits;
        std::memcpy(&bits, &s, 4);
        std::string why;
        if (row[layout.index_scale] != static_cast<unsigned char>(bits >> 23)) {
            why = "exponent " + std::to_string(row[layout.index_scale]) + " against " +
                  std::to_string(bits >> 23);
        }
        for (int i = 0; i < 128; ++i) {
            const unsigned char want = s ? e4m3(x[512 + i] / s) : 0;
            if (why.empty() && row[layout.index + i] != want) {
                why = "code " + std::to_string(i) + " " + std::to_string(row[layout.index + i]) +
                      " against " + std::to_string(want) + " for " +
                      std::to_string(float(ik[p * 128 + i]));
            }
            to[512 + i] = x[512 + i];
        }
        for (int i = layout.index_scale + 1; i < layout.bytes; ++i) {
            if (why.empty() && row[i]) { why = "pad byte " + std::to_string(i); }
        }
        expect(why.empty(), std::string(name) + " index keys of position " + std::to_string(p) +
                                ": " + why);
    }
    std::cout << name << " rows: keys " << ek.rel() << ", values " << ev.rel() << " RMS error\n";
    expect(ek.rel() < key_bound && ev.rel() < value_bound,
           std::string(name) + " rows: keys " + std::to_string(ek.rel()) + ", values " +
               std::to_string(ev.rel()));
    std::vector<float> query(iq.host.begin(), iq.host.end());
    round_fp8(query.data(), int(query.size()));
    // Each 128 of the query turns by H / 16 (unrotate) for the rk rows, which store H k / 8: it
    // attends as H / 8 of that, the query itself unless the kernel rounded it.
    std::vector<double> turned(q.host.begin(), q.host.end());
    if (rotated(form) && tiles) {
        unrotate(turned);
        read(turned);
        unrotate(turned);
        for (double& z : turned) { z *= 2; }
    }
    check_attention(cached, query, turned, iw, top, y, base, n, 1e-4, .01);
}

void draft() {
    // At a chunk boundary the first pair uses the preceding target's final row.
    constexpr int n = 3;
    Array<B> table(n * hidden), h(n * hidden), prior(hidden), we(hidden), wh(hidden),
        paired(2 * n * hidden), sum(n * hidden), out(n * hidden);
    Array<int> ids(n);
    table.random();
    h.random();
    prior.random();
    we.random();
    wh.random();
    ids.host = {2, 0, 1};
    ids.upload();
    k::draft_input(ids.p(), table.p(), prior.p(), h.p(), we.p(), wh.p(), paired.p(), n, nullptr);
    k::residual_norm(h.p(), table.p(), table.p(), wh.p(), sum.p(), out.p(), n, nullptr);
    out.load();
    sum.load();
    paired.load();
    for (int t = 0; t < n; ++t) {
        for (int part = 0; part < 3; ++part) {
            double sq = 0;
            std::vector<double> x(hidden);
            for (int i = 0; i < hidden; ++i) {
                int j = t * hidden + i;
                x[i]  = part == 0   ? double(table[ids[t] * hidden + i])
                        : part == 1 ? double(t ? h[j - hidden] : prior[i])
                                    : double(h[j]) + 2 * double(table[j]);
                sq += x[i] * x[i];
                if (part == 2) { close(sum[j], rounded(x[i]), 0, "MTP residual"); }
            }
            double inv = 1 / std::sqrt(sq / hidden + 1e-5);
            for (int i = 0; i < hidden; ++i) {
                double actual = part == 2 ? double(out[t * hidden + i])
                                          : double(paired[(2 * t + part) * hidden + i]);
                close(actual, x[i] * inv * float(part == 0 ? we[i] : wh[i]), 1e-6, "MTP pair",
                      .004);
            }
        }
    }
}

void pixtral() {
    constexpr int w = 6, n = 4 * w, h = 2048;
    Array<B> x(n * h), update(n * h), norm(h), normalized(n * h), merged(n * h);
    Array<B> q(n * h), kvec(n * h), gate(n * h), up(n * h);
    x.random();
    update.random();
    norm.random();
    q.random();
    kvec.random();
    gate.random();
    up.random();
    k::vision_norm(x.p(), update.p(), norm.p(), normalized.p(), n, nullptr);
    k::vision_merge(normalized.p(), merged.p(), n, w, nullptr);
    k::vision_rope(q.p(), kvec.p(), n, w, nullptr);
    k::vision_activation(gate.p(), up.p(), n * h, nullptr);
    k::vision_activation(up.p(), nullptr, n * h, nullptr);
    auto q0 = q.host, k0 = kvec.host, gate0 = gate.host, up0 = up.host;
    q.load();
    kvec.load();
    merged.load();
    gate.load();
    up.load();
    for (int t = 0; t < n; ++t) {
        double sq = 0;
        for (int c = 0; c < h; ++c) {
            int j    = t * h + c;
            double z = rounded(double(x[j]) + double(update[j]));
            sq += z * z;
        }
        for (int c = 0; c < h; ++c) {
            int j     = t * h + c;
            double z  = rounded(double(x[j]) + double(update[j]));
            int cell  = (t / w / 2) * (w / 2) + (t % w) / 2;
            int pixel = (t / w % 2) * 2 + t % 2;
            close(merged[(cell * h + c) * 4 + pixel], z * float(norm[c]) / std::sqrt(sq / h + 1e-5),
                  1e-6, "patch merge", .004);
            double f = gate0[j], g = up0[j];
            close(gate[j], f * sigmoid(f) * g, 1e-6, "SwiGLU", .004);
            close(up[j],
                  .5 * g *
                      (1 + std::tanh(std::sqrt(2 / std::acos(-1.)) * (g + .044715 * g * g * g))),
                  1e-6, "GELU", .004);
            if (c % 2) { continue; }
            int pair     = (c % 128) / 2;
            int freq     = (pair % 32) * 2 + int(pair >= 32);
            double angle = double(pair < 32 ? t / w : t % w) / std::pow(10000., freq / 64.);
            auto rotate  = [&](auto& original, auto& actual) {
                double a = original[j], b = original[j + 1];
                close(actual[j], a * std::cos(angle) - b * std::sin(angle), 1e-6, "vision cosine",
                       .004);
                close(actual[j + 1], b * std::cos(angle) + a * std::sin(angle), 1e-6, "vision sine",
                       .004);
            };
            rotate(q0, q);
            rotate(k0, kvec);
        }
    }
}

} // namespace

std::string fp8_rows_mismatch(); // test_fp8_rows.cu

int main() {
    int devices = 0;
    auto err    = cudaGetDeviceCount(&devices);
    if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        wide(1, true);
        wide(5, true);
        wide(3, false);
        recurrent({3, 2});
        recurrent({130, 5, 97});
        for (int n : {1, 2, 3, 7}) {
            for (int form : {0, 1, 2}) { projections(n, n == 3 ? 768 : 3072, form); }
        }
        int sms = 0;
        expect(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess,
               "no SM count");
        for (int form : {0, 1, 2}) { projections(3, 3072, form, 32 * sms + 64); }
        decoded(1001, 3072);
        decoded(64, 12288);
        decoded8(1001, 3072);
        decoded8(64, 12288);
        q8_rows(4096 * 33);
        for (int bits : {6, 8}) {
            mixed_rows(768, bits);
            mixed_rows(3072, bits);
        }
        rows_quantized(33, 3072);
        rows_quantized(64, 768);
        wide_products(1400, 3072, 9, true);
        wide_products(3001, 3072, 70, false);
        wide_products(350, 12288, 700, false);
        wide_products(1152, 588, 130, false);
        if (k::fp16_products()) {
            wide_products(1400, 3072, 9, true, true);
            wide_products(3001, 3072, 70, false, true);
            wide_products(350, 12288, 700, false, true);
            wide_products(1152, 588, 130, false, true);
            wide_products(5500, 3072, 2048, false, true);
            wide_products(700, 12288, 1500, true, true);
        }
        routing();
        products(1, selected);
        products(6, 14);
        products(190, 14);
        products(6, 14, true);
        products(190, 14, true);
        products(2048, 40, true);
        if (const std::string why = fp8_rows_mismatch(); !why.empty()) {
            throw std::runtime_error(why);
        }
        const std::pair<bool, bool> rows[] = {{true, true}, {false, true}, {false, false}};
        for (const auto [fp8, round_kv] : rows) {
            attention(100, 2, fp8, round_kv); // pieces past the positions stay empty
            attention(index_top + 500, 1, fp8, round_kv);
            attention(30000, 3, fp8, round_kv);
            attention(index_top - 1, 5, fp8, round_kv);
            attention(index_top - 20, 41, fp8, round_kv);
            attention(6000, 17, fp8, round_kv);
            attention(21003, 34, fp8, round_kv);
        }
        for (const auto& [form, name, key_bound, value_bound] :
             {std::tuple{KvForm::K8v4, "k8v4", 1e-9, .12},
              std::tuple{KvForm::Nvfp4, "nvfp4", .12, .12},
              std::tuple{KvForm::Rk8v4, "rk8v4", 8e-3, .12},
              std::tuple{KvForm::Rk4v4, "rk4v4", .13, .12},
              std::tuple{KvForm::Rk4v4E8, "rk4v4-e8", .2, .12},
              std::tuple{KvForm::Rk2v4E8, "rk2v4-e8", .57, .12}}) {
            coded_attention(form, name, 100, 2, key_bound, value_bound);
            coded_attention(form, name, index_top + 500, 1, key_bound, value_bound);
            coded_attention(form, name, index_top - 1, 5, key_bound, value_bound);
            coded_attention(form, name, 6000, 17, key_bound, value_bound);
        }
        draft();
        pixtral();
        // Each 4096-token scoring window feeds all but the final token, 256 rows at a time.
        std::vector<int> chunks(16, 256);
        chunks.back() = 255;
        recurrent(chunks, true);
        std::cout << "Mistral 5 wide residual, GDP, MoE, DSA, MTP and Pixtral passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
