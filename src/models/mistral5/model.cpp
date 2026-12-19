#include "models/mistral5/model.h"
#include "artifact/views.h"
#include "core/device_launch.h"
#include "core/weight_view.h"
#include "models/expert_pinning.h"
#include "models/mistral5/kernels.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string_view>
#include <cstdio>
#include <type_traits>
#include <utility>
#if defined(__linux__)
#include <malloc.h>
#endif

namespace {

// BF16 bits to FP32.
[[nodiscard]] float bf16_float(std::uint16_t bits) {
    const std::uint32_t wide = std::uint32_t(bits) << 16;
    float out;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

// FP32 to FP16 bits, round to nearest even. Quantization scales are small positive values far
// from the overflow and underflow edges, where this stays exact to <0.1%.
[[nodiscard]] std::uint16_t float_half(float value) {
    std::uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const std::uint32_t sign = (x & 0x80000000U) >> 16;
    int exponent             = int((x >> 23) & 0xffU) - 127 + 15;
    std::uint32_t mantissa   = x & 0x7fffffU;
    if (exponent >= 31) { return static_cast<std::uint16_t>(sign | 0x7c00U); }
    if (exponent <= 0) {
        if (exponent < -10) { return static_cast<std::uint16_t>(sign); }
        mantissa |= 0x800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exponent);
        const std::uint32_t add = ((1U << (shift - 1)) - 1U) + ((mantissa >> shift) & 1U);
        return static_cast<std::uint16_t>(sign | ((mantissa + add) >> shift));
    }
    const std::uint32_t add = 0xfffU + ((mantissa >> 13) & 1U);
    return static_cast<std::uint16_t>(sign | (std::uint32_t(exponent) << 10) +
                                       ((mantissa + add) >> 13));
}

// A 12-bit block (QType::BF16_C12_G256) of 256 values in 400 bytes to its BF16 words, exactly
// (the layout in core/qtype.h; the device decoder is ops/hyper_connection/coded_bf16.cuh).
void decode_c12_block(const std::byte* block, std::uint16_t* out) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(block);
    std::uint32_t tail[4];
    std::memcpy(tail, bytes + 384, 16);
    const unsigned base = tail[0] & 0xffU;
    for (int i = 0; i < 256; ++i) {
        const unsigned code_byte = bytes[256 + (i / 8) * 4 + (i % 8) % 4];
        const unsigned nibble    = (i % 8) < 4 ? code_byte & 0xfU : code_byte >> 4;
        const unsigned high      = (base + (nibble & 7U)) | ((nibble & 8U) << 4);
        out[i]                   = static_cast<std::uint16_t>((high << 8) | bytes[i]);
    }
    const int fixes = int((tail[0] >> 8) & 0xffU);
    for (int k = 0; k < fixes; ++k) {
        const unsigned word   = tail[(k + 1) >> 1];
        const unsigned record = (word >> (16 * ((k + 1) & 1))) & 0xffffU;
        const int index       = int(record & 511U);
        if (index < 256) {
            out[index] = static_cast<std::uint16_t>((out[index] & 0x80ffU) | ((record >> 9) << 8));
        }
    }
}

// Decode a RowSplit QType::MXFP8 tensor (codes followed by UE8M0 scales at scale_offset) to its
// exact BF16 words on the host, for --dense-bits requantization at load.
void decode_mxfp8_rows(const std::byte* bytes, std::size_t scale_offset, std::int64_t rows,
                       int cols, std::uint16_t* out) {
    // Precompute E4M3 codes scaled by 2^-8 so multiplying by 2^(e - 127 + 8) stays normal even for e=0.
    static const auto lut = [] {
        std::array<float, 256> t{};
        for (int c = 0; c < 256; ++c) {
            const int E = (c >> 3) & 15, M = c & 7;
            const float v = (E ? float(8 + M) * std::ldexp(1.0F, E - 18)
                               : float(M) * std::ldexp(1.0F, -17)) *
                            ((c & 0x80) ? -1.0F : 1.0F);
            t[std::size_t(c)] = v;
        }
        return t;
    }();
    const auto* codes        = reinterpret_cast<const unsigned char*>(bytes);
    const auto* scales       = reinterpret_cast<const unsigned char*>(bytes + scale_offset);
    const std::size_t groups = std::size_t(rows) * std::size_t(cols / 32);
    for (std::size_t g = 0; g < groups; ++g) {
        const std::uint32_t sbits = (std::uint32_t(scales[g]) + 8U) << 23;
        float s;
        std::memcpy(&s, &sbits, sizeof(s));
        const unsigned char* gc = codes + g * 32;
        std::uint16_t* go       = out + g * 32;
        for (int j = 0; j < 32; ++j) {
            const float f = lut[gc[j]] * s;
            std::uint32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            bits  = (bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U;
            go[j] = static_cast<std::uint16_t>(bits >> 16);
        }
    }
}

// BF16 words [rows, cols] to the --dense-bits layout kernels::quantize_rows writes, on the host:
// codes block by block (32 values), then every block's FP16 scale.
void quantize_rows_host(const std::uint16_t* source, std::int64_t rows, int cols, int bits,
                        std::byte* packed) {
    const std::size_t blocks  = std::size_t(rows) * std::size_t(cols / 32);
    const std::size_t scale_at =
        std::size_t(ninfer::models::mistral5::kernels::rows_scale_offset(bits, rows, cols));
    const float levels = bits == 6 ? 31.0F : 127.0F;
    for (std::size_t block = 0; block < blocks; ++block) {
        const std::uint16_t* in = source + block * 32;
        float amax              = 0.0F;
        for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(bf16_float(in[j]))); }
        const float scale  = amax / levels;
        const auto half    = float_half(scale);
        std::memcpy(packed + scale_at + block * 2, &half, 2);
        int q[32];
        for (int j = 0; j < 32; ++j) {
            const float v = scale > 0.0F ? bf16_float(in[j]) / scale : 0.0F;
            q[j]          = std::clamp(int(std::lround(v)), -int(levels), int(levels));
        }
        if (bits == 8) {
            auto* out = reinterpret_cast<std::int8_t*>(packed + block * 32);
            for (int j = 0; j < 32; ++j) { out[j] = static_cast<std::int8_t>(q[j]); }
        } else {
            std::uint64_t word[3] = {0, 0, 0};
            for (int j = 0; j < 32; ++j) {
                const auto code = std::uint64_t(q[j] + 31);
                const int bit = 6 * j, at = bit >> 6, shift = bit & 63;
                word[at] |= code << shift;
                if (shift > 58) { word[at + 1] |= code >> (64 - shift); }
            }
            std::memcpy(packed + block * 24, word, 24);
        }
    }
}

} // namespace

namespace ninfer::models::mistral5 {

bool is_mistral5(const artifact::Reader& reader) {
    const auto& parts = reader.directory().components;
    const auto text   = parts.find("text");
    return text != parts.end() && text->second.config.contains("architectures") &&
           text->second.config.at("architectures") ==
               nlohmann::json::array({"Mistral5ForCausalLM"});
}

std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement, std::optional<std::uint64_t> host_bytes,
                            const std::filesystem::path& routing_profile,
                            std::optional<std::uint64_t> expert_cache_bytes,
                            std::uint32_t max_context, int dense_bits, bool head_q6, bool mtp,
                            bool draft_head, bool vision, bool host_embedding,
                            DeviceContext& device, const StartupObserver* observer) {
    const auto& c = reader.directory().component("text").config;
    const auto& g = c.at("gdp");
    const auto& m = c.at("moe");
    const auto& d = c.at("dsa");
    if (!is_mistral5(reader) || c.at("hybrid_layer_pattern") != pattern ||
        c.at("n_layers") != sizeof(pattern) - 1 || c.at("dim") != hidden ||
        c.at("vocab_size") != vocab || c.at("hidden_dim") != 12288 || c.at("n_heads") != 16 ||
        c.at("head_dim") != 256 || c.at("n_kv_heads") != 1 || c.at("nope") != "nope" ||
        c.at("norm_eps") != 1e-5 || c.at("ffn_type") != "squared_relu" ||
        c.at("squared_relu_tanh_clamp_scale") != 16 || g.at("num_householder") != 3 ||
        g.at("n_qk_heads") != heads || g.at("n_v_heads") != heads || g.at("qk_head_dim") != key ||
        g.at("v_head_dim") != value || g.at("conv_kernel_size") != 4 ||
        g.at("output_gate") != "mamba2" || g.at("decay").at("activation") != "softplus" ||
        !g.at("decay").at("lower_bound").is_null() || d.at("topk") != index_top ||
        d.at("head_dim") != 128 || d.at("n_heads") != 4 || d.at("rope_head_dim") != 0 ||
        m.at("expert_latent_dim") != latent || m.at("expert_hidden_dim") != width ||
        m.at("num_experts") != experts || m.at("num_experts_per_tok") != selected ||
        m.at("routed_scale") != 3.16 || m.at("num_shared_experts") != 1 ||
        m.at("router_bias_space") != "score" || m.at("renorm_strategy") != "NORMALIZED_SIGMOID" ||
        !m.at("expert_latent_rms_norm").get<bool>() || !m.at("shortcut_moe_pos1").get<bool>() ||
        c.at("residual").at("wide_residual").at("num_residuals") != 3 ||
        c.at("residual").at("wide_residual").at("retention").at("max_forget") != 0.1) {
        throw artifact::ArtifactError(
            "Expected the Mistral 5 Nano GDP, DSA and shortcut MoE configuration");
    }
    auto model        = std::make_unique<Model>();
    auto& out         = *model;
    out.placement     = placement;
    out.identity.name = reader.directory().metadata.value("name", std::string("Mistral 5 Nano"));
    out.identity.artifact_id = reader.artifact_id();
    artifact::Binder binder(reader);
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    auto& front                  = out.frontend;
    front.tokenizer_json         = resource("tokenizer.json");
    front.tokenizer_config_json  = resource("tokenizer_config.json");
    front.chat_template_jinja    = resource("chat_template.jinja");
    front.generation_config_json = resource("generation_config.json");
    front.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            front.tokenizer_json, front.tokenizer_config_json, front.generation_config_json});
    if (front.tokenizer->vocab_size() != vocab || !front.tokenizer->has_exact_token_domain(vocab)) {
        throw artifact::ArtifactError("Mistral 5 requires the full Tekken vocabulary");
    }
    front.public_token_count = vocab;
    std::vector<std::pair<Weight*, artifact::ObjectHandle>> pending;
    std::vector<std::pair<Matrix*, artifact::ObjectHandle>> mxfp8;
    std::string component = "text/";
    // A Matrix takes BF16 words plain or in 12 bits each, a Weight the one format `type`.
    auto bind = [&](auto& slot, const std::string& name, artifact::Shape shape,
                    QType type                = QType::BF16,
                    artifact::Residency where = artifact::Residency::Device) {
        constexpr bool matrix = std::is_same_v<std::remove_reference_t<decltype(slot)>, Matrix>;
        auto ref = binder.parameter(component + name, shape, where,
                                    matrix ? std::nullopt : std::optional(type));
        if (ref.binding.parts.size() != 1 || ref.binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object = ref.binding.parts.front().object;
        Weight* data      = nullptr;
        if constexpr (matrix) {
            const auto& geometry = reader.geometry(object);
            slot.coded           = geometry.format == QType::BF16_C12_G256;
            slot.values          = std::int64_t(shape[0]) * shape[1];
            if (geometry.format == QType::MXFP8) {
                if (geometry.layout != QuantLayout::RowSplit || shape[1] % 256 ||
                    geometry.padded_columns != shape[1] || where != artifact::Residency::Device) {
                    throw artifact::ArtifactError(name + " needs MXFP8 rows of whole 256 columns");
                }
                mxfp8.emplace_back(&slot, object);
            } else if (!slot.coded && geometry.format != QType::BF16) {
                throw artifact::ArtifactError(
                    name + " needs BF16 words, plain, in 12 bits each or as MXFP8 rows");
            }
            const bool encoded = slot.coded || geometry.format == QType::MXFP8;
            out.coded |= encoded;
            if (encoded && name != "output/weight") {
                out.coded_values = std::max(out.coded_values, slot.values);
            }
            data = &slot.data;
        } else {
            data = &slot;
        }
        if (where == artifact::Residency::Device) { pending.emplace_back(data, object); }
        return ref;
    };
    // --dense-bits: a dense Matrix requantized at load. Its BF16 words (the artifact's own, or
    // its 12-bit blocks decoded here) are read from the files as it is bound, encoded, uploaded
    // and dropped: no BF16 device or host copy stays. `kind` selects the mix's width.
    const auto bind_dense = [&](Matrix& slot, const std::string& name, artifact::Shape shape,
                                const char* kind, int head_bits = 0) {
        int bits = &slot == &out.head ? head_bits : dense_bits;
        if (bits == -1) { // the mix: the wide readers at 6, the rest at 8
            bits = std::string_view(kind) == "mixer" || std::string_view(kind) == "index" ||
                           std::string_view(kind) == "mtp"
                       ? 8
                       : 6;
        }
        const auto rows = std::int64_t(shape[0]), cols = std::int64_t(shape[1]);
        if (bits == 0 || cols % 32 != 0) {
            bind(slot, name, std::move(shape));
            return;
        }
        const auto& binding = reader.directory().bindings.at(component + name);
        if (binding.parts.size() != 1 || binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object  = binding.parts.front().object;
        const QType stored = reader.geometry(object).format;
        std::vector<std::uint16_t> words;
        words.resize(std::size_t(rows * cols));
        if (stored == QType::BF16) {
            auto ref = binder.parameter(component + name, shape, artifact::Residency::Values,
                                        std::nullopt);
            const auto values = binder.values(ref.binding, QType::BF16);
            std::memcpy(words.data(), values.data.data(), values.data.size());
        } else if (stored == QType::BF16_C12_G256) {
            const auto& tensor = reader.directory().tensor(object);
            std::vector<std::byte> coded(tensor.bytes);
            reader.read_into(tensor.offset, coded);
            const std::size_t blocks = std::size_t(rows * cols) / 256;
            if (coded.size() != blocks * 400) {
                throw artifact::ArtifactError(name + " needs whole 12-bit blocks");
            }
            for (std::size_t block = 0; block < blocks; ++block) {
                decode_c12_block(coded.data() + block * 400, words.data() + block * 256);
            }
        } else if (stored == QType::MXFP8) {
            const auto& geometry = reader.geometry(object);
            if (geometry.layout != QuantLayout::RowSplit || cols % 256 != 0 ||
                geometry.padded_columns != cols) {
                throw artifact::ArtifactError(name + " needs MXFP8 rows of whole 256 columns");
            }
            const auto& tensor = reader.directory().tensor(object);
            std::vector<std::byte> raw(tensor.bytes);
            reader.read_into(tensor.offset, raw);
            decode_mxfp8_rows(raw.data(), geometry.scale_offset, rows, int(cols), words.data());
        } else {
            throw artifact::ArtifactError(
                name + " needs BF16 words, plain, in 12 bits each or as MXFP8 rows");
        }
        std::vector<std::byte> packed(std::size_t(kernels::rows_bytes(bits, rows, int(cols))));
        quantize_rows_host(words.data(), rows, int(cols), bits, packed.data());
        DeviceBuffer storage(packed.size());
        storage.copy_from_host(packed.data(), packed.size());
        slot.data   = storage.p;
        slot.scales = static_cast<const std::byte*>(storage.p) +
                      kernels::rows_scale_offset(bits, rows, int(cols));
        slot.bits   = bits;
        slot.values = rows * cols;
        out.coded   = true; // a wide call decodes it like a coded matrix (executor's words)
        if (&slot != &out.head) { out.coded_values = std::max(out.coded_values, slot.values); }
        out.dense_storage.push_back(std::move(storage));
    };
    const auto table =
        bind(out.embedding, "tok_embeddings/weight", {vocab, hidden}, QType::BF16,
             host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    const int head_bits = head_q6 ? 6 : 0;
    bind_dense(out.head, "output/weight", {vocab, hidden}, "head", head_bits);
    if (head_bits) {
        std::fprintf(stderr, "Mistral 5: output head %d bits, %.0f MiB\n", head_bits,
                     double(kernels::rows_bytes(head_bits, vocab, hidden)) / 1048576);
    }
    bind(out.norm, "norm/weight", {hidden});
    bind(out.readout, "wide_residual_readout/read_logit", {3});
    std::vector<ExpertBankReferences> banks;
    out.layers.reserve(sizeof(pattern));
    const int count = int(sizeof(pattern)) - 1;
    for (int i = 0; i < count + int(mtp); ++i) {
        const bool drafting = i == count;
        if (drafting) {
            const auto& config = reader.directory().component("mtp").config;
            if (config.at("n_layers") != 1 || config.at("depth") != 3 ||
                config.at("norm_strategy") != "megatron" || !config.at("is_moe").get<bool>() ||
                config.at("nope") != "nope" || config.at("dsa").at("topk") != index_top ||
                !config.at("shortcut_moe").get<bool>()) {
                throw artifact::ArtifactError("Expected the Nano MTP block");
            }
            component = "mtp/";
            auto& d   = out.mtp.emplace();
            bind(d.norm_e, "norm_e/weight", {hidden});
            bind(d.norm_h, "norm_h/weight", {hidden});
            bind(d.norm, "norm/weight", {hidden});
            bind_dense(d.linear, "linear/weight", {hidden, hidden * 2}, "mtp");
        }
        if (pattern[i] == 'E') { continue; }
        auto& l               = drafting ? out.mtp->layer : out.layers.emplace_back();
        l.kind                = drafting ? '*' : pattern[i];
        const std::string p   = "layers/" + std::to_string(drafting ? 0 : i) + "/";
        const auto connection = [&](Connection& x, const std::string& name) {
            const auto base = p + name + "_connection/";
            if (!drafting) {
                bind(x.read, base + "reader/read_logit", {3});
                bind(x.write, base + "writer/write_logit", {3});
                bind(x.retention, base + "writer/discount/retention_logit", {3});
            }
            bind(x.norm, p + name + "_norm/weight", {hidden});
        };
        if (l.kind == '-') {
            connection(l.ffn, "ffn");
            bind_dense(l.up, p + "ffn/ffn/w1/weight", {12288, hidden}, "dense");
            bind_dense(l.down, p + "ffn/ffn/w2/weight", {hidden, 12288}, "dense");
            continue;
        }
        connection(l.mixer, "attention");
        const auto a = p + "attention/";
        if (l.kind == 'M') {
            l.state = out.recurrent++;
            bind_dense(l.q, a + "wq/weight", {3072, hidden}, "mixer");
            bind_dense(l.k, a + "wk/weight", {9216, hidden}, "mixer");
            bind_dense(l.v, a + "wv/weight", {4608, hidden}, "mixer");
            bind(l.q_conv, a + "q_conv1d/weight", {3072, 4});
            bind(l.k_conv, a + "k_conv1d/weight", {9216, 4});
            bind(l.v_conv, a + "v_conv1d/weight", {4608, 4});
            bind(l.decay, a + "w_decay/weight", {24, hidden});
            bind(l.beta, a + "w_beta/weight", {72, hidden});
            bind_dense(l.gate, a + "wo_gate/weight", {1536, hidden}, "mixer");
            bind(l.a_log, a + "decay/A_log", {24});
            bind(l.dt, a + "decay/dt_bias", {24});
            bind(l.o_norm, a + "o_norm/weight", {1536});
            bind_dense(l.out, a + "wo/weight", {hidden, 1536}, "mixer");
        } else {
            l.state = out.attention++;
            bind_dense(l.q, a + "wq/weight", {4096, hidden}, "attn");
            bind_dense(l.k, a + "wk/weight", {256, hidden}, "attn");
            bind_dense(l.v, a + "wv/weight", {256, hidden}, "attn");
            bind_dense(l.out, a + "wo/weight", {hidden, 4096}, "attn");
            const auto j = a + "indexer/";
            bind_dense(l.idx_q, j + "wq_b/weight", {512, hidden}, "index");
            bind(l.idx_k, j + "wk/weight", {128, hidden});
            bind(l.idx_w, j + "weights_proj/weight", {4, hidden});
            bind(l.idx_norm, j + "q_input_norm/weight", {hidden});
            bind(l.idx_bias, j + "q_input_norm/bias", {hidden});
            bind(l.idx_k_norm, j + "k_norm/weight", {128});
            bind(l.idx_k_bias, j + "k_norm/bias", {128});
        }
        if (!drafting && pattern[i + 1] != 'E') { continue; }
        l.bank = out.routed++;
        connection(l.ffn, "ffn");
        if (!drafting) { bind(l.shortcut, p + "shortcut_moe_reader/read_logit", {3}); }
        bind(l.pre_norm, p + "shortcut_moe_pre_norm/weight", {hidden});
        bind(l.router, p + "gate/weight", {experts, hidden});
        bind(l.bias, p + "router_biases", {experts}, QType::FP32);
        bind_dense(l.compress, p + "routed_expert_down_proj/weight", {latent, hidden}, "latent");
        bind(l.latent_norm, p + "routed_expert_norm/weight", {latent});
        bind_dense(l.expand, p + "routed_expert_up_proj/weight", {hidden, latent}, "latent");
        bind_dense(l.up, p + "shared_experts/w1/weight", {width, hidden}, "shared");
        bind_dense(l.down, p + "shared_experts/w2/weight", {hidden, width}, "shared");
        const auto where = placement == ExpertResidency::Device ? artifact::Residency::Device
                           : placement == ExpertResidency::Host ? artifact::Residency::PinnedOrFiles
                                                                : artifact::Residency::Values;
        auto w1 = bind(l.w1, p + "experts/w1", {experts * width, latent}, QType::GGUF_MXFP4, where);
        auto w2 = bind(l.w2, p + "experts/w2", {experts * latent, width}, QType::GGUF_MXFP4, where);
        if (where != artifact::Residency::Device) {
            banks.push_back({std::move(w1), std::move(w2)});
        }
    }
    if (vision) {
        const auto& config = reader.directory().component("vision").config;
        if (config.at("num_hidden_layers") != 30 || config.at("num_attention_heads") != 16 ||
            config.at("patch_size") != 14 || config.at("spatial_merge_size") != 2 ||
            config.at("hidden_size") != 2048 || config.at("max_image_size") != 1540 ||
            config.at("image_token_id") != 10 || config.at("image_break_token_id") != 12 ||
            config.at("image_end_token_id") != 13 || config.at("rope_theta") != 10000 ||
            !config.at("projector_gelu_tanh_approximate").get<bool>()) {
            throw artifact::ArtifactError("Expected the Mistral 5 Nano Pixtral encoder");
        }
        component = "vision/";
        auto& v   = out.vision.emplace();
        bind(v.patch, "vision_encoder/patch_conv/weight", {2048, 588});
        bind(v.pre, "vision_encoder/ln_pre/weight", {2048});
        bind(v.norm, "pre_mm_projector_norm/weight", {2048});
        bind(v.merge, "patch_merger/merging_layer/weight", {2048, 8192});
        bind(v.input, "vision_language_adapter/w_in/weight", {hidden, 2048});
        bind(v.output, "vision_language_adapter/w_out/weight", {hidden, hidden});
        int i = 0;
        for (auto& b : v.blocks) {
            const auto prefix = "vision_encoder/transformer/layers/" + std::to_string(i++) + "/";
            bind(b.attention_norm, prefix + "attention_norm/weight", {2048});
            bind(b.ffn_norm, prefix + "ffn_norm/weight", {2048});
            bind(b.q, prefix + "attention/wq/weight", {2048, 2048});
            bind(b.k, prefix + "attention/wk/weight", {2048, 2048});
            bind(b.v, prefix + "attention/wv/weight", {2048, 2048});
            bind(b.out, prefix + "attention/wo/weight", {2048, 2048});
            bind(b.gate, prefix + "feed_forward/w1/weight", {6144, 2048});
            bind(b.up, prefix + "feed_forward/w3/weight", {6144, 2048});
            bind(b.down, prefix + "feed_forward/w2/weight", {2048, 6144});
        }
    }
    std::optional<artifact::ParameterReference> drafts;
    if (mtp && draft_head) {
        drafts = binder.parameter("proposal/head", {vocab, hidden}, artifact::Residency::Device);
    }
    StoredExpertBanks stored(reader, banks,
                             {.experts = experts, .width = width, .input = latent, .gated = false});
    auto plan = std::move(binder).finish();
    if (placement == ExpertResidency::Host) {
        // The device cache the pinning may assume, since it leaves those experts out of host
        // memory: what is free after the plan's device weights, less what the executor then takes
        // (KV, workspace, the layer banks and the cache's reserve). An expert assumed cached that
        // finds no slot is read from the files at every miss, so this stays under the cache the
        // executor logs; a lower figure only duplicates experts in host memory.
        std::optional<std::uint64_t> assumed = expert_cache_bytes;
        if (!assumed) {
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t planned = plan.device_capacity(0);
            // What the executor then takes: a fixed part (workspace, layer banks, the cache's
            // reserve) and the sequence state, which grows with the context. Measured on an
            // RTX 3090: the state was 382 MiB at 64K tokens and 1366 MiB at 256K (5248 bytes a
            // token and 54 MiB), and 5632 MiB in all left no hot expert without a place at 64K.
            // Free memory already excludes the re-packed dense weights. The two prefill
            // banks can lend slots during decode, but are not permanent homes. Allow for
            // allocation rounding, and never subtract the short-context KV loan here.
            // Disjoint workspace arena aliasing reclaimed 152 MiB (scores + top + router + span).
            constexpr std::uint64_t kFixed = 4808ULL << 20, kStateBytesPerToken = 5248;
            const std::uint64_t after = kFixed + kStateBytesPerToken * max_context +
                                        (mtp ? (64ULL << 20) + 1280ULL * max_context : 0);
            assumed = free > planned + after ? free - planned - after : 0;
            std::fprintf(stderr,
                         "Mistral 5: pinning assumes a %.0f MiB expert cache (%.0f MiB free, "
                         "%.0f MiB of device weights planned)\n",
                         double(*assumed) / 1048576, double(free) / 1048576,
                         double(planned) / 1048576);
        }
        // The most routed experts first across every layer, not the artifact's first banks whole.
        order_pinned_experts(plan, device, reader, "mistral5", stored.pieces(),
                             {.profile = routing_profile, .cache_bytes = assumed});
    }
    out.backing = artifact::materialize(reader, std::move(plan), device, observer, nullptr,
                                        {.files_after_bytes = host_bytes});
    for (const auto& [slot, id] : pending) { *slot = out.backing.device_parent(id).data; }
    for (const auto& [matrix, id] : mxfp8) {
        const auto& parent = out.backing.device_parent(id);
        if (parent.geometry.format != QType::MXFP8 || parent.geometry.layout != QuantLayout::RowSplit) {
            throw artifact::ArtifactError("Mistral 5 MXFP8 rows changed their layout at load");
        }
        matrix->scales = parent.data + parent.geometry.scale_offset;
    }
    if (host_embedding) {
        out.embedding = out.backing.mapped_parent(table.binding.parts.front().object).data;
    }
    if (drafts) { out.mtp->head = native_weight(artifact::bind_view(*drafts, out.backing)); }
    out.banks = std::move(stored).resolve(reader, out.backing);
    if (!banks.empty()) {
        for (const auto& file : reader.directory().files) {
            out.files.push_back(file.path ? path.parent_path() / *file.path : path);
        }
    }
#if defined(__linux__)
    ::malloc_trim(0);
#endif
    return model;
}

} // namespace ninfer::models::mistral5
