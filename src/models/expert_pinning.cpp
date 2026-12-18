#include "models/expert_pinning.h"

#include "artifact/schema.h"
#include "models/expert_profile.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace ninfer::models {

void order_pinned_experts(artifact::MaterializationPlan& plan, DeviceContext& device,
                          const artifact::Reader& reader, std::string_view family,
                          std::span<const std::vector<ExpertPieces>> experts,
                          const ExpertPinning& options) {
    std::vector<std::size_t> widths;
    std::uint64_t bytes = 0, count = 0;
    for (const auto& layer : experts) {
        widths.push_back(layer.size());
        count += layer.size();
        for (const ExpertPieces& expert : layer) {
            for (const auto& piece : expert) { bytes += piece.bytes; }
        }
    }
    if (bytes == 0) { return; }
    const auto profile = expert_profile(options.profile, reader.artifact_id(), family, widths,
                                        reader.directory().expert_counts);
    if (!profile) { return; }
    // The cache is sized once the context has its memory. Half of what each device has free beside
    // its weights is an estimate it reaches, so no expert is pinned too late.
    std::uint64_t cache = 0;
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        const ScopedDeviceRank bound(device, rank);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t weights = plan.device_capacity(rank);
        cache += free > weights ? (free - weights) / 2 : 0;
    }
    // An explicit cache (--expert-cache-mib, or a family's own sizing like Mistral 5's) is the
    // figure to skip: the half-of-free estimate above only stands in for one.
    if (options.cache_bytes) { cache = *options.cache_bytes; }
    const auto skip = cache / (bytes / count);
    auto order = pinning_order(*profile, family == "mistral5" ? 0 : skip);
    if (family == "mistral5") {
        // ExpertDelivery::prime compares raw counts, not per-layer shares. Recorded
        // profiles may have unequal totals. Match the same layer/expert tie break too.
        std::sort(order.begin(), order.end(), [&](auto a, auto b) {
            const auto x = (*profile)[a.first][a.second], y = (*profile)[b.first][b.second];
            return x == y ? a < b : x > y;
        });
        const auto mid = order.begin() + std::ptrdiff_t(std::min<std::size_t>(skip, order.size()));
        std::reverse(order.begin(), mid);
        std::rotate(order.begin(), mid, order.end());
    }
    for (const auto& [layer, expert] : order) {
        const ExpertPieces& pieces = experts[layer][expert];
        plan.pinned_pieces.insert(plan.pinned_pieces.end(), pieces.begin(), pieces.end());
    }
}

ExpertBlob stored_expert_blob(const artifact::Reader& reader,
                              const artifact::MaterializedArtifact& backing,
                              const artifact::PinnedPiece& run, std::uint64_t zero_tail) {
    ExpertBlob blob;
    blob.bytes     = run.bytes;
    blob.zero_tail = zero_tail;
    if (const std::byte* pinned = backing.pinned_bytes(run.object, run.begin, run.bytes)) {
        blob.pinned        = pinned;
        blob.pinned_device = backing.pinned_device_alias(pinned, std::size_t(run.bytes));
        blob.pinned_region =
            reinterpret_cast<std::uintptr_t>(backing.pinned_registration(pinned));
        return blob;
    }
    const std::uint64_t offset = artifact::object_offset(reader.directory().object(run.object));
    for (const auto& segment : reader.segments(offset + run.begin, run.bytes)) {
        blob.extents.push_back({segment.file_index, segment.file_offset, segment.bytes});
    }
    return blob;
}

} // namespace ninfer::models
