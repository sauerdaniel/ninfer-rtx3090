#pragma once

// A list of copies queued on a stream with one CUDA 13 runtime call. The caller falls back to
// individual cudaMemcpyAsync calls when the runtime has no batched copy or refuses this list.

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace ninfer {

inline bool memcpy_batch_async([[maybe_unused]] const std::vector<void*>& dsts,
                               [[maybe_unused]] const std::vector<const void*>& srcs,
                               [[maybe_unused]] const std::vector<std::size_t>& lens,
                               [[maybe_unused]] cudaStream_t stream) {
#if CUDART_VERSION >= 13000
    if (dsts.empty()) { return true; }
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    std::size_t attrs_from = 0;
    if (cudaMemcpyBatchAsync(dsts.data(), srcs.data(), lens.data(), dsts.size(), &attrs,
                             &attrs_from, 1, stream) == cudaSuccess) {
        return true;
    }
    (void)cudaGetLastError();
#endif
    return false;
}

} // namespace ninfer
