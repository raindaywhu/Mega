#pragma once
#include <cstdint>

namespace mega::v41 {
// Build a DeepGEMM gm_ptr from the host launcher without calling its
// __aicore__ constructor. The field order mirrors deep_gemm::gm_ptr.
template <class G>
inline G host_gm(uint64_t stride_outer, uintptr_t addr, uint64_t stride_batch = 0) {
    struct Raw {
        uintptr_t addr;
        uint64_t stride_outer;
        uint64_t stride_batch;
    };
    static_assert(sizeof(Raw) == sizeof(G), "gm_ptr layout differs");
    static_assert(alignof(Raw) == alignof(G), "gm_ptr alignment differs");
    Raw raw{addr, stride_outer, stride_batch};
    return *reinterpret_cast<const G*>(&raw);
}
}  // namespace mega::v41
