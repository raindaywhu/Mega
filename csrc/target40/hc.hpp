#pragma once
#include <deep_gemm/mega_mhc.hpp>
#include <deep_gemm/mega_gate.hpp>

namespace mega::v41 {
using HC = deep_gemm::layout::mega_mhc::KernelArgs;
using Gate = deep_gemm::mega_gate::layout::KernelArgs<bfloat16_t>;

// BF16+FP8 branch only. Route with BF16, choose row SF for the expert
// control and column SF for input projection. Never infer A4 from FP8 here.
template<bool RowSF>
__aicore__ inline void hc_b64(const HC& args) {
    deep_gemm::mega_mhc::mega_mhc_kernel_stage<
        4 * 5120, 1024, 1, RowSF, true, true, 8, true, 16, true, true>(args);
}

// Simple BF16 router specialization, no EPLB or optional routing masks.
// 4 M tiles * 3 N tiles <= 32 teams. Re-specialize with the deployment
// heuristic for physical mapping, extra bias modes, or a different K split.
template<bool HasBias>
__aicore__ inline void gate_b64(const Gate& args) {
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    deep_gemm::mega_gate::mega_gate_impl_stage<
        384, 5120, 16, 128, 256, 16, 128, 64, 2, 2, 32,
        cache, cache, 6, 0, 0, HasBias, false, false, false, false,
        false, false, 1, 1, false>(args);
}
} // namespace mega::v41
