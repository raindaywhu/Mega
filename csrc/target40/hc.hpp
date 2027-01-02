#pragma once
#include <deep_gemm/mega_mhc.hpp>
#include <deep_gemm/mega_gate.hpp>
#include "retire.hpp"

namespace mega::v41 {
using HC = deep_gemm::layout::mega_mhc::KernelArgs;
using Gate = deep_gemm::mega_gate::layout::KernelArgs<bfloat16_t>;

// BF16+FP8 branch only. Route with BF16, choose row SF for the expert
// control and column SF for input projection. Never infer A4 from FP8 here.
template<bool RowSF>
__aicore__ inline void hc_b64(const HC& args,__gm__ uint32_t* slots=nullptr,unsigned epoch=0) {
    deep_gemm::mega_mhc::mega_mhc_kernel_stage<
        4 * 5120, 1024, 1, RowSF, true, true, 8, true, 16, true, true>(args,slots,epoch);
    retire_hc_b64();
}

// Simple BF16 router specialization, no EPLB or optional routing masks.
// Six N tiles cover all 384 experts, giving 24 independent tasks in
// one wave. Keep the 12-task baseline for on-board ablations.
// Re-specialize for physical mapping, extra bias modes, or a different K split.
template<bool HasBias>
__aicore__ inline void gate_b64(const Gate& args,__gm__ uint32_t* ready=nullptr,unsigned epoch=0) {
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
#ifdef MEGA_GATE_N128
    constexpr unsigned tile_n = 128;
#else
    constexpr unsigned tile_n = 64;
#endif
    static_assert(384 % tile_n == 0 && 4 * (384 / tile_n) <= 32);
    deep_gemm::mega_gate::mega_gate_impl_stage<
        384, 5120, 16, tile_n, 256, 16, tile_n, 64, 2, 2, 32,
        cache, cache, 6, 0, 0, HasBias, false, false, false, false,
        false, false, 1, 1, false>(args,ready,epoch);
    retire_gate_b64();
}
} // namespace mega::v41
