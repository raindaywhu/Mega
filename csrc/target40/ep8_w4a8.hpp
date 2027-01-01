#pragma once
// Public DeepGEMM control only. Keep the 32-team metadata/dispatch/GEMM/
// combine/retire protocol intact. This is NOT the deployment A4W4 path.
#include <deep_gemm/mega_moe.hpp>

namespace mega::v41 {
namespace moe = deep_gemm::mega_moe;

template<unsigned Capacity, bool LowLatency, bool WithRms = false>
__aicore__ inline void ep8_w4a8(
    __gm__ bfloat16_t* output, __gm__ int32_t* stats, const moe::layout::Weights& weights,
    unsigned valid_rows, float clamp, const moe::layout::SymBuffer& sym,
    __gm__ bfloat16_t* rms_weight, float eps) {
    static_assert(deep_gemm::kNumAICores == 32 && deep_gemm::kNumAIVs == 64);
    static_assert(Capacity >= 64);
    // Even ranks with no local requests can have incoming work.
    moe::mega_moe_impl_stage<8, 384, 1, Capacity, 6, 5120, 2304,
        LowLatency, 0, bfloat16_t, WithRms>(
            output, stats, weights, valid_rows, clamp, sym, rms_weight, eps);
}
} // namespace mega::v41
