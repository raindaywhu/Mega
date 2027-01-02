#pragma once
#include "pod_layout.hpp"
#include <deep_gemm_pod/mega_mhc.hpp>
#include <deep_gemm_pod/mega_moe.hpp>
#include "retire.hpp"

namespace mega::v41 {
// B64/H5120. Norm/Quant (40 tasks) and Mix (8 tasks) fit on 64 AIVs.
// Row-major SF for both formats. Keep projection HC on its column-SF specialization.
__aicore__ inline void hc_expert_b64(const PodHC& args,__gm__ uint32_t* slots=nullptr,unsigned epoch=0) {
    deep_gemm_pod::mega_mhc::mega_mhc_dual_stage<
        4 * 5120, 1024, 1, true, true, true, true, true, 8, true, 16, true, true>(args,slots,epoch);
    retire_hc_b64();
}

// Non-LL MTE. All 32 teams enter on every rank, including valid_rows=0.
// The caller owns stage fences, an initialized symmetric root and rank agreement.
template<bool WithRms = false>
__aicore__ inline void ep8_w4a4(
    __gm__ bfloat16_t* output, __gm__ int32_t* stats, const pod::layout::Weights& weights,
    unsigned valid_rows, float clamp, const pod::layout::SymBuffer& sym,
    __gm__ bfloat16_t* rms_weight, float eps, bool check_offsets=false) {
    pod::mega_moe_a4_stage<8, 384, 1, 64, 6, 5120, 2304, false,
        pod64.num_max_progress_blocks, bfloat16_t, WithRms, false, 0, false, 6, 64, 5120>(
            output, stats, weights, valid_rows, clamp, sym, rms_weight, eps, nullptr, check_offsets);
    static_assert(pod::kNumL0Stages==2 && pod::kNumL1AStages==3 && pod::kNumSFStages==4);
    static_assert(pod::kNumEpilogueStages==2 && pod::kNumPullStages==3 && pod::kNumReduceStages==2);
    static_assert(pod::kLinear2Empty.base==2 && pod::kReduceEmpty.base==5);
    retire_pod_b64<WithRms>();
}
} // namespace mega::v41
