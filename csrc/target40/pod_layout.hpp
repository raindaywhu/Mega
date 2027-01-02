#pragma once
#include <deep_gemm_pod/layout/mega_mhc.hpp>
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <deep_gemm/layout/mega_gate.hpp>

namespace mega::v41 {
namespace pod = deep_gemm_pod::mega_moe;
using PodHC = deep_gemm_pod::layout::mega_mhc::KernelArgs;

// Same root geometry on all ranks. A borrowed view with a different
// combine reservation or progress capacity needs its OWN specialization.
inline constexpr pod::layout::Workspace pod64{
    {8, 384, 1, 64, 6, 5120, 2304, pod::layout::PodUnionSync::kOff, true}};
static_assert(pod64.config.native_a4 && pod64.config.num_input_sf_pairs == 80);
static_assert(pod64.input.acts.data_row_stride == 5120 &&
              pod64.routed.l1_acts.data_row_stride == 2560 &&
              pod64.routed.l2_acts.data_row_stride == 1152 &&
              pod64.shared_l2_acts.data_row_stride == 2304);
static_assert(pod64.routed.l1_acts.sf_row_stride == 80 &&
              pod64.routed.l2_acts.sf_row_stride == 36);
static_assert(deep_gemm_pod::kNumAICores == 32 && deep_gemm_pod::kNumAIVs == 64);

// Bind only the producer/consumer edges. The caller supplies the HC state,
// weights, bias, gate scratch, and a distinct [64,5120] BF16 destination.
// Shape 64 is a full tile. Mask padding before dispatch on ragged requests.
template<class BF16>
__aicore__ inline void bind_pod_b64(deep_gemm_pod::layout::mega_mhc::NormArgs& n,
                                    deep_gemm::mega_gate::layout::KernelArgs<BF16>& g,
                                    const pod::layout::SymBuffer& sym, uintptr_t bf16) {
    const auto base = static_cast<uint64_t>(sym.base);
    n.shape_m = g.shape_m = 64;
    n.y_bf16 = {5120, bf16};
    g.gm_a = {5120, bf16, 5120};
    n.y_fp8 = {5120, base + pod64.input.acts.data.offset};
    n.y_fp4 = {2560, base + pod64.x_A4.offset};
    // Strides in uint16 pairs, not bytes. Never alias these two scales.
    n.y_fp8_sf = {80, base + pod64.input.acts.sf.offset};
    n.y_sf = {80, base + pod64.x_A4_sf.offset};
    n.y_fp8_sf_stride = n.y_sf_stride = 80;
    g.gate.topk_idx = pod64.input.topk_idx.get_ptr(base);
    g.gate.topk_weights = pod64.input.topk_weights.get_ptr(base);
    g.gate.ep_rank = sym.rank_idx;
}
} // namespace mega::v41
