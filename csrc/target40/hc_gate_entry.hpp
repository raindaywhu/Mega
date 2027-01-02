#pragma once
// Development entry: native BF16+FP8 shifted mHC -> BF16 Gate in one mixed
// launch. It binds the upstream stage arguments directly so the next layer
// can consume HC output without changing the two earlier diagnostic ABIs.
#include <utility>
#include <deep_gemm/layout/mega_gate.hpp>
#include <deep_gemm/layout/mega_mhc.hpp>
#include "host_gm.hpp"
#include "hc.hpp"

namespace mega::v41 {
using HCPack = deep_gemm::layout::mega_mhc::KernelArgs;
using GatePack = deep_gemm::mega_gate::layout::KernelArgs<bfloat16_t>;

constexpr unsigned kHCPayloadCount = 22;
// Shape [64, 384] with a 16x128 single-tile routing kernel.
constexpr auto kGateUB = deep_gemm::mega_gate::layout::UBLayout{
    384, 0, 1, 1, 0, false, false, false, false, false, false, 256, 6};
constexpr uint64_t kGateUBBytes = deep_gemm::mega_gate::layout::fix_staging_bytes(
    16, 128, 16, 128, kGateUB.num_bytes, false);
static_assert(kGateUB.num_bytes == 6528 && kGateUBBytes == 6528);

// HC leaves one free-slot credit per ring stage on flags 0..4 (AIC -> AIV)
// and per UB new-residual stage on flags 5..6 (AIV -> AIC). Drain them before
// a second stage reuses the same intra-block flag space in this kernel.
__aicore__ inline void drain_hc_ring_credits() {
#ifdef __CCE__
    if DG_IS_AIV {
        deep_gemm::wait_intra_block(PIPE_MTE2, 0, 0);
        deep_gemm::wait_intra_block(PIPE_MTE2, 0, 1);
        deep_gemm::wait_intra_block(PIPE_MTE2, 0, 2);
        deep_gemm::wait_intra_block(PIPE_MTE2, 0, 3);
        deep_gemm::wait_intra_block(PIPE_MTE2, 0, 4);
    } else if DG_IS_AIC {
        deep_gemm::wait_intra_block(PIPE_FIX, 0, 5);
        deep_gemm::wait_intra_block(PIPE_FIX, 1, 5);
        deep_gemm::wait_intra_block(PIPE_FIX, 0, 6);
        deep_gemm::wait_intra_block(PIPE_FIX, 1, 6);
    }
#endif
}

__global__ __mix__(1, 2) void decode_hc_gate(HCPack hc, GatePack gate) {
    AscendC::InitSocState();
    hc_b64<false>(hc);
    drain_hc_ring_credits();
    join_grid();
    gate_b64<true>(gate);
    join_grid();
}

__global__ __mix__(1, 2) void decode_gate_only(GatePack gate) {
    AscendC::InitSocState();
    gate_b64<true>(gate);
    join_grid();
}

inline HCPack bind_hc_payload(void** p) {
    using namespace deep_gemm;
    using BF = bfloat16_t;
    using HC = layout::mega_mhc::KernelArgs;
    using Norm = layout::mega_mhc::NormArgs;
    using Mix = layout::mega_mhc::MixArgs;
    using RBF = decltype(std::declval<HC>().gm_residual);
    using RF = decltype(std::declval<HC>().gm_fn);
    using RNORM = decltype(std::declval<Norm>().weight);
    using RY = decltype(std::declval<Norm>().y_bf16);
    using RM = decltype(std::declval<Mix>().scales);
    return HC{
        host_gm<RBF>(4 * 5120, uintptr_t(p[1])),
        host_gm<RF>(4 * 5120, uintptr_t(p[5])),
        reinterpret_cast<decltype(std::declval<HC>().workspace)>(uintptr_t(p[11])),
        Norm{64,
             host_gm<RNORM>(5120, uintptr_t(p[8])),
             host_gm<RBF>(4 * 5120, uintptr_t(p[13])),
             7e-6f,
             1.25f,
             host_gm<RY>(5120, uintptr_t(p[17])),
             host_gm<decltype(std::declval<Norm>().y_fp8)>(5120, uintptr_t(p[18])),
             host_gm<decltype(std::declval<Norm>().y_sf)>(80, uintptr_t(p[19])),
             64},
        host_gm<decltype(std::declval<HC>().gm_layer_input)>(5120, uintptr_t(p[0])),
        host_gm<decltype(std::declval<HC>().gm_shifted_prev_mix)>(4, uintptr_t(p[2])),
        host_gm<decltype(std::declval<HC>().gm_post_mix)>(4, uintptr_t(p[3])),
        host_gm<decltype(std::declval<HC>().gm_comb_res_mix)>(16, uintptr_t(p[4]), 16),
        Mix{host_gm<RM>(3, uintptr_t(p[6])),
            host_gm<RM>(24, uintptr_t(p[7])),
            host_gm<RM>(4, uintptr_t(p[14])),
            host_gm<RM>(4, uintptr_t(p[15])),
            host_gm<RM>(16, uintptr_t(p[16]), 16),
            2e-5f,
            3e-4f,
            1.25f,
            2e-6f,
            20}};
}

inline GatePack bind_gate_payload(void** p) {
    using namespace deep_gemm;
    using G = mega_gate::layout::KernelArgs<bfloat16_t>;
    using GA = mega_gate::layout::GateArgs;
    using RA = decltype(std::declval<G>().gm_a);
    using RF = decltype(std::declval<G>().gm_d);
    return G{
        host_gm<RA>(5120, uintptr_t(p[17])),
        host_gm<RA>(5120, uintptr_t(p[9])),
        host_gm<RF>(kGateUB.stride, uintptr_t(p[12])),
        64,
        GA{reinterpret_cast<decltype(std::declval<GA>().bias)>(uintptr_t(p[10])),
           nullptr,
           nullptr,
           nullptr,
           nullptr,
           nullptr,
           nullptr,
           reinterpret_cast<decltype(std::declval<GA>().topk_idx)>(uintptr_t(p[20])),
           nullptr,
           reinterpret_cast<decltype(std::declval<GA>().topk_weights)>(uintptr_t(p[21])),
           nullptr,
           0,
           0,
           0,
           1.5f}};
}

inline bool valid_hc_payload(void** p, unsigned count) {
    if (!p || count != kHCPayloadCount)
        return false;
    for (unsigned i = 0; i < count; ++i)
        if (!p[i] || reinterpret_cast<uintptr_t>(p[i]) % 32)
            return false;
    return true;
}
}  // namespace mega::v41

#include "attention_bind.hpp"
extern "C" int mega_hc_gate_b64(void** p, unsigned count, aclrtStream stream) {
    using namespace mega::v41;
    if (!valid_hc_payload(p, count))
        return -1;
    const auto hc = bind_hc_payload(p);
    const auto gate = bind_gate_payload(p);
    decode_hc_gate<<<32, static_cast<unsigned>(kGateUBBytes), stream>>>(hc, gate);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}

extern "C" int mega_gate_b64(void** p, unsigned count, aclrtStream stream) {
    using namespace mega::v41;
    if (!valid_hc_payload(p, count))
        return -1;
    const auto gate = bind_gate_payload(p);
    decode_gate_only<<<32, static_cast<unsigned>(kGateUBBytes), stream>>>(gate);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
