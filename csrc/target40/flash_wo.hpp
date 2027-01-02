#pragma once
// v41fp4_h64_decode_sink_nonorm + v41f_wv_o_proj, pinned by rsi/device.py.
// Initial full-grid schedule. No host launches or nested dispatch in this file.
#include "ascend_kernels/prefill/sparse/kernel_body.h"
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>

namespace mega::v41 {
namespace sparse = ascend::prefill::sparse_fwd;
using Flash = sparse::Kernel<sparse::Config{SparseAttnFwdMode::Decode, 64, 640, true,
                                           ModelType::V41, ModelType::V41_FP4, true, false}>;
using Wo = deep_gemm::mega_wo::WvOProjArgs;
static_assert(Flash::GRID_SHAPE == 32 && Flash::NUM_HEAD_SPLITS == 1);
static_assert(deep_gemm::kNumAICores == Flash::GRID_SHAPE && deep_gemm::kNumAIVs == 64);

// Standalone FlashMLA seeds reusable EMPTY events on entry. A complete B64
// job returns one credit per slot. Consume each on its original destination
// before Wo borrows the same event numbers. No empty/inactive teams allowed.
__aicore__ inline void drain_flash() {
    using X = Flash::CrossCoreFlags;
    using V = Flash::VectorCoreFlags;
    using C = Flash::CubeCoreFlags;
    if ASC_IS_AIV {
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(X::L1_S_EMPTY);
        #pragma unroll
        for (unsigned i = 0; i < Flash::NUM_L1_KV_BUFS; ++i)
            AscendC::CrossCoreWaitFlag<4, PIPE_S>(X::L1_KV_BUF_EMPTY + i);
        #pragma unroll
        for (unsigned i = 0; i < Flash::NUM_ROPE_COS_SIN_BUFS; ++i)
            wait_flag(PIPE_V, PIPE_MTE2, event_t(V::ROPE_COS_SIN_BUF_EMPTY + i));
        #pragma unroll
        for (unsigned i = 0; i < Flash::NUM_UB_Q_FRAG_BUFS; ++i)
            wait_flag(PIPE_MTE3, PIPE_V, event_t(V::Q_FRAG_BUF_EMPTY + i));
    } else {
        cross_core_wait_flag_2aiv<PIPE_S>(X::UBUF_P_EMPTY);
        #pragma unroll
        for (unsigned i = 0; i < Flash::NUM_OUTPUT_FRAG_BUFS; ++i)
            cross_core_wait_flag_2aiv<PIPE_S>(X::UBUF_O_FRAG_EMPTY + i);
        #pragma unroll
        for (unsigned i = 0; i < Flash::NUM_OUTPUT_FRAGS; ++i)
            cross_core_wait_flag_2aiv<PIPE_S>(X::UBUF_O_ACCUM_EMPTY + i);
        #pragma unroll
        for (unsigned i = 0; i < Flash::NUM_UB_Q_FRAG_BUFS; ++i)
            cross_core_wait_flag_2aiv<PIPE_S>(X::UBUF_Q_FRAG_EMPTY + i);
        #pragma unroll
        for (unsigned i = 0; i < Flash::NUM_L1_Q_BUFS; ++i)
            wait_flag(PIPE_MTE1, PIPE_MTE2, event_t(C::L1_Q_EMPTY + i));
    }
}

// This full-grid publication edge covers *both* FP8 output and the subsequent
// scale transpose. Inter-AIV flag 3 is distinct from Flash (0) and Wo (0,1).
// Callers must also retire intra-team ID 3, notably the HC X ring.
// Each AIC joins through its two AIVs. This does not synchronize EP peers.
__aicore__ inline void join_grid() {
    asc_sync_pipe(PIPE_ALL);
    if ASC_IS_AIV {
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(3);
        asc_sync_inter_arrive(PIPE_MTE3, 3);
        asc_sync_inter_wait(PIPE_S, 3);
        AscendC::CrossCoreSetFlag<4, PIPE_S>(3);
    } else {
        cross_core_set_flag_2aiv<PIPE_S>(3);
        cross_core_wait_flag_2aiv<PIPE_S>(3);
    }
    asc_sync_pipe(PIPE_ALL);
}

// Caller initializes the SoC once. Wo consumes the producer buffers directly.
// x_sf_stride counts int16 pairs, despite Flash's shared uint32_t* ABI field.
__aicore__ inline void flash_stage_b64(const Flash::Params& p, const Flash::AuxParams& aux,__gm__ uint32_t* slots=nullptr,unsigned epoch=0) {
    static_assert(Flash::Q_TOKENS_PER_JOB_STEP==32);
    Flash::sparse_attn_fwd_kernel_devfunc(p, aux,slots,epoch);
    drain_flash();
}
__aicore__ inline void wo_stage_b64(const Flash::Params& p, Wo wo,__gm__ uint32_t* slots=nullptr,unsigned epoch=0) {
    wo.x = p.out_fp8;
    wo.x_sf = reinterpret_cast<__gm__ int16_t*>(p.out_sf);
    wo.x_sf_stride = p.stride_out_sf_head_dim;
    wo.shape_m = 64;
#if MEGA_V10_W == 32
    if (slots) {
        deep_gemm::mega_wo::v41f_wv_o_proj_kernel_stage<32,false>(wo,slots,epoch);
        return;
    }
#endif
    deep_gemm::mega_wo::v41f_wv_o_proj_kernel_stage<64, true>(wo,slots,epoch);
}
__aicore__ inline void flash_wo_b64(const Flash::Params& p, const Flash::AuxParams& aux, Wo wo) {
    flash_stage_b64(p,aux);
    join_grid();
    wo_stage_b64(p,wo);
    join_grid();
}
}  // namespace mega::v41
