#pragma once
#include <deep_gemm/fp8_gemm.hpp>
namespace mega::v41 {
// The packed vLLM path supplies E4M3FN bytes with group-32 E8M0 scales.
// Both operands here are K-major. Scale pairs are MN-major [96,M or N].
__aicore__ inline void engram_mx_b64(kv::Table t,uintptr_t weight) {
    using namespace deep_gemm;
    using namespace kv::backbone;
    constexpr auto load=asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto store=asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    fp8_gemm_impl_stage<Major::K,Major::K,64,25600,6144,
        64,128,256,32,128,128,2,2,4,2,1,32,load,load,store,false,GemmType::Normal,
        float8_e4m3_t,float,epilogue::operators::Identity,1,false,true>(
        {6144,t[EMB]},{6144,weight},kv::ptr<int16_t>(t,EMB_SF),kv::ptr<int16_t>(t,PROJ_SF),
        {25600,t[EPROJ]},64,25600,6144,nullptr,1,epilogue::Args{});
    if ASCEND_IS_AIC {
        wait_flags<PIPE_MTE1,PIPE_MTE2,2>();
        wait_flags<PIPE_MTE1,PIPE_MTE2,2,2>();
        wait_flags<PIPE_M,PIPE_MTE1,2>();
        wait_intra_block(PIPE_FIX,0,0);
        wait_intra_block(PIPE_FIX,1,0);
    }
}
} // namespace mega::v41
