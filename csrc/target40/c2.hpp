#pragma once
#include <deep_gemm/bf16_gemm.hpp>

namespace mega::v41 {
// Like V4.1 c2_project, BF16 x BF16 -> FP32. We pack Wkv above Wgate
// and append weights_proj (32 BF16 head weights) offline.
struct C2Args {
    deep_gemm::gm_ptr<bfloat16_t,deep_gemm::Major::K> x, weight;
    deep_gemm::gm_ptr<float> projection;
};

template<unsigned N,unsigned K>
__aicore__ inline void project_b64(const C2Args& a) {
    using namespace deep_gemm;
    constexpr auto load = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto store = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    // Two M subtiles per tile, one UB slot on each AIV.
    // Narrow C1 gain has only 32 outputs. Tile M and N to give four
    // teams independent work, still two complete MAD tiles per team.
#ifdef MEGA_GAIN_SINGLE
    constexpr bool narrow=false;
#else
    constexpr bool narrow=N==32;
#endif
    constexpr unsigned m=narrow ? 32 : 64, n=narrow ? 16 : 32;
    static_assert(N%n==0 && 64%m==0);
    bf16_gemm_impl_stage<Major::K,Major::K,64,N,K,m,n,128,m/2,n,64,
        2,2,1,32,load,load,store,false,GemmType::Normal,float,
        epilogue::operators::Identity,1,false>(
        a.x,a.weight,a.projection,64,N,K,nullptr,1,epilogue::Args{});
    // The global kernel leaves reusable slots signalled at return. Consume
    // both MTE credits, both operand credits and one FIX credit per subblock.
    if ASCEND_IS_AIC {
        wait_flags<PIPE_MTE1, PIPE_MTE2, 2>();
        wait_flags<PIPE_M, PIPE_MTE1, 2>();
        wait_intra_block(PIPE_FIX,0,0);
        wait_intra_block(PIPE_FIX,1,0);
    }
}
__aicore__ inline void c2_b64(const C2Args& a) { project_b64<1056,5120>(a); }
} // namespace mega::v41
