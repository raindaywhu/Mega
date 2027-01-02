#pragma once
#include <deep_gemm/paged_sparse_mqa_logits.hpp>
namespace mega::v41 {
// L24 gathers the L20 physical blocks into POD-independent compact pages.
// Later queries consume exactly the same compact layout and mapping.
template<bool First>
__aicore__ inline void sparse_b64(const ScoreArgs& s,kv::Table t) {
    using namespace deep_gemm;
    using namespace kv::backbone;
    paged_sparse_mqa_logits_impl_stage<First,true,32,8,4352,64>(
        32,s.logits.stride_outer,s.q.ptr(),reinterpret_cast<__gm__ int16_t*>(t[ROW_SF]),
        s.cache.ptr(),reinterpret_cast<__gm__ uint8_t*>(t[COMPACT]),s.weights.ptr(),
        s.logits.ptr(),reinterpret_cast<__gm__ uint32_t*>(t[STARTS]),
        reinterpret_cast<__gm__ uint16_t*>(t[MAP]),reinterpret_cast<__gm__ uint32_t*>(t[SPLITS]));
    // Balance the initial credits still live when the standalone kernel exits.
    constexpr unsigned scores=First ? 1 : 2;
    if ASCEND_IS_AIC {
        constexpr l0b_ptr<float4_e2m1x2_t> rhs(512,128);
        wait_flags<PIPE_M,PIPE_MTE1,(rhs.offset(2)<=L0BSizeBytes ? 2 : 1)>();
        if constexpr (!First) wait_flags<PIPE_MTE1,PIPE_MTE2,6,2>();
        for (unsigned sub=0;sub<2;++sub)
            for (unsigned i=0;i<scores;++i) wait_intra_block(PIPE_FIX,sub,i);
    } else if constexpr (First) {
        const unsigned sub=asc_get_sub_block_id();
        for (unsigned i=0;i<6;++i)
            if (sub==((i^1u)&1u)) wait_intra_block(PIPE_MTE3,sub,scores+i);
    }
}
} // namespace mega::v41
