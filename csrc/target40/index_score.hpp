#pragma once
#include <deep_gemm/mqa_logits.hpp>

namespace mega::v41 {
// Same geometry as select_paged_mqa_logits_config for H32, D128.
// The caller owns page validation, metadata, top-k and global ID restoration.
struct ScoreArgs {
    uint32_t queries, table_stride;
    uint64_t page_bytes;
    deep_gemm::gm_ptr<uint8_t, deep_gemm::Major::K> q, cache;
    __gm__ int16_t* q_scales;
    deep_gemm::gm_ptr<bfloat16_t, deep_gemm::Major::K> weights, logits;
    __gm__ uint32_t *lengths, *table, *indices, *metadata;
};

template<bool FP4, unsigned Page, bool AscendLayout>
__aicore__ inline void index_score(const ScoreArgs& a) {
    static_assert(Page == 64 || Page == 128);
    deep_gemm::paged_mqa_logits_impl_stage<FP4, 32, 128, Page,
        FP4 ? 512 : 256, FP4 ? 64 : 128, 2, 2, 4, AscendLayout>(
        a.queries, a.table_stride, a.page_bytes, a.q, a.q_scales,
        a.cache, a.weights, a.logits, a.lengths, a.table, a.indices, a.metadata);
}

__aicore__ inline void index_score_online(const ScoreArgs& a,__gm__ uint16_t* peaks=nullptr) {
    deep_gemm::paged_mqa_logits_impl_stage<true,32,128,64,512,64,2,2,4,false,true>(
        a.queries,a.table_stride,a.page_bytes,a.q,a.q_scales,
        a.cache,a.weights,a.logits,a.lengths,a.table,a.indices,a.metadata,peaks);
}
} // namespace mega::v41
