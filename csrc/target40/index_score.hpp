#pragma once
#if defined(__NPU_ARCH__)
#include <deep_gemm/mqa_logits.hpp>
#else
#include <deep_gemm/common.hpp>
#endif

namespace mega::v41 {
// Same geometry as select_paged_mqa_logits_config for H32, D128.
// The caller owns page validation, metadata, top-k and global ID restoration.
#if defined(__NPU_ARCH__)
using ScoreBf16 = bfloat16_t;
#else
// The host pass only needs the argument layout. uint16_t has the same
// 8-byte pointer/stride representation as a BF16 gm_ptr on the device.
using ScoreBf16 = uint16_t;
#endif
struct ScoreArgs {
    uint32_t queries, table_stride;
    uint64_t page_bytes;
    deep_gemm::gm_ptr<uint8_t, deep_gemm::Major::K> q, cache;
#if defined(__NPU_ARCH__)
    __gm__ int16_t* q_scales;
    deep_gemm::gm_ptr<ScoreBf16, deep_gemm::Major::K> weights, logits;
    __gm__ uint32_t *lengths, *table, *indices, *metadata;
#else
    int16_t* q_scales;
    deep_gemm::gm_ptr<ScoreBf16, deep_gemm::Major::K> weights, logits;
    uint32_t *lengths, *table, *indices, *metadata;
#endif
};

#if defined(__NPU_ARCH__)
template<bool FP4, unsigned Page, bool AscendLayout>
__aicore__ inline void index_score(const ScoreArgs& a) {
    static_assert(Page == 64 || Page == 128);
    deep_gemm::paged_mqa_logits_impl_stage<FP4, 32, 128, Page,
        FP4 ? 512 : 256, FP4 ? 64 : 128, 2, 2, 4, AscendLayout>(
        a.queries, a.table_stride, a.page_bytes, a.q, a.q_scales,
        a.cache, a.weights, a.logits, a.lengths, a.table, a.indices, a.metadata);
}
#endif
} // namespace mega::v41
