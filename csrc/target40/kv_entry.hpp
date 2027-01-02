#pragma once
#include "host_gm.hpp"
#include "index_score.hpp"
#include "kv_core.hpp"

namespace mega::v41 {
// Preconfigured 32 teams, one request per AIV. MQA owns both vector
// subblocks and the cube exclusively between the first two joins.
__aicore__ inline void publish_kv(ScoreArgs score, kv::Table t, unsigned pitch,
                               unsigned wpitch, float eps) {
    unsigned b = 0;
    if ASC_IS_AIV { b = asc_get_block_idx()*2 + asc_get_sub_block_id(); }
    auto* scratch = reinterpret_cast<__ubuf__ float*>(0);
    if ASC_IS_AIV {
        asc_vf_call<kv::produce>(dim3(256,1,1),t,b,score.table_stride,pitch,
                                unsigned(score.page_bytes),wpitch,eps,scratch);
    }
    join_grid();
    index_score<true,64,false>(score);
    join_grid();
    if ASC_IS_AIV {
        asc_vf_call<kv::select_rows>(dim3(256,1,1),t,b,score.table_stride,pitch,
                                     unsigned(score.logits.stride_outer),
                                     reinterpret_cast<__ubuf__ uint32_t*>(scratch));
    }
    join_grid();
}

__aicore__ inline void consume_kv(kv::Table t, unsigned pages, unsigned pitch, unsigned wpitch,
                                   bool write_window) {
    unsigned b = 0;
    if ASC_IS_AIV {
        b = asc_get_block_idx()*2 + asc_get_sub_block_id();
        asc_vf_call<kv::consume>(dim3(256,1,1),t,b,pages,pitch,write_window ? wpitch : 0u);
    }
    join_grid();
    if ASC_IS_AIV {
        asc_vf_call<kv::read_windows>(dim3(256,1,1),t,b,wpitch);
    }
    join_grid();
}

__global__ __mix__(1,2) void decode_kv(ScoreArgs score, __gm__ const uint64_t* t, unsigned pitch,
                                      unsigned wpitch, float eps) {
    AscendC::InitSocState();
    publish_kv(score,t,pitch,wpitch,eps);
    consume_kv(t,score.table_stride,pitch,wpitch,true);
}
} // namespace mega::v41

namespace mega::v41 {
inline ScoreArgs bind_score(void** t, unsigned pages, unsigned ipitch, unsigned stride) {
    using namespace kv;
    ScoreArgs score{64,pages,ipitch,
        host_gm<deep_gemm::gm_ptr<uint8_t, deep_gemm::Major::K>>(64,reinterpret_cast<uintptr_t>(t[Q])),
        host_gm<deep_gemm::gm_ptr<uint8_t, deep_gemm::Major::K>>(64,reinterpret_cast<uintptr_t>(t[INDEX_K])),
        static_cast<int16_t*>(t[QSF]),
        host_gm<deep_gemm::gm_ptr<ScoreBf16, deep_gemm::Major::K>>(32,reinterpret_cast<uintptr_t>(t[WEIGHT])),
        host_gm<deep_gemm::gm_ptr<ScoreBf16, deep_gemm::Major::K>>(stride,reinterpret_cast<uintptr_t>(t[LOGITS])),
        static_cast<uint32_t*>(t[LENGTH]),static_cast<uint32_t*>(t[PAGES]),
        static_cast<uint32_t*>(t[OWNERS]),static_cast<uint32_t*>(t[PARTITION])};
    return score;
}
} // namespace mega::v41

// One mixed launch. The host pointer array describes exactly the same storage
// as its device mirror. It is not a nested launch inside the device function.
extern "C" int mega_kv_pair(void** t, unsigned count, uint64_t* mirror, unsigned pages,
                            unsigned pitch, unsigned ipitch, unsigned wpitch,
                            unsigned stride, float eps, aclrtStream stream) {
    using namespace mega::v41;
    using namespace mega::v41::kv;
    if (!t || !mirror || count != COUNT || !pages || pages > 8192 || stride < pages*64 ||
        stride%256 || pitch < 64*288 || ipitch < 64*68 || wpitch < 128*528 ||
        (pitch|ipitch|wpitch)%32 || !(eps>0 && eps<=1)) return -1;
    for (unsigned i=0; i<count; ++i)
        if (!t[i] || reinterpret_cast<uintptr_t>(t[i])%32) return -2;
    auto score = bind_score(t,pages,ipitch,stride);
    mega::v41::decode_kv<<<32,219392,stream>>>(score,mirror,pitch,wpitch,eps);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
