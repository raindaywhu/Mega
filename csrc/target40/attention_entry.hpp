#pragma once
#include "projections.hpp"
#include "c2.hpp"

// B64, two independent sets of weights, one reusable workspace. Input activation
// for L3 remains externally supplied at the attention-only milestone.
namespace mega::v41 {
struct AttentionLayer { QKV qkv; Wo wo; };
struct AttentionPair {
    AttentionLayer layers[2];
    Flash::Params p;
    Flash::AuxParams aux;
    ScoreArgs score;
    kv::Table table;
    C2Args c2;
};

// qkv_b64 owns the SWA writes here. Leaving both window writers active would
// silently discard the result of the actual KV projection.
__aicore__ inline void attention_pair(const AttentionPair& a) {
    auto p = a.p;
    #pragma unroll 1
    for (unsigned l=0; l<2; ++l) {
        const auto& layer = a.layers[l];
        if (l==0) qkv_index_b64(layer.qkv);
        else qkv_b64(layer.qkv);
        join_grid();
        if (l==0) {
            c2_b64(a.c2);
            join_grid();
            if ASC_IS_AIV {
                unsigned b=asc_get_block_idx()*2 + asc_get_sub_block_id();
                asc_vf_call<kv::prepare_index>(dim3(256,1,1),a.table,b,
                    reinterpret_cast<__gm__ float*>(a.c2.projection.addr),reinterpret_cast<__gm__ uint16_t*>(layer.qkv.q),
                    layer.qkv.cos_sin,layer.qkv.positions);
            }
            join_grid();
            publish_kv(a.score,a.table,p.stride_extra_kv_block,0,layer.qkv.eps_hi);
        } else
            consume_kv(a.table,a.score.table_stride,p.stride_extra_kv_block,p.stride_kv_block,false);
        p.stride_q_b = l==0 ? 36864 : 32768;
        p.indices = a.p.indices + l*64*128;
        p.attn_sink = a.p.attn_sink + l*64;
        flash_wo_b64(p,a.aux,layer.wo);
    }
}
__global__ __mix__(1,2) void decode_attention(AttentionPair a) {
    AscendC::InitSocState();
    attention_pair(a);
}
} // namespace mega::v41

#include "attention_bind.hpp"
extern "C" int mega_attention_pair(void** t, unsigned count, uint64_t* mirror, unsigned pages,
                                   unsigned pitch, unsigned ipitch, unsigned wpitch, unsigned stride,
                                   void** z, unsigned nz, aclrtStream stream) {
    using namespace mega::v41;
    if (!valid_attention(t,count,mirror,pages,pitch,ipitch,wpitch,stride,z,nz)) return -1;
    auto args = bind_attention(t,mirror,pages,pitch,ipitch,wpitch,stride,z,stream);
    mega::v41::decode_attention<<<32,219392,stream>>>(args);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
