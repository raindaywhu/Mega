#pragma once

namespace mega::v41 {
// Same static team assignment in both ablations. The full-score control
// keeps v6's selector. The online version never dereferences t[LOGITS].
template<bool Online>
__aicore__ inline void attention_v7_layer(const AttentionPair& a,unsigned l,kv::online::Buffer partial) {
    const auto& layer=a.layers[l];
    auto p=a.p;
    if (!l) qkv_index_b64(layer.qkv);
    else qkv_b64(layer.qkv);
    join_grid();
    if (!l) {
        c2_b64(a.c2);
        join_grid();
        auto score=a.score;
        auto* scratch=reinterpret_cast<__ubuf__ float*>(1024);
        unsigned b=0;
        if ASC_IS_AIV {
            b=asc_get_block_idx()*2+asc_get_sub_block_id();
            if constexpr (Online)
                asc_vf_call<kv::online::clear>(dim3(256,1,1),partial,b);
            asc_vf_call<kv::publish_row>(dim3(256,1,1),a.table,b,score.table_stride,
                unsigned(p.stride_extra_kv_block),unsigned(score.page_bytes),layer.qkv.eps_hi,scratch,
                reinterpret_cast<__gm__ const float*>(a.c2.projection.addr),
                reinterpret_cast<__gm__ const uint16_t*>(layer.qkv.q),layer.qkv.cos_sin,layer.qkv.positions);
        }
        join_grid();
        if constexpr (Online) {
            score.logits.addr=reinterpret_cast<uintptr_t>(partial);
            index_score_online(score);
        } else index_score<true,64,false>(score);
        join_grid();
        if ASC_IS_AIV {
            if constexpr (Online)
                asc_vf_call<kv::online::finish>(dim3(256,1,1),a.table,b,score.table_stride,partial,
                    reinterpret_cast<kv::online::Local>(scratch));
            else
                asc_vf_call<kv::select_lean>(dim3(256,1,1),a.table,b,score.table_stride,
                    unsigned(p.stride_extra_kv_block),unsigned(score.logits.stride_outer),
                    reinterpret_cast<__ubuf__ uint32_t*>(scratch));
        }
        join_grid();
    }
    p.stride_q_b=l ? 32768 : 36864;
    p.indices=a.p.indices+l*64*128;
    p.attn_sink=a.p.attn_sink+l*64;
    flash_wo_b64(p,a.aux,layer.wo);
}

__global__ __mix__(1,2) void decode_v7(AttentionPair a,kv::online::Buffer partial) {
    AscendC::InitSocState();
    if (partial) {
        attention_v7_layer<true>(a,0,partial);
        attention_v7_layer<true>(a,1,partial);
    } else {
        attention_v7_layer<false>(a,0,partial);
        attention_v7_layer<false>(a,1,partial);
    }
}
} // namespace mega::v41
extern "C" int mega_attention_v7(void** t,unsigned count,uint64_t* mirror,unsigned pages,
                                  unsigned pitch,unsigned ipitch,unsigned wpitch,unsigned stride,
                                  void** z,unsigned nz,uint64_t* partial,unsigned bytes,aclrtStream stream) {
    using namespace mega::v41;
    if (!valid_attention(t,count,mirror,pages,pitch,ipitch,wpitch,stride,z,nz)) return -1;
    if (partial ? (reinterpret_cast<uintptr_t>(partial)%32 || bytes!=kv::online::Bytes) : bytes!=0)
        return -2;
    auto args=bind_attention(t,mirror,pages,pitch,ipitch,wpitch,stride,z,stream);
    mega::v41::decode_v7<<<32,0,stream>>>(args,partial);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
