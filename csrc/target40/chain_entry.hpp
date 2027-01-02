#pragma once
#include "hc.hpp"
#include "ep8_w4a4.hpp"
#include "chain_bind.hpp"
#ifdef MEGA_BACKBONE
#include "target40/v9_sync.hpp"
#endif

namespace mega::v41 {
__aicore__ inline void run_expert(const ExpertLayer& e,ResidualState state,uintptr_t wo,
                                  uintptr_t trace_ids=0,uintptr_t trace_weights=0,
                                  __gm__ uint32_t* ready=nullptr,unsigned epoch=0) {
    Gate gate{};
    const auto hc=expert_args(e,state,wo,gate);
#if MEGA_V10_HC
    hc_expert_b64(hc,ready,epoch);
#else
    hc_expert_b64(hc);
#endif
#ifdef MEGA_BACKBONE
    if (ready) {
        if constexpr (MEGA_V9_SYNC>=2) {
            v9::edge<v9::Ticket>();
            v9::publish(ready,epoch);
            gate_b64<true>(gate,ready,epoch);
        } else {
            v9::edge<v9::Vector>();
            gate_b64<true>(gate);
        }
        // POD consumes all BF16 routes, FP4 activations and their scales.
        v9::edge<v9::Vector>();
    } else
#endif
    {
        join_grid();
        gate_b64<true>(gate);
        join_grid();
    }
#if defined(MEGA_BACKBONE) || defined(MEGA_KV_HOST)
    if (trace_ids) {
        if ASC_IS_AIV {
            asc_vf_call<kv::backbone::copy_routes>(dim3(256,1,1),
                asc_get_block_idx()*2+asc_get_sub_block_id(),gate.gate.topk_idx,gate.gate.topk_weights,
                reinterpret_cast<__gm__ int64_t*>(trace_ids),reinterpret_cast<__gm__ float*>(trace_weights));
        }
        join_grid();
    }
#endif
    // Only the POD stage owns peer progress. A grid join is local to this rank.
    ep8_w4a4<false>(reinterpret_cast<__gm__ bfloat16_t*>(e.moe),
        reinterpret_cast<__gm__ int32_t*>(e.stats),e.weights,64,10.f,e.sym,nullptr,0.f,epoch==1);
#if defined(MEGA_BACKBONE) && MEGA_V9_SYNC==3
    if (ready) v9::edge<v9::LocalRelease>();
    else
#endif
        join_grid();
}

__aicore__ inline void post_wo(const ExpertLayer& e,ResidualState state,uintptr_t wo,
                              uintptr_t fp8,uintptr_t sf) {
    run_expert(e,state,wo);
    hc_b64<false>(projection_args(e,fp8,sf));
    join_grid();
}

__global__ __mix__(1,2) void decode_chain(AttentionPair a,Chain c,kv::online::Buffer partial) {
    AscendC::InitSocState();
    ResidualState state=c.initial;
    #pragma unroll 1
    for (unsigned l=0;l<2;++l) {
        attention_v7_layer<true>(a,l,partial);
        const auto& q=a.layers[1].qkv;
        post_wo(c.layer[l],state,reinterpret_cast<uintptr_t>(a.layers[l].wo.y),
                l ? c.final_fp8 : reinterpret_cast<uintptr_t>(q.x),
                l ? c.final_sf : reinterpret_cast<uintptr_t>(q.x_sf));
        state=c.layer[l].projection.next;
    }
}
} // namespace mega::v41

extern "C" int mega_chain_validate(const uintptr_t* v,unsigned n,unsigned rank) {
    return mega::v41::valid_chain(v,n,rank) ? 0 : -1;
}
extern "C" int mega_chain_ep8(void** t,unsigned count,uint64_t* mirror,unsigned pages,
                               unsigned pitch,unsigned ipitch,unsigned wpitch,unsigned stride,
                               void** z,unsigned nz,uint64_t* partial,unsigned bytes,
                               uintptr_t* v,unsigned n,unsigned rank,aclrtStream stream) {
    using namespace mega::v41;
    if (!valid_attention(t,count,mirror,pages,pitch,ipitch,wpitch,stride,z,nz)
        || !valid_chain(v,n,rank) || !partial || reinterpret_cast<uintptr_t>(partial)%32
        || bytes!=kv::online::Bytes) return -1;
    auto args=bind_attention(t,mirror,pages,pitch,ipitch,wpitch,stride,z,stream);
    auto chain=bind_chain(v,rank);
    mega::v41::decode_chain<<<32,0,stream>>>(args,chain,partial);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
