#pragma once
#include "v12_config.hpp"
#include "v11.hpp"

namespace mega::v41::v12 {
using v10::Slots;
// One generation per layer. Different slot for each monotonically wider
// interval: a fast reader never destroys a slower reader's narrower proof.
constexpr unsigned Mid=v11::End, Rows=Mid+5*32, Stripe=Rows+2*32, End=Stripe+2*4;
static_assert(End*32<=64*512);
#ifndef MEGA_KV_HOST
__aicore__ inline void reset(Slots p) {
    if ASC_IS_AIV {
        for(unsigned i=Mid+v10::lane();i<End;i+=64) {
            if ((MEGA_V12_WO==2 && i<Rows) ||
                (MEGA_V12_QA==1 && i>=Rows) || (MEGA_V12_QA==2 && i>=Stripe))
                asc_store_dev(p+32*i,uint32_t{0});
        }
        asc_sync_data_barrier(DSB_DDR);
    }
}
// Called on AIC after both local AIV MidStored credits. Retain the native
// self-forwarding and the original cyclic, FP32 accumulation order.
__aicore__ inline void mid_publish(Slots p,unsigned core,unsigned epoch) {
    asc_sync_pipe(PIPE_ALL);
    v10::post(p,Mid+core,epoch);
}
// At step d=2^level core c already owns [c,c+d). Import [c+d,c+2d)
// from that interval's owner before issuing its first GM read. No final
// broadcast: each consumer stops after learning its own last 16 tiles.
__aicore__ inline void mid_extend(Slots p,unsigned core,unsigned d,unsigned epoch) {
    unsigned level=d==1 ? 0 : d==2 ? 1 : d==4 ? 2 : d==8 ? 3 : 4;
    unsigned base=Mid+32*level;
    v10::await(p,base+((core+d)&31),1,1,epoch);
    if(d<16) v10::post(p,base+32+core,epoch);
}
// A stripe is 16 rows of *both* packed FP8 data and MX pairs. AIV1 keeps
// the KV rows of its original team. Do not let a Q writer wait on the
// other K slice: both releases can progress in the producer's program order.
__aicore__ inline void qa_publish(Slots p,unsigned core,unsigned slice,unsigned epoch) {
    asc_sync_pipe(PIPE_ALL);
    if constexpr (MEGA_V12_QA==1) {
        const unsigned base=Rows+32*slice;
        v10::post(p,base+core,epoch);
        if(core%8) return;
        v10::await(p,base+core+1,7,1,epoch);
        v10::post(p,Stripe+4*slice+core/8,epoch);
    } else {
        v10::post(p,Stripe+4*slice+core,epoch);
    }
}
__aicore__ inline void qa_read(Slots p,unsigned stripe,unsigned slice,unsigned epoch) {
    v10::await(p,Stripe+4*slice+stripe,1,1,epoch);
}
#else
__aicore__ inline void reset(Slots) {}
#endif
} // namespace mega::v41::v12
