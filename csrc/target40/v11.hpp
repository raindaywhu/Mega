#pragma once
#include "v11_config.hpp"
#include "v10.hpp"

namespace mega::v41::v11 {
// Conservative separation: neither HC epilogue may consume a sibling's
// publication, even at the same layer epoch. All indices are in READ_IDS.
constexpr unsigned Attn=v10::End, Expert=Attn+64, Down=Expert+64, Ready=Down+28, End=Ready+2;
static_assert(End*32<=64*512);
#ifndef MEGA_KV_HOST
using v10::Slots;
__aicore__ inline void reset(Slots p) {
    if ASC_IS_AIV {
        for (unsigned i=Attn+v10::lane();i<End;i+=64)
            asc_store_dev(p+32*i,uint32_t{0});
        asc_sync_data_barrier(DSB_DDR);
    }
}
// L0 Attention uses the merged FFTS path even in row mode. The L0
// outer Vector edge completes all clears before the first ticket read.
template<unsigned Base>
__aicore__ inline void hc_rows(Slots p,unsigned epoch) {
    static_assert(Base==Attn || Base==Expert);
    const unsigned v=v10::lane();
    // Intra FIX -> MTE3 and both statistics stores precede this point.
    asc_sync_pipe(PIPE_ALL);
    v10::post(p,Base+v,epoch);
    // M8 x H1024 NormQuant on lanes 0..39. Reverse M8 Mix on 63..56.
    // All eight H640 splits contribute to the square sum, including
    // splits outside this norm task's own output columns.
    if(v<40 || v>=56) {
        const unsigned m=v<40 ? v/5 : 63-v;
        v10::await(p,Base+m,8,8,epoch);
    }
}
__aicore__ inline void down_done(Slots p,unsigned n,unsigned epoch) {
    asc_sync_pipe(PIPE_ALL);
    v10::post(p,Down+n,epoch);
}
// Local ready still orders the lifetime of the old L1/UB event rings.
// Two distinct leaders acquire 20 Q-A or 8 KV columns. Every consumer
// takes exactly one group publication, including teams with no down GEMM.
__aicore__ inline void down_read(Slots p,unsigned sub,unsigned epoch) {
    if(asc_get_block_idx()==0) {
        v10::await(p,Down+(sub ? 20 : 0),sub ? 8 : 20,1,epoch);
        v10::post(p,Ready+sub,epoch);
    } else {
        v10::await(p,Ready+sub,1,1,epoch);
    }
}
#else
__aicore__ inline void reset(v10::Slots) {}
#endif
} // namespace mega::v41::v11
