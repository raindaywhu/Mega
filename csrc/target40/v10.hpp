#pragma once
#include "v10_config.hpp"

namespace mega::v41::v10 {
// 128-byte spacing, in the dead diagnostic READ_IDS area. Slots 0..39
// belong to v9 Gate. No shared counter, RMW, or monotone (>=) comparison.
constexpr unsigned Raw=40, Scale=Raw+64, Output=Scale+4, Input=Output+32, End=Input+40;
static_assert(End*32<=64*512);
using Slots=__gm__ uint32_t*;

#ifndef MEGA_KV_HOST
__aicore__ inline unsigned lane() {
    return 2*asc_get_block_idx()+asc_get_sub_block_id();
}
__aicore__ inline void post(Slots p,unsigned i,unsigned epoch) {
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(p+32*i,epoch);
    asc_sync_data_barrier(DSB_DDR);
}
// One timeout budget per consumer range, matching the upstream Gate guard.
__aicore__ inline void await(Slots p,unsigned first,unsigned count,unsigned step,unsigned epoch) {
    auto start=uint64_t(asc_get_system_cycle());
    for (unsigned j=0;j<count;++j) {
        while (asc_load_dev(p+32*(first+j*step))!=epoch) {
            if (uint64_t(asc_get_system_cycle())-start>=60000000000ull) trap();
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}
__aicore__ inline void reset(Slots p) {
    // Layer zero keeps the original HC publication, so all resets precede
    // the earliest observer. Each launch starts again at epoch one.
    if ASC_IS_AIV {
        for (unsigned i=Raw+lane();i<End;i+=64) asc_store_dev(p+32*i,uint32_t{0});
        asc_sync_data_barrier(DSB_DDR);
    }
}
__aicore__ inline void publish_input(Slots p,unsigned epoch) {
    if ASC_IS_AIV {
        asc_sync_pipe(PIPE_ALL);
        if (lane()<40) post(p,Input+lane(),epoch);
    }
}
__aicore__ inline void publish_output(Slots p,unsigned epoch) {
    if ASC_IS_AIC {
        asc_sync_pipe(PIPE_ALL);
        post(p,Output+asc_get_block_idx(),epoch);
    }
}
// Local producers have finished both adjacent decode jobs. Only one
// transposer per 16 rows waits, and only for the 8 teams in its stripe.
__aicore__ inline unsigned transpose_start(Slots p,unsigned epoch) {
    unsigned v=lane();
    asc_sync_pipe(PIPE_ALL);
    post(p,Raw+v,epoch);
    if (v%16) return 64;
    await(p,Raw+v,16,1,epoch);
    return v;
}
__aicore__ inline void transpose_done(Slots p,unsigned epoch,unsigned row) {
    asc_sync_pipe(PIPE_ALL);
    post(p,Scale+row/16,epoch);
}
#else
__aicore__ inline void reset(Slots) {}
__aicore__ inline void publish_input(Slots,unsigned) {}
__aicore__ inline void publish_output(Slots,unsigned) {}
#endif
} // namespace mega::v41::v10
