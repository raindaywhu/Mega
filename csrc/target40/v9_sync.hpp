#pragma once
#include "v9_config.hpp"

namespace mega::v41::v9 {
// The names describe the producer set, not just who issues a wait.
// Never reduce the participants of an upstream FFTS event.
enum Edge { Grid, Vector, Cube, Team, LocalRelease, Ticket, Tail, Heads, Scales, InputRows, OutputCols };

__aicore__ inline unsigned flash_row(unsigned team,unsigned lane) {
    // Match the decode iterator. v10 groups adjacent rows in one team.
#if MEGA_V10_Q || MEGA_V10_W
    return 2*team+lane;
#else
    return team+32*lane;
#endif
}

template<Edge Kind>
__aicore__ inline void edge() {
    constexpr Edge mode=MEGA_V9_SYNC==0 ? Grid : Kind;
    if constexpr (mode==Grid) {
        join_grid();
    } else {
#ifdef MEGA_KV_HOST
        record_edge(mode);
#else
        if constexpr (mode==Scales) {
            // V->C 3 is free even while Flash drains. Acknowledge on 12
            // only after BOTH V lanes have retired their Flash credits.
            // Neither Wo variant seeds C->V 12. Do not send C->V 3 twice.
            asc_sync_pipe(PIPE_ALL);
            if ASC_IS_AIC {
                cross_core_wait_flag_2aiv<PIPE_S>(3);
                cross_core_set_flag_2aiv<PIPE_S>(12);
            } else {
                AscendC::CrossCoreSetFlag<4,PIPE_S>(3);
                AscendC::CrossCoreWaitFlag<4,PIPE_S>(12);
            }
            asc_sync_pipe(PIPE_ALL);
        } else if constexpr (mode==Cube || mode==LocalRelease || mode==OutputCols) {
            // Wo: only FIX writes y. The AIC has already joined its local
            // AIVs at kODrainSlot. POD: reuse kPayloadRetiredID, which now
            // follows BOTH output stores and local reader retirement.
            // Next HC consumes layer_input on the vector side. Keeping the
            // wait on FIX lets independent MTE2 FN/residual loads issue early.
            asc_sync_pipe(PIPE_ALL);
            if ASC_IS_AIC {
                if constexpr (mode==Cube) {
                    asc_sync_inter_arrive(PIPE_FIX,3);
                    asc_sync_inter_wait(PIPE_FIX,3);
                }
                cross_core_set_flag_2aiv<PIPE_FIX>(15);
            } else {
                AscendC::CrossCoreWaitFlag<4,PIPE_S>(15);
                asc_sync_pipe(PIPE_ALL);
            }
        } else if constexpr (mode==Vector || mode==Team || mode==Heads || mode==InputRows) {
            // Vector phase ACK 12 avoids the *next* QKV weight / MQA SF
            // free flags (including 3). Team ACK 3 is unused by Flash.
            constexpr unsigned ack=(mode==Vector || mode==InputRows) ? 12 : 3;
            // Vector producers rendezvous before notifying their local Cube.
            // A Team edge has no cross-team dependency. Always acknowledge
            // before a Vector can recycle UB or issue new intra events.
            asc_sync_pipe(PIPE_ALL);
            if ASC_IS_AIV {
                if constexpr (mode==Vector) {
                    asc_sync_inter_arrive(PIPE_MTE3,3);
                    asc_sync_inter_wait(PIPE_S,3);
                }
                AscendC::CrossCoreSetFlag<4,PIPE_S>(12);
                AscendC::CrossCoreWaitFlag<4,PIPE_S>(ack);
            } else {
                cross_core_wait_flag_2aiv<PIPE_S>(12);
                cross_core_set_flag_2aiv<PIPE_S>(ack);
            }
            asc_sync_pipe(PIPE_ALL);
        } else {
            // Ticket consumers wait inside the Gate K loop. The terminal
            // collapse has private outputs, with no in-kernel reader.
            asc_sync_pipe(PIPE_ALL);
        }
#endif
    }
}

// One cache line per (8 rows,1024 columns) NormQuant producer.
// Scratch is the unused v6 READ_IDS buffer, [64,512] int32 in this ABI.
// The first HC -> QKV publication follows reset even for repeat launches.
__aicore__ inline void publish(__gm__ uint32_t* slots,unsigned generation) {
#if MEGA_V9_SYNC>=2 && !defined(MEGA_KV_HOST)
    if ASC_IS_AIV {
        unsigned lane=asc_get_block_idx()*2+asc_get_sub_block_id();
        if (lane<40) {
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(slots+32*lane,generation);
            asc_sync_data_barrier(DSB_DDR);
        }
    }
#endif
}
} // namespace mega::v41::v9
