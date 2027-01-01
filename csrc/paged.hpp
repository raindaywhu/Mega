// Included in namespace mega. AIV1 specializes in moving pages, AIV0 owns the
// complete softmax state. Their independent programs share no UB or GM scratch.
// Two score buffers, two probability buffers, masks, sink, two stats,
// two PV buffers and one online state. UB offsets in bytes.
constexpr unsigned P_SCORE_BYTES = MAXR * N * 4;
constexpr unsigned P_PROB_BYTES = MAXR * N * 2;
constexpr unsigned P_STAT_BYTES = MAXR * STAT * 4;
constexpr unsigned V_SCORE = 0;
constexpr unsigned V_PROB = V_SCORE + 2 * P_SCORE_BYTES;
constexpr unsigned V_MASK = V_PROB + 2 * P_PROB_BYTES;
constexpr unsigned V_SINK = V_MASK + 1024;
constexpr unsigned V_STATS = V_SINK + 128;
constexpr unsigned V_RESULT = V_STATS + 2 * P_STAT_BYTES;
constexpr unsigned V_STATE = V_RESULT + 2 * MAXR * D * 4;
constexpr unsigned DONE_PAIR = 7, FILLED = 8, RELEASED = 11;
static_assert(L1KV + 3*KV_BYTES <= 512*1024);
static_assert(V_STATE + MAXR*(D+STAT)*4 <= 253952);

// Each ready or release event has exactly one producer and one consumer.
// Keep event ids immediate even for the three-slot modulo ring.
template<bool Send, bool OnCube>
__aicore__ inline void ring_event(unsigned slot) {
    constexpr unsigned base = (OnCube ? BANK : 0) + (Send == OnCube ? RELEASED : FILLED);
    if constexpr (Send) {
        constexpr auto role_pipe = OnCube ? PIPE_FIX : PIPE_MTE3;
        if (!slot) asc_sync_intra_arrive(role_pipe, base);
        else if (slot==1) asc_sync_intra_arrive(role_pipe, base+1);
        else asc_sync_intra_arrive(role_pipe, base+2);
    } else {
        constexpr auto role_pipe = OnCube ? PIPE_MTE1 : PIPE_MTE2;
        if (!slot) asc_sync_intra_wait(role_pipe, base);
        else if (slot==1) asc_sync_intra_wait(role_pipe, base+1);
        else asc_sync_intra_wait(role_pipe, base+2);
    }
}

// Two 16-row staging buffers let MTE2 (GM->UB) and MTE3 (UB->L1) overlap:
// while stripe s is being written to L1, stripe s+1 is already being fetched.
// Consecutive physical rows are still coalesced into one GM read (the SWA tile
// is usually one or two long runs), and masked rows reuse a single UB zero row.
template<unsigned Depth>
__aicore__ inline void stage_pages(__gm__ bfloat16_t* cmp, __gm__ bfloat16_t* window,
                                  __gm__ bfloat16_t* zero, __gm__ int32_t* slots,
                                  unsigned cmp_rows, unsigned win_rows, unsigned count) {
    auto* ids = BUF(__ubuf__, int32_t, 0);
    constexpr unsigned Stripe = 16, Rows0 = 1024, Rows1 = Rows0 + Stripe*D*2;
    constexpr unsigned Padding = Rows1 + Stripe*D*2;
    static_assert(Padding + D*2 <= 128*1024);
    auto* padding = BUF(__ubuf__, bfloat16_t, Padding);
    asc_copy_gm2ub_align(padding, zero, D*2);
    unsigned stripe = 0;
    for (unsigned i=0; i<count; ++i) {
        const unsigned buf = i % Depth;
        if (i>=Depth) ring_event<false,false>(buf);
        auto* bank = i==1 ? window : cmp;
        const unsigned bound = i==1 ? win_rows : cmp_rows;
        asc_copy_gm2ub_align(ids, slots+i*N, N*sizeof(int32_t));
        FENCE(PIPE_MTE2, PIPE_S);
        for (unsigned base=0; base<N; base+=Stripe,++stripe) {
            const unsigned b = stripe & 1;
            const event_t ready = static_cast<event_t>(b ? EVENT_ID1 : EVENT_ID0);
            const event_t free = static_cast<event_t>(b ? EVENT_ID3 : EVENT_ID2);
            auto* rows = BUF(__ubuf__, bfloat16_t, b ? Rows1 : Rows0);
            if (stripe>=2) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, free);
            for (unsigned j=0; j<Stripe;) {
                const unsigned id = static_cast<unsigned>(ids[base+j]);
                unsigned run = 1;
                if (id<bound) {
                    while (j+run<Stripe && id+run<bound &&
                           static_cast<unsigned>(ids[base+j+run])==id+run) ++run;
                    asc_copy_gm2ub_align(rows+j*D, bank+static_cast<uint64_t>(id)*D, run*D*2);
                }
                j += run;
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ready);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ready);
            // Row-major BF16 to NZ. Destination jumps N rows per 16 columns.
            for (unsigned j=0; j<Stripe; ++j) {
                auto* src = static_cast<unsigned>(ids[base+j])<bound ? rows+j*D : padding;
                asc_copy_ub2l1(BUF(__cbuf__,void,L1KV+buf*KV_BYTES+(base+j)*32),
                               src, D/16, 1, 0, N-1);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, free);
        }
        ring_event<true,false>(buf);
    }
    // Drain the two outstanding free credits so event counters reset per team.
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
}

template<unsigned Slot, unsigned Depth, unsigned Rows, bool Ping>
__aicore__ inline void score_tile(unsigned tile,unsigned count) {
    if (tile>=count) return;
    const unsigned buf = tile%Depth;
    ring_event<false,true>(buf);
    qk_math<0,Slot,1+Slot,Rows,Ping>(BUF(__cbuf__, bfloat16_t, L1KV+buf*KV_BYTES),Slot*P_SCORE_BYTES);
}

template<unsigned Slot, unsigned Depth, unsigned Rows, bool Ping>
__aicore__ inline void value_tile(unsigned tile,unsigned count) {
    if (tile>=count) return;
    const unsigned buf = tile%Depth;
    pv_math<0,Slot,3+Slot,5+Slot,Rows,Ping>(BUF(__cbuf__, bfloat16_t, L1KV+buf*KV_BYTES),
                                 V_RESULT+Slot*Rows*D*4);
    // Only grant a credit if another tile will reuse the slot.
    if (tile+Depth<count) ring_event<true,true>(buf);
}

__simd_vf__ inline void slot_mask(__ubuf__ int32_t* ids,__ubuf__ float* valid,int32_t size) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t end = asc_duplicate_scalar(size, all);
    vector_int32_t low = asc_duplicate_scalar(int32_t(-1), all);
    vector_float one=asc_duplicate_scalar(1.f,all),zero=asc_duplicate_scalar(0.f,all);
    for (uint16_t j=0;j<N;j+=VEC) {
        vector_int32_t x=asc_loadalign(ids+j);
        vector_float live=asc_select(one,zero,asc_lt(low,x,all));
        asc_storealign(valid+j,asc_select(live,zero,asc_lt(x,end,all)),all);
    }
}

__aicore__ inline unsigned tail_bound(unsigned tile, unsigned cmp_rows, unsigned win_rows) {
    return tile == 1 ? win_rows : cmp_rows;
}
__aicore__ inline bool live_gm(__gm__ int32_t* selected, unsigned tile, unsigned bound) {
    auto* row = selected + static_cast<uint64_t>(tile) * N;
    for (unsigned j = 0; j < N; ++j) {
        const int32_t id = row[j];
        if (id >= 0 && static_cast<unsigned>(id) < bound) return true;
    }
    return false;
}
__simd_vf__ inline void live_vec(__ubuf__ int32_t* ids, __ubuf__ float* out, int32_t size) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t end = asc_duplicate_scalar(size, all);
    vector_int32_t low = asc_duplicate_scalar(int32_t(-1), all);
    vector_float one = asc_duplicate_scalar(1.f, all), zero = asc_duplicate_scalar(0.f, all);
    vector_float any = zero;
    for (uint16_t j = 0; j < N; j += VEC) {
        vector_int32_t x = asc_loadalign(ids + j);
        vector_float live = asc_select(one, zero, asc_lt(low, x, all));
        live = asc_select(live, zero, asc_lt(x, end, all));
        any = asc_max(any, live, all);
    }
    asc_storealign(out, any, all);
}

template<unsigned Rows>
__simd_vf__ inline void finalize_empty(__ubuf__ float* state, __ubuf__ float* sinks) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t h = 0; h < Rows; ++h) {
        auto* old = state + Rows*D + h*STAT;
        vector_float m = asc_loadalign_brc_elem(old);
        vector_float z = asc_loadalign_brc_elem(old + 8);
        vector_float sink = asc_loadalign_brc_elem(sinks + h);
        vector_float high = asc_max(m, sink, all);
        vector_float a = asc_exp(asc_sub(m, high, all), all);
        vector_float zn = asc_add(asc_mul(a, z, all), asc_exp(asc_sub(sink, high, all), all), all);
        a = asc_div(a, zn, all);
        for (uint16_t col = 0; col < D; col += VEC) {
            const unsigned off = h*D + col;
            asc_storealign(state + off, asc_mul(a, asc_loadalign(state + off), all), all);
        }
    }
}

template<unsigned Rows>
struct VectorContext {
    __gm__ int32_t* ids;
    unsigned cmp_rows;
    unsigned win_rows;
    float scale;
    unsigned active;

    template<unsigned Slot>
    __aicore__ inline void normalize(unsigned tile,unsigned) {
        if (tile>=active) return;
        constexpr unsigned M = Rows < 16 ? 16 : Rows;
        auto* idx=BUF(__ubuf__,int32_t,V_MASK+512);
        auto* mask=BUF(__ubuf__,float,V_MASK);
        auto* p=BUF(__ubuf__,bfloat16_t,V_PROB+Slot*P_PROB_BYTES);
        auto* stats=BUF(__ubuf__,float,V_STATS+Slot*P_STAT_BYTES);
        // Keep the id staging area live through slot_mask.
        asc_copy_gm2ub_align(idx,ids+tile*N,N*sizeof(int32_t));
        FENCE(PIPE_MTE2,PIPE_V);
        slot_mask(idx,mask,static_cast<int32_t>(tile==1 ? win_rows : cmp_rows));
        asc_sync_pipe(PIPE_V);
        asc_sync_intra_wait(PIPE_V,1+Slot);
        probabilities<Rows>(BUF(__ubuf__,float,V_SCORE+Slot*P_SCORE_BYTES),mask,p,stats,scale);
        FENCE(PIPE_V,PIPE_MTE3);
        for (unsigned h=0; h<Rows; ++h) {
            asc_copy_ub2l1(BUF(__cbuf__,void,L1P+Slot*PROB_BYTES+h*32),p+h*N,8,1,0,M-1);
        }
        asc_sync_intra_arrive(PIPE_MTE3,3+Slot);
        FENCE(PIPE_V,PIPE_MTE2);
    }

    template<unsigned Slot>
    __aicore__ inline void accumulate(unsigned tile,unsigned count) {
        auto* value=BUF(__ubuf__,float,V_RESULT+Slot*Rows*D*4);
        auto* stats=BUF(__ubuf__,float,V_STATS+Slot*P_STAT_BYTES);
        auto* state=BUF(__ubuf__,float,V_STATE);
        auto* sink=BUF(__ubuf__,float,V_SINK);
        if (tile>=active) {
            finalize_empty<Rows>(state,sink);
            asc_sync_pipe(PIPE_V);
            return;
        }
        asc_sync_intra_wait(PIPE_V,5+Slot);
        if (!tile) merge<true,false,Rows>(state,value,stats,sink);
        else if (tile+1==count) merge<false,true,Rows>(state,value,stats,sink);
        else merge<false,false,Rows>(state,value,stats,sink);
        asc_sync_pipe(PIPE_V);
    }
};

#include "plans.inc"

// Team boundary rendezvous. A block may serve several teams in sequence when
// teams exceeds the co-resident 1C2V block limit. Drain all pipes of this role,
// then have AIC wait for both AIVs and acknowledge them, so L1/UB/L0 slots are
// free before the next team writes them. Event ids 14/15 are unused by plans.
__aicore__ inline void team_boundary() {
    asc_sync_pipe(PIPE_ALL);
    if ASC_IS_AIC {
        asc_sync_intra_wait(PIPE_S, 14);
        asc_sync_intra_wait(PIPE_S, 14 + BANK);
        asc_sync_intra_arrive(PIPE_S, 15);
        asc_sync_intra_arrive(PIPE_S, 15 + BANK);
    } else {
        asc_sync_intra_arrive(PIPE_S, 14);
        asc_sync_intra_wait(PIPE_S, 15);
    }
}

template<class Plan, unsigned Rows>
__global__ __mix__(1,2) __schedmode__(1) void paged(
    __gm__ bfloat16_t* q, __gm__ bfloat16_t* cmp, __gm__ bfloat16_t* win, __gm__ int32_t* slots,
    __gm__ float* sink, __gm__ bfloat16_t* zero, __gm__ float* out, unsigned teams, unsigned groups,
    unsigned count, unsigned cmp_rows,unsigned win_rows,float scale) {
    asc_init();
    const unsigned grid=static_cast<unsigned>(block_num);
    for (unsigned team=static_cast<unsigned>(block_idx); team<teams; team+=grid) {
        auto* selected=slots+static_cast<uint64_t>(team/groups)*count*N;
        const unsigned tail=count-1;
        const unsigned bound=tail_bound(tail,cmp_rows,win_rows);
        if ASC_IS_AIC {
#ifdef MEGA_HOST_TEST
            const bool tail_live=live_gm(selected,tail,bound);
#else
            asc_sync_intra_wait(PIPE_S,0);
            const bool tail_live=out[static_cast<uint64_t>(team)*Rows*D]!=0.f;
#endif
            const unsigned active=tail_live ? count : count-1;
            load_nz(BUF(__cbuf__,bfloat16_t,0),q+team*Rows*D,Rows,Rows < 16 ? 16 : Rows);
            FENCE(PIPE_MTE2,PIPE_MTE1);
            for (unsigned i=0; i<active; i+=2) {
                Plan::template issue<Rows>(i,active);
                if constexpr (Plan::drain) asc_sync_intra_wait(PIPE_MTE1,DONE_PAIR);
            }
        }
        if ASC_IS_AIV {
            if (asc_get_sub_block_id()==0) {
                asc_copy_gm2ub_align(BUF(__ubuf__,float,V_SINK),sink+(team%groups)*Rows,Rows*4);
#ifdef MEGA_HOST_TEST
                const bool tail_live=live_gm(selected,tail,bound);
#else
                auto* idx=BUF(__ubuf__,int32_t,V_MASK+512);
                auto* flag=BUF(__ubuf__,float,V_MASK);
                asc_copy_gm2ub_align(idx,selected+static_cast<uint64_t>(tail)*N,N*sizeof(int32_t));
                FENCE(PIPE_MTE2,PIPE_V);
                live_vec(idx,flag,static_cast<int32_t>(bound));
                FENCE(PIPE_V,PIPE_S);
                const bool tail_live=flag[0]>0.f;
                flag[0]=tail_live ? 1.f : 0.f;
                FENCE(PIPE_S,PIPE_MTE3);
                asc_copy_ub2gm_align(out+static_cast<uint64_t>(team)*Rows*D,flag,32);
                asc_sync_intra_arrive(PIPE_MTE3,0);
#endif
                const unsigned active=tail_live ? count : count-1;
                VectorContext<Rows> v{selected,cmp_rows,win_rows,scale,active};
                for (unsigned i=0; i<count; i+=2) {
                    Plan::consume(v,i,count);
                    if constexpr (Plan::drain) {
                        FENCE(PIPE_V,PIPE_MTE3);
                        asc_sync_intra_arrive(PIPE_MTE3,DONE_PAIR);
                    }
                }
                FENCE(PIPE_V,PIPE_MTE3);
                asc_copy_ub2gm_align(out+team*Rows*D,BUF(__ubuf__,float,V_STATE),Rows*D*4);
            } else {
#ifdef MEGA_HOST_TEST
                const bool tail_live=live_gm(selected,tail,bound);
#else
                auto* idx=BUF(__ubuf__,int32_t,0);
                auto* flag=BUF(__ubuf__,float,512);
                asc_copy_gm2ub_align(idx,selected+static_cast<uint64_t>(tail)*N,N*sizeof(int32_t));
                FENCE(PIPE_MTE2,PIPE_V);
                live_vec(idx,flag,static_cast<int32_t>(bound));
                FENCE(PIPE_V,PIPE_S);
                const bool tail_live=flag[0]>0.f;
#endif
                const unsigned active=tail_live ? count : count-1;
                stage_pages<Plan::depth>(cmp,win,zero,selected,cmp_rows,win_rows,active);
            }
        }
        team_boundary();
    }
}
