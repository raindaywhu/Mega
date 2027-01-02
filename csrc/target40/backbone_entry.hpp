#pragma once
#include "sparse_stage.hpp"
#include "engram_mx.hpp"
#include "target40/v12.hpp"

namespace mega::v41::full {
using namespace kv::backbone;
using Partial=kv::online::Buffer;

// Host packs the same compiler's actual argument types, not ctypes replicas.
// Load one immutable record per iteration. No 40-way template expansion.
struct alignas(32) Record {
    AttentionPair attn;
    ExpertLayer expert;
    ResidualState init;
    uintptr_t zero,engram_w,trace_ids,trace_weights;
    kv::Table future_table;
    uintptr_t future_weight;
};
constexpr unsigned Words=sizeof(Record)/sizeof(uint32_t);
struct Encoded { uint32_t data[Words]; };
static_assert(sizeof(Encoded)==sizeof(Record) && __is_trivially_copyable(Record));

__aicore__ inline unsigned row_id() { return asc_get_block_idx()*2+asc_get_sub_block_id(); }

__aicore__ inline void engram_project(kv::Table t,uintptr_t weight) {
    if (reinterpret_cast<__gm__ const int*>(t[PACKED_MX])[0]) engram_mx_b64(t,weight);
    else project_b64<25600,6144>({{6144,t[EMB]},{6144,weight},{25600,t[EPROJ]}});
}

__aicore__ inline void pre_attention(const Record& rec,unsigned l,ResidualState src,uintptr_t x,unsigned engram) {
    const auto& a=rec.attn;
    const auto& q=a.layers[0].qkv;
    const auto& h=rec.expert.projection;
    auto t=a.table;
    if (engram<2) {
        if (engram==0 || !MEGA_V9_AHEAD) {
            if ASC_IS_AIV {
                auto* scratch=reinterpret_cast<__ubuf__ unsigned*>(1024);
                asc_vf_call<lookup>(dim3(256,1,1),t,row_id(),engram,scratch);
                if constexpr (MEGA_V9_AHEAD) {
                    asc_sync_pipe(PIPE_ALL);
                    asc_vf_call<lookup>(dim3(256,1,1),rec.future_table,row_id(),1u,scratch);
                }
            }
            v9::edge<v9::Vector>();
            if constexpr (MEGA_V9_AHEAD) {
                engram_project(rec.future_table,rec.future_weight);
                v9::edge<v9::Team>();
            }
            engram_project(t,rec.engram_w);
            v9::edge<v9::Vector>();
        }
        if ASC_IS_AIV {
            asc_vf_call<inject>(dim3(256,1,1),t,row_id(),reinterpret_cast<BF>(src.residual),
                reinterpret_cast<BF>(x),reinterpret_cast<FP>(src.post),reinterpret_cast<FP>(src.comb),
                reinterpret_cast<kv::Scratch>(1024));
        }
        v9::edge<v9::Vector>();
        // Keep the delayed FFN pre. The residual already includes its
        // previous FFN post and the current Engram contribution.
        src={t[MATERIAL],src.pre,rec.init.post,rec.init.comb};
        x=rec.zero;
    }
    deep_gemm::layout::mega_mhc::NormArgs n{
        64,{0},{0},0,0,{5120,h.bf16},{5120,reinterpret_cast<uintptr_t>(q.x)},
        {80,reinterpret_cast<uintptr_t>(q.x_sf)},64};
    hc_b64<false>(shifted_args<HC>(h,src,x,n),reinterpret_cast<v10::Slots>(t[kv::READ_IDS]),l+1);
    if (MEGA_V10_HC>=2 && l>0) {
        v10::publish_input(reinterpret_cast<v10::Slots>(t[kv::READ_IDS]),l+1);
        v9::edge<v9::InputRows>();
    } else {
        // This first publication also orders the cross-launch flag reset.
        v9::edge<v9::Vector>();
    }
}

__aicore__ inline void refresh(const AttentionPair& a,unsigned l,Partial partial,unsigned source) {
    auto t=a.table;
    auto s=a.score;
    const auto& q=a.layers[0].qkv;
    unsigned pitch=a.p.stride_extra_kv_block, stride=s.logits.stride_outer;
    bool online=source==2 || (MEGA_V9_PEAKS && source==1);
    // QKV and projection read the same normalized source. Their outputs
    // are disjoint. Only local scratch/events are recycled here.
    v9::edge<v9::Team>();
    if (source==2) c2_b64(a.c2);
    else if (source==1) project_b64<544,5120>(a.c2);
    else project_b64<32,5120>(a.c2);
    // Indexed Q and SWA were handed to both local AIVs by Team.
    // The projected rows are stored by the mixed GEMM's AIV epilogue.
    // The all-vector publication still gates the 8 indexed packs.
    v9::edge<MEGA_V10_Q ? v9::Vector : v9::Grid>();
    auto scratch=reinterpret_cast<kv::Scratch>(1024);
    if ASC_IS_AIV {
        if (online) asc_vf_call<kv::online::clear>(dim3(256,1,1),partial,row_id());
        auto* proj=reinterpret_cast<__gm__ const float*>(a.c2.projection.addr);
        auto* query=reinterpret_cast<__gm__ const uint16_t*>(q.q);
        if (source==2)
            asc_vf_call<kv::publish_row>(dim3(256,1,1),t,row_id(),s.table_stride,pitch,
                unsigned(s.page_bytes),q.eps_hi,scratch,proj,query,q.cos_sin,q.positions);
        else
            asc_vf_call<index_row>(dim3(256,1,1),t,row_id(),s.table_stride,pitch,unsigned(s.page_bytes),
                proj,query,q.cos_sin,q.positions,source==1,scratch);
    }
    v9::edge<v9::Vector>();
    if (online) {
        auto* peaks=source==1 ? reinterpret_cast<__gm__ uint16_t*>(s.logits.addr) : nullptr;
        s.logits.addr=reinterpret_cast<uintptr_t>(partial);
        index_score_online(s,peaks);
    } else if (source==1) index_score<true,64,false>(s);
    else if (l==24) sparse_b64<true>(s,t);
    else sparse_b64<false>(s,t);
    v9::edge<v9::Vector>();
    if ASC_IS_AIV {
        auto* tmp=reinterpret_cast<__ubuf__ uint32_t*>(1024);
        auto work=reinterpret_cast<kv::online::Local>(tmp);
        const unsigned b=MEGA_V9_SYNC==0 ? row_id() : v9::flash_row(asc_get_block_idx(),asc_get_sub_block_id());
        if (online)
            asc_vf_call<kv::online::finish>(dim3(256,1,1),t,b,s.table_stride,partial,work);
        else if (source==1)
            asc_vf_call<kv::select_lean>(dim3(256,1,1),t,b,s.table_stride,pitch,stride,tmp);
        else asc_vf_call<restore>(dim3(256,1,1),t,b,s.table_stride,stride,tmp);
        if (source==1) {
            asc_sync_pipe(PIPE_ALL);
            asc_vf_call<candidates>(dim3(256,1,1),t,b,s.table_stride,stride,work,online);
        }
    }
    v9::edge<v9::Team>();
}

inline bool indexed(unsigned l) { return l==2 || l==8 || l==14 || (l>=20 && !(l%4)); }

// Reset every active generation before the first HC publication, including
// repeated launches with unchanged descriptor addresses. Both entries share it.
__aicore__ inline void reset_step(v10::Slots ready) {
    v9::publish(ready,0);
    if constexpr (MEGA_V10_W || MEGA_V10_HC) v10::reset(ready);
    if constexpr (MEGA_V11_HC==2 || MEGA_V11_QKV==2) v11::reset(ready);
    if constexpr (MEGA_V12_WO==2 || MEGA_V12_QA) v12::reset(ready);
}

__aicore__ inline void normal_qkv(const AttentionPair& a,unsigned l,v10::Slots slots) {
    qkv_b64(a.layers[0].qkv,slots,l+1);
    // The first Flash load acquires Q head waves. SWA stays with the team.
    v9::edge<MEGA_V10_Q ? v9::Heads : v9::Grid>();
}

__aicore__ inline void finish_attention(const AttentionPair& a,unsigned l) {
    const auto& z=a.layers[0];
    auto* slots=reinterpret_cast<v10::Slots>(a.table[kv::READ_IDS]);
    flash_stage_b64(a.p,a.aux,slots,l+1);
    v9::edge<MEGA_V10_W ? v9::Scales : v9::Grid>();
    wo_stage_b64(a.p,z.wo,slots,l+1);
    if constexpr (MEGA_V10_HC) {
        v10::publish_output(slots,l+1);
        v9::edge<v9::OutputCols>();
    } else v9::edge<v9::Cube>();
}

#ifdef MEGA_TPOT41_B64
#include "target40/tpot41_b64.hpp"
constexpr unsigned RecordStride=sizeof(Frame);
#else
constexpr unsigned RecordStride=sizeof(Record);
__aicore__ inline void layer_attention(const AttentionPair& a,unsigned l,Partial partial) {
    const auto& z=a.layers[0];
    auto* slots=reinterpret_cast<v10::Slots>(a.table[kv::READ_IDS]);
    if (l==2 || l==8 || l==14 || (l>=20 && !(l%4))) {
        qkv_index_b64(z.qkv,slots,l+1);
        refresh(a,l,partial,l<20 ? 2 : l==20 ? 1 : 0);
    } else {
        normal_qkv(a,l,slots);
    }
    finish_attention(a,l);
}

__global__ __mix__(1,2) void decode40(__gm__ const uint32_t* records,Partial partial) {
    AscendC::InitSocState();
    ResidualState state{};
    uintptr_t x=0;
    #pragma unroll 1
    for (unsigned l=0;l<40;++l) {
        Encoded raw;
        #pragma unroll 1
        for (unsigned i=0;i<Words;++i) raw.data[i]=records[l*Words+i];
        const Record rec=__builtin_bit_cast(Record,raw);
        auto* ready=reinterpret_cast<__gm__ uint32_t*>(rec.attn.table[kv::READ_IDS]);
        if (l==0) {
            state=rec.init; x=rec.zero;
            reset_step(ready);
        }
        pre_attention(rec,l,state,x,l==1 ? 0u : l==14 ? 1u : ~0u);
        layer_attention(rec.attn,l,partial);
        const auto& e=rec.expert;
        run_expert(e,e.projection.next,reinterpret_cast<uintptr_t>(rec.attn.layers[0].wo.y),
                   rec.trace_ids,rec.trace_weights,ready,l+1);
        state=e.expert.next;
        x=e.moe;
        if (l==39) {
            if ASC_IS_AIV {
                asc_vf_call<collapse>(dim3(256,1,1),rec.attn.table,row_id(),
                    reinterpret_cast<BF>(state.residual),reinterpret_cast<BF>(x),
                    reinterpret_cast<FP>(state.pre),reinterpret_cast<FP>(state.post),
                    reinterpret_cast<FP>(state.comb),reinterpret_cast<kv::Scratch>(1024));
            }
            v9::edge<v9::Tail>();
        }
    }
}

#endif

// One row = KV+extensions, projection buffers, expert buffers, then initial
// state, zero, Engram weight and device mirror. Fixed page pitches enable
// direct FIRST/REUSE on the verified sparse-MQA specialization.
constexpr unsigned Columns=EXTRA_COUNT+30+35+7;
} // namespace mega::v41::full

// Report the settings baked into this binary, independently of shell variables.
#ifdef MEGA_TPOT41_B64
extern "C" const char* mega_tpot41_revision() { return MEGA_TPOT41_REVISION; }
#endif
extern "C" unsigned mega_v12_policy() {
    return MEGA_V12_WO*100+MEGA_V12_QA*10+MEGA_V12_LEAD;
}
extern "C" unsigned mega_v11_policy() {
    return MEGA_V11_HC*100+MEGA_V11_QKV*10+MEGA_V11_WV;
}
extern "C" unsigned mega_v10_policy() {
    return MEGA_V10_Q*1000+MEGA_V10_W*10+MEGA_V10_HC;
}
extern "C" unsigned mega_v9_policy() {
    return MEGA_V9_SYNC*100+MEGA_V9_PEAKS*10+MEGA_V9_AHEAD;
}
extern "C" unsigned mega_record_bytes() { return mega::v41::full::RecordStride; }
extern "C" int mega_pack40(uintptr_t* rows,unsigned cols,unsigned rank,unsigned pages,
                            unsigned stride,void* out,unsigned bytes) {
    using namespace mega::v41;
    using namespace full;
    if (!rows || (cols!=Columns && cols!=Columns+2) || rank>=8 || !pages || pages>8192 || stride%512 ||
        stride<pages*64 || !out || bytes!=40*RecordStride) return -1;
    for (unsigned l=0;l<40;++l) {
        auto* t=rows+l*cols;
        for (unsigned j=0;j<cols;++j) if (!t[j] || t[j]%32) return -2;
        if (t[kv::READ_IDS]!=rows[kv::READ_IDS]) return -6;
        if (MEGA_V9_AHEAD && l==14) {
            constexpr unsigned split[]={EMB,EMB_SF,EPROJ};
            for (auto k:split)
                if (t[k]==rows[cols+k]) return -7;
        }
        auto* z=t+kv::backbone::EXTRA_COUNT;
        auto* v=z+30;
        auto* tail=v+35;
        if (z[27]!=v[33]) return -3;
        // Check the physical pointers, independently of Python's bank().
        // Warmup binds source 2 but disables all long reads. A C2 source
        // must never share storage with C1 or another live ring.
        unsigned src=l>=20 ? 20 : l>=14 ? 14 : l>=8 ? 8 : 2;
        auto* bank=rows+src*cols;
        constexpr unsigned fields[]={kv::LONG_KV,kv::INDEX_K,kv::PAGES,kv::LENGTH,
            kv::APPEND,kv::PARTITION,kv::ROPE,kv::RING};
        for (auto k:fields) {
            if (k==kv::RING && src==20) continue;
            if (t[k]!=bank[k]) return -4;
            if (l==src)
                for (unsigned prev=2;prev<src;prev+=6)
                    if (rows[prev*cols+k]==t[k]) return -4;
        }
        for (unsigned prev=0;prev<l;++prev)
            if (rows[prev*cols+kv::SWA]==t[kv::SWA]) return -5;
        void* tensors[kv::COUNT]; void* proj[30];
        for (unsigned i=0;i<kv::COUNT;++i) tensors[i]=reinterpret_cast<void*>(t[i]);
        for (unsigned i=0;i<30;++i) proj[i]=reinterpret_cast<void*>(z[i]);
        auto a=bind_attention(tensors,reinterpret_cast<uint64_t*>(tail[6]),pages,64*288,4352,
                              128*528,stride,proj,nullptr,1);
        a.p.num_blocks=64;
        a.layers[0].qkv.num_slots=64*128;
        a.p.stride_q_b=indexed(l) ? 36864 : 32768;
        a.c2.projection.stride_outer=l<20 ? 1056 : (l==20 ? 544 : 32);
        auto* future=rows+14*cols+Columns-7;
        Record rec{a,bind_expert(v,rank),{tail[0],tail[1],tail[2],tail[3]},tail[4],tail[5],
                   cols==Columns ? 0 : tail[7],cols==Columns ? 0 : tail[8],
                   l==1 ? reinterpret_cast<kv::Table>(future[6]) : nullptr,l==1 ? future[5] : 0};
        auto* dst=static_cast<uint8_t*>(out)+l*RecordStride;
#ifdef MEGA_TPOT41_B64
        const auto meta=target_meta(l);
        __builtin_memset(dst,0,RecordStride);
        __builtin_memcpy(dst,&meta,sizeof(meta));
        dst+=__builtin_offsetof(Frame,rec);
#endif
        __builtin_memcpy(dst,&rec,sizeof(Record));
    }
    return 0;
}
extern "C" int mega_backbone40(uint32_t* records,unsigned bytes,uint64_t* partial,unsigned size,
                               aclrtStream stream) {
    using namespace mega::v41;
    if (!records || !partial || bytes!=40*full::RecordStride || size!=kv::online::Bytes ||
        (reinterpret_cast<uintptr_t>(records)|reinterpret_cast<uintptr_t>(partial))%32) return -1;
#ifdef MEGA_TPOT41_B64
    if (reinterpret_cast<uintptr_t>(records)%64) return -2;
#endif
    mega::v41::full::decode40<<<32,0,stream>>>(records,partial);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
