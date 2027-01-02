#pragma once
#include "sparse_stage.hpp"
#include "engram_mx.hpp"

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
};
constexpr unsigned Words=sizeof(Record)/sizeof(uint32_t);
struct Encoded { uint32_t data[Words]; };
static_assert(sizeof(Encoded)==sizeof(Record) && __is_trivially_copyable(Record));

__aicore__ inline unsigned row_id() { return asc_get_block_idx()*2+asc_get_sub_block_id(); }

__aicore__ inline void pre_attention(const Record& rec,unsigned l,ResidualState src,uintptr_t x) {
    const auto& a=rec.attn;
    const auto& q=a.layers[0].qkv;
    const auto& h=rec.expert.projection;
    auto t=a.table;
    if (l==1 || l==14) {
        if ASC_IS_AIV {
            asc_vf_call<lookup>(dim3(256,1,1),t,row_id(),unsigned(l==14),
                                reinterpret_cast<__ubuf__ unsigned*>(1024));
        }
        join_grid();
        if (kv::ptr<int>(t,PACKED_MX)[0]) engram_mx_b64(t,rec.engram_w);
        else project_b64<25600,6144>({{6144,t[EMB]},{6144,rec.engram_w},{25600,t[EPROJ]}});
        join_grid();
        if ASC_IS_AIV {
            asc_vf_call<inject>(dim3(256,1,1),t,row_id(),reinterpret_cast<BF>(src.residual),
                reinterpret_cast<BF>(x),reinterpret_cast<FP>(src.post),reinterpret_cast<FP>(src.comb),
                reinterpret_cast<kv::Scratch>(1024));
        }
        join_grid();
        // Keep the delayed FFN pre. The residual already includes its
        // previous FFN post and the current Engram contribution.
        src={t[MATERIAL],src.pre,rec.init.post,rec.init.comb};
        x=rec.zero;
    }
    deep_gemm::layout::mega_mhc::NormArgs n{
        64,{0},{0},0,0,{5120,h.bf16},{5120,reinterpret_cast<uintptr_t>(q.x)},
        {80,reinterpret_cast<uintptr_t>(q.x_sf)},64};
    hc_b64<false>(shifted_args<HC>(h,src,x,n));
    join_grid();
}

__aicore__ inline void c1_index(const AttentionPair& a,unsigned l) {
    auto t=a.table;
    const auto& s=a.score;
    const auto& q=a.layers[0].qkv;
    unsigned pitch=a.p.stride_extra_kv_block, stride=s.logits.stride_outer;
    if (l==20) project_b64<544,5120>(a.c2);
    else project_b64<32,5120>(a.c2);
    join_grid();
    if ASC_IS_AIV {
        asc_vf_call<index_row>(dim3(256,1,1),t,row_id(),s.table_stride,pitch,unsigned(s.page_bytes),
            reinterpret_cast<__gm__ const float*>(a.c2.projection.addr),
            reinterpret_cast<__gm__ const uint16_t*>(q.q),q.cos_sin,q.positions,l==20,
            reinterpret_cast<kv::Scratch>(1024));
    }
    join_grid();
    if (l==20) index_score<true,64,false>(s);
    else if (l==24) sparse_b64<true>(s,t);
    else sparse_b64<false>(s,t);
    join_grid();
    if ASC_IS_AIV {
        auto* tmp=reinterpret_cast<__ubuf__ uint32_t*>(1024);
        if (l==20) {
            asc_vf_call<kv::select_lean>(dim3(256,1,1),t,row_id(),s.table_stride,pitch,stride,tmp);
            asc_sync_pipe(PIPE_ALL);
            asc_vf_call<candidates>(dim3(256,1,1),t,row_id(),s.table_stride,stride,
                                    reinterpret_cast<kv::online::Local>(tmp));
        } else asc_vf_call<restore>(dim3(256,1,1),t,row_id(),s.table_stride,stride,tmp);
    }
    join_grid();
}

__aicore__ inline void layer_attention(const AttentionPair& a,unsigned l,Partial partial) {
    if (l==2 || l==8 || l==14) {
        // C2: online stable Top512, including the no-append path.
        attention_v7_layer<true>(a,0,partial);
        return;
    }
    const auto& z=a.layers[0];
    const bool index=l>=20 && !(l%4);
    if (index) qkv_index_b64(z.qkv);
    else qkv_b64(z.qkv);
    join_grid();
    if (index) c1_index(a,l);
    // L0/1 bind dedicated zero lengths. Every other consumer reads
    // selection from the previous refresh, but always writes private SWA.
    flash_wo_b64(a.p,a.aux,z.wo);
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
        if (l==0) { state=rec.init; x=rec.zero; }
        pre_attention(rec,l,state,x);
        layer_attention(rec.attn,l,partial);
        const auto& e=rec.expert;
        run_expert(e,e.projection.next,reinterpret_cast<uintptr_t>(rec.attn.layers[0].wo.y),
                   rec.trace_ids,rec.trace_weights);
        state=e.expert.next;
        x=e.moe;
        if (l==39) {
            if ASC_IS_AIV {
                asc_vf_call<collapse>(dim3(256,1,1),rec.attn.table,row_id(),
                    reinterpret_cast<BF>(state.residual),reinterpret_cast<BF>(x),
                    reinterpret_cast<FP>(state.pre),reinterpret_cast<FP>(state.post),
                    reinterpret_cast<FP>(state.comb),reinterpret_cast<kv::Scratch>(1024));
            }
            join_grid();
        }
    }
}

// One row = KV+extensions, projection buffers, expert buffers, then initial
// state, zero, Engram weight and device mirror. Fixed page pitches enable
// direct FIRST/REUSE on the verified sparse-MQA specialization.
constexpr unsigned Columns=EXTRA_COUNT+30+35+7;
inline bool indexed(unsigned l) { return l==2 || l==8 || l==14 || (l>=20 && !(l%4)); }
} // namespace mega::v41::full

extern "C" unsigned mega_record_bytes() { return sizeof(mega::v41::full::Record); }
extern "C" int mega_pack40(uintptr_t* rows,unsigned cols,unsigned rank,unsigned pages,
                            unsigned stride,void* out,unsigned bytes) {
    using namespace mega::v41;
    using namespace full;
    if (!rows || (cols!=Columns && cols!=Columns+2) || rank>=8 || !pages || pages>8192 || stride%512 ||
        stride<pages*64 || !out || bytes!=40*sizeof(Record)) return -1;
    for (unsigned l=0;l<40;++l) {
        auto* t=rows+l*cols;
        for (unsigned j=0;j<cols;++j) if (!t[j] || t[j]%32) return -2;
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
        Record rec{a,bind_expert(v,rank),{tail[0],tail[1],tail[2],tail[3]},tail[4],tail[5],
                   cols==Columns ? 0 : tail[7],cols==Columns ? 0 : tail[8]};
        __builtin_memcpy(static_cast<uint8_t*>(out)+l*sizeof(Record),&rec,sizeof(Record));
    }
    return 0;
}
extern "C" int mega_backbone40(uint32_t* records,unsigned bytes,uint64_t* partial,unsigned size,
                               aclrtStream stream) {
    using namespace mega::v41;
    if (!records || !partial || bytes!=40*sizeof(full::Record) || size!=kv::online::Bytes ||
        (reinterpret_cast<uintptr_t>(records)|reinterpret_cast<uintptr_t>(partial))%32) return -1;
    mega::v41::full::decode40<<<32,0,stream>>>(records,partial);
    return static_cast<int>(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}
