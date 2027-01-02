#pragma once
// Included in mega::v41::full. Only the target part of SuperKernel B.
// B64 ordinary decode has per-request positions and no speculative PairB.
#include <tp41/metadata.inc>

constexpr bool TargetGrid=!(MEGA_V9_SYNC || MEGA_V9_PEAKS || MEGA_V9_AHEAD ||
                MEGA_V10_Q || MEGA_V10_W || MEGA_V10_HC ||
                MEGA_V11_HC || MEGA_V11_QKV || MEGA_V11_WV ||
                MEGA_V12_WO || MEGA_V12_QA || MEGA_V12_LEAD);
constexpr bool TargetPipe=MEGA_V9_SYNC==3 && MEGA_V9_PEAKS==1 && MEGA_V9_AHEAD==1 &&
                MEGA_V10_Q==1 && MEGA_V10_W==64 && MEGA_V10_HC==1 &&
                MEGA_V11_HC==1 && MEGA_V11_QKV==1 && MEGA_V11_WV==1 &&
                MEGA_V12_WO==2 && MEGA_V12_QA==1 && MEGA_V12_LEAD==4;
static_assert(TargetGrid || TargetPipe, "TPOT41 B64 requires exact v9-grid or v12-pipe");
struct alignas(64) Frame {
    LayerMeta meta;
    // The upstream descriptor types inside Record need not be standard-layout.
    // Use aligned byte storage for the serialized ABI, as in mega_pack40.
    alignas(32) uint8_t rec[sizeof(Record)];
};
static_assert(__is_standard_layout(Frame) && alignof(Record)<=32);
// The mixed entry and host packer must agree on every TPOT41 field we read.
static_assert(alignof(LayerMeta)==64 && sizeof(LayerMeta)==64);
static_assert(__builtin_offsetof(LayerMeta,desc_ptr)==0 &&
              __builtin_offsetof(LayerMeta,is_indexed)==8 &&
              __builtin_offsetof(LayerMeta,merge_mode)==12 &&
              __builtin_offsetof(LayerMeta,source)==16 &&
              __builtin_offsetof(LayerMeta,engram_idx)==44);
static_assert(__builtin_offsetof(Frame,meta)==0 && __builtin_offsetof(Frame,rec)==64 &&
              alignof(Frame)==64 && sizeof(Frame)==64+((sizeof(Record)+63)/64)*64);
static_assert(__builtin_offsetof(ExpertLayer,sym)==0 &&
              __builtin_offsetof(pod::layout::SymBuffer,base)==0 &&
              __builtin_offsetof(pod::layout::SymBuffer,rank_idx)==8 &&
              __builtin_offsetof(pod::layout::SymBuffer,offsets)==16 &&
              sizeof(pod::layout::SymBuffer)==24);
inline LayerMeta target_meta(unsigned l) {
    LayerMeta m{};
    // Relative byte displacement from the start of the packed device table.
    m.desc_ptr=sizeof(Frame)*l+__builtin_offsetof(Frame,rec);
    m.is_indexed=indexed(l);
    m.engram_idx=l==1 ? 0u : l==14 ? 1u : ~0u;
    m.merge_mode=l==0 ? 0u : m.engram_idx<2 ? 2u : 1u;
    m.source=!m.is_indexed ? 0u : l<20 ? 2u : l==20 ? 1u : 0u;
    m.tail_idx=m.source==2 ? (l-2)/6 : ~0u;
    m.tap_offset=~0u;
    return m;
}

__aicore__ inline void target_body(__gm__ const Frame* frames, Partial partial,
        __gm__ bfloat16_t** out_h_p, __gm__ float** out_pre_p, __gm__ uint8_t** out_x_p,
        __gm__ float** out_post_p, __gm__ float** out_comb_p) {
    constexpr unsigned num_layers=40;
    auto* initial=reinterpret_cast<__gm__ const Record*>(frames[0].rec);
    auto* h_in=reinterpret_cast<__gm__ bfloat16_t*>(initial->init.residual);
    auto* pre_in=reinterpret_cast<__gm__ float*>(initial->init.pre);
    // Upstream seeds cur_h/pre, starts x/post/comb null and opens the layer loop.
#include <tp41/body_begin.inc>
        auto* desc=reinterpret_cast<__gm__ const uint32_t*>(
            reinterpret_cast<__gm__ const uint8_t*>(frames)+frames[li].meta.desc_ptr);
        Encoded raw;
        #pragma unroll 1
        for (unsigned i=0;i<Words;++i) raw.data[i]=desc[i];
        const Record rec=__builtin_bit_cast(Record,raw);
        auto* ready=reinterpret_cast<__gm__ uint32_t*>(rec.attn.table[kv::READ_IDS]);
        if (li==0) reset_step(ready);
        // Mega HC needs valid zero/identity tensors even on the first layer.
        const bool first=merge_mode==0;
        ResidualState in{reinterpret_cast<uintptr_t>(cur_h),reinterpret_cast<uintptr_t>(cur_pre),
                         first ? rec.init.post : reinterpret_cast<uintptr_t>(cur_post),
                         first ? rec.init.comb : reinterpret_cast<uintptr_t>(cur_comb)};
        pre_attention(rec,li,in,first ? rec.zero : reinterpret_cast<uintptr_t>(cur_x),
                      merge_mode==2 ? engram_idx : ~0u);
        const auto& a=rec.attn;
        const auto& z=a.layers[0];
        auto* slots=reinterpret_cast<v10::Slots>(ready);
#include <tp41/normal.inc>
            normal_qkv(a,li,slots);
#include <tp41/indexed.inc>
            qkv_index_b64(z.qkv,slots,li+1);
            refresh(a,li,partial,src);
        }
        finish_attention(a,li);
        const auto& e=rec.expert;
        run_expert(e,e.projection.next,reinterpret_cast<uintptr_t>(z.wo.y),
                   rec.trace_ids,rec.trace_weights,ready,li+1);
        const auto& next=e.expert.next;
        auto* moe_res=reinterpret_cast<__gm__ bfloat16_t*>(next.residual);
        auto* moe_next_pre=reinterpret_cast<__gm__ float*>(next.pre);
        auto* moe_out=reinterpret_cast<__gm__ bfloat16_t*>(e.moe);
        auto* moe_next_post=reinterpret_cast<__gm__ float*>(next.post);
        auto* moe_next_comb=reinterpret_cast<__gm__ float*>(next.comb);
        // Advance the actual five TPOT41 pointers, close the loop and return L39.
#include <tp41/body_end.inc>
}

// Keep the upstream launch attributes and final pipe drain. The two arguments
// are Mega's existing packed descriptors and online attention workspace.
// Spell out the address space at the global boundary for Bisheng's host
// pass. The internal target_body can still take the typed Partial alias.
#include <tp41/kernel.inc>
        __gm__ const uint32_t* records,__gm__ uint64_t* partial) {
    AscendC::InitSocState();
    auto* frames=reinterpret_cast<__gm__ const Frame*>(records);
#include <tp41/outputs.inc>
    target_body(frames,partial,&cur_h,&cur_pre,&cur_x,&cur_post,&cur_comb);
    if ASC_IS_AIV {
        auto* last=reinterpret_cast<__gm__ const Record*>(frames[39].rec);
        asc_vf_call<collapse>(dim3(256,1,1),last->attn.table,row_id(),
            reinterpret_cast<BF>(cur_h),reinterpret_cast<BF>(cur_x),
            reinterpret_cast<FP>(cur_pre),reinterpret_cast<FP>(cur_post),
            reinterpret_cast<FP>(cur_comb),reinterpret_cast<kv::Scratch>(1024));
    }
    v9::edge<v9::Tail>();
#include <tp41/drain.inc>
