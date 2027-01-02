// Simulate address and event ordering only. No NPU memory or BF16 arithmetic.
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>

namespace layout = deep_gemm_pod::mega_moe::layout;
using deep_gemm_pod::aligned, layout::ceil_div, deep_gemm_pod::kNumAIVs;
using deep_gemm_pod::kNumPipeEvents, deep_gemm_pod::kDataBlockBytes, deep_gemm_pod::UBSizeBytes;
using deep_gemm_pod::asc_load_l2_cache_mode, deep_gemm_pod::asc_store_l2_cache_mode;
using layout::BLOCK_M;
using layout::BLOCK_N;
using std::min;
using bfloat16_t=uint16_t;
using float8_e4m3_t=uint8_t;
using vector_bfloat16_t=bfloat16_t[128];
using vector_float=float[64];
using rmsnorm_type=bfloat16_t;
constexpr layout::Workspace kWorkspace{{8,384,1,64,6,5120,2304,layout::PodUnionSync::kOff,true}};
constexpr auto& kConfig=kWorkspace.config;
constexpr bool kLowLatency=false, kRMSNorm=false, kSentinel=false, kUseSentinelCombine=false;
constexpr unsigned hidden=5120;
alignas(32) uint16_t ub[UBSizeBytes/2];
#include "ptr.inc"
    elem_t* ptr() const { return reinterpret_cast<elem_t*>(reinterpret_cast<uint8_t*>(ub)+addr); }
};
template<class T> using ub_ptr=result_ptr<T*,T>;
#include "decl.inc"
#define __ubuf__
#define MEGA_POD_COMBINE_URMA 0
#define MEGA_POD_PACKED_COMBINE 0
#include "plan.inc"
namespace diagnostic {
#include "active.inc"
}
#define MEGA_BACKBONE 1
#include "active.inc"
constexpr auto control=diagnostic::ub_reduce_inputs;
constexpr auto bounded=make_reduce_buffer<kWorkspace,false,bfloat16_t>(control.addr,225792);
constexpr auto drain=make_reduce_buffer<kWorkspace,false,bfloat16_t,true>();
static_assert(control.addr==179264 && control.shape_n==2944 && bounded.shape_n==1536);
static_assert(ub_reduce_inputs.addr==control.addr && ub_reduce_inputs.shape_n==(BOUNDED ? 1536 : 2944));
static_assert(drain.shape_n==hidden && drain.offset(2)==143360);

enum Pipe { PIPE_MTE2, PIPE_V, PIPE_MTE3 };
enum Event { kReduceEmpty, kReduceFull, kReduceOutputFull };
bool credits[3][2];
unsigned peak, cursor, valid, row, reads;
uint16_t* out;
constexpr bool pair_matches(Pipe from,Pipe to,Event e) {
    return (e==kReduceEmpty && from==PIPE_MTE3 && to==PIPE_MTE2) ||
           (e==kReduceFull && from==PIPE_MTE2 && to==PIPE_V) ||
           (e==kReduceOutputFull && from==PIPE_V && to==PIPE_MTE3);
}
template<Pipe From,Pipe To> void wait(Event e,unsigned slot) {
    assert(pair_matches(From,To,e) && slot<2 && credits[e][slot]);
    credits[e][slot]=false;
}
template<Pipe From,Pipe To> void notify(Event e,unsigned slot) {
    assert(pair_matches(From,To,e) && slot<2 && !credits[e][slot]);
    credits[e][slot]=true;
}
template<class T> T asc_load_dev(const T* p) { T v; std::memcpy(&v,p,sizeof(v)); return v; }
unsigned asc_ffz(uint64_t m) { return std::countr_one(m); }
void copy_gm_to_ub(uint16_t* dst,const uint16_t* src,unsigned m,unsigned n,unsigned bytes,
                   asc_load_l2_cache_mode) {
    assert(m==1 && bytes==2*n && dst>=ub && dst+n<=std::end(ub));
    peak=std::max(peak,unsigned(dst+n-ub)*2);
    std::copy_n(src,n,dst);
    ++reads;
}
void copy_ub_to_gm(uint16_t* dst,const uint16_t* src,unsigned m,unsigned n,unsigned bytes,
                   asc_store_l2_cache_mode) {
    assert(m==1 && bytes==2*n && dst==out+row*hidden+cursor && cursor+n<=hidden);
    std::copy_n(src,n,dst);
    cursor+=n;
}
// A distinct tag per input and channel catches out-of-order, duplicate or omitted copies.
constexpr uint16_t tag(unsigned input,unsigned channel) { return 1+input*hidden+channel; }
constexpr auto ub_output_row=drain, ub_square_sum=drain;
template<bool Rms> void vf_combine_reduce(uint16_t* src,uint16_t* dst,unsigned count,
                                          unsigned n,uint16_t*,bool first) {
    assert(!Rms && dst==src && count==reads && count==std::popcount(valid)+1u);
    assert(n%128==0 && first==(cursor==0));
    unsigned packed=0;
    for(unsigned input=0;input<=6;++input) if(input==6 || (valid & (1u<<input))) {
        for(unsigned j=0;j<n;++j) assert(src[packed*n+j]==tag(input,cursor+j));
        ++packed;
    }
    reads=0;
    for(unsigned j=0;j<n;++j) dst[j]=cursor+j+1;
}

bool advance(uint8_t* buffer, uint16_t* output, CombineReduceState<kWorkspace>& state,
             const ub_ptr<uint16_t>& ub_reduce_inputs, unsigned num_steps) {
    constexpr unsigned active_bank=0, num_tokens=64;
#include "advance.inc"
}

int main() {
    std::unique_ptr<uint8_t[]> mem(new uint8_t[kWorkspace.num_aligned_bytes]);
    auto* buffer=mem.get();
    std::unique_ptr<uint16_t[]> result(new uint16_t[hidden*64]);
    out=result.get();
    unsigned peaks[2]{}, cases=0;
    for(unsigned mode=0;mode<2;++mode) {
        const auto& early=mode ? (BOUNDED ? ub_reduce_inputs : bounded) : control;
        for(valid=0;valid<64;++valid) {
            row=2*(valid%32)+1; // AIV1 owns the odd rows.
            auto meta=kWorkspace.token_dst_metadata.get_ptr(buffer,row*6);
            auto publish=[&](uint64_t value) {
                for(unsigned k=0;k<6;++k) *kWorkspace.combine_ready_prefix.get_ptr(buffer,k)=value;
            };
            for(unsigned k=0;k<7;++k) {
                if(k<6) {
                    meta[k]=(valid>>k)&1 ? k<<24 : ~0u;
                }
                auto dst=k<6 ? kWorkspace.combine_input.get_ptr(buffer,(64*k+row)*hidden)
                             : kWorkspace.shared_output.get_ptr(buffer,row*hidden);
                for(unsigned j=0;j<hidden;++j) dst[j]=tag(k,j);
            }
            for(unsigned turns=0;turns<=2;++turns) {
                ++cases;
                peak=cursor=reads=0;
                std::fill_n(out+row*hidden,hidden,0);
                publish(0);
                credits[kReduceEmpty][0]=credits[kReduceEmpty][1]=true;
                CombineReduceState<kWorkspace> state{.token_idx=row,.num_remaining_tokens=1};
                assert(!advance(buffer,out,state,early,2)); // Shared Linear2 still missing.
                state.shared_output_ready=true;
                if(valid) {
                    assert(!advance(buffer,out,state,early,2)); // No routed prefixes yet.
                    assert(state.blocking_rank_idx==unsigned(std::countr_zero(valid)));
                }
                assert(!cursor && !reads && !state.channel_idx);
                publish(1);
                for(unsigned i=0;i<turns;++i) {
                    bool done=advance(buffer,out,state,early,2);
                    assert(done==(cursor==hidden));
                    assert(cursor==min<unsigned>(hidden,(i+1)*2*early.shape_n));
                    assert(state.channel_idx==cursor%hidden && state.stage_idx==0);
                }
                peaks[mode]=std::max(peaks[mode],peak);
                if(mode) assert(peak<=225792);
                assert(advance(buffer,out,state,drain,~0u));
                assert(cursor==hidden && state.num_remaining_tokens==0 && state.reduced_token_mask[0]==1);
                for(unsigned i=0;i<2;++i)
                    assert(credits[kReduceEmpty][i] && !credits[kReduceFull][i] && !credits[kReduceOutputFull][i]);
                for(unsigned j=0;j<hidden;++j) assert(out[row*hidden+j]==j+1);
            }
        }
    }
    std::printf("host_only cases=%u control_end=%u bounded_end=%u\n",cases,peaks[0],peaks[1]);
}
