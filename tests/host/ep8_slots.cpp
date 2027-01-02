// B64 EP8 host replay. Each synthetic allocation models just the control prefix.
#include <deep_gemm_pod/common.hpp>
#define __CCE__
#include <deep_gemm_pod/layout/sym_buffer.hpp>
#undef __CCE__
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <cassert>
#include <cstring>
#include <map>
#include <set>

#define __simt_callee__
#define DG_SIMT_WAIT_UNTIL(pred, unused) do { assert(pred); } while (0)
namespace layout = deep_gemm_pod::mega_moe::layout;
constexpr layout::Workspace kWorkspace{
    {8,384,1,64,6,5120,2304,layout::PodUnionSync::kOff,true}};
constexpr auto& kConfig = kWorkspace.config;
constexpr unsigned kNumCountsPerSector = deep_gemm_pod::kL2SectorBytes / 4;
constexpr unsigned kNumExpertsPerRank=48, num_metadata_cores=12, meta_bank=0;
static_assert(kWorkspace.expert_recv_count.offset==33024 &&
              kWorkspace.expert_recv_stats.offset==41216 && kWorkspace.num_aligned_bytes==299892736);
alignas(128) static uint32_t roots[2][8][11264];

// Different per-source values reveal a swapped peer or an incorrect masked zero.
static unsigned value(unsigned step, unsigned src, unsigned dst, unsigned e) {
    if (step%4==0) return e<6 && (src+e)%8==dst ? 64 : 0;
    if (step%4==1) return 0;
    return (step+7*src+11*dst+3*e)%65;
}

template<bool kLowLatency, bool kSlots>
static void check() {
    #include "isolate.inc"
    constexpr bool active=EXPECTED && !kLowLatency && !kSlots;
    static_assert(kIsolateCounts==active);
    for (unsigned d=0; d<8; ++d)
    for (unsigned e=0; e<48; ++e) {
        unsigned split=d%2 ? 16 : 32;
        unsigned slot=e<split ? 32-split+e : 64+e-split;
        assert(count_slot(d,e)==(active ? slot : e));
    }
    if constexpr (kLowLatency || kSlots) return;

    for (unsigned shift=0; shift<32; shift+=8)
    for (unsigned step=0; step<40; ++step) {
        // A new base address is a new allocation. Otherwise prior stats would
        // overlap the tail of the second count bank at the next alignment.
        if (step==0) std::memset(roots,0,sizeof roots);
        auto base=[&](unsigned r) { return uintptr_t(&roots[step%2][r][shift]); };
        std::map<uintptr_t,std::set<unsigned>> owners;
        unsigned stores=0;
        for (unsigned rank_idx=0; rank_idx<8; ++rank_idx) {
            uint64_t buffer=base(rank_idx);
            int64_t ub_offsets[8];
            uint32_t ub_expert_send_count[384];
            for (unsigned d=0; d<8; ++d) {
                ub_offsets[d]=int64_t(base(d))-int64_t(buffer);
                for (unsigned e=0; e<48; ++e)
                    ub_expert_send_count[48*d+e]=value(step,rank_idx,d,e);
            }
            for (unsigned core_idx=0; core_idx<12; ++core_idx) {
                #include "experts.inc"
                auto asc_stcg=[&](uint32_t* p, uint32_t word) {
                    assert(!*p && (word & layout::kCountArrivalBit));
                    *p=word;
                    owners[uintptr_t(p)/128].insert(12*rank_idx+core_idx);
                    ++stores;
                };
                for (unsigned thread_idx=0; thread_idx<layout::kNumDispatchThreads; ++thread_idx) {
                    #include "send.inc"
                }
            }
        }
        assert(stores==3072);
        unsigned shared=0;
        for (const auto& entry:owners) shared+=entry.second.size()>1;
        if (active) assert(shared==0);
        if (!shift) assert(owners.size()==128 && shared==(active ? 0u : 32u));

        for (unsigned rank_idx=0; rank_idx<8; ++rank_idx) {
            uint64_t buffer=base(rank_idx);
            for (unsigned src_rank_idx=0; src_rank_idx<8; ++src_rank_idx)
            for (unsigned local_expert_idx=0; local_expert_idx<48; ++local_expert_idx) {
                uint32_t prefix=0;
                auto stat=kWorkspace.expert_recv_stats.get_ptr(buffer,src_rank_idx*48+local_expert_idx);
                *stat=~0u;
                #include "receive.inc"
                auto expected=value(step,src_rank_idx,rank_idx,local_expert_idx);
                assert(*stat==expected && prefix==expected && !*recv_count_ptr);
            }
            for (unsigned i=0; i<2048; ++i)
                assert(!*kWorkspace.expert_recv_count.get_ptr(buffer,i));
        }
    }
}

int main() {
    check<false,false>();
    check<true,false>();
    check<true,true>();
}
