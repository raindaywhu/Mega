// Only arithmetic on synthetic addresses. No copies to or from device memory.
#include <deep_gemm_pod/common.hpp>
#define __CCE__
#include <deep_gemm_pod/layout/sym_buffer.hpp>
#undef __CCE__
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <map>
#include <set>

using deep_gemm_pod::kNumAICores;
using deep_gemm_pod::kL2SectorBytes;
namespace simt { constexpr unsigned ceil_div(unsigned a,unsigned b) { return (a+b-1)/b; } }
namespace layout = deep_gemm_pod::mega_moe::layout;
constexpr layout::Workspace kWorkspace{
    {8, 384, 1, 64, 6, 5120, 2304, layout::PodUnionSync::kOff, true}};
constexpr auto& kConfig = kWorkspace.config;
constexpr unsigned kNumExpertsPerRank = 48;
static_assert(kWorkspace.num_aligned_bytes == 299892736);
static_assert(kNumAICores == 32 && kL2SectorBytes == 128);
static_assert(layout::kNumMaxExperts == 1024 && layout::kCountArrivalBit == (1u << 24));

// Host counterexample to the diagnostic that continued after a timed-out
// poll. Use the real predicate, clear and mask. Never bypass a device wait.
static unsigned after_break(uint32_t& word, bool& missing, uint32_t late=0) {
    volatile uint32_t* recv_count_ptr=&word;
    uint32_t prefix=0;
    missing=false;
    // Interleave a late publication between the last failed poll and the clear.
#define DG_SIMT_WAIT_UNTIL(pred, unused) do { \
    while (!(pred)) { missing=true; break; } \
    if (missing && late) *recv_count_ptr=late; \
} while (0)
    #include "poll.inc"
#undef DG_SIMT_WAIT_UNTIL
    return prefix;
}

int main() {
    using std::min;
    using std::max;
    constexpr unsigned kNumCountsPerSector = kL2SectorBytes / sizeof(uint32_t);
    #include "teams.inc"
    assert(num_metadata_cores == 12);
    constexpr uint32_t meta_bank = 0;
    constexpr bool kSlots = false;
    // Simulate a different mapping in each process and remap to (dst, offset).
    using Key = std::pair<unsigned, uint64_t>;
    std::map<Key, std::pair<unsigned,unsigned>> sent;
    for (unsigned rank_idx=0; rank_idx<8; ++rank_idx) {
        uint64_t peers[8];
        for (unsigned d=0; d<8; ++d)
            peers[d]=0x100000000ull + ((3*d+rank_idx)%8)*0x20000000ull;
        uint64_t buffer=peers[rank_idx];
        int64_t ub_offsets[8];
        uint32_t ub_expert_send_count[384]{};
        for (unsigned d=0; d<8; ++d) {
            ub_offsets[d]=int64_t(peers[d])-int64_t(buffer);
            // Include zero counts: every expert must receive an arrival word.
            for (unsigned e=0; e<6; ++e) ub_expert_send_count[d*48+e]=8;
        }
        for (uint32_t core_idx=0; core_idx<num_metadata_cores; ++core_idx) {
            #include "experts.inc"
            auto asc_stcg = [&](uint32_t* ptr, uint32_t value) {
                auto addr=reinterpret_cast<uintptr_t>(ptr);
                unsigned dst=0;
                while (dst<8 && addr-peers[dst]>=kWorkspace.num_aligned_bytes) ++dst;
                assert(dst<8);
                assert(sent.emplace(Key{dst,addr-peers[dst]},std::pair{core_idx,value}).second);
            };
            for (unsigned thread_idx=0; thread_idx<layout::kNumDispatchThreads; ++thread_idx) {
                #include "send.inc"
            }
        }
    }
    assert(sent.size()==3072);
    uint32_t word=0;
    bool missing=false;
    assert(after_break(word,missing)==0 && missing);
    assert(after_break(word,missing,layout::kCountArrivalBit | 64u)==0 && missing && word==0);
    word=layout::kCountArrivalBit;
    assert(after_break(word,missing)==0 && !missing && word==0);
    word=layout::kCountArrivalBit | 64u;
    assert(after_break(word,missing)==64 && !missing && word==0);

    // Drop one complete (source, sender core) group at a time. Track the
    // DISTINCT receiver cores that could not reach 497 on clean counters.
    using Sender=std::pair<unsigned,unsigned>;
    std::map<Sender,std::map<unsigned,std::set<unsigned>>> receivers;
    // Group actual generated stores by destination and aligned physical sector.
    std::map<Key,std::set<unsigned>> owners;
    for (const auto& [key,record]:sent)
        owners[{key.first,key.second/kL2SectorBytes}].insert(record.first);
    assert(owners.size()==128);
    unsigned bypass=0, empty=0, split=0;
    for (unsigned dst=0; dst<8; ++dst) {
        const uint64_t buffer=0x800000000ull;
        for (uint32_t core_idx=0; core_idx<32; ++core_idx)
        for (uint32_t local_expert_idx=core_idx; local_expert_idx<48; local_expert_idx+=32)
        for (uint32_t src_rank_idx=0; src_rank_idx<8; ++src_rank_idx) {
            #include "recv.inc"
            auto off=reinterpret_cast<uintptr_t>(recv_count_ptr)-buffer;
            assert(off==kWorkspace.expert_recv_count.offset+4*(128*src_rank_idx+local_expert_idx));
            auto it=sent.find({dst,off});
            assert(it!=sent.end());
            auto [sender,value]=it->second;
            assert(sender==(dst*48+local_expert_idx)/32);
            receivers[{src_rank_idx,sender}][dst].insert(core_idx);
            unsigned publishers=owners.at({dst,off/kL2SectorBytes}).size();
            assert(publishers==((dst%2 && local_expert_idx<32) ? 2u : 1u));
            split+=publishers==2;
            assert(value==(layout::kCountArrivalBit | (local_expert_idx<6 ? 8u : 0u)));
            empty+=value==layout::kCountArrivalBit;
            bypass+=sender==0;
            sent.erase(it);
        }
    }
    assert(sent.empty() && bypass==256 && empty==2688 && split==1024);
    assert(receivers.size()==96);
    unsigned dual=0;
    for (const auto& entry:receivers) {
        const auto& targets=entry.second;
        assert(targets.size()==1 || targets.size()==2);
        dual+=targets.size()==2;
        for (const auto& target:targets)
            assert(target.second.size()==32/targets.size());
    }
    assert(dual==32);
    std::printf("host_only words=3072 bypass=%u zero_count=%u count_offset=%llu\n",
                bypass,empty,(unsigned long long)kWorkspace.expert_recv_count.offset);
}
