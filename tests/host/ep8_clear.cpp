// Logical order and footprint only. No device cache or time model.
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <random>

using deep_gemm_pod::kNumAICores;
using std::min;
namespace layout = deep_gemm_pod::mega_moe::layout;
constexpr layout::Workspace kWorkspace{{8,384,1,64,6,5120,2304,layout::PodUnionSync::kOff,true}};
constexpr auto& kConfig=kWorkspace.config;
constexpr unsigned kNumExpertsPerRank=kConfig.num_experts/kConfig.num_ranks;
constexpr unsigned ranks=kConfig.num_ranks, arrival=layout::kCountArrivalBit;
static_assert(kNumAICores==32 && kNumExpertsPerRank==48 && layout::kNumDispatchThreads==512);
static_assert(deep_gemm_pod::kL2SectorBytes==128 && kWorkspace.expert_recv_count.offset%128==0);
using Row=std::array<uint32_t,2*layout::kNumMaxExperts>;

template<bool kLowLatency> constexpr bool backbone() {
#define MEGA_BACKBONE 1
#include "config.inc"
#undef MEGA_BACKBONE
    return kDeferredClear;
}
constexpr bool standalone() {
#include "config.inc"
    return kDeferredClear;
}
constexpr bool urma() {
#define MEGA_BACKBONE 1
#define MEGA_POD_COMBINE_URMA 1
#include "config.inc"
#undef MEGA_POD_COMBINE_URMA
#undef MEGA_BACKBONE
    return kDeferredClear;
}
static_assert(backbone<false>() && !backbone<true>() && !standalone() && !urma());

bool arrived(uint32_t value) {
    const auto* routed_m_block_count_ptr=&value;
    uint32_t packed_count;
#define DG_SIMT_WAIT_UNTIL(pred, unused) return (pred)
#include "arrivals.inc"
#undef DG_SIMT_WAIT_UNTIL
}

template<bool kDeferredClear> void consume(volatile uint32_t* recv_count_ptr) {
#include "immediate.inc"
}

template<bool kDeferredClear> void retire(Row& row, unsigned rank_idx, unsigned core_idx) {
    const uint64_t buffer=reinterpret_cast<uintptr_t>(row.data())-kWorkspace.expert_recv_count.offset;
    constexpr uint64_t meta_bank=0;
    for (unsigned thread_idx=0;thread_idx<layout::kNumDispatchThreads;++thread_idx) {
#define __gm__
#include "clear.inc"
#undef __gm__
    }
}

unsigned released_peer(unsigned rank_idx, unsigned step_idx) {
    return
#include "peer.inc"
    ;
}
unsigned index_of(unsigned source, unsigned expert) {
    unsigned idx=kConfig.get_expert_recv_idx(source,expert);
    assert(idx==source*128+expert);
    return idx;
}
void publish(Row& row, unsigned source, unsigned layer) {
    for (unsigned e=0;e<48;++e) {
        auto& word=row[index_of(source,e)];
        assert(word==0);
        // Include empty ranks and individual counts of zero.
        word=arrival | ((layer%3==0) ? 0u : (source+e+layer)%65);
    }
}

int main() {
    // At destination 1, senders 1 and 2 can publish the two halves separately.
    Row partial{};
    for (unsigned e=0;e<16;++e) partial[index_of(0,e)]=arrival;
    auto old=partial;
    for (unsigned e=0;e<16;++e) {
        consume<true>(&partial[e]);
        consume<false>(&old[e]);
        assert(old[e]==0 && partial[e]==arrival && partial[e+16]==0);
    }
    retire<false>(partial,0,0);
    assert(partial[0]==arrival);
    for (unsigned n=0;n<=33;++n)
        for (auto payload:{0u,48u,0x00ffffffu})
            assert(arrived(n*arrival+payload)==(n==32));

    std::mt19937 gen(950);
    std::array<unsigned,kNumAICores> order{};
    std::iota(order.begin(),order.end(),0);
    for (unsigned dst=0;dst<ranks;++dst) {
        std::array<Row,2> roots;
        for (unsigned b=0;b<2;++b) {
            roots[b].fill(0x5a5a5a5au);
            for (unsigned s=0;s<ranks;++s) {
                for (unsigned e=0;e<48;++e) roots[b][index_of(s,e)]=0;
                publish(roots[b],s,b);
            }
        }
        for (unsigned layer=0;layer<40;++layer) {
            auto& row=roots[layer%2];
            auto expected=row;
            const auto inactive=roots[1-layer%2];
            std::shuffle(order.begin(),order.end(),gen);
            unsigned packed=layer%3==0 ? 0 : 48;
            for (auto team:order) {
                assert(!arrived(packed));
                for (unsigned e=team;e<48;e+=kNumAICores)
                    for (unsigned s=0;s<ranks;++s) {
                        auto& word=row[index_of(s,e)];
                        assert(word & arrival);
                        consume<true>(&word);
                    }
                assert(row==expected);
                packed+=arrival;
            }
            assert(arrived(packed));
            std::shuffle(order.begin(),order.end(),gen);
            for (auto team:order) {
                retire<true>(row,dst,team);
                if (team<ranks) {
                    const unsigned s=released_peer(dst,team);
                    for (unsigned e=0;e<48;++e) expected[index_of(s,e)]=0;
                    assert(row==expected);
                    // Stress the earliest possible per-peer reuse with other teams still late.
                    publish(row,s,layer+2);
                    publish(expected,s,layer+2);
                }
                assert(row==expected && roots[1-layer%2]==inactive);
            }
        }
    }
}
