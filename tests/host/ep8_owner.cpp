// Simulate sender arrival orders, not device execution or cache visibility.
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <random>

namespace layout = deep_gemm_pod::mega_moe::layout;
constexpr layout::Workspace kWorkspace{{8,384,1,64,6,5120,2304,layout::PodUnionSync::kOff,true}};
constexpr unsigned ranks=8, senders=12, slots=384, kNumExpertsPerRank=48;
constexpr unsigned num_metadata_cores=senders;
constexpr auto& kConfig=kWorkspace.config;

template<bool kLowLatency> constexpr bool backbone() {
#define MEGA_BACKBONE 1
#include "config.inc"
#undef MEGA_BACKBONE
    return kOwnerInit;
}
constexpr bool standalone() {
#include "config.inc"
    return kOwnerInit;
}
static_assert(backbone<false>() && !backbone<true>() && !standalone());

template<bool kOwnerInit> bool waits(unsigned core_idx, unsigned thread_idx=0) {
#define DG_SIMT_WAIT_UNTIL(pred, msg) return true
#include "publish.inc"
#undef DG_SIMT_WAIT_UNTIL
    return false;
}
using Row=std::array<uint32_t,slots>;
using Table=std::array<Row,ranks>;
using Order=std::array<unsigned,ranks*senders>;
constexpr uint32_t mask=~uint32_t{0};
constexpr uint32_t poison=0x5a5a5a5au;

uint64_t root(Row& row) {
    return reinterpret_cast<uintptr_t>(row.data())-kWorkspace.token_dst_metadata.offset;
}

// A destination can reply as soon as its 48 arrival words from each source are in.
// Each arrival includes the zero-count case. Deliberately allow an early reply
// while an unrelated local sender (including core 0) has not yet started.
template<bool kOwnerInit>
unsigned run(const Order& order, const Table& ids, Table& out, unsigned width) {
    Table writes{};
    std::array<unsigned,ranks> arrivals{};
    for (unsigned sender:order) {
        const unsigned src=sender/senders, core_idx=sender%senders;
        const auto buffer=root(out[src]);
#include "range.inc"
        assert(expert_end-expert_begin==32);
        for (unsigned token_topk_idx=0;token_topk_idx<width;++token_topk_idx) {
            const unsigned expert_idx=ids[src][token_topk_idx];
            // Detect each write even if the previous contents were identical.
            auto& word=out[src][token_topk_idx];
            auto old=word;
            word=poison;
#include "init.inc"
            if (word==poison) { word=old; continue; }
            assert(++writes[src][token_topk_idx]==1);
            if (expert_idx==mask) assert(core_idx==0 && word==mask);
            else {
                assert(word==((expert_idx/48<<24)|0xffffffu));
                if constexpr (kOwnerInit) assert(expert_idx/32==core_idx);
            }
        }
        for (unsigned e=expert_begin;e<expert_end;++e) {
            const unsigned rank_idx=e/kNumExpertsPerRank;
            if (++arrivals[rank_idx]!=ranks*kNumExpertsPerRank) continue;
            for (unsigned from=0;from<ranks;++from) {
                const auto src_base=root(out[from]);
                for (unsigned i=0;i<width;++i) {
                    auto id=ids[from][i];
                    if (id==mask || id/48!=rank_idx) continue;
                    const uint64_t token_metadata=(0x3f800000ull<<32)|i;
                    const unsigned pool_block_begin=id%48, expert_m_block_idx=0;
#include "reply.inc"
                }
            }
        }
    }
    for (unsigned a:arrivals) assert(a==384);
    unsigned bad=0;
    for (unsigned r=0;r<ranks;++r)
    for (unsigned i=0;i<slots;++i) {
        assert(writes[r][i]==(i<width));
        if (i>=width) continue;
        auto id=ids[r][i];
        bad+=out[r][i]!=(id==mask ? mask : ((id/48<<24)|(id%48)));
    }
    return bad;
}

int main() {
    Order order;
    std::iota(order.begin(),order.end(),0);
    Table ids{}, out[2]{};
    for (auto& row:ids) std::iota(row.begin(),row.end(),0);
    for (unsigned c=0;c<senders;++c) {
        assert(waits<false>(c)==(c!=0));
        assert(!waits<true>(c) && !waits<true>(c,1));
    }
    assert(run<false>(order,ids,out[0],slots)==0);
    std::reverse(order.begin(),order.end());
    // Negative control: disable the wait alone with original core-0 initialization.
    assert(run<false>(order,ids,out[0],slots)>0);
    assert(run<true>(order,ids,out[0],slots)==0);
    std::mt19937 rng(20270102);
    for (unsigned layer=0;layer<400;++layer) {
        std::shuffle(order.begin(),order.end(),rng);
        for (auto& row:ids) for (auto& e:row)
            e=layer%7==0 ? mask : (rng()%5 ? rng()%slots : mask);
        unsigned width=6u*std::array{0u,1u,63u,64u,64u}[layer%5];
        auto& dst=out[layer%2];
        const Table before=dst;
        assert(run<true>(order,ids,dst,width)==0);
        for (unsigned r=0;r<ranks;++r)
            assert(std::equal(dst[r].begin()+width,dst[r].end(),before[r].begin()+width));
    }
}
