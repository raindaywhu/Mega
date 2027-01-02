// Locked POD expressions on synthetic data. No emulation of cache coherence or device timing.
#include <deep_gemm_pod/layout/mega_moe.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

using deep_gemm_pod::kNumAICores;
using deep_gemm_pod::kNumAICoresPerDomain;
using deep_gemm_pod::kNumLocalityDomains;
using std::min;
namespace layout = deep_gemm_pod::mega_moe::layout;
using layout::ceil_div;
template<class T> T asc_load_dev(const T* p) { return *p; }
namespace replay {
#include "tasks.inc"
#include "ready.inc"
}
using Phase = replay::BlockPhase;
constexpr layout::Workspace kWorkspace{{8,384,1,64,6,5120,2304,layout::PodUnionSync::kOff,true}};
constexpr auto& cfg = kWorkspace.config;
static_assert(kNumAICores == 32 && !replay::kSingleProgress<kWorkspace>);
static_assert(cfg.get_num_shared_linear1_n_blocks() == 18 && cfg.get_num_linear2_n_blocks() == 20);

// Only the high byte is the number of arrivals. Replay the exact line 503 predicate.
bool metadata_arrived(uint32_t value) {
    constexpr auto kNumExpertsPerRank=cfg.num_experts/cfg.num_ranks;
    const auto* routed_m_block_count_ptr=&value;
    uint32_t packed_count;
#define DG_SIMT_WAIT_UNTIL(pred, unused) return (pred)
#include "arrivals.inc"
#undef DG_SIMT_WAIT_UNTIL
}

// Issue is distinct from completion. Simulate waiting at kNone and then releasing metadata.
void check_schedule(unsigned routed) {
    std::array<unsigned,18> l1{};
    std::array<unsigned,20> l2{};
    for (unsigned core=0; core<32; ++core) {
        replay::LinearTaskState s{};
        Phase phase{};
        for (;;) {
            auto task = replay::take_linear_task<kWorkspace,false>(64,0,s,core,phase,false);
            if (phase==Phase::kNone) break;
            assert(phase==Phase::kSharedLinear1 && task<l1.size());
            assert(++l1[task]==1);
        }
        auto task = replay::take_linear_task<kWorkspace,false>(64,routed,s,core,phase,true);
        if (phase==Phase::kSharedLinear2) {
            assert(task<l2.size());
            assert(++l2[task]==1);
        }
    }
    for (auto v:l1) assert(v==1);
    for (auto v:l2) assert(v==1);
}

// Use actual 128-byte progress strides. Other slots and high bytes must not help.
void check_shards() {
    std::vector<uint8_t> mem(kWorkspace.progress.num_issued_gemms.offset, 0xff);
    const auto test = [&](layout::ProgressStage stage, unsigned threshold) {
        auto slot = [&](unsigned shard) {
            auto idx = cfg.get_progress_idx(stage,0,shard,kWorkspace.num_max_progress_blocks);
            return kWorkspace.progress.blocks.get_ptr<uint8_t>(mem.data(),idx);
        };
        for (unsigned i=0;i<4;++i) *slot(i)=0;
        for (unsigned i=0;i<threshold;++i) {
            assert(!replay::is_block_ready<kWorkspace>(mem.data(),stage,0,threshold));
            ++*slot(i%4);
        }
        assert(replay::is_block_ready<kWorkspace>(mem.data(),stage,0,threshold));
    };
    test(layout::kLinear1Ready,18);
    test(layout::kLinear1SecondReady,18);
    test(layout::kLinear2Ready,20);
}

// A peer served entirely by nonzero senders could return a block before source core 0
// initializes this word if the epoch wait is removed. No stale cache lines required.
void check_order() {
    constexpr unsigned kNumExpertsPerRank=48, core_idx=0, expert_idx=48, rank_idx=1;
    constexpr unsigned token_topk_idx=0, pool_block_begin=0, expert_m_block_idx=0;
    constexpr uint64_t token_metadata=token_topk_idx;
    static_assert(expert_idx/32!=0 && expert_idx/kNumExpertsPerRank==rank_idx);
    uint32_t dst[384]{};
    uint64_t prefixes[8]{};
    // Rebase each field independently onto a small typed host allocation.
    const uint64_t src_base=reinterpret_cast<uintptr_t>(dst)-kWorkspace.token_dst_metadata.offset;
    const uint64_t buffer=reinterpret_cast<uintptr_t>(prefixes)-kWorkspace.combine_ready_prefix.offset;
    auto init = [&] {
        const auto buffer=src_base;
#include "init.inc"
    };
    auto reply = [&] {
#include "return.inc"
    };
    struct {
        uint64_t combine_ready_prefix[8]{};
        uint32_t blocking_rank_idx{};
    } state{};
#include "route.inc"
    *kWorkspace.combine_ready_prefix.get_ptr(buffer,rank_idx)=1;
    auto word=&dst[token_topk_idx];
    init(); reply();
    assert(is_route_ready(*word));
    reply(); init();
    assert(!is_route_ready(*word) && state.blocking_rank_idx==rank_idx);
    // A final all-ones prefix can still unblock the placeholder. Not proof of a timeout.
    *kWorkspace.combine_ready_prefix.get_ptr(buffer,rank_idx)=~uint64_t{0};
    assert(is_route_ready(*word));
}

int main() {
    for (unsigned n=0;n<=cfg.get_num_max_m_blocks();++n) {
        for (unsigned arrived=0;arrived<=33;++arrived)
            assert(metadata_arrived(arrived*layout::kCountArrivalBit+n)==(arrived==32));
        check_schedule(n);
    }
    check_shards();
    check_order();
    std::puts("host_only metadata=32 shared=18/18/20 overwrite=1");
}
