// Run the v12-pipe outer handshakes. Host atomics test event pairing and
// participation, not NPU DMA visibility or the internal operator protocols.
#include "sync_model.hpp"
#include "target40/v12_config.hpp"
#include <iterator>
namespace mega::v41 {
#include "join_grid.inc"
}
alignas(128) uint32_t slots[64*512];
void reset_store(uint32_t* p,uint32_t v) {
    assert(ASC_IS_AIV && v==0 && p>=slots && p<slots+std::size(slots));
    const unsigned i=(p-slots)/32;
    assert((p-slots)%32==0);
    const unsigned base=i<40 ? 0 : i<180 ? 40 : 338;
    assert((i-base)%64==unsigned(unit));
    // Exactly one owner per cache line. A second reset fails even if the
    // final value would have been correct.
    assert(std::atomic_ref(*p).exchange(v)!=0);
}
#define asc_store_dev reset_store
#include "target40/v9_sync.hpp"
#include "target40/v12.hpp"
namespace mega::v41::full {
#include "reset.inc"
}
#undef asc_store_dev

namespace v9 = mega::v41::v9;
struct Step {
    void (*run)();
    int writers;
};
template<v9::Edge Kind>
constexpr Step handoff{v9::edge<Kind>,Kind==v9::Vector ? 64 : 0};
constexpr Step capture{mega::v41::join_grid,96};
constexpr Step pipe_only{[]{asc_sync_pipe(PIPE_ALL);},0};
constexpr Step plan[]={
#include "plan.inc"
};
constexpr unsigned launches=5;
std::atomic<unsigned> ready[launches][std::size(plan)][96]{};

void run(int id) {
    unit=id;
    unsigned expected=0;
    for(unsigned launch=0;launch<launches;++launch) {
        const bool trace=launch%2;
        // Poison before launch only. No added rendezvous inside the step.
        if (!id) for(auto& slot:slots) slot=launch+1;
        grid.arrive_and_wait();
        mega::v41::full::reset_step(slots);
        for(unsigned i=0;i<std::size(plan);++i) {
            auto [edge,writers]=plan[i];
            if (edge==capture.run && !trace) continue;
            if (id<writers) {
                if (i%64==unsigned(id)) std::this_thread::yield();
                ready[launch][i][id].store(1,std::memory_order_relaxed);
            }
            edge();
            if (!i) {
                assert(writers==64);
                for(unsigned j=id;j<std::size(slots);j+=96) {
                    unsigned k=j/32;
                    bool reset=j%32==0 && (k<180 || (338<=k && k<570));
                    assert(std::atomic_ref(slots[j]).load()==(reset ? 0u : launch+1));
                }
            }
            expected+=writers && ASC_IS_AIV;
            assert(!pending_inter && inter_completions==expected);
            for(int src=0;src<writers;++src)
                assert(ready[launch][i][src].load(std::memory_order_relaxed));
        }
        // Only the launch boundary is a synthetic host barrier.
        grid.arrive_and_wait();
    }
    assert(inter_completions==(ASC_IS_AIV ? 5*108+2*40 : 0));
    // Check the distinct AIC FIX/FIX pairing used in the Cube fallback.
    v9::edge<v9::Cube>();
    assert(!pending_inter && inter_completions==expected+ASC_IS_AIC);
}

int main() {
    std::vector<std::thread> pool;
    for(int id=0;id<96;++id) pool.emplace_back(run,id);
    for(auto& t:pool) t.join();
    for(auto& f:up) assert(!f.slot.load());
    for(auto& f:down) assert(!f.slot.load());
}
