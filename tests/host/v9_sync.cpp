#include "sync_model.hpp"
void wait_gate(uint32_t* ready,unsigned epoch,unsigned m_idx,unsigned k_idx) {
#include "gate_wait.inc"
}

#include "target40/v9_sync.hpp"
using namespace mega::v41;
alignas(128) uint32_t tickets[40*32];
unsigned norms[40],routes[64],scores[64],wo[32];
void run(int id) {
    unit=id;
    unsigned team=asc_get_block_idx();
    // Re-enter with stale generation 40 from the previous invocation.
    for(unsigned launch=0;launch<2;++launch) {
        v9::publish(tickets,0);
        for(unsigned l=1;l<=40;++l) {
            unsigned epoch=launch*40+l;
            v9::edge<v9::Vector>();
            if ASC_IS_AIV scores[v9::flash_row(team,unit%2)]=epoch;
            v9::edge<v9::Team>();
            assert(scores[team]==epoch && scores[team+32]==epoch);
            v9::edge<v9::Grid>();
            if ASC_IS_AIC wo[team]=epoch;
            v9::edge<v9::Cube>();
            if ASC_IS_AIV {
                for(unsigned x:wo) assert(x==epoch);
                if (unit<40) norms[unit]=epoch;
            }
            v9::edge<v9::Ticket>();
            v9::publish(tickets,l);
            if (ASC_IS_AIC && team<24) {
                unsigned m=team%4;
                for(unsigned k=0;k<5120;k+=256) {
                    wait_gate(tickets,l,m*16,k);
                    for(unsigned half=0;half<2;++half)
                        assert(norms[m*10+half*5+k/1024]==epoch);
                }
            }
            // Existing Gate wave and POD retirement are assumptions.
            join_grid();
            if ASC_IS_AIV routes[unit]=epoch;
            v9::edge<v9::Vector>();
            for(unsigned x:routes) assert(x==epoch);
            join_grid();
            v9::edge<v9::LocalRelease>();
        }
        v9::edge<v9::Tail>();
        join_grid();
    }
}
int main() {
    std::vector<std::thread> pool;
    for(int id=0;id<96;++id) pool.emplace_back(run,id);
    for(auto& t:pool) t.join();
    for(auto& f:up) assert(f.slot==0);
    for(auto& f:down) assert(f.slot==0);
}
