// CPU protocol litmus, not an Ascend memory-model simulator. Compile the
// actual edge() branches and staged Gate wait with instrumented events.
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>
#define __aicore__
#define __gm__
#define ASC_IS_AIC (unit>=64)
#define ASC_IS_AIV (unit<64)
enum { PIPE_ALL, PIPE_FIX, PIPE_S, DSB_DDR };
thread_local int unit;
unsigned asc_get_block_idx() { return ASC_IS_AIC ? unit-64 : unit/2; }
unsigned asc_get_sub_block_id() { assert(ASC_IS_AIV); return unit%2; }
void asc_sync_pipe(int) {}
void asc_sync_data_barrier(int) {}
void asc_store_dev(uint32_t* p,uint32_t v) { std::atomic_ref(*p).store(v); }
uint32_t asc_load_dev(uint32_t* p) { return std::atomic_ref(*p).load(); }
auto asc_get_system_cycle() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
void trap() { assert(false); }
void wait_gate(uint32_t* ready,unsigned epoch,unsigned m_idx,unsigned k_idx) {
#include "gate_wait.inc"
}

std::barrier grid(96),vectors(64),cubes(32);
void join_grid() { grid.arrive_and_wait(); }
void asc_sync_inter_arrive(int pipe,int id) {
    assert(id==3 && (ASC_IS_AIC ? pipe==PIPE_FIX : pipe==PIPE_S));
}
void asc_sync_inter_wait(int pipe,int id) {
    asc_sync_inter_arrive(pipe,id);
    (ASC_IS_AIC ? cubes : vectors).arrive_and_wait();
}
struct Flag {
    std::atomic<unsigned> slot{0};
    void send(unsigned id) {
        assert(slot.exchange(id)==0);
        slot.notify_one();
    }
    void take(unsigned id) {
        slot.wait(0);
        assert(slot.exchange(0)==id);
    }
};
Flag up[64],down[64];
namespace AscendC {
template<int Mode,int Pipe> void CrossCoreSetFlag(unsigned id) {
    assert(Mode==4 && Pipe==PIPE_S && ASC_IS_AIV);
    up[unit].send(id);
}
template<int Mode,int Pipe> void CrossCoreWaitFlag(unsigned id) {
    assert(Mode==4 && Pipe==PIPE_S && ASC_IS_AIV);
    down[unit].take(id);
}
}
template<int Pipe> void cross_core_set_flag_2aiv(unsigned id) {
    assert(ASC_IS_AIC && (Pipe==PIPE_FIX ? id==15 : id==3 || id==12));
    for(unsigned s=0;s<2;++s) down[2*asc_get_block_idx()+s].send(id);
}
template<int Pipe> void cross_core_wait_flag_2aiv(unsigned id) {
    assert(ASC_IS_AIC && Pipe==PIPE_S && id==12);
    for(unsigned s=0;s<2;++s) up[2*asc_get_block_idx()+s].take(id);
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
