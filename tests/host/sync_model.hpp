#pragma once
// CPU protocol litmus, not an Ascend memory-model simulator. Compile the
// actual edge() branches and staged Gate wait with instrumented events.
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <optional>
#include <thread>
#include <utility>
#include <vector>
#define __aicore__
#define __gm__
#define ASC_IS_AIC (unit>=64)
#define ASC_IS_AIV (unit<64)
enum { PIPE_ALL, PIPE_FIX, PIPE_S, DSB_DDR, PIPE_MTE3 };
thread_local int unit;
unsigned asc_get_block_idx() { return ASC_IS_AIC ? unit-64 : unit/2; }
unsigned asc_get_sub_block_id() { assert(ASC_IS_AIV); return unit%2; }
void asc_sync_pipe(int) {}
void asc_sync_data_barrier(int) {}
void asc_store_dev(uint32_t* p,uint32_t v) { std::atomic_ref(*p).store(v); }
uint32_t asc_load_dev(uint32_t* p) { std::this_thread::yield(); return std::atomic_ref(*p).load(); }
auto asc_get_system_cycle() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
void trap() { assert(false); }
std::barrier grid(96),vectors(64),cubes(32);
void join_grid() { grid.arrive_and_wait(); }
// Model the flag-3 sites in edge() and join_grid() only. On dav-3510
// an AIV can wait on S but cannot publish from S. A wait cannot supply
// a missing arrival or consume the same generation twice.
thread_local std::optional<decltype(vectors)::arrival_token> pending_inter;
thread_local unsigned inter_completions=0;
void asc_sync_inter_arrive(int pipe,int id) {
    assert(id==3 && !pending_inter && (ASC_IS_AIC ? pipe==PIPE_FIX : pipe==PIPE_MTE3));
    pending_inter.emplace((ASC_IS_AIC ? cubes : vectors).arrive());
}
void asc_sync_inter_wait(int pipe,int id) {
    assert(id==3 && pending_inter && (ASC_IS_AIC ? pipe==PIPE_FIX : pipe==PIPE_S));
    (ASC_IS_AIC ? cubes : vectors).wait(std::move(*pending_inter));
    pending_inter.reset();
    ++inter_completions;
}
struct Flag {
    std::atomic<unsigned> slot{0};
    void send(unsigned id) {
        assert(!(slot.fetch_or(1u<<id)&(1u<<id)));
        slot.notify_one();
    }
    void take(unsigned id) {
        const unsigned bit=1u<<id;
        while (true) {
            unsigned mask=slot.load();
            if (mask&bit) break;
            slot.wait(mask);
        }
        assert(slot.fetch_and(~bit)&bit);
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
    assert(ASC_IS_AIC && Pipe==PIPE_S && (id==12 || id==3));
    for(unsigned s=0;s<2;++s) up[2*asc_get_block_idx()+s].take(id);
}
