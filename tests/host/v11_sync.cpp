// Exercise the B64 v11 ticket protocol under asymmetric progress. The two
// artificial dependencies would deadlock if any row waited for all writers.
#include "sync_model.hpp"
#include "target40/v11.hpp"
using namespace mega::v41;
alignas(128) uint32_t flags[64*512];
unsigned stats[64],fix[32],cols[28];
std::atomic<unsigned> first_norm{}, first_q{};
std::atomic<unsigned> row_groups{}, merged{}, down_groups{};
thread_local unsigned stamp;
void signal(std::atomic<unsigned>& f) {
    f.store(stamp);
    f.notify_all();
}
void until(std::atomic<unsigned>& f) {
    while (true) {
        auto n=f.load();
        if(n==stamp) return;
        assert(n<stamp);
        f.wait(n);
    }
}
enum { PIPE_MTE2=5, kFFTSChunkFlagOffset=0, kNumEpilogueMBlocksPerChunk=128 };
void merge_wait(unsigned pipe,unsigned id){
    assert(pipe==PIPE_MTE2 && id==0);
    if(!unit) ++merged;
    vectors.arrive_and_wait();
}
#define asc_sync_inter_wait merge_wait
struct Task {
    bool mix;
    int state=0;
    void prepare(int n) { assert(!state && n==128);state=1; }
    void drain() {
        assert(state==1);state=2;
        if(mix ? unit<56 : unit>=40) return;
        const int row=mix ? 63-unit : unit/5;
        for(int s=0;s<8;s++){
            assert(stats[s*8+row]==stamp);
            if(mix) assert(fix[s*4+row/2]==stamp);
        }
        if(!mix && !unit) signal(first_norm);
    }
};
struct Epilogue {
    Task norm_quant{false},mix{true};
    void drain_steps(){ assert(false); }
    void drain_flags(){assert(norm_quant.state==2 && mix.state==2);}
};
void hc(bool expert,unsigned mega_epoch) {
    auto* mega_slots=flags;
    const unsigned shape_m=64;
    const unsigned g=asc_get_block_idx();
    if ASC_IS_AIC {
        fix[g]=stamp;
        for(unsigned v=0;v<2;v++)down[2*g+v].send(5);
        for(unsigned v=0;v<2;v++)up[2*g+v].take(5);
    } else {
        const bool ticket=MEGA_V11_HC==2 && (expert || mega_epoch>1);
        if(ticket && unit==63) until(first_norm);
        stats[unit]=stamp;
        down[unit].take(5);
        up[unit].send(5);
        Epilogue epilogue;
        if(ticket && !unit) ++row_groups;
        if(expert) {
#include "expert.inc"
        } else {
#include "attn.inc"
        }
    }
    join_grid(); // v10 outer edge or downstream reuse boundary
}
void run(int id) {
    unit=id;
    unsigned g=asc_get_block_idx();
    for(unsigned launch=0;launch<2;launch++){
        v11::reset(flags);
        for(unsigned epoch=1;epoch<=40;epoch++) {
            stamp=(launch*40+epoch)*2;
            hc(false,epoch);
            if ASC_IS_AIC {
                // A permutation tests publication by scheduler N, not core.
                if (g<28) {
                    unsigned col=(g*5)%28;
                    if(col==27) until(first_q);
                    cols[col]=stamp;
                    v11::down_done(flags,col,epoch);
                }
                for(unsigned sub=0;sub<2;sub++)down[2*g+sub].send(15);
            } else {
                down[id].take(15);
                v11::down_read(flags,id%2,epoch);
                for(unsigned n=(id%2?20:0);n<(id%2?28:20);++n)assert(cols[n]==stamp);
                if(!id){++down_groups;signal(first_q);}
            }
            join_grid(); // Q up and attention
            ++stamp;
            hc(true,epoch);
        }
    }
}
int main(){
    for(auto& f:flags)f=1; // stale launch
    std::vector<std::thread> pool;
    for(int id=0;id<96;id++)pool.emplace_back(run,id);
    for(auto& t:pool)t.join();
    assert(down_groups==80 && row_groups==(MEGA_V11_HC==2?158:0));
    assert(row_groups+merged==160);
    for(auto& f:up)assert(!f.slot);
    for(auto& f:down)assert(!f.slot);
}
