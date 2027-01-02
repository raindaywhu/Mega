// Feed the real adapter and pinned deep_gemm synchronization helpers the
// *net* free events from the standalone kernels. This is a protocol test,
// not an NPU simulator. Count both directions and both Vector subblocks.
#include <cstdint>
#include <cassert>
#include <set>
#include <tuple>
#define __aicore__
#define __forceinline__ inline
int lane;
#define ASCEND_IS_AIC (lane==0)
#define ASCEND_IS_AIV (lane!=0)
enum pipe_t { PIPE_FIX, PIPE_MTE1, PIPE_MTE2, PIPE_MTE3, PIPE_M, PIPE_V };
using event_t=int;
unsigned asc_get_sub_block_id() { assert(lane); return lane-1; }
using Key=std::tuple<int,int,int,int>;
std::set<Key> events;
void seed(int dst,int a,int b,int id,int count) {
    for(int i=0;i<count;i++) assert(events.emplace(dst,a,b,id+i).second);
}
void asc_sync_wait(pipe_t a,pipe_t b,int slot) { assert(events.erase({lane,a,b,slot})==1); }
void asc_sync_intra_wait(pipe_t p,int slot) { assert(events.erase({lane,p,-1,slot})==1); }
void asc_sync_notify(pipe_t,pipe_t,int) { assert(false); }
void asc_sync_intra_arrive(pipe_t,int) { assert(false); }
#include "target40/retire.hpp"
using namespace mega::v41;
void join() {
    // A previous free event on either side would collide with join_grid().
    assert(events.empty());
}
#define __NPU_HOST__
#include <deep_gemm/scheduler/mega_gate.hpp>
// Run both real upstream task mappings, including the idle wave members.
template<unsigned N>
void check_gate() {
    deep_gemm::mega_gate::sched::Scheduler<384,16,N,1,false> sched{64};
    assert(sched.num_tasks==4*384/N && sched.num_tasks<=32);
    int covered[64][384]{};
    for(unsigned task=0;task<sched.num_tasks;++task) {
        unsigned m,n,k;
        sched.get_task(task,m,n,k);
        assert(k==0 && m<4 && n<384/N);
        assert(m==task%4); // v9 visibility model
        for(unsigned i=16*m;i<16*m+16;i++)
            for(unsigned j=N*n;j<N*n+N;j++) ++covered[i][j];
    }
    for(auto& row:covered) for(auto v:row) assert(v==1);
}
int main() {
    check_gate<64>();
    check_gate<128>();
    for(int l=0;l<40;l++) {
        for(int stage=0;stage<2;stage++) {
            for(int sub=0;sub<2;sub++) {
                seed(sub+1,PIPE_MTE3,-1,0,1);
                seed(sub+1,PIPE_MTE3,-1,1,4);
                seed(0,PIPE_FIX,-1,16*sub+5,2);
            }
            assert(events.count({1,PIPE_MTE3,-1,3}));
            for(lane=0;lane<3;lane++) retire_hc_b64();
            join();
        }
        seed(0,PIPE_MTE1,PIPE_MTE2,0,2);
        seed(0,PIPE_M,PIPE_MTE1,0,2);
        for(int sub=0;sub<2;sub++) seed(0,PIPE_FIX,-1,16*sub,2);
        for(lane=0;lane<3;lane++) retire_gate_b64();
        join();
        for(bool rms:{false,true}) {
            seed(0,PIPE_M,PIPE_MTE1,0,2);
            seed(0,PIPE_MTE1,PIPE_MTE2,0,3);
            seed(0,PIPE_MTE1,PIPE_MTE2,3,4);
            seed(0,PIPE_FIX,-1,0,1);
            seed(0,PIPE_FIX,-1,17,1);
            seed(0,PIPE_FIX,-1,18,2);
            seed(2,PIPE_MTE3,PIPE_MTE2,0,3);
            for(int v:{1,2}) {
                seed(v,PIPE_V,PIPE_MTE2,0,1);
                if (rms) {
                    seed(v,PIPE_V,PIPE_MTE2,5,2);
                    seed(v,PIPE_MTE3,PIPE_V,5,1);
                } else seed(v,PIPE_MTE3,PIPE_MTE2,5,2);
            }
            for(lane=0;lane<3;lane++)
                if(rms) retire_pod_b64<true>(); else retire_pod_b64<false>();
            join();
        }
    }
}
