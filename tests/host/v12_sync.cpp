// Execute generated AIC handoffs with two adversarial late producers.
// The host atomics check causal coverage, not NPU DMA visibility or timing.
#include "sync_model.hpp"
#include "target40/v12.hpp"
using namespace mega::v41;
using U=unsigned;
alignas(128) U slots[64*512],qa_rows[2][64],mid[64];
thread_local U seq;
std::atomic<U> first_dma{},first_k{},first_span{},joins{};
void signal(std::atomic<U>& e){e.store(seq); e.notify_all();}
void until(std::atomic<U>& e){
    for(auto n=e.load();n!=seq;n=e.load()){
        assert(n<seq);
        e.wait(n);
    }
}
enum { PIPE_MTE2=5, PIPE_MTE1=6, kL1Full=0,kSFEmpty=4,kSFFull=4,kRemainingSFFull=6,
       kQReadyEvent=14,kMidStoredSlot=13 };
constexpr U BLOCK_M=64,BLOCK_K=256,kNumKBlocks=5,kNumOKBlocks=32;
constexpr U kDataBlockBytes=32,kShapeSFK=20,kBlockSFK=4,kRemainingSFK=16;
constexpr bool kSingleMBlock=true,kSplitMidM=false;
struct Ptr{
    U address,stride;
    Ptr operator[](U idx)const{return offset_bytes(idx*stride);}
    Ptr offset_bytes(U n)const{return {address+n,stride};}
    Ptr index(U a,U b)const{return offset_bytes(stride*a+b);}
};
const Ptr l1a{0,64*256},l1_sfa{0,2560},gm_a{0,64},gm_sfa_first{0,4},gm_sfa_remaining{256,16};
thread_local U groups, events, credit, sf_open;
void wait_intra_block(int p,U sub,U event){
    assert(p==PIPE_FIX && !sub && !credit++ && event==kQReadyEvent);
    up[2*asc_get_block_idx()].take(event);
}
template<int A,int B> void wait(U event,U slot){
    assert(A==PIPE_MTE1 && B==PIPE_MTE2 && event==kSFEmpty && !slot && !sf_open++);
}
template<int A,int B> void notify(U event,U slot=0){
    assert(A==PIPE_MTE2 && B==PIPE_MTE1 && groups%4==0);
    assert(event+slot==(events==0 ? 0u : events==1 ? 4u : events==2 ? 1u : 6u));
    ++events;
}
template<bool NZ> void copy_gm_to_l1(Ptr d,Ptr s,U m,U k,U,U batch,U pitch){
    U part=groups/4,r=(groups%4)*16;
    assert(NZ && sf_open && m==16 && k==256 && batch==1 && pitch==64);
    assert(d.address==s.address && d.address==part*16384+32*r);
    for(U i=r;i<r+16;i++)assert(qa_rows[part][i]==seq);
    if(!groups && unit==64) signal(first_dma);
}
void copy_gm_to_l1_mx(Ptr d,Ptr s,U m,U k,U){
    U part=groups/4,r=(groups%4)*16;
    assert(m==16 && k==(part ? 16u : 4u) && part==credit);
    assert(s.address==part*256+r*k && d.address==r*40+part*128);
    ++groups;
}
void qa_consume(U mega_epoch){
    auto* mega_slots=slots;
    constexpr U sf_stage_idx=0,m_sf_stage_idx=0,kL2CtrlA=0,shape_m=64;
    groups=events=credit=sf_open=0;
    for(U k_block_idx=0;k_block_idx<2;++k_block_idx){
        U l1_stage_idx=k_block_idx,k_idx=256*k_block_idx;
#include "target40/v12_qa.inc"
        if(!k_block_idx && unit==64) signal(first_k);
    }
    assert(groups==8 && events==4 && credit==1 && sf_open==1);
}
void arrive(int p,U h){assert(p==PIPE_MTE2 && !h && MEGA_V12_WO==1);}
void acquire(int p,U h){arrive(p,h);cubes.arrive_and_wait();if(unit==64) ++joins;}
#define asc_sync_inter_arrive arrive
#define asc_sync_inter_wait acquire
void wo_consume(U mega_epoch){
    auto* mega_slots=slots;
    U core_idx=asc_get_block_idx(),seen=0;
    const auto wait_mid_stage=[&]<int P>(U key,U h){
        assert(P==PIPE_MTE2 && key==kMidStoredSlot && h==seen++);
        up[2*core_idx+h].take(key);
    };
#include "mid.inc"
    sync_mid_stored(0);
    assert(seen==2);
    for(U step_idx=1;step_idx<32;++step_idx){
        if(step_idx==1)sync_mid_stored(1);
        else {
#include "expand.inc"
        }
        const unsigned owner=(core_idx+step_idx)%32;
        for(U j=0;j<2;j++) assert(mid[2*owner+j]==seq);
        if(!core_idx && step_idx==15)signal(first_span);
    }
}
void run(int id){
    unit=id;
    U g=asc_get_block_idx();
    for(U launch=0;launch<2;++launch){
        v12::reset(slots);
        join_grid(); // L0 Attention's vector publication and team edges
        for(U epoch=1;epoch<=40;++epoch){
            seq=launch*40+epoch;
            if ASC_IS_AIV {
                if(!(id%2)){
                    constexpr U n=MEGA_V12_QA==1 ? 2 : 16;
                    if(g*n<64){
                        for(U part=0;part<2;++part){
                            if(g*n+n==64) {
                                if(!part) until(first_dma);
                                else until(first_k);
                            }
                            for(U i=0;i<n;++i) qa_rows[part][g*n+i]=seq;
                            v12::qa_publish(slots,g,part,epoch);
                        }
                    }
                    up[id].send(kQReadyEvent);
                }
                if(MEGA_V12_WO==2 && id==63) until(first_span);
                mid[id]=seq;
                up[id].send(kMidStoredSlot);
            } else {
                qa_consume(epoch);
                wo_consume(epoch);
            }
            join_grid(); // downstream retirement before the next layer
        }
    }
}
int main(){
    for(U i=0;i<v12::End;++i)slots[i*32]=1;
    std::vector<std::thread> threads;
    for(int i=0;i<96;++i)threads.emplace_back(run,i);
    for(auto& t:threads)t.join();
    for(auto& f:up)assert(!f.slot.load());
    assert(joins==(MEGA_V12_WO==1 ? 80u : 0u));
    assert(first_k==80 && first_span==80 && first_dma==80);
}
