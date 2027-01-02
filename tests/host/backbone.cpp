#define MEGA_KV_HOST
#include "target40/kv_core.hpp"
using namespace mega::v41::kv;
using namespace mega::v41::kv::backbone;
extern "C" void blocks(Table t,unsigned pages,unsigned stride) {
    uint64_t w[4096];
    candidates(t,0,pages,stride,w);
}
extern "C" void select_sparse(Table t,unsigned pages,unsigned stride) {
    uint32_t w[2048];
    restore(t,0,pages,stride,w);
}
extern "C" void engram(Table t,unsigned slot) {
    unsigned slots[24];
    for(unsigned b=0;b<64;b++) lookup(t,b,slot,slots);
}
extern "C" void hc_tail(Table t,BF h,BF x,FP pre,FP mix,FP comb,unsigned last) {
    float w[5888];
    for(unsigned b=0;b<64;b++) {
        if(last) collapse(t,b,h,x,pre,mix,comb,w);
        else inject(t,b,h,x,mix,comb,w);
    }
}
extern "C" void c1(Table t,float* proj,BF q,float* rope,int32_t* positions,unsigned full) {
    float w[1664];
    for(unsigned b=0;b<64;b++) {
        index_row(t,b,2,64*288,4352,proj,q,rope,positions,full,w);
    }
}
