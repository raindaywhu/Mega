// Host-only interpreter of SIMT phases. The MQA host implementation decodes
// the exact ABI fed to DeepGEMM on device. It does not emulate its timing.
#define MEGA_KV_HOST
#include "target40/kv_core.hpp"
using namespace mega::v41::kv;

static float decode(const uint8_t* v, unsigned d, unsigned e) {
    return unpack4(v[d/2]>>((d&1)*4))*power(e);
}
static void score(Table t, unsigned b, unsigned pages, unsigned ipitch, unsigned stride) {
    float q[32][128]{};
    for (unsigned h=0; h<32; ++h) {
        unsigned row = b*32+h;
        for (unsigned d=0; d<128; ++d) {
            unsigned e = ptr<uint8_t>(t,QSF)[((d/64)*2048+row)*2+(d/32)%2];
            q[h][d] = decode(ptr<uint8_t>(t,Q)+row*64,d,e);
        }
    }
    for (unsigned j=0; j<ptr<unsigned>(t,LENGTH)[b]; ++j) {
        unsigned id = physical(t,b,pages,j);
        auto* page = ptr<uint8_t>(t,INDEX_K)+uint64_t(id/64)*ipitch;
        float k[128];
        for (unsigned d=0; d<128; ++d)
            k[d] = decode(page+(id%64)*64,d,page[4096+(id%64)*4+d/32]);
        float sum = 0;
        for (unsigned h=0; h<32; ++h) {
            float dot = 0;
            for (unsigned d=0; d<128; ++d) dot += q[h][d]*k[d];
            if (dot>0) sum += dot*bf16(ptr<uint16_t>(t,WEIGHT)[b*32+h]);
        }
        ptr<uint16_t>(t,LOGITS)[b*stride+j] = round_bf(sum);
    }
}

extern "C" void host_pair(Table t, unsigned pages, unsigned pitch,
                          unsigned ipitch, unsigned wpitch, unsigned stride, float eps) {
    alignas(32) float scratch[2048];
    alignas(32) uint32_t sort[2048];
    for (unsigned b=0;b<64;++b) produce(t,b,pages,pitch,ipitch,wpitch,eps,scratch);
    for (unsigned b=0;b<64;++b) score(t,b,pages,ipitch,stride);
    for (unsigned b=0;b<64;++b) select_rows(t,b,pages,pitch,stride,sort);
    for (unsigned b=0;b<64;++b) consume(t,b,pages,pitch,wpitch);
    for (unsigned b=0;b<64;++b) read_windows(t,b,wpitch);
}

extern "C" void host_sort(Table t, unsigned pages, unsigned pitch, unsigned stride) {
    alignas(32) uint32_t sort[2048];
    select_rows(t,0,pages,pitch,stride,sort);
}

extern "C" void host_consume(Table t, unsigned pages, unsigned pitch, unsigned wpitch) {
    consume(t,0,pages,pitch,wpitch);
}

extern "C" void host_index_codes(const float* x, uint8_t* index, uint8_t* kv) {
    for (unsigned j=0;j<16;++j) {
        index[j] = index_code(x[j]);
        kv[j] = fp4(x[j]);
    }
}

extern "C" void host_prepare(Table t, float* projected, uint16_t* q, float* rope, int32_t* pos) {
    for (unsigned b=0;b<64;++b) prepare_index(t,b,projected,q,rope,pos);
}

// Replay the paged MQA three-score-stage (MAD_M=64) AIV ownership rule on CPU.
// The input score planes below are fixtures, not a v7 device allocation.
extern "C" void host_online(Table t,unsigned pages,unsigned stride,uint64_t* partial) {
    auto* cuts=ptr<unsigned>(t,PARTITION);
    for (unsigned q=0;q<64;++q) online::clear(partial,q);
    for (unsigned team=0;team<32;++team) {
        unsigned tile=0;
        for (unsigned q=cuts[2*team]; q<64 && q<=cuts[2*team+2]; ++q) {
            uint64_t scratch[2][online::Scratch/8];
            bool fresh[2]={true,true};
            unsigned start=q==cuts[2*team] ? cuts[2*team+1] : 0;
            unsigned end=q==cuts[2*team+2] ? cuts[2*team+3] : ptr<unsigned>(t,LENGTH)[q];
            for (unsigned off=start;off<end;off+=512) {
                unsigned sub=((tile++ + 2)/3)&1;
                online::feed(scratch[sub],ptr<uint16_t>(t,LOGITS)+q*stride+off,off,
                    end-off<512 ? end-off : 512,fresh[sub],nullptr);
                fresh[sub]=false;
            }
            for (unsigned s=0;s<2;++s)
                if (!fresh[s]) online::flush(scratch[s],partial,q,team,s);
        }
    }
    uint64_t scratch[1024];
    for (unsigned q=0;q<64;++q) online::finish(t,q,pages,partial,scratch);
}

extern "C" void host_publish(Table t,unsigned pages,unsigned pitch,unsigned ipitch,float eps,
                              float* projected,uint16_t* q,float* rope,int32_t* pos) {
    float tmp[2048];
    for (unsigned b=0;b<64;++b) publish_row(t,b,pages,pitch,ipitch,eps,tmp,projected,q,rope,pos);
}
extern "C" void host_v7(Table t,unsigned pages,unsigned pitch,unsigned ipitch,unsigned wpitch,
                         unsigned stride,float* projected,uint16_t* q,float* rope,int32_t* pos,
                         uint64_t* partial,uint16_t* oracle_scores) {
    host_publish(t,pages,pitch,ipitch,1e-6f,projected,q,rope,pos);
    uint64_t fixture[COUNT];
    for (unsigned i=0;i<COUNT;i++) fixture[i]=t[i];
    if (partial) fixture[LOGITS]=reinterpret_cast<uintptr_t>(oracle_scores);
    uint32_t sort[2048];
    for (unsigned b=0;b<64;++b) {
        store_window_fp8(t,b,0,wpitch);
        store_window_fp8(t,b,1,wpitch);
        score(fixture,b,pages,ipitch,stride);
        if (!partial) select_lean(t,b,pages,pitch,stride,sort);
    }
    if (partial) host_online(fixture,pages,stride,partial);
}
