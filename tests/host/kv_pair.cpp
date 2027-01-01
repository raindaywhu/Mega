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
