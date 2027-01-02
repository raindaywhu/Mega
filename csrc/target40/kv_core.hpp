#pragma once
// Shared CPU / 950DT SIMT source. The CPU runner executes all lanes of
// each phase, including each step of the sorting network, before the next.
// A physical AIV owns one request. No lane may diverge across a phase barrier.
#include <cstdint>
#ifdef MEGA_KV_HOST
#include <cmath>
#define KV_FN inline
#define KV_VF inline
#define KV_GM
#define KV_UB
#define KV_FOR(i, n) for (unsigned i = 0; i < (n); ++i)
#define KV_SYNC() ((void)0)
#else
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>
#include <simt_api/math_functions.h>
#define KV_FN __simt_callee__ __aicore__ inline
#define KV_VF __simt_vf__ __aicore__ __launch_bounds__(256)
#define KV_GM __gm__
#define KV_UB __ubuf__
#define KV_FOR(i, n) for (unsigned i = threadIdx.x; i < (n); i += 256)
#define KV_SYNC() asc_syncthreads()
#endif

namespace mega::v41::kv {
using Table = KV_GM const uint64_t*;
using Scratch = KV_UB float*;
// Tensors and allocation checks in mega/target40/kv.py. Only FP32 projection
// inputs, BF16 model weights and pre-rotated SWA rows are supplied by the caller.
enum Slot : unsigned {
    PROJ, RING, NORM, WK, KNORM, ROPE, WINDOW, LENGTH, APPEND, PAGES, SWA_IDX,
    Q, QSF, WEIGHT, OWNERS, PARTITION, LONG_KV, INDEX_K, SWA, LOGITS,
    IDS, MAPPED, READ_IDS, KV2, KV3, WIN2, WIN3, USED, COUNT
};
template<class T>
KV_FN KV_GM T* ptr(Table t, unsigned k) { return __builtin_bit_cast(KV_GM T*, t[k]); }
KV_FN uint32_t bits(float x) { return __builtin_bit_cast(uint32_t, x); }
KV_FN float as_float(uint32_t i) { return __builtin_bit_cast(float, i); }
KV_FN float bf16(uint16_t b) { return as_float(uint32_t(b) << 16); }
KV_FN uint16_t round_bf(float x) {
    unsigned v = bits(x);
    return uint16_t((v + 0x7fffu + ((v >> 16) & 1u)) >> 16);
}
KV_FN float rounded(float x) { return bf16(round_bf(x)); }
KV_FN float absolute(float x) { return as_float(bits(x) & 0x7fffffffu); }
KV_FN unsigned ue8(float x) { return (bits(x) + 0x7fffffu) >> 23; }
KV_FN float power(unsigned biased) { return as_float(biased << 23); }

// E4M3FN, saturating round-to-nearest-even, including denormals.
KV_FN unsigned fp8(float v) {
    const unsigned sign = (bits(v) >> 24) & 128;
    const float x = absolute(v);
    if (x >= 448.f) return sign | 126;
    if (x < 0.015625f) {
        float a = x * 512.f;
        unsigned i = unsigned(a);
        float f = a - float(i);
        return sign | (i + unsigned(f > 0.5f || (f == 0.5f && (i & 1))));
    }
    unsigned b = bits(x);
    return sign | (((b + 0x7ffffu + ((b >> 20) & 1u)) >> 20) - 960u);
}
KV_FN float unpack8(unsigned v) {
    unsigned a = v & 127;
    float x = a < 8 ? float(a) / 512.f : as_float((a + 960u) << 20);
    return v & 128 ? -x : x;
}
KV_FN unsigned fp4(float x) {
    float a = absolute(x);
    unsigned n = unsigned(a > .25f) + unsigned(a >= .75f) + unsigned(a > 1.25f)
               + unsigned(a >= 1.75f) + unsigned(a > 2.5f) + unsigned(a >= 3.5f) + unsigned(a > 5.f);
    return n | ((bits(x) >> 28) & 8);
}
KV_FN float unpack4(unsigned v) {
    unsigned a = v & 7;
    float x = a <= 4 ? .5f * float(a) : (a == 5 ? 3.f : (a == 6 ? 4.f : 6.f));
    return v & 8 ? -x : x;
}
KV_FN float rotate(float x, float partner, unsigned d, KV_GM const float* rope) {
    const unsigned pair = (d & 63) >> 1;
    return rounded(x * rope[pair] + (d & 1 ? partner : -partner) * rope[pair + 32]);
}
KV_FN unsigned physical(Table t, unsigned b, unsigned stride, unsigned logical) {
    return ptr<uint32_t>(t, PAGES)[b * stride + logical / 64] * 64 + logical % 64;
}
KV_FN uint64_t addr(unsigned id, unsigned pitch) {
    return uint64_t(id / 64) * pitch + (id % 64) * 288;
}

// Scratch lanes [0,512) hold the pre-RoPE latent, [512,640) index K,
// [640,1152) reduction, [1152,1664) rotated KV. All units in FP32 words.
template<unsigned N>
KV_FN void rms(Scratch x, Scratch tmp, KV_GM const uint16_t* weight, float eps) {
    KV_FOR(i, N) tmp[i] = x[i] * x[i];
    KV_SYNC();
    for (unsigned step = N / 2; step; step /= 2) {
        KV_FOR(i, step) tmp[i] += tmp[i + step];
        KV_SYNC();
    }
    KV_FOR(i, N) x[i] = rounded((x[i] / sqrtf(tmp[0] / N + eps)) * bf16(weight[i]));
    KV_SYNC();
}

KV_FN void store_c2_mxfp4(Scratch src, KV_GM uint8_t* dst) {
    KV_FOR(g, 32) {
        float peak = 0;
        for (unsigned j = 0; j < 16; ++j) {
            float x = absolute(src[g*16+j]);
            if (x > peak) peak = x;
        }
        unsigned scale = fp8(peak / 6.f);
        if (!scale) scale = 1;
        dst[256+g] = uint8_t(scale);
        for (unsigned j = 0; j < 16; j += 2) {
            unsigned d = 16*g+j;
            unsigned lo = fp4(src[d] / unpack8(scale));
            unsigned hi = fp4(src[d+1] / unpack8(scale));
            dst[d/2] = uint8_t(lo | (hi << 4));
        }
    }
}

// vllm-ascend quantize_mxfp4_indexer._fp4_e2m1_code breaks ties toward
// the lower magnitude and tests value<0. Long KV uses a different rule.
KV_FN unsigned index_code(float x) {
    float a=absolute(x);
    unsigned n=unsigned(a>.25f)+unsigned(a>.75f)+unsigned(a>1.25f)+unsigned(a>1.75f)
             + unsigned(a>2.5f)+unsigned(a>3.5f)+unsigned(a>5.f);
    return n | (unsigned(x<0.f)<<3);
}
// L2 Q-B returns [64, 32768+4096]. Leave the 64 attention heads in place.
// Each active lane packs one index head's 32-channel group, using its own
// RoPE tail. Scales are interleaved by pair as required by paged MQA.
KV_FN void pack_query(Table t, unsigned b, KV_GM const float* gain,
                         KV_GM const uint16_t* q, KV_GM const float* rotations,
                         KV_GM const int32_t* positions, unsigned sf_slot=QSF) {
    KV_FOR(h,32) {
        // BF16 weights_proj then width^-0.5 * heads^-0.5 = 1/64.
        ptr<uint16_t>(t,WEIGHT)[b*32+h]=round_bf(rounded(gain[h])*(1.f/64));
    }
    auto* rope = rotations+uint64_t(positions[b])*64;
    KV_FOR(i,128) {
        unsigned h=i/4, g=i%4, row=b*32+h;
        auto* raw=q+uint64_t(b)*36864+32768+h*128;
        // Recompute the rotation in pass two. Avoid dynamic per-thread
        // arrays that can spill to a VF stack over the manually assigned UB.
        float peak=6.f * 0x1p-126f;
        for (unsigned j=0;j<32;++j) {
            unsigned d=g*32+j;
            float a=bf16(raw[d]);
            float v=d<64 ? a : rotate(a,bf16(raw[d^1]),d,rope);
            if (absolute(v)>peak) peak=absolute(v);
        }
        unsigned e=ue8(peak/6.f);
        // Dense MQA consumes column scale pairs. Sparse FIRST/REUSE
        // consumes row pairs directly, avoiding a second GM/VF pass.
        unsigned off=sf_slot==QSF ? ((g/2)*2048+row)*2+g%2 : row*4+g;
        ptr<uint8_t>(t,sf_slot)[off]=uint8_t(e);
        for (unsigned j=0;j<32;j+=2) {
            unsigned d=g*32+j;
            float a=bf16(raw[d]), c=bf16(raw[d+1]);
            unsigned lo=index_code((d<64 ? a : rotate(a,c,d,rope))/power(e));
            unsigned hi=index_code((d<64 ? c : rotate(c,a,d+1,rope))/power(e));
            ptr<uint8_t>(t,Q)[row*64+g*16+j/2]=uint8_t(lo | (hi<<4));
        }
    }
}

KV_FN void pack_index(Table t, unsigned b, KV_GM const float* projected,
                         KV_GM const uint16_t* q, KV_GM const float* rotations,
                         KV_GM const int32_t* positions) {
    pack_query(t,b,projected+uint64_t(b)*1056+1024,q,rotations,positions);
}
KV_FN void store_index(Scratch src, KV_GM uint8_t* page, unsigned row) {
    // DeepGEMM paged layout without the optional Ascend shuffle.
    // 64 x 64 data bytes followed by a separate 64 x 4 scale plane.
    KV_FOR(g, 4) {
        float peak = 6.f * 0x1p-126f;
        for (unsigned j = 0; j < 32; ++j) {
            float x = absolute(src[g*32+j]);
            if (x > peak) peak = x;
        }
        unsigned e = ue8(peak / 6.f);
        page[4096+row*4+g] = uint8_t(e);
        for (unsigned j = 0; j < 32; j += 2) {
            unsigned d = 32*g+j;
            page[row*64+d/2] = uint8_t(index_code(src[d]/power(e)) | (index_code(src[d+1]/power(e)) << 4));
        }
    }
}

KV_FN void store_window_fp8(Table t, unsigned b, unsigned layer, unsigned pitch) {
    const unsigned r = b + 64 * layer;
    auto* src = ptr<uint16_t>(t, WINDOW) + r * 512;
    const unsigned id = ptr<unsigned>(t, SWA_IDX)[r];
    auto* dst = ptr<uint8_t>(t, SWA) + uint64_t(id / 128) * pitch + (id % 128) * 528;
    KV_FOR(g, 16) {
        float peak = 0;
        for (unsigned j = 0; j < 32; ++j) {
            float x = absolute(bf16(src[32*g+j]));
            if (x > peak) peak = x;
        }
        float scale = peak / 448.f;
        unsigned e = ue8(scale < 1.e-4f ? 1.e-4f : scale);
        dst[512+g] = uint8_t(e);
        for (unsigned j = 0; j < 32; ++j)
            dst[32*g+j] = uint8_t(fp8(bf16(src[32*g+j])/power(e)));
    }
}

KV_FN void publish_latent(Table t,unsigned b,unsigned pages,unsigned pitch,unsigned ipitch,
                           float eps,Scratch tmp) {
    rms<512>(tmp, tmp+640, ptr<uint16_t>(t,NORM), eps);
    auto* rope = ptr<float>(t,ROPE) + b*64;
    KV_FOR(i, 128) {
        auto* w = ptr<uint16_t>(t, WK) + i*512;
        float sum = 0;
        for (unsigned j=0; j<512; ++j) sum += bf16(w[j])*tmp[j];
        tmp[512+i] = rounded(sum);
    }
    KV_SYNC();
    rms<128>(tmp+512, tmp+640, ptr<uint16_t>(t,KNORM), eps);
    KV_FOR(i, 512) tmp[1152+i] = i<448 ? tmp[i] : rotate(tmp[i],tmp[i^1],i,rope);
    KV_FOR(i, 128) tmp[640+i] = i<64 ? tmp[512+i] : rotate(tmp[512+i],tmp[512+(i^1)],i,rope);
    KV_SYNC();
    unsigned id = physical(t,b,pages,ptr<unsigned>(t,LENGTH)[b]-1);
    store_c2_mxfp4(tmp+1152, ptr<uint8_t>(t,LONG_KV)+addr(id,pitch));
    store_index(tmp+640,ptr<uint8_t>(t,INDEX_K)+uint64_t(id/64)*ipitch,id%64);
}

KV_FN void produce_row(Table t, unsigned b, unsigned pages, unsigned pitch, unsigned ipitch,
                   unsigned wpitch, float eps, Scratch tmp, KV_GM const float* curr) {
    if (wpitch) store_window_fp8(t, b, 0, wpitch);
    unsigned append = ptr<unsigned>(t, APPEND)[b];
    unsigned n = ptr<unsigned>(t,LENGTH)[b];
    unsigned slot = (2*n - append) & 31;
    auto* ring = ptr<float>(t, RING) + (b*32 + (slot & ~1u))*1024;

    // One decode token per request. A completed pair reads its predecessor;
    // an even position becomes the predecessor for the next invocation.
    KV_FOR(i, 1024) ring[append*1024+i] = curr[i];
    if (!append) return;
    KV_FOR(i, 512) {
        float a = ring[512+i], c = curr[512+i], m = a > c ? a : c;
        float p = expf(a-m), q = expf(c-m);
        tmp[i] = rounded(ring[i]*(p/(p+q)) + curr[i]*(q/(p+q)));
    }
    KV_SYNC();
    publish_latent(t,b,pages,pitch,ipitch,eps,tmp);
}

KV_VF void prepare_index(Table t, unsigned b, KV_GM const float* projected,
                         KV_GM const uint16_t* q, KV_GM const float* rotations,
                         KV_GM const int32_t* positions) {
    KV_FOR(i,1024) ptr<float>(t,PROJ)[b*1024+i]=projected[b*1056+i];
    pack_index(t,b,projected,q,rotations,positions);
}
KV_VF void produce(Table t, unsigned b, unsigned pages, unsigned pitch, unsigned ipitch,
                   unsigned wpitch, float eps, Scratch tmp) {
    produce_row(t,b,pages,pitch,ipitch,wpitch,eps,tmp,ptr<float>(t,PROJ)+b*1024);
}
// Independent reads of the projection. No GM copy or producer/consumer
// fence between the two phases. Only this AIV writes its ring and query.
KV_VF void publish_row(Table t,unsigned b,unsigned pages,unsigned pitch,unsigned ipitch,
                       float eps,Scratch tmp,KV_GM const float* projected,
                       KV_GM const uint16_t* q,KV_GM const float* rotations,
                       KV_GM const int32_t* positions) {
    pack_index(t,b,projected,q,rotations,positions);
    produce_row(t,b,pages,pitch,ipitch,0,eps,tmp,projected+b*1056);
}

// Descending BF16 score, then increasing logical row. +0 and -0 tie.
// Keep only 512 winners between chunks. No padding sentinel can outrank a
// valid finite score. The sort carries full 32-bit IDs even beyond 64K rows.
KV_FN unsigned order_key(uint16_t s) {
    if ((s & 0x7fffu) == 0) s = 0;
    return s & 0x8000u ? (s ^ 0xffffu) : (s ^ 0x8000u);
}
KV_FN void exchange(KV_UB uint32_t* key, KV_UB uint32_t* ids, unsigned a, unsigned b, bool desc) {
    bool first = key[a] > key[b] || (key[a] == key[b] && ids[a] < ids[b]);
    if (first != desc) {
        auto k = key[a], v = ids[a];
        key[a] = key[b]; ids[a] = ids[b]; key[b] = k; ids[b] = v;
    }
}
KV_FN void read_row(Table t, unsigned b, unsigned pitch, int id, unsigned tap) {
    KV_FOR(d, 512) {
        float value = 0;
        if (id >= 0) {
            auto* p = ptr<uint8_t>(t,LONG_KV)+addr(unsigned(id),pitch);
            value = unpack4(p[d/2] >> ((d&1)*4)) * unpack8(p[256+d/16]);
        }
        ptr<uint16_t>(t,tap)[b*512+d] = round_bf(value);
    }
}

KV_FN void select_impl(Table t, unsigned b, unsigned pages, unsigned pitch,
                       unsigned stride, KV_UB uint32_t* key,bool diagnostic,
                       KV_GM const int* blocks=nullptr,unsigned valid=0) {
    auto* ids = key+1024;
    auto* logit = ptr<uint16_t>(t,LOGITS) + uint64_t(b)*stride;
    unsigned n = ptr<unsigned>(t,LENGTH)[b];
    unsigned visible=n;
    if (blocks) n=valid;
    KV_FOR(i,1) ptr<int>(t,USED)[b]=int(n<512 ? n : 512);
    KV_FOR(i,512) { key[i] = 0; ids[i] = ~0u; }
    KV_SYNC();
    for (unsigned base=0; base<n; base+=512) {
        // Sort the new run ascending, compare against the descending winners,
        // then merge just the surviving half of the bitonic sequence.
        KV_FOR(i,512) {
            unsigned j = base+i;
            key[512+i] = j<n ? order_key(logit[j]) : 0;
            ids[512+i] = j<n ? (blocks ? unsigned(blocks[j/8])*8+j%8 : j) : ~0u;
        }
        KV_SYNC();
        for (unsigned w=2; w<=512; w*=2) {
            for (unsigned gap=w/2; gap; gap/=2) {
                KV_FOR(i,256) {
                    unsigned a = i + (i & ~(gap-1));
                    exchange(key,ids,512+a,512+a+gap,(a&w)!=0);
                }
                KV_SYNC();
            }
        }
        for (unsigned gap=512; gap; gap/=2) {
            KV_FOR(i,512) {
                unsigned a = i + (i & ~(gap-1));
                if (a<512) exchange(key,ids,a,a+gap,true);
            }
            KV_SYNC();
        }
    }
    KV_FOR(i,512) {
        ptr<int>(t,IDS)[b*512+i] = int(ids[i]);
        ptr<int>(t,MAPPED)[b*512+i] = ids[i]<visible ? int(physical(t,b,pages,ids[i])) : -1;
    }
    if (diagnostic) read_row(t,b,pitch,n ? int(physical(t,b,pages,ids[0])) : -1,KV2);
}
KV_VF void select_rows(Table t,unsigned b,unsigned pages,unsigned pitch,unsigned stride,KV_UB uint32_t* key) {
    select_impl(t,b,pages,pitch,stride,key,true);
}
KV_VF void select_lean(Table t,unsigned b,unsigned pages,unsigned pitch,unsigned stride,KV_UB uint32_t* key) {
    select_impl(t,b,pages,pitch,stride,key,false);
}

KV_VF void consume(Table t, unsigned b, unsigned pages, unsigned pitch, unsigned wpitch) {
    // Consumer reloads the published selection from GM after the grid fence.
    if (wpitch) store_window_fp8(t,b,1,wpitch);
    unsigned n = ptr<unsigned>(t,LENGTH)[b];
    KV_FOR(i,512) {
        int id = ptr<int>(t,MAPPED)[b*512+i];
        int logical = ptr<int>(t,IDS)[b*512+i];
        bool ok = logical == -1 ? id == -1 :
            (unsigned(logical) < n && physical(t,b,pages,unsigned(logical)) == unsigned(id));
        ptr<int>(t,READ_IDS)[b*512+i] = ok ? logical : -2;
    }
    int row = ptr<int>(t,MAPPED)[b*512];
    read_row(t,b,pitch,unsigned(row)<64*64*pages ? row : -1,KV3);
}

KV_VF void read_windows(Table t, unsigned b, unsigned wpitch) {
    for (unsigned l=0; l<2; ++l) {
        unsigned id = ptr<unsigned>(t,SWA_IDX)[l*64+b];
        auto* row = ptr<uint8_t>(t,SWA) + uint64_t(id/128)*wpitch + (id%128)*528;
        KV_FOR(i,512) ptr<uint16_t>(t,l ? WIN3 : WIN2)[b*512+i] =
            round_bf(unpack8(row[i])*power(row[512+i/32]));
    }
}
#include "online.inc"
#if defined(MEGA_BACKBONE) || defined(MEGA_KV_HOST)
#include "backbone.inc"
#endif
} // namespace mega::v41::kv
#undef KV_FN
#undef KV_VF
#undef KV_GM
#undef KV_UB
#undef KV_FOR
#undef KV_SYNC
