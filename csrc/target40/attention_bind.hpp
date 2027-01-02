#pragma once
#include "host_gm.hpp"
namespace mega::v41 {
inline bool valid_attention(void** t, unsigned count, uint64_t* mirror, unsigned pages,
                            unsigned pitch, unsigned ipitch, unsigned wpitch, unsigned stride,
                            void** z, unsigned nz) {
    if (!t || !mirror || count != kv::COUNT || !z || nz != 30 || !pages || pages > 8192 ||
        stride < pages*64 || stride%256 || pitch < 64*288 || ipitch < 64*68 ||
        wpitch < 128*528 || (pitch|ipitch|wpitch)%32) return false;
    for (unsigned i=0; i<count; ++i)
        if (!t[i] || reinterpret_cast<uintptr_t>(t[i])%32) return false;
    for (unsigned i=0; i<nz; ++i)
        if (!z[i] || reinterpret_cast<uintptr_t>(z[i])%32) return false;
    return true;
}
inline AttentionPair bind_attention(void** t, uint64_t* mirror, unsigned pages,
                                    unsigned pitch, unsigned ipitch, unsigned wpitch,
                                    unsigned stride, void** z, aclrtStream stream) {
    // z follows mega/target40/attention.py. Every layer has private weights
    // and output taps. Only dead temporaries are overwritten.
    using BF16K = deep_gemm::gm_ptr<bfloat16_t, deep_gemm::Major::K>;
    AttentionPair a{{},{},{},bind_score(t,pages,ipitch,stride),mirror,
        {host_gm<BF16K>(5120,reinterpret_cast<uintptr_t>(z[27])),
         host_gm<BF16K>(5120,reinterpret_cast<uintptr_t>(z[28])),
         host_gm<deep_gemm::gm_ptr<float>>(1056,reinterpret_cast<uintptr_t>(z[29]))}};
    void* edge[] = {z[11],t[kv::SWA],z[14],z[15],z[16],t[kv::LONG_KV],t[kv::MAPPED],z[12],z[13],
                    z[17],z[18],z[19],z[20],z[21],z[22],z[23],z[24],z[25],z[26],t[kv::USED]};
    bind_flash(edge,stream,a.p,a.aux,a.layers[0].wo);
    a.p.num_blocks = 128;
    a.p.extra_num_blocks = 64*pages;
    a.p.stride_kv_block = wpitch;
    a.p.stride_extra_kv_block = pitch;
    a.layers[1].wo = a.layers[0].wo;
    for (unsigned l=0;l<2;++l) {
        auto& q = a.layers[l].qkv;
        q.x = static_cast<fp8_e4m3*>(z[0]) + l*64*5120;
        q.x_sf = static_cast<int16_t*>(z[1]) + l*80*64;
        q.wa = static_cast<fp8_e4m3*>(z[2]) + l*1792*5120;
        q.wa_sf = static_cast<int16_t*>(z[3]) + l*80*1792;
        q.wb = static_cast<fp8_e4m3*>(z[4]) + l*36864*1280;
        q.wb_sf = static_cast<int16_t*>(z[5]) + l*20*36864;
        q.qw = static_cast<bf16*>(z[6]) + l*1280;
        q.kw = static_cast<bf16*>(z[7]) + l*512;
        q.qkv = static_cast<bf16*>(z[8]);
        q.qa = static_cast<fp8_e4m3*>(z[9]);
        q.qa_sf = static_cast<int16_t*>(z[10]);
        q.q = static_cast<bf16*>(z[11]);
        q.shape_m = q.x_sf_stride = 64;
        q.eps_hi = 1.e-6f;
        q.eps_lo = float(1.e-6 - double(q.eps_hi));
        q.positions = static_cast<int32_t*>(z[12]);
        q.cos_sin = static_cast<float*>(z[13]);
        q.slots = static_cast<int32_t*>(t[kv::SWA_IDX]) + l*64;
        q.cache = static_cast<uint8_t*>(t[kv::SWA]);
        q.num_slots = 128*128;
        q.cache_block_size = 128;
        q.cache_page_stride_bytes = wpitch;
        auto& wo = a.layers[l].wo;
        wo.wv = static_cast<fp8_e4m3*>(z[20]) + l*8*1024*4096;
        wo.wv_sf = static_cast<int16_t*>(z[21]) + l*8*64*1024;
        wo.o = static_cast<fp8_e4m3*>(z[22]) + l*5120*8192;
        wo.o_sf = static_cast<int16_t*>(z[23]) + l*128*5120;
        wo.y = static_cast<bf16*>(z[26]) + l*64*5120;
    }
    return a;
}
} // namespace mega::v41
