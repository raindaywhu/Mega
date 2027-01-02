// Unit test shim. Real DeepGEMM and FlashMLA host argument types are included
// by test_device.py. Device stages record their received descriptors only.
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>
#define __global__
#define __mix__(...)
#define __ubuf__
#define ASC_IS_AIV (true)
#define MEGA_KV_HOST
#include "target40/kv_core.hpp"
namespace AscendC { void InitSocState() {} }
int asc_get_block_idx() {return 0;}
int asc_get_sub_block_id() {return 0;}
struct dim3 {int x,y,z;};
int calls[20], total, joins;
#ifdef MEGA_TPOT41_B64
#include "tests/host/tpot41_numeric.hpp"
unsigned target_tails;
void check_tail(const uint64_t*,unsigned,uint16_t*,uint16_t*,float*,float*,float*,float*);
#endif
template<auto VF, class... Args> void asc_vf_call(dim3 grid, Args... args) {
    assert(grid.x==256);
    using namespace mega::v41;
#ifdef MEGA_TPOT41_B64
    if (numeric) {
        numeric_vf::dispatch<VF,&kv::backbone::lookup>(args...);
        numeric_vf::dispatch<VF,&kv::backbone::inject>(args...);
        numeric_vf::dispatch<VF,&kv::backbone::collapse>(args...);
    }
    if constexpr (std::is_same_v<decltype(VF),decltype(&kv::backbone::collapse)>)
        if constexpr (VF==&kv::backbone::collapse) check_tail(args...);
#endif
    if constexpr (std::is_same_v<decltype(VF),decltype(&kv::produce)>) calls[total++]=2;
    else if constexpr (std::is_same_v<decltype(VF),decltype(&kv::select_rows)>) calls[total++]=4;
    else if constexpr (std::is_same_v<decltype(VF),decltype(&kv::consume)>) calls[total++]=6;
    else if constexpr (std::is_same_v<decltype(VF),decltype(&kv::prepare_index)>) calls[total++]=9;
    else calls[total++]=7;
}
namespace mega::v41 {
using QKV=deep_gemm::experimental::QKVLoRAArgs;
void join_grid() { ++joins; }
void c2_b64(const C2Args& a) {
    assert(a.x.stride_outer==5120 && a.weight.stride_outer==5120 && a.projection.stride_outer==1056);
    calls[total++]=8;
}
template<bool, unsigned, bool> void index_score(const ScoreArgs& s){
    assert(s.queries==64 && s.table_stride==10 && s.page_bytes==4416 && s.logits.stride_outer==768);
    calls[total++]=3;
}
QKV q[2]; Wo w[2]; Flash::Params p[2];
int layer=0;
void qkv_index_b64(const QKV& a) { q[layer]=a; calls[total++]=10; }
void qkv_b64(const QKV& a) { q[layer]=a; calls[total++]=1; }
void flash_wo_b64(Flash::Params in, Flash::AuxParams, Wo wo) {
    joins+=2; p[layer]=in; w[layer++]=wo; calls[total++]=5;
}
}
