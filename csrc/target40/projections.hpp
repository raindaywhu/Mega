#pragma once
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>

namespace mega::v41 {
using QKV = deep_gemm::experimental::QKVLoRAArgs;

// For the upstream weights/scale convention (including Q-A norm *2).
// Preserve QA/SF for the index producer until its final read.
__aicore__ inline void qkv_b64(const QKV& args,__gm__ uint32_t* slots=nullptr,unsigned epoch=0) {
    deep_gemm::experimental::v41f_qkv_lora_kernel_stage<32768, 64, true>(args,slots,epoch);
}
// Full layer. The same Q-A result feeds the main and index Q-B weights.
__aicore__ inline void qkv_index_b64(const QKV& args,__gm__ uint32_t* slots=nullptr,unsigned epoch=0) {
    deep_gemm::experimental::v41f_qkv_lora_kernel_stage<36864, 64, true>(args,slots,epoch);
}
} // namespace mega::v41
