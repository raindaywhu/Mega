#pragma once
#include <deep_gemm/ascend/sync.hpp>

namespace mega::v41 {
// These waits belong to the exact B64 specializations below. A grid join
// orders execution, but does not consume any outstanding free-buffer events.
// Recheck the counts when updating either DeepGEMM source fingerprint.
__aicore__ inline void retire_hc_b64() {
    // M=16, 8 rows/subblock, one VF block. The L1 residual and X rings
    // are seeded by Cube (1 + 4). The UB ring is seeded by each Vector (2).
    // Prenorm and the epilogue already retire their own events.
    if ASCEND_IS_AIC {
        deep_gemm::wait_intra_blocks<PIPE_FIX,2,5>(0);
        deep_gemm::wait_intra_blocks<PIPE_FIX,2,5>(1);
    } else {
        deep_gemm::wait_intra_blocks<PIPE_MTE3,5,0>(asc_get_sub_block_id());
    }
}

__aicore__ inline void retire_gate_b64() {
    // All teams seed both rings, including teams without a GEMM tile.
    // The AIVs return slot 0 at wave end. Slot 1 was seeded but never used.
    if ASCEND_IS_AIC {
        deep_gemm::wait_flags<PIPE_MTE1,PIPE_MTE2,2>();
        deep_gemm::wait_flags<PIPE_M,PIPE_MTE1,2>();
        deep_gemm::wait_intra_blocks<PIPE_FIX,2>(0);
        deep_gemm::wait_intra_blocks<PIPE_FIX,2>(1);
    }
}

// Non-LL native A4 MTE. The standalone POD global entry retires peer
// traffic and output DMA but seeds private free slots for the kernel lifetime.
// AIV0 owns the first SwiGLU half, AIV1 the second half and Linear2.
// Even a zero-row or zero-expert team seeded the same empty rings.
template<bool WithRms>
__aicore__ inline void retire_pod_b64() {
    using namespace deep_gemm;
    if ASCEND_IS_AIC {
        wait_flags<PIPE_M,PIPE_MTE1,2>();
        wait_flags<PIPE_MTE1,PIPE_MTE2,7>(); // 3 activation + 4 scale
        wait_intra_blocks<PIPE_FIX,1,0>(0);
        wait_intra_blocks<PIPE_FIX,3,1>(1);
    } else {
        wait_flags<PIPE_V,PIPE_MTE2,1>(); // topk
        if (asc_get_sub_block_id()==1)
            wait_flags<PIPE_MTE3,PIPE_MTE2,3>(); // pull
        if constexpr (WithRms) {
            wait_flags<PIPE_V,PIPE_MTE2,2,5>();
            wait_flags<PIPE_MTE3,PIPE_V,1,5>();
        } else {
            wait_flags<PIPE_MTE3,PIPE_MTE2,2,5>();
        }
    }
}
} // namespace mega::v41
