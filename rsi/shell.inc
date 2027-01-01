// P0a. Debug-only 1C2V handoff, one rank. No cross-block dependencies.
#ifdef MEGA_HOST_TEST
#include "tests/host/runner.cpp"
#else
#include <cstdint>
#include "acl/acl.h"
#include "c_api/asc_simd.h"
#endif

namespace rsi {
#ifdef MEGA_HOST_TEST
inline thread_local unsigned phase = 0;
#endif
__aicore__ inline void meet() {
    asc_sync_pipe(PIPE_ALL);
    if ASC_IS_AIC {
        asc_sync_intra_wait(PIPE_S, 14);
        asc_sync_intra_wait(PIPE_S, 30);
        asc_sync_intra_arrive(PIPE_S, 15);
        asc_sync_intra_arrive(PIPE_S, 31);
    } else {
        asc_sync_intra_arrive(PIPE_S, 14);
        asc_sync_intra_wait(PIPE_S, 15);
    }
#ifdef MEGA_HOST_TEST
    ++phase;
#endif
}

__aicore__ inline void put(__gm__ volatile int32_t* out, unsigned layer,
                          unsigned role, unsigned row, int32_t value) {
#ifdef MEGA_HOST_TEST
    host::check(layer<40 && row<64 && role==host::role && phase==3*layer+role);
    host::check(row%block_num==block_idx);
    host::check(out[(layer*3+role)*64+row]==-777);
#endif
    out[(layer*3+role)*64+row] = value;
}

__global__ __mix__(1,2) __schedmode__(1) void p0_kernel(
        __gm__ volatile int32_t* in, __gm__ volatile int32_t* meta,
        __gm__ volatile int32_t* out, unsigned active, int32_t delta) {
    asc_init();
    const unsigned block = static_cast<unsigned>(block_idx);
    const unsigned grid = static_cast<unsigned>(block_num);
    unsigned role = 0;
    if ASC_IS_AIV { role = 1u + asc_get_sub_block_id(); }
#ifdef MEGA_HOST_TEST
    phase = 0;
#endif
#include "candidate.inc"
#ifdef MEGA_HOST_TEST
    host::check(phase == 120);
#endif
}
}
#ifdef MEGA_HOST_TEST
extern "C" int p0(int32_t* in, int32_t* meta, int32_t* out, unsigned active,
                  int32_t delta, unsigned grid, void*) {
    return run_blocks(grid, [&]{ rsi::p0_kernel(in,meta,out,active,delta); });
}
#else
extern "C" int p0(int32_t* in, int32_t* meta, int32_t* out, unsigned active,
                  int32_t delta, unsigned grid, aclrtStream stream) {
    rsi::p0_kernel<<<grid,0,stream>>>(in,meta,out,active,delta);
    return 0;
}
#endif
