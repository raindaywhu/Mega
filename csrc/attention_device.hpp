#pragma once
// Shared by the standalone R28 launcher and persistent target programs.
// This header contains device functions only, no host launcher or global kernel.
// A5 / dav-3510. One mixed launch, one 1C2V team per (token, 8/16/32/64 paged query heads).
// Input is a sequence of pairs of selected BF16 shared-KV tiles. See docs/design.md.
#include <cstdint>
#ifdef MEGA_HOST_TEST
#include "host_isa.hpp"
#else
#include "acl/acl.h"
#include "c_api/asc_simd.h"
#endif

namespace mega {
constexpr unsigned H = 8, D = 512, N = 128, K = 128;
constexpr unsigned MAXR = 32; // largest paged tile: 32 query heads share one KV
constexpr unsigned Q_BYTES = MAXR * D * 2, PROB_BYTES = MAXR * N * 2, KV_BYTES = N * D * 2;
constexpr unsigned SCORE = 1, PROB = 2, PRODUCT = 3, FREE = 4, POST = 5, JOIN = 6;
constexpr unsigned BANK = 16;
constexpr unsigned VEC = 64, STAT = 16;
constexpr unsigned STATE = H * (D + STAT); // FP32 elements, numerator then (max,sum)
constexpr float FLOOR = -1.e30f;
// Byte offsets. Pre-gathered control uses at most 288 KiB of L1, 72 KiB per UB. No overlap between live tiles.
constexpr unsigned L1P = Q_BYTES, L1KV = 49152;
constexpr unsigned U_SCORE = 0, U_P = 4096, U_VALID = 8192, U_SINK = 8704;
constexpr unsigned U_STATS = 9216, U_PV = 12288, U_ACC = 32768, U_OTHER = 51200;
static_assert(L1P + 2 * PROB_BYTES <= L1KV && L1KV + 2 * KV_BYTES <= 512 * 1024);
static_assert(U_ACC + 4 * STATE <= U_OTHER && U_OTHER + 4 * STATE <= 96 * 1024);

// 'space' is used only by the functional host harness. Device addresses are
// byte offsets in separate hardware memory spaces.
#ifdef MEGA_HOST_TEST
#define BUF(space, type, off) host::buf<type>(#space, (off))
#else
#define BUF(space, type, off) ((space type*)asc_get_phy_buf_addr(off))
#endif
#define FENCE(from, to) do { asc_sync_notify(from, to, EVENT_ID0); asc_sync_wait(from, to, EVENT_ID0); } while (0)

__aicore__ inline void load_nz(__cbuf__ bfloat16_t* dst, __gm__ bfloat16_t* src,
                               unsigned rows, unsigned pitch) {
    asc_set_gm2l1_nz_para((static_cast<uint64_t>(pitch) << 32) | 0x10001ULL);
    asc_copy_gm2l1_nd2nz(dst, src, D * sizeof(bfloat16_t),
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, rows, D, 0, false);
}

// AIC writes just the chosen AIV. That lane observes the local event id;
// on the AIC side ids 16..31 designate the second lane.
template<unsigned Lane, unsigned Rows>
__aicore__ inline void send_fp32(__cc__ float* acc, unsigned dst, unsigned stride) {
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub(BUF(__ubuf__, float, dst), acc, N, Rows, stride, Rows < 16 ? 16 : Rows, Lane,
                    asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE,
                    asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
}

// A and B have room for two independent MTE1 transfers. Only wait
// before overwriting a slot, then drain the last MMAD before leaving.
template<bool Ping>
__aicore__ inline void before_load(unsigned j) {
    if constexpr (Ping) {
        if (j==2) asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
        if (j==3) asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
}
template<bool Ping>
__aicore__ inline void after_mmad(unsigned j) {
    if constexpr (Ping) {
        if (j==0) asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
        if (j==1) asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID1);
        if (j==3) FENCE(PIPE_M, PIPE_MTE1);
    } else {
        FENCE(PIPE_M, PIPE_MTE1);
    }
}

template<unsigned Lane, unsigned Slot = Lane, unsigned Signal = SCORE + Lane * BANK, unsigned Rows = H, bool Ping=false, unsigned QBase=0>
__aicore__ inline void qk_math(__cbuf__ bfloat16_t* kv, unsigned target) {
    constexpr unsigned M = Rows < 16 ? 16 : Rows; // L0 rows: one or two M fractals
    constexpr unsigned A_BYTES = M * K * 2, C_BYTES = M * N * 4;
    auto* q = BUF(__cbuf__, bfloat16_t, QBase);
    auto* c = BUF(__cc__, float, Slot * C_BYTES);
    for (unsigned j = 0; j < D / K; ++j) {
        before_load<Ping>(j);
        const unsigned side=Ping ? j%2 : 0;
        auto* a = BUF(__ca__, bfloat16_t, side*A_BYTES);
        auto* b = BUF(__cb__, bfloat16_t, side*32768);
        asc_copy_l12l0a(a, q, 0, j * 8, M / 16, 8, M / 16, M / 16);
        asc_copy_l12l0b(b, kv, 0, j * 8, 8, 8, 8, 8);
        FENCE(PIPE_MTE1, PIPE_M);
        asc_mmad(c, a, b, M, K, N, j == 3 ? asc_unit_flag_mode::ENABLE_UPDATE :
                 asc_unit_flag_mode::ENABLE_KEEP, false, false, j == 0);
        after_mmad<Ping>(j);
    }
    send_fp32<Lane,Rows>(c, target, N);
    asc_sync_intra_arrive(PIPE_FIX, Signal);
}

template<unsigned Lane>
__aicore__ inline void qk(__gm__ bfloat16_t* bank) {
    auto* kv = BUF(__cbuf__, bfloat16_t, L1KV + Lane * KV_BYTES);
    load_nz(kv, bank, N, N);
    FENCE(PIPE_MTE2, PIPE_MTE1);
    qk_math<Lane>(kv, U_SCORE);
}

template<unsigned Lane, unsigned Slot = Lane, unsigned Wait = PROB + Lane * BANK,
         unsigned Signal = PRODUCT + Lane * BANK, unsigned Rows = H, bool Ping=false>
__aicore__ inline void pv_math(__cbuf__ bfloat16_t* kv, unsigned target) {
    constexpr unsigned M = Rows < 16 ? 16 : Rows;
    constexpr unsigned C_BYTES = M * N * 4;
    auto* p = BUF(__cbuf__, bfloat16_t, L1P + Slot * PROB_BYTES);
    auto* a = BUF(__ca__, bfloat16_t, 0);
    asc_sync_intra_wait(PIPE_MTE1, Wait);
    asc_copy_l12l0a(a, p, 0, 0, M / 16, 8, M / 16, M / 16);
    for (unsigned j = 0; j < D / N; ++j) {
        auto* c = BUF(__cc__, float, (2 + 4 * Slot + j) * C_BYTES);
        before_load<Ping>(j);
        auto* b = BUF(__cb__, bfloat16_t, Ping ? (j%2)*32768 : 0);
        asc_copy_l12l0b_transpose(b, kv, 0, j * 8, 8, 8, 8, 8);
        FENCE(PIPE_MTE1, PIPE_M);
        asc_mmad(c, a, b, M, N, N, asc_unit_flag_mode::ENABLE_UPDATE, false, false, true);
        after_mmad<Ping>(j);
        send_fp32<Lane,Rows>(c, target + j * N * sizeof(float), D);
    }
    asc_sync_intra_arrive(PIPE_FIX, Signal);
}

template<unsigned Lane>
__aicore__ inline void pv() {
    pv_math<Lane>(BUF(__cbuf__, bfloat16_t, L1KV + Lane * KV_BYTES), U_PV);
}

// The two schedules differ only in issue order. No polling of a global task queue.
template<bool Overlap>
__aicore__ inline void cube(__gm__ bfloat16_t* query, __gm__ bfloat16_t* kv, unsigned rounds) {
    load_nz(BUF(__cbuf__, bfloat16_t, 0), query, H, 16);
    for (unsigned r = 0; r < rounds; ++r) {
        auto* pair = kv + r * 2 * N * D;
        qk<0>(pair);
        if constexpr (Overlap) {
            qk<1>(pair + N * D);
            pv<0>();
        } else {
            pv<0>();
            asc_sync_intra_wait(PIPE_S, FREE);
            FENCE(PIPE_S, PIPE_MTE2);
            qk<1>(pair + N * D);
        }
        pv<1>();
        if constexpr (Overlap) asc_sync_intra_wait(PIPE_S, FREE);
        asc_sync_intra_wait(PIPE_S, FREE + BANK);
        FENCE(PIPE_S, PIPE_MTE2);
    }
    // Relay after V1's final MTE3 transfer. No dependence between different teams.
    asc_sync_intra_wait(PIPE_S, POST + BANK);
    asc_sync_intra_arrive(PIPE_S, JOIN);
}

template<unsigned Rows=H>
__simd_vf__ inline void probabilities(__ubuf__ float* score, __ubuf__ float* valid,
                                     __ubuf__ bfloat16_t* prob, __ubuf__ float* stats, float scale) {
    vector_bool all = asc_create_mask_b32(PAT_ALL), eight = asc_create_mask_b32(PAT_VL8);
    vector_float zero = asc_duplicate_scalar(0.f, all), floor_v = asc_duplicate_scalar(FLOOR, all);
    vector_float factor = asc_duplicate_scalar(scale, all);
    vector_bool lo = asc_lt(zero, asc_loadalign(valid), all);
    vector_bool hi = asc_lt(zero, asc_loadalign(valid + VEC), all);
    for (uint16_t h = 0; h < Rows; ++h) {
        vector_float x = asc_select(asc_mul(asc_loadalign(score + h*N), factor, all), floor_v, lo);
        vector_float y = asc_select(asc_mul(asc_loadalign(score + h*N + VEC), factor, all), floor_v, hi);
        vector_float peak = asc_duplicate(asc_reduce_max(asc_max(x, y, all), all), all);
        // Keep invalid positions zero even if the entire tile was masked.
        vector_float u = asc_select(asc_exp(asc_sub(x, peak, all), all), zero, lo);
        vector_float v = asc_select(asc_exp(asc_sub(y, peak, all), all), zero, hi);
        vector_float mass = asc_duplicate(asc_reduce_sum(asc_add(u, v, all), all), all);
        asc_storealign(stats + h*STAT, peak, eight);
        asc_storealign(stats + h*STAT + 8, mass, eight);
        vector_bfloat16_t p0 = asc_float2bfloat16_rn(u, all, ASC_POSITION_EVEN);
        vector_bfloat16_t p1 = asc_float2bfloat16_rn(v, all, ASC_POSITION_EVEN);
        asc_storealign_pack((__ubuf__ uint32_t*)(prob + h*N), reinterpret_cast<vector_uint32_t&>(p0), all);
        asc_storealign_pack((__ubuf__ uint32_t*)(prob + h*N + VEC), reinterpret_cast<vector_uint32_t&>(p1), all);
    }
}

template<bool First, bool Final, unsigned Rows=H>
__simd_vf__ inline void merge(__ubuf__ float* dst, __ubuf__ float* value,
                              __ubuf__ float* stats, __ubuf__ float* sinks) {
    vector_bool all = asc_create_mask_b32(PAT_ALL), eight = asc_create_mask_b32(PAT_VL8);
    for (uint16_t h = 0; h < Rows; ++h) {
        auto* old = dst + Rows*D + h*STAT;
        vector_float m = asc_loadalign_brc_elem(stats + h*STAT);
        vector_float z = asc_loadalign_brc_elem(stats + h*STAT + 8);
        vector_float a = asc_duplicate_scalar(0.f, all), b = asc_duplicate_scalar(1.f, all);
        if constexpr (!First) {
            vector_float prev = asc_loadalign_brc_elem(old);
            vector_float high = asc_max(prev, m, all);
            vector_float sink = asc_duplicate_scalar(FLOOR, all);
            if constexpr (Final) {
                sink = asc_loadalign_brc_elem(sinks + h);
                high = asc_max(high, sink, all);
            }
            a = asc_exp(asc_sub(prev, high, all), all);
            b = asc_exp(asc_sub(m, high, all), all);
            z = asc_add(asc_mul(a, asc_loadalign_brc_elem(old + 8), all), asc_mul(b, z, all), all);
            if constexpr (Final) {
                z = asc_add(z, asc_exp(asc_sub(sink, high, all), all), all);
                a = asc_div(a, z, all);
                b = asc_div(b, z, all);
            }
            m = high;
        }
        for (uint16_t col = 0; col < D; col += VEC) {
            unsigned off = h*D + col;
            vector_float x = asc_loadalign(value + off);
            if constexpr (!First)
                x = asc_add(asc_mul(a, asc_loadalign(dst + off), all), asc_mul(b, x, all), all);
            asc_storealign(dst + off, x, all);
        }
        if constexpr (!Final) {
            asc_storealign(old, m, eight);
            asc_storealign(old + 8, z, eight);
        }
    }
}

__aicore__ inline void vector_role(__gm__ float* valid, __gm__ float* sink, __gm__ float* partial,
                                    __gm__ float* output, unsigned rounds, float scale) {
    const unsigned lane = static_cast<unsigned>(asc_get_sub_block_id());
    auto* prob = BUF(__ubuf__, bfloat16_t, U_P);
    auto* stats = BUF(__ubuf__, float, U_STATS);
    auto* pv_out = BUF(__ubuf__, float, U_PV);
    auto* state = BUF(__ubuf__, float, U_ACC);
    auto* mask = BUF(__ubuf__, float, U_VALID);
    auto* bias = BUF(__ubuf__, float, U_SINK);
    if (!lane) asc_copy_gm2ub_align(bias, sink, H * sizeof(float));
    for (unsigned r = 0; r < rounds; ++r) {
        asc_copy_gm2ub_align(mask, valid + (2*r + lane)*N, N * sizeof(float));
        FENCE(PIPE_MTE2, PIPE_V);
        asc_sync_intra_wait(PIPE_V, SCORE);
        probabilities(BUF(__ubuf__, float, U_SCORE), mask, prob, stats, scale);
        FENCE(PIPE_V, PIPE_MTE3);
        // Scatter eight BF16 16-element strips per head into L1 NZ with M pitch 16.
        for (unsigned h = 0; h < H; ++h) {
            asc_copy_ub2l1(BUF(__cbuf__, void, L1P + lane * PROB_BYTES + h*32),
                           prob + h*N, 8, 1, 0, 15);
        }
        asc_sync_intra_arrive(PIPE_MTE3, PROB);
        asc_sync_intra_wait(PIPE_V, PRODUCT);
        if (!r) merge<true, false>(state, pv_out, stats, bias);
        else merge<false, false>(state, pv_out, stats, bias);
        FENCE(PIPE_V, PIPE_MTE3);
        asc_sync_intra_arrive(PIPE_MTE3, FREE);
        FENCE(PIPE_V, PIPE_MTE2);
    }
    if (lane) {
        FENCE(PIPE_V, PIPE_MTE3);
        asc_copy_ub2gm_align(partial, state, STATE * sizeof(float));
        asc_sync_intra_arrive(PIPE_MTE3, POST);
    } else {
        auto* other = BUF(__ubuf__, float, U_OTHER);
        asc_sync_intra_wait(PIPE_MTE2, JOIN);
        asc_copy_gm2ub_align(other, partial, STATE * sizeof(float));
        FENCE(PIPE_MTE2, PIPE_V);
        merge<false, true>(state, other, other + H*D, bias);
        FENCE(PIPE_V, PIPE_MTE3);
        asc_copy_ub2gm_align(output, state, H*D*sizeof(float));
    }
}

#include "paged.hpp"
#undef BUF
#undef FENCE
} // namespace mega
