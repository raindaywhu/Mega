// Included in namespace mega. AIV1 specializes in moving pages, AIV0 owns the
// complete softmax state. Their independent programs share no UB or GM scratch.
// Two score buffers, two probability buffers, masks, sink, two stats,
// two PV buffers and one online state. UB offsets in bytes.
constexpr unsigned P_SCORE_BYTES = MAXR * N * 4;
constexpr unsigned P_PROB_BYTES = MAXR * N * 2;
constexpr unsigned P_STAT_BYTES = MAXR * STAT * 4;
constexpr unsigned DONE_PAIR = 7, FILLED = 8, RELEASED = 11;
constexpr unsigned DUAL_CHUNK_BYTES = MAXR * N * 4;
constexpr unsigned L1Q1 = L1KV + 3 * KV_BYTES;
static_assert(L1KV + 3*KV_BYTES <= 512*1024);
static_assert(L1Q1 + (64/2)*D*2 <= 512*1024);

// Rows=64 is two independent 32-row query halves sharing one KV tile and a
// single AIV0. The two halves keep separate states and stream PV in 16 KiB
// column chunks so both states fit in one UB.
template<unsigned Rows>
struct Layout {
    static constexpr bool Dual = Rows == 64;
    static constexpr unsigned G = Dual ? Rows / 2 : Rows;
    static constexpr unsigned Score = 0;
    static constexpr unsigned Prob = Score + 2 * P_SCORE_BYTES;
    static constexpr unsigned ProbSlot = Dual ? 0 : P_PROB_BYTES;
    static constexpr unsigned Mask = Prob + (Dual ? P_PROB_BYTES : 2 * P_PROB_BYTES);
    static constexpr unsigned Sink = Mask + 1024;
    static constexpr unsigned SinkBytes = Dual ? 2 * G * 4 : 128;
    static constexpr unsigned Stats = Sink + SinkBytes;
    static constexpr unsigned Result = Stats + 2 * P_STAT_BYTES;
    static constexpr unsigned ResultBytes = Dual ? 4 * DUAL_CHUNK_BYTES : 2 * MAXR * D * 4;
    static constexpr unsigned State = Result + ResultBytes;
    static constexpr unsigned StateBytes = G * (D + STAT) * 4;
    static constexpr unsigned Total = State + (Dual ? 2 : 1) * StateBytes;
    static_assert(Total <= 253952 && State % 32 == 0 && Result % 32 == 0);
};

// Each ready or release event has exactly one producer and one consumer.
// Keep event ids immediate even for the three-slot modulo ring.
template<bool Send, bool OnCube>
__aicore__ inline void ring_event(unsigned slot) {
    constexpr unsigned base = (OnCube ? BANK : 0) + (Send == OnCube ? RELEASED : FILLED);
    if constexpr (Send) {
        constexpr auto role_pipe = OnCube ? PIPE_FIX : PIPE_MTE3;
        if (!slot) asc_sync_intra_arrive(role_pipe, base);
        else if (slot==1) asc_sync_intra_arrive(role_pipe, base+1);
        else asc_sync_intra_arrive(role_pipe, base+2);
    } else {
        constexpr auto role_pipe = OnCube ? PIPE_MTE1 : PIPE_MTE2;
        if (!slot) asc_sync_intra_wait(role_pipe, base);
        else if (slot==1) asc_sync_intra_wait(role_pipe, base+1);
        else asc_sync_intra_wait(role_pipe, base+2);
    }
}

// Gather row-major rows with coalesced GM reads, convert 64-row halves to NZ
// layout in UB with UB->UB panel copies, then write each half to L1 in one
// 2 KiB-burst transfer. This keeps MTE2 efficient while removing the scattered
// 32-byte MTE3 writes that contended with AIC L1 reads.
template<unsigned Depth>
__aicore__ inline void stage_pages(__gm__ bfloat16_t* cmp, __gm__ bfloat16_t* window,
                                  __gm__ bfloat16_t* zero, __gm__ int32_t* slots,
                                  unsigned cmp_rows, unsigned win_rows, unsigned count) {
    constexpr unsigned Half = N / 2;
    constexpr unsigned Row0 = 1024, Row1 = Row0 + Half*D*2;
    constexpr unsigned Nz = Row1 + Half*D*2;
    constexpr unsigned IdTiles = 64, IdBase = 197632;
    static_assert(Nz + Half*D*2 <= IdBase);
    static_assert(IdBase + IdTiles*N*4 <= 250*1024);
    auto* ids = BUF(__ubuf__, int32_t, IdBase);
    unsigned chunk = 0;
    for (; chunk<count; chunk+=IdTiles) {
      const unsigned n = count-chunk > IdTiles ? IdTiles : count-chunk;
      asc_copy_gm2ub_align(ids, slots+static_cast<uint64_t>(chunk)*N, n*N*sizeof(int32_t));
      FENCE(PIPE_MTE2, PIPE_S);
      for (unsigned i=chunk; i<chunk+n; ++i) {
        const unsigned buf = i % Depth;
        if (i>=Depth) ring_event<false,false>(buf);
        auto* bank = i==1 ? window : cmp;
        const unsigned bound = i==1 ? win_rows : cmp_rows;
        const unsigned idoff = (i-chunk)*N;
        for (unsigned h=0; h<2; ++h) {
            const unsigned rowbase = h ? Row1 : Row0;
            const unsigned base = h*Half;
            if (h==0) {
                if (i>0) asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID2);
                auto* rows = BUF(__ubuf__, bfloat16_t, rowbase);
                for (unsigned j=0; j<Half; j+=2) {
                    const unsigned id0 = static_cast<unsigned>(ids[idoff+base+j]);
                    const unsigned id1 = static_cast<unsigned>(ids[idoff+base+j+1]);
                    const bool c0 = id0 < bound, c1 = id1 < bound;
                    auto* s0 = c0 ? bank+static_cast<uint64_t>(id0)*D : zero;
                    auto* s1 = c1 ? bank+static_cast<uint64_t>(id1)*D : zero;
                    if (c0 && c1 && id1 == id0+1) {
                        asc_copy_gm2ub_align(rows+j*D, s0, 2*D*2);
                    } else {
                        asc_copy_gm2ub_align(rows+j*D, s0, D*2);
                        asc_copy_gm2ub_align(rows+(j+1)*D, s1, D*2);
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (i>0) asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
                for (unsigned b=0; b<D/16; ++b) {
                    const unsigned nz = Nz + b*Half*32;
                    asc_copy_ub2ub(BUF(__ubuf__,void,nz),
                                   BUF(__ubuf__,void,rowbase+b*32), Half, 1, D/16-1, 0);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID2);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            } else {
                if (i>0) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
                auto* rows = BUF(__ubuf__, bfloat16_t, rowbase);
                for (unsigned j=0; j<Half; j+=2) {
                    const unsigned id0 = static_cast<unsigned>(ids[idoff+base+j]);
                    const unsigned id1 = static_cast<unsigned>(ids[idoff+base+j+1]);
                    const bool c0 = id0 < bound, c1 = id1 < bound;
                    auto* s0 = c0 ? bank+static_cast<uint64_t>(id0)*D : zero;
                    auto* s1 = c1 ? bank+static_cast<uint64_t>(id1)*D : zero;
                    if (c0 && c1 && id1 == id0+1) {
                        asc_copy_gm2ub_align(rows+j*D, s0, 2*D*2);
                    } else {
                        asc_copy_gm2ub_align(rows+j*D, s0, D*2);
                        asc_copy_gm2ub_align(rows+(j+1)*D, s1, D*2);
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                for (unsigned b=0; b<D/16; ++b)
                    asc_copy_ub2l1(BUF(__cbuf__,void,L1KV+buf*KV_BYTES+b*N*32+base*32),
                                   BUF(__ubuf__,void,rowbase+b*32), Half, 1, D/16-1, 0);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
            }
        }
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2l1(BUF(__cbuf__,void,L1KV+buf*KV_BYTES),
                       BUF(__ubuf__,void,Nz), D/16, Half, 0, N-Half);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
        ring_event<true,false>(buf);
      }
    }
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID2);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

#include "packed_layout.hpp"
#ifndef MEGA_HOST_TEST
__aicore__ inline void gather_packed_row(__ubuf__ uint8_t* dst, __gm__ uint8_t* src,
                                         unsigned width) {
    if (width == 528) {
        // Do not read past the last token of a page. Both lengths are 32B multiples.
        asc_copy_gm2ub_align(dst, src, 512);
        asc_copy_gm2ub_align(dst + 512, src + 496, 32);
    } else {
        asc_copy_gm2ub_align(dst, src, width);
    }
}

__aicore__ inline float packed_bf2f(uint16_t b) {
    union { uint32_t u; float f; } x;
    x.u = static_cast<uint32_t>(b) << 16;
    return x.f;
}
__simd_vf__ inline void decode_fp8_rows_vf(__ubuf__ fp8_e4m3fn_t* p, __ubuf__ bfloat16_t* d) {
    uint32_t n8 = 256, n32 = 64, n16 = 128;
    vector_bool m8 = asc_update_mask_b8(n8);
    vector_bool m32 = asc_update_mask_b32(n32);
    vector_bool m16 = asc_update_mask_b16(n16);
    vector_int16_t idx = asc_arange(static_cast<int16_t>(0));
    vector_int16_t one, zero;
    asc_duplicate_scalar(one, static_cast<int16_t>(1), m16);
    asc_duplicate_scalar(zero, static_cast<int16_t>(0), m16);
    vector_bool even = asc_eq(asc_and(idx, one, m16), zero, m16);
    vector_int16_t base16 = asc_shiftright_scalar(idx, static_cast<int16_t>(4), m16);
    vector_int16_t t8 = asc_add_scalar(base16, static_cast<int16_t>(8), m16);
    vector_uint16_t ix0 = __builtin_bit_cast(vector_uint16_t, base16);
    vector_uint16_t ix8 = __builtin_bit_cast(vector_uint16_t, t8);
    for (unsigned r = 0; r < 64; ++r) {
      __ubuf__ fp8_e4m3fn_t* pr = p + r * 544u;
      __ubuf__ bfloat16_t* dr = d + r * 512u;
      auto* raw = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(pr) + 512u);
      vector_bfloat16_t sv = asc_loadalign(raw);
      for (unsigned c = 0; c < 2; ++c) {
        vector_fp8_e4m3fn_t x = asc_loadalign(pr + c * 256);
        vector_float q0 = asc_e4m32float(x, m8, ASC_DISPERSE_FIRST_QUARTER);
        vector_float q1 = asc_e4m32float(x, m8, ASC_DISPERSE_SECOND_QUARTER);
        vector_float q2 = asc_e4m32float(x, m8, ASC_DISPERSE_THIRD_QUARTER);
        vector_float q3 = asc_e4m32float(x, m8, ASC_DISPERSE_FOURTH_QUARTER);
        vector_bfloat16_t ya0 = asc_float2bfloat16_rn(q0, m32, ASC_POSITION_EVEN);
        vector_bfloat16_t yb0 = asc_float2bfloat16_rn(q1, m32, ASC_POSITION_ODD);
        vector_bfloat16_t ya1 = asc_float2bfloat16_rn(q2, m32, ASC_POSITION_EVEN);
        vector_bfloat16_t yb1 = asc_float2bfloat16_rn(q3, m32, ASC_POSITION_ODD);
        vector_bfloat16_t s = c == 0 ? asc_gather(sv, ix0) : asc_gather(sv, ix8);
        vector_bfloat16_t y0 = asc_mul(asc_select(ya0, yb0, even), s, m16);
        vector_bfloat16_t y1 = asc_mul(asc_select(ya1, yb1, even), s, m16);
        asc_storealign(dr + c * 256, y0, m16);
        asc_storealign(dr + c * 256 + 128, y1, m16);
      }
    }
}
__simd_vf__ inline void decode_fp4_rows_vf(__ubuf__ fp4x2_e2m1_t* p, __ubuf__ bfloat16_t* d) {
    uint32_t n8 = 256, n16 = 128;
    vector_bool m8 = asc_update_mask_b8(n8);
    vector_bool m16 = asc_update_mask_b16(n16);
    vector_int16_t idx = asc_arange(static_cast<int16_t>(0));
    vector_uint16_t ix4 = __builtin_bit_cast(vector_uint16_t,
        asc_shiftright_scalar(idx, static_cast<int16_t>(2), m16));
    for (unsigned r = 0; r < 64; ++r) {
      __ubuf__ fp4x2_e2m1_t* pr = p + r * 320u;
      __ubuf__ bfloat16_t* dr = d + r * 512u;
      auto* raw = reinterpret_cast<__ubuf__ bfloat16_t*>(reinterpret_cast<__ubuf__ uint8_t*>(pr) + 256u);
      vector_fp4x2_e2m1_t x = asc_loadalign(pr);
      vector_bfloat16_t q0 = asc_e2m1x22bfloat16(x, m8, ASC_DISPERSE_FIRST_QUARTER);
      vector_bfloat16_t q1 = asc_e2m1x22bfloat16(x, m8, ASC_DISPERSE_SECOND_QUARTER);
      vector_bfloat16_t q2 = asc_e2m1x22bfloat16(x, m8, ASC_DISPERSE_THIRD_QUARTER);
      vector_bfloat16_t q3 = asc_e2m1x22bfloat16(x, m8, ASC_DISPERSE_FOURTH_QUARTER);
      vector_bfloat16_t sv = asc_loadalign(raw);
      vector_bfloat16_t s4 = asc_gather(sv, ix4);
      vector_bfloat16_t y0 = asc_mul(q0, s4, m16);
      vector_bfloat16_t y1 = asc_mul(q1, s4, m16);
      vector_bfloat16_t y2 = asc_mul(q2, s4, m16);
      vector_bfloat16_t y3 = asc_mul(q3, s4, m16);
      vector_uint32_t u0 = __builtin_bit_cast(vector_uint32_t, y0);
      vector_uint32_t u1 = __builtin_bit_cast(vector_uint32_t, y1);
      vector_uint32_t u2 = __builtin_bit_cast(vector_uint32_t, y2);
      vector_uint32_t u3 = __builtin_bit_cast(vector_uint32_t, y3);
      vector_uint32_t a, b, c, e;
      asc_intlv(a, b, u0, u2);
      asc_intlv(c, e, u1, u3);
      uint32_t n32 = 64;
      vector_bool m32 = asc_update_mask_b32(n32);
      asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dr), a, m32);
      asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dr + 128), c, m32);
      asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dr + 256), b, m32);
      asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dr + 384), e, m32);
    }
}

// Q uses the same physical D permutation as decoded KV rows: 256-col half,
// 128-col even/odd pair blocks. BF16 pairs are uint32 lanes.
__simd_vf__ inline void permute_q_rows_vf(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst,
                                          unsigned rows) {
    uint32_t n32 = 64;
    vector_bool m32 = asc_update_mask_b32(n32);
    for (unsigned r = 0; r < rows; ++r) {
      auto* s = src + r * 256u;
      auto* d = dst + r * 256u;
      vector_uint32_t v0 = asc_loadalign(s);
      vector_uint32_t v1 = asc_loadalign(s + 64);
      vector_uint32_t v2 = asc_loadalign(s + 128);
      vector_uint32_t v3 = asc_loadalign(s + 192);
      vector_uint32_t e0, o0, e1, o1;
      asc_deintlv(e0, o0, v0, v1);
      asc_deintlv(e1, o1, v2, v3);
      asc_storealign(d, e0, m32);
      asc_storealign(d + 64, o0, m32);
      asc_storealign(d + 128, e1, m32);
      asc_storealign(d + 192, o1, m32);
    }
}

// Invert the KV/Q permutation on FP32 state rows before writing out.
__simd_vf__ inline void unpermute_state_vf(__ubuf__ float* state, unsigned rows) {
    uint32_t n32 = 64;
    vector_bool m32 = asc_update_mask_b32(n32);
    for (unsigned r = 0; r < rows; ++r) {
      __ubuf__ float* base = state + r * 512u;
      for (unsigned hf = 0; hf < 2; ++hf) {
        __ubuf__ float* p = base + hf * 256u;
        vector_float a0 = asc_loadalign(p);
        vector_float a1 = asc_loadalign(p + 64);
        vector_float b0 = asc_loadalign(p + 128);
        vector_float b1 = asc_loadalign(p + 192);
        vector_float ae, ao, be, bo, E, Ehi, O, Ohi, N0, N1, N2, N3;
        asc_deintlv(ae, ao, a0, a0);
        asc_deintlv(be, bo, b0, b0);
        asc_intlv(E, Ehi, ae, be);
        asc_intlv(O, Ohi, ao, bo);
        asc_intlv(N0, N1, E, O);
        asc_deintlv(ae, ao, a1, a1);
        asc_deintlv(be, bo, b1, b1);
        asc_intlv(E, Ehi, ae, be);
        asc_intlv(O, Ohi, ao, bo);
        asc_intlv(N2, N3, E, O);
        asc_storealign(p, N0, m32);
        asc_storealign(p + 64, N1, m32);
        asc_storealign(p + 128, N2, m32);
        asc_storealign(p + 192, N3, m32);
      }
    }
}

__aicore__ inline void prepare_q_rows(__gm__ bfloat16_t* q, unsigned team, unsigned rows,
                                      unsigned g, bool dual, unsigned m) {
    constexpr unsigned QRow = 34816, QTemp = 165888;
    auto* qsrc = reinterpret_cast<__gm__ uint8_t*>(q + static_cast<uint64_t>(team) * rows * D);
    auto* qt = BUF(__ubuf__, uint8_t, QTemp);
    asc_copy_gm2ub_align(qt, qsrc, rows * D * 2u);
    FENCE(PIPE_MTE2, PIPE_V);
    permute_q_rows_vf(BUF(__ubuf__, uint32_t, QTemp), BUF(__ubuf__, uint32_t, QRow), rows);
    FENCE(PIPE_V, PIPE_MTE3);
    const unsigned halves = dual ? 2 : 1;
    const unsigned hrows = dual ? g : rows;
    for (unsigned s = 0; s < halves; ++s) {
        const unsigned srcbase = QRow + s * hrows * D * 2u;
        const unsigned dstbase = s == 0 ? 0 : L1Q1;
        for (unsigned b = 0; b < D / 16; ++b)
            asc_copy_ub2l1(BUF(__cbuf__, void, dstbase + b * m * 32u),
                           BUF(__ubuf__, void, srcbase + b * 32u), hrows, 1, D / 16 - 1, 0);
    }
    asc_sync_intra_arrive(PIPE_MTE3, 4);
}

// Packed MXFP cache staging: ids -> packed-row gather -> SIMD decode ->
// 32 strided MTE3 panel writes per 64-row half into the L1 ring slot.
// Sequential halves reuse one 64-row row-major buffer; UB fits all regions.
template<unsigned Depth>
__aicore__ inline void stage_pages_packed(__gm__ uint8_t* cmp, __gm__ uint8_t* window,
                                          __gm__ uint8_t* zero, __gm__ int32_t* slots,
                                          unsigned cmp_rows, unsigned win_rows, unsigned count,
                                          unsigned cmp_width, unsigned win_width,
                                          unsigned cmp_page, uint64_t cmp_pitch,
                                          unsigned win_page, uint64_t win_pitch) {
    constexpr unsigned Half = N / 2;
    constexpr unsigned Packed = 0, PackedBytes = Half * 544, Rows = 100352;
    constexpr unsigned Nz = 165888;
    constexpr unsigned IdTiles = 8, IdBase = 231424;
    static_assert(Packed + 2 * PackedBytes <= Rows);
    static_assert(Rows + Half * D * 2 <= Nz);
    static_assert(Nz + Half * D * 2 <= IdBase);
    static_assert(IdBase + IdTiles * N * 4 <= 253952);
    auto* ids = BUF(__ubuf__, int32_t, IdBase);
    unsigned chunk = 0;
    for (; chunk < count; chunk += IdTiles) {
        const unsigned n = count - chunk > IdTiles ? IdTiles : count - chunk;
        asc_copy_gm2ub_align(ids, slots + static_cast<uint64_t>(chunk) * N, n * N * sizeof(int32_t));
        FENCE(PIPE_MTE2, PIPE_S);
        const unsigned tasks = 2 * n;
        {
            const unsigned w0 = chunk == 1 ? win_width : cmp_width;
            auto* b0 = chunk == 1 ? window : cmp;
            auto* p0 = BUF(__ubuf__, uint8_t, Packed);
            for (unsigned j = 0; j < Half; ++j) {
                const unsigned id = static_cast<unsigned>(ids[j]);
                const bool ok = id < (chunk == 1 ? win_rows : cmp_rows);
                __gm__ uint8_t* src = ok ? b0 + packed_offset(id, w0,
                    chunk == 1 ? win_page : cmp_page, chunk == 1 ? win_pitch : cmp_pitch) : zero;
                gather_packed_row(p0 + j * packed_ub_width(w0), src, w0);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        for (unsigned k = 0; k < tasks; ++k) {
            const unsigned i = chunk + (k >> 1);
            const unsigned h = k & 1;
            const unsigned pb = k & 1;
            const unsigned base = h * Half;
            const unsigned slot = i % Depth;
            const unsigned rowbase = Rows;
            auto* packed = BUF(__ubuf__, uint8_t, Packed + pb * PackedBytes);
            auto* rows = BUF(__ubuf__, bfloat16_t, rowbase);
            const unsigned width = i == 1 ? win_width : cmp_width;
            if (!pb) asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            else asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            const unsigned local_width = packed_ub_width(width);
            if (local_width != width) {
                // Correctness path for FlashMLA. Reuse the R28 VF with BF16
                // scales expanded only in this half-tile's private UB.
                FENCE(PIPE_MTE2, PIPE_S);
                for (unsigned j = 0; j < Half; ++j)
                    expand_packed_scales(packed + j * local_width, width);
                FENCE(PIPE_S, PIPE_V);
            }
            if (local_width == 544)
                decode_fp8_rows_vf(reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(packed), rows);
            else
                decode_fp4_rows_vf(reinterpret_cast<__ubuf__ fp4x2_e2m1_t*>(packed), rows);
            if (!pb) asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID2);
            else asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID3);
            if (k + 1 < tasks) {
                const unsigned nk = k + 1;
                const unsigned ni = chunk + (nk >> 1);
                const unsigned nh = nk & 1;
                const unsigned nb = nk & 1;
                const unsigned nwidth = ni == 1 ? win_width : cmp_width;
                auto* nbank = ni == 1 ? window : cmp;
                const unsigned nbound = ni == 1 ? win_rows : cmp_rows;
                const unsigned nidoff = (ni - chunk) * N + nh * Half;
                auto* npacked = BUF(__ubuf__, uint8_t, Packed + nb * PackedBytes);
                if (nk >= 2) {
                    if (!nb) asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    else asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID3);
                }
                for (unsigned j = 0; j < Half; ++j) {
                    const unsigned id = static_cast<unsigned>(ids[nidoff + j]);
                    const bool ok = id < nbound;
                    __gm__ uint8_t* src = ok ? nbank + packed_offset(id, nwidth,
                        ni == 1 ? win_page : cmp_page, ni == 1 ? win_pitch : cmp_pitch) : zero;
                    gather_packed_row(npacked + j * packed_ub_width(nwidth), src, nwidth);
                }
                if (!nb) asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                else asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
            if (h == 0) {
                if (i > 0) asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
                for (unsigned b = 0; b < D / 16; ++b)
                    asc_copy_ub2ub(BUF(__ubuf__, void, Nz + b * Half * 32),
                                   BUF(__ubuf__, void, rowbase + b * 32), Half, 1, D / 16 - 1, 0);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                if (i >= Depth) asc_sync_intra_wait(PIPE_MTE3, RELEASED + slot);
                asc_copy_ub2l1(BUF(__cbuf__, void, L1KV + slot * KV_BYTES),
                               BUF(__ubuf__, void, Nz), D / 16, Half, 0, N - Half);
                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
            } else {
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                for (unsigned b = 0; b < D / 16; ++b)
                    asc_copy_ub2l1(BUF(__cbuf__, void, L1KV + slot * KV_BYTES + b * N * 32 + base * 32),
                                   BUF(__ubuf__, void, rowbase + b * 32), Half, 1, D / 16 - 1, 0);
                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
                ring_event<true, false>(slot);
            }
        }
        if (tasks >= 1) asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID2);
        if (tasks >= 2) asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID3);
    }
    if (count > 0) asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
}
#endif

template<unsigned Slot, unsigned Parity>
__aicore__ constexpr unsigned dual_prod() {
    if constexpr (Slot == 0) return Parity ? 6 : 5;
    else return Parity ? 9 : 8;
}
template<unsigned Slot, unsigned Parity>
__aicore__ constexpr unsigned dual_ack() {
    if constexpr (Slot == 0) return Parity ? 11 : 10;
    else return Parity ? 13 : 12;
}

template<unsigned Slot, unsigned J, unsigned G, bool Ping>
__aicore__ inline void pv_chunk(__cbuf__ bfloat16_t* kv, unsigned target) {
    constexpr unsigned M = G, C_BYTES = M * N * 4;
    auto* a = BUF(__ca__, bfloat16_t, 0);
    auto* c = BUF(__cc__, float, (2 + 4 * Slot + J) * C_BYTES);
    before_load<Ping>(J);
    auto* b = BUF(__cb__, bfloat16_t, Ping ? (J % 2) * 32768 : 0);
    asc_copy_l12l0b_transpose(b, kv, 0, J * 8, 8, 8, 8, 8);
    FENCE(PIPE_MTE1, PIPE_M);
    asc_mmad(c, a, b, M, N, N, asc_unit_flag_mode::ENABLE_UPDATE, false, false, true);
    after_mmad<Ping>(J);
    if constexpr (J >= 2) asc_sync_intra_wait(PIPE_S, dual_ack<Slot, J % 2>());
    send_fp32<0, G>(c, target + (J % 2) * DUAL_CHUNK_BYTES, N);
    asc_sync_intra_arrive(PIPE_FIX, dual_prod<Slot, J % 2>());
}

template<unsigned Slot, unsigned G, bool Ping>
__aicore__ inline void pv_dual(__cbuf__ bfloat16_t* kv, unsigned target) {
    constexpr unsigned M = G;
    auto* p = BUF(__cbuf__, bfloat16_t, L1P + Slot * PROB_BYTES);
    auto* a = BUF(__ca__, bfloat16_t, 0);
    asc_sync_intra_wait(PIPE_MTE1, 3 + Slot);
    asc_copy_l12l0a(a, p, 0, 0, M / 16, 8, M / 16, M / 16);
    pv_chunk<Slot, 0, G, Ping>(kv, target);
    pv_chunk<Slot, 1, G, Ping>(kv, target);
    pv_chunk<Slot, 2, G, Ping>(kv, target);
    pv_chunk<Slot, 3, G, Ping>(kv, target);
    asc_sync_intra_wait(PIPE_S, dual_ack<Slot, 0>());
    asc_sync_intra_wait(PIPE_S, dual_ack<Slot, 1>());
}

template<unsigned Slot, unsigned Depth, unsigned Rows, bool Ping>
__aicore__ inline void score_tile(unsigned tile,unsigned count) {
    if constexpr (Rows == 64) {
        constexpr unsigned G = Rows / 2;
        const unsigned p = tile >> 1, active = count >> 1;
        if (p >= active) return;
        const unsigned buf = p % Depth;
        if constexpr (Slot == 0) ring_event<false,true>(buf);
        qk_math<0, Slot, 1 + Slot, G, Ping, (Slot == 0 ? 0 : L1Q1)>(
            BUF(__cbuf__, bfloat16_t, L1KV + buf * KV_BYTES),
            Layout<Rows>::Score + Slot * P_SCORE_BYTES);
    } else {
        if (tile>=count) return;
        const unsigned buf = tile%Depth;
        ring_event<false,true>(buf);
        qk_math<0,Slot,1+Slot,Rows,Ping>(BUF(__cbuf__, bfloat16_t, L1KV+buf*KV_BYTES),Slot*P_SCORE_BYTES);
    }
}

template<unsigned Slot, unsigned Depth, unsigned Rows, bool Ping>
__aicore__ inline void value_tile(unsigned tile,unsigned count) {
    if constexpr (Rows == 64) {
        constexpr unsigned G = Rows / 2;
        const unsigned p = tile >> 1, active = count >> 1;
        if (p >= active) return;
        const unsigned buf = p % Depth;
        pv_dual<Slot, G, Ping>(BUF(__cbuf__, bfloat16_t, L1KV + buf * KV_BYTES),
                               Layout<Rows>::Result + Slot * 2 * DUAL_CHUNK_BYTES);
        if constexpr (Slot == 1)
            if (p + Depth < active) ring_event<true,true>(buf);
    } else {
        if (tile>=count) return;
        const unsigned buf = tile%Depth;
        pv_math<0,Slot,3+Slot,5+Slot,Rows,Ping>(BUF(__cbuf__, bfloat16_t, L1KV+buf*KV_BYTES),
                                     Layout<Rows>::Result+Slot*Rows*D*4);
        // Only grant a credit if another tile will reuse the slot.
        if (tile+Depth<count) ring_event<true,true>(buf);
    }
}

__simd_vf__ inline void slot_mask(__ubuf__ int32_t* ids,__ubuf__ float* valid,int32_t size) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t end = asc_duplicate_scalar(size, all);
    vector_int32_t low = asc_duplicate_scalar(int32_t(-1), all);
    vector_float one=asc_duplicate_scalar(1.f,all),zero=asc_duplicate_scalar(0.f,all);
    for (uint16_t j=0;j<N;j+=VEC) {
        vector_int32_t x=asc_loadalign(ids+j);
        vector_float live=asc_select(one,zero,asc_lt(low,x,all));
        asc_storealign(valid+j,asc_select(live,zero,asc_lt(x,end,all)),all);
    }
}

__aicore__ inline unsigned tail_bound(unsigned tile, unsigned cmp_rows, unsigned win_rows) {
    return tile == 1 ? win_rows : cmp_rows;
}
__aicore__ inline bool live_gm(__gm__ int32_t* selected, unsigned tile, unsigned bound) {
    auto* row = selected + static_cast<uint64_t>(tile) * N;
    for (unsigned j = 0; j < N; ++j) {
        const int32_t id = row[j];
        if (id >= 0 && static_cast<unsigned>(id) < bound) return true;
    }
    return false;
}
__simd_vf__ inline void live_vec(__ubuf__ int32_t* ids, __ubuf__ float* out, int32_t size) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t end = asc_duplicate_scalar(size, all);
    vector_int32_t low = asc_duplicate_scalar(int32_t(-1), all);
    vector_float one = asc_duplicate_scalar(1.f, all), zero = asc_duplicate_scalar(0.f, all);
    vector_float any = zero;
    for (uint16_t j = 0; j < N; j += VEC) {
        vector_int32_t x = asc_loadalign(ids + j);
        vector_float live = asc_select(one, zero, asc_lt(low, x, all));
        live = asc_select(live, zero, asc_lt(x, end, all));
        any = asc_max(any, live, all);
    }
    any = asc_reduce_max(any, all);
    asc_storealign(out, any, all);
}

template<unsigned Rows>
__simd_vf__ inline void finalize_empty(__ubuf__ float* state, __ubuf__ float* sinks) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t h = 0; h < Rows; ++h) {
        auto* old = state + Rows*D + h*STAT;
        vector_float m = asc_loadalign_brc_elem(old);
        vector_float z = asc_loadalign_brc_elem(old + 8);
        vector_float sink = asc_loadalign_brc_elem(sinks + h);
        vector_float high = asc_max(m, sink, all);
        vector_float a = asc_exp(asc_sub(m, high, all), all);
        vector_float zn = asc_add(asc_mul(a, z, all), asc_exp(asc_sub(sink, high, all), all), all);
        a = asc_div(a, zn, all);
        for (uint16_t col = 0; col < D; col += VEC) {
            const unsigned off = h*D + col;
            asc_storealign(state + off, asc_mul(a, asc_loadalign(state + off), all), all);
        }
    }
}

template<bool First, bool Final, unsigned Rows>
__simd_vf__ inline void prepare_merge(__ubuf__ float* state, __ubuf__ float* stats,
                                      __ubuf__ float* sinks, __ubuf__ float* coeff) {
    vector_bool all = asc_create_mask_b32(PAT_ALL), eight = asc_create_mask_b32(PAT_VL8);
    for (uint16_t h = 0; h < Rows; ++h) {
        auto* old = state + Rows * D + h * STAT;
        vector_float m = asc_loadalign_brc_elem(stats + h * STAT);
        vector_float z = asc_loadalign_brc_elem(stats + h * STAT + 8);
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
        asc_storealign(coeff + h * STAT, a, eight);
        asc_storealign(coeff + h * STAT + 8, b, eight);
        if constexpr (!Final) {
            asc_storealign(old, m, eight);
            asc_storealign(old + 8, z, eight);
        }
    }
}

template<bool First, bool Final, unsigned Rows, unsigned J>
__simd_vf__ inline void merge_chunk(__ubuf__ float* state, __ubuf__ float* value,
                                    __ubuf__ float* coeff) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t h = 0; h < Rows; ++h) {
        vector_float a, b;
        if constexpr (!First) {
            a = asc_loadalign_brc_elem(coeff + h * STAT);
            b = asc_loadalign_brc_elem(coeff + h * STAT + 8);
        }
        for (uint16_t col = 0; col < N; col += VEC) {
            const unsigned off_s = h * D + J * N + col;
            const unsigned off_v = h * N + col;
            vector_float x = asc_loadalign(value + off_v);
            if constexpr (!First)
                x = asc_add(asc_mul(a, asc_loadalign(state + off_s), all), asc_mul(b, x, all), all);
            asc_storealign(state + off_s, x, all);
        }
    }
}

template<unsigned Rows>
struct VectorContext {
    __gm__ int32_t* ids;
    unsigned cmp_rows;
    unsigned win_rows;
    float scale;
    unsigned active;

    template<unsigned Slot>
    __aicore__ inline void normalize(unsigned tile,unsigned) {
        constexpr bool Dual = Rows == 64;
        constexpr unsigned G = Dual ? Rows / 2 : Rows;
        constexpr unsigned M = G < 16 ? 16 : G;
        const unsigned p = Dual ? tile >> 1 : tile;
        if (Dual ? p >= active : tile >= active) return;
        auto* idx=BUF(__ubuf__,int32_t,Layout<Rows>::Mask+512);
        auto* mask=BUF(__ubuf__,float,Layout<Rows>::Mask);
        auto* prob=BUF(__ubuf__,bfloat16_t,Layout<Rows>::Prob+Slot*Layout<Rows>::ProbSlot);
        auto* stats=BUF(__ubuf__,float,Layout<Rows>::Stats+Slot*P_STAT_BYTES);
        if (!(Dual && Slot == 1)) {
            // Dual slot 1 shares slot 0's page mask.
            asc_copy_gm2ub_align(idx,ids+static_cast<uint64_t>(p)*N,N*sizeof(int32_t));
            FENCE(PIPE_MTE2,PIPE_V);
            slot_mask(idx,mask,static_cast<int32_t>(p==1 ? win_rows : cmp_rows));
            asc_sync_pipe(PIPE_V);
        }
        asc_sync_intra_wait(PIPE_V,1+Slot);
        probabilities<G>(BUF(__ubuf__,float,Layout<Rows>::Score+Slot*P_SCORE_BYTES),mask,prob,stats,scale);
        FENCE(PIPE_V,PIPE_MTE3);
        for (unsigned b=0; b<N/16; ++b) {
            asc_copy_ub2l1(BUF(__cbuf__,void,L1P+Slot*PROB_BYTES+b*M*32),prob+b*16,G,1,N/16-1,0);
        }
        asc_sync_intra_arrive(PIPE_MTE3,3+Slot);
        if constexpr (Dual) {
            asc_sync_notify(PIPE_MTE3,PIPE_V,EVENT_ID0);
            asc_sync_wait(PIPE_MTE3,PIPE_V,EVENT_ID0);
        }
        FENCE(PIPE_V,PIPE_MTE2);
    }

    template<unsigned Slot,bool First,bool Final,unsigned G>
    __aicore__ inline void merge_chunks(__ubuf__ float* state,__ubuf__ float* coeff) {
        auto* base=BUF(__ubuf__,float,Layout<Rows>::Result+Slot*2*DUAL_CHUNK_BYTES);
        asc_sync_intra_wait(PIPE_V,dual_prod<Slot,0>());
        merge_chunk<First,Final,G,0>(state,base,coeff);
        asc_sync_intra_arrive(PIPE_V,dual_ack<Slot,0>());
        asc_sync_intra_wait(PIPE_V,dual_prod<Slot,1>());
        merge_chunk<First,Final,G,1>(state,base+DUAL_CHUNK_BYTES/4,coeff);
        asc_sync_intra_arrive(PIPE_V,dual_ack<Slot,1>());
        asc_sync_intra_wait(PIPE_V,dual_prod<Slot,0>());
        merge_chunk<First,Final,G,2>(state,base,coeff);
        asc_sync_intra_arrive(PIPE_V,dual_ack<Slot,0>());
        asc_sync_intra_wait(PIPE_V,dual_prod<Slot,1>());
        merge_chunk<First,Final,G,3>(state,base+DUAL_CHUNK_BYTES/4,coeff);
        asc_sync_intra_arrive(PIPE_V,dual_ack<Slot,1>());
    }

    template<unsigned Slot>
    __aicore__ inline void accumulate(unsigned tile,unsigned count) {
        constexpr bool Dual = Rows == 64;
        constexpr unsigned G = Dual ? Rows / 2 : Rows;
        auto* stats=BUF(__ubuf__,float,Layout<Rows>::Stats+Slot*P_STAT_BYTES);
        auto* sink=BUF(__ubuf__,float,Layout<Rows>::Sink+(Dual ? Slot*G*4 : 0));
        auto* state=BUF(__ubuf__,float,Layout<Rows>::State+(Dual ? Slot*Layout<Rows>::StateBytes : 0));
        const unsigned p = Dual ? tile >> 1 : tile;
        if (Dual ? p >= active : tile >= active) {
            finalize_empty<G>(state,sink);
            asc_sync_pipe(PIPE_V);
            return;
        }
        if constexpr (Dual) {
            auto* coeff=BUF(__ubuf__,float,Layout<Rows>::Prob);
            const unsigned total=count>>1;
            if (!p) {
                prepare_merge<true,false,G>(state,stats,sink,coeff);
                merge_chunks<Slot,true,false,G>(state,coeff);
            } else if (p+1==total) {
                prepare_merge<false,true,G>(state,stats,sink,coeff);
                merge_chunks<Slot,false,true,G>(state,coeff);
            } else {
                prepare_merge<false,false,G>(state,stats,sink,coeff);
                merge_chunks<Slot,false,false,G>(state,coeff);
            }
        } else {
            auto* value=BUF(__ubuf__,float,Layout<Rows>::Result+Slot*Rows*D*4);
            asc_sync_intra_wait(PIPE_V,5+Slot);
            if (!tile) merge<true,false,G>(state,value,stats,sink);
            else if (tile+1==count) merge<false,true,G>(state,value,stats,sink);
            else merge<false,false,G>(state,value,stats,sink);
        }
        asc_sync_pipe(PIPE_V);
    }
};

#include "plans.inc"

// Team boundary rendezvous. A block may serve several teams in sequence when
// teams exceeds the co-resident 1C2V block limit. Drain all pipes of this role,
// then have AIC wait for both AIVs and acknowledge them, so L1/UB/L0 slots are
// free before the next team writes them. Event ids 14/15 are unused by plans.
__aicore__ inline void team_boundary() {
    asc_sync_pipe(PIPE_ALL);
    if ASC_IS_AIC {
        asc_sync_intra_wait(PIPE_S, 14);
        asc_sync_intra_wait(PIPE_S, 14 + BANK);
        asc_sync_intra_arrive(PIPE_S, 15);
        asc_sync_intra_arrive(PIPE_S, 15 + BANK);
    } else {
        asc_sync_intra_arrive(PIPE_S, 14);
        asc_sync_intra_wait(PIPE_S, 15);
    }
}

// Exactly one (token, head-group) tile. All three lanes must call this for the
// same team. The local rendezvous retires scratch, not cross-block GM writes.
// Caller owns asc_init(), team assignment and the layer publication protocol.
template<class Plan, unsigned Rows, bool Packed = false>
__aicore__ inline void paged_team_body(
    __gm__ bfloat16_t* q, __gm__ bfloat16_t* cmp, __gm__ bfloat16_t* win, __gm__ int32_t* slots,
    __gm__ float* sink, __gm__ bfloat16_t* zero, __gm__ float* out, unsigned team, unsigned groups,
    unsigned count, unsigned cmp_rows,unsigned win_rows,float scale,
    unsigned cmp_width=0, unsigned win_width=0,
    unsigned cmp_page=128, uint64_t cmp_pitch=0, unsigned win_page=128, uint64_t win_pitch=0) {
#ifdef MEGA_HOST_TEST
    (void)cmp_page; (void)cmp_pitch; (void)win_page; (void)win_pitch;
#endif
    if constexpr (!Packed) { (void)cmp_width; (void)win_width; }
    constexpr bool Dual = Rows == 64;
    constexpr unsigned G = Dual ? Rows / 2 : Rows;
    constexpr unsigned M = G < 16 ? 16 : G;
    auto* selected=slots+static_cast<uint64_t>(team/groups)*count*N;
    const unsigned tail=count-1;
    const unsigned bound=tail_bound(tail,cmp_rows,win_rows);
    if ASC_IS_AIC {
#ifdef MEGA_HOST_TEST
        const bool tail_live=live_gm(selected,tail,bound);
#else
        asc_sync_intra_wait(PIPE_S,0);
        const bool tail_live=out[static_cast<uint64_t>(team)*Rows*D]!=0.f;
#endif
        const unsigned active=tail_live ? count : count-1;
#ifndef MEGA_HOST_TEST
        if constexpr (Packed) {
            asc_sync_intra_wait(PIPE_MTE1, BANK+4);
        } else {
            load_nz(BUF(__cbuf__,bfloat16_t,0),q+team*Rows*D,G,M);
            if constexpr (Dual)
                load_nz(BUF(__cbuf__,bfloat16_t,L1Q1),q+team*Rows*D+G*D,G,M);
            FENCE(PIPE_MTE2,PIPE_MTE1);
        }
#else
        load_nz(BUF(__cbuf__,bfloat16_t,0),q+team*Rows*D,G,M);
        if constexpr (Dual) {
            load_nz(BUF(__cbuf__,bfloat16_t,L1Q1),q+team*Rows*D+G*D,G,M);
        }
        FENCE(PIPE_MTE2,PIPE_MTE1);
#endif
        const unsigned plan_count = Dual ? 2*count : active;
        const unsigned issue_count = Dual ? 2*active : active;
        for (unsigned i=0; i<plan_count; i+=2) {
            Plan::template issue<Rows>(i,issue_count);
            if constexpr (Plan::drain)
                if (!Dual || (i >> 1) < active) asc_sync_intra_wait(PIPE_MTE1,DONE_PAIR);
        }
    }
    if ASC_IS_AIV {
        if (asc_get_sub_block_id()==0) {
            asc_copy_gm2ub_align(BUF(__ubuf__,float,Layout<Rows>::Sink),sink+(team%groups)*Rows,Rows*4);
#ifdef MEGA_HOST_TEST
            const bool tail_live=live_gm(selected,tail,bound);
#else
            auto* idx=BUF(__ubuf__,int32_t,Layout<Rows>::Mask+512);
            auto* flag=BUF(__ubuf__,float,Layout<Rows>::Mask);
            asc_copy_gm2ub_align(idx,selected+static_cast<uint64_t>(tail)*N,N*sizeof(int32_t));
            FENCE(PIPE_MTE2,PIPE_V);
            live_vec(idx,flag,static_cast<int32_t>(bound));
            FENCE(PIPE_V,PIPE_S);
            const bool tail_live=flag[0]>0.f;
            flag[0]=tail_live ? 1.f : 0.f;
            FENCE(PIPE_S,PIPE_MTE3);
            asc_copy_ub2gm_align(out+static_cast<uint64_t>(team)*Rows*D,flag,32);
            asc_sync_intra_arrive(PIPE_MTE3,0);
#endif
            const unsigned active=tail_live ? count : count-1;
            VectorContext<Rows> v{selected,cmp_rows,win_rows,scale,active};
            const unsigned consume_count = Dual ? 2*count : count;
            for (unsigned i=0; i<consume_count; i+=2) {
                Plan::consume(v,i,consume_count);
                if constexpr (Plan::drain) {
                    if (!Dual || (i >> 1) < active) {
                        FENCE(PIPE_V,PIPE_MTE3);
                        asc_sync_intra_arrive(PIPE_MTE3,DONE_PAIR);
                    }
                }
            }
#ifndef MEGA_HOST_TEST
            if constexpr (Packed) {
                if constexpr (Dual) {
                    for (unsigned s=0; s<2; ++s)
                        unpermute_state_vf(BUF(__ubuf__,float,
                            Layout<Rows>::State+s*Layout<Rows>::StateBytes),G);
                } else {
                    unpermute_state_vf(BUF(__ubuf__,float,Layout<Rows>::State),Rows);
                }
            }
#endif
            FENCE(PIPE_V,PIPE_MTE3);
            if constexpr (Dual) {
                for (unsigned s=0; s<2; ++s) {
                    asc_copy_ub2gm_align(out+team*Rows*D+s*G*D,
                        BUF(__ubuf__,float,Layout<Rows>::State+s*Layout<Rows>::StateBytes),G*D*4);
                }
            } else {
                asc_copy_ub2gm_align(out+team*Rows*D,BUF(__ubuf__,float,Layout<Rows>::State),Rows*D*4);
            }
        } else {
#ifdef MEGA_HOST_TEST
            const bool tail_live=live_gm(selected,tail,bound);
#else
            auto* idx=BUF(__ubuf__,int32_t,0);
            auto* flag=BUF(__ubuf__,float,512);
            asc_copy_gm2ub_align(idx,selected+static_cast<uint64_t>(tail)*N,N*sizeof(int32_t));
            FENCE(PIPE_MTE2,PIPE_V);
            live_vec(idx,flag,static_cast<int32_t>(bound));
            FENCE(PIPE_V,PIPE_S);
            const bool tail_live=flag[0]>0.f;
#endif
            const unsigned active=tail_live ? count : count-1;
            if constexpr (!Packed) {
                stage_pages<Plan::depth>(cmp,win,zero,selected,cmp_rows,win_rows,active);
            } else {
#ifndef MEGA_HOST_TEST
                prepare_q_rows(q,team,Rows,G,Dual,M);
                stage_pages_packed<Plan::depth>(
                    reinterpret_cast<__gm__ uint8_t*>(cmp),reinterpret_cast<__gm__ uint8_t*>(win),
                    reinterpret_cast<__gm__ uint8_t*>(zero),selected,cmp_rows,win_rows,active,
                    cmp_width,win_width,cmp_page,cmp_pitch,win_page,win_pitch);
#endif
            }
        }
    }
    team_boundary();
}
