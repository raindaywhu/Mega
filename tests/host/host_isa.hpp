// Functional model of ONLY the operations invoked by dual_bank.asc. Local
// pipelines complete immediately; inter-core events rendezvous real threads.
// Independent of the Ascend SDK. Not an ISA validator or a performance model.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#define __global__
#define __aicore__
#define __simd_vf__
#define __mix__(c, v)
#define __schedmode__(s)
#define __ubuf__
#define __gm__
#define __cc__
#define __cbuf__
#define ASC_IS_AIC (host::role == 0)
#define ASC_IS_AIV (host::role != 0)
using bfloat16_t = uint16_t;
using event_t = int;
using vector_bool = std::array<bool, 64>;
using vector_float = std::array<float, 64>;
using vector_bfloat16_t = std::array<uint32_t, 64>;
using vector_uint32_t = vector_bfloat16_t;
enum {
    PIPE_S,
    PIPE_M,
    PIPE_MTE1,
    PIPE_MTE2,
    PIPE_MTE3,
    PIPE_FIX,
    PIPE_V,
    PIPE_ALL,
    EVENT_ID0,
    EVENT_ID1,
    EVENT_ID2,
    EVENT_ID3,
    PAT_ALL = 64,
    PAT_VL8 = 8,
    ASC_POSITION_EVEN
};
enum class asc_load_l2_cache_mode { NORMAL_LAST_VICTIM };
enum class asc_dual_dst_mode { DUAL_DST_DISABLE };
enum class asc_unit_flag_mode { ENABLE_UPDATE, ENABLE_KEEP };
enum class asc_quant_mode { NoQuant };
enum class asc_relu_pre_mode { NONE };
inline thread_local unsigned block_idx, block_num;

namespace host {
inline void check(bool ok) {
    if (!ok)
        throw std::runtime_error("invalid host ISA operation");
}
struct Team {
    alignas(64) uint8_t ub[2][253952]{}, l1[512 * 1024]{}, a[65536]{}, b[65536]{}, c[262144]{};
    bool flags[2][32]{};
    bool local[3][PIPE_ALL][PIPE_ALL][8]{};
    std::mutex lock;
    std::condition_variable cv;
    bool stopped = false;
};
inline thread_local Team* team;
inline thread_local unsigned role, pitch;
template <class T> T* buf(const char* space, unsigned off) {
    auto& t = *team;
    auto at = [&](auto& data) {
        check(off < sizeof(data) && off % 32 == 0);
        return reinterpret_cast<T*>(data + off);
    };
    if (!std::strcmp(space, "__cbuf__"))
        return at(t.l1);
    if (!std::strcmp(space, "__ubuf__"))
        return at(t.ub[role ? role - 1 : 0]);
    if (!std::strcmp(space, "__ca__"))
        return at(t.a);
    if (!std::strcmp(space, "__cb__"))
        return at(t.b);
    check(!std::strcmp(space, "__cc__"));
    return at(t.c);
}
inline float fp(uint16_t x) {
    uint32_t bits = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline uint16_t bf(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
inline unsigned nz(unsigned row, unsigned col, unsigned rows) {
    return (col / 16 * rows + row) * 16 + col % 16;
}
inline void event(unsigned id, bool send) {
    auto& t = *team;
    if (role) {
        check(id < 16);
        id += 16 * (role - 1);
    }
    check(id < 32);
    std::unique_lock<std::mutex> guard(t.lock);
    bool& flag = t.flags[(role == 0) == send][id];
    if (send) {
        check(!flag);
        flag = true;
        t.cv.notify_all();
    } else {
        check(t.cv.wait_for(guard, std::chrono::seconds(5), [&] { return flag || t.stopped; }));
        check(!t.stopped);
        flag = false;
    }
}
} // namespace host

inline void asc_init() {}
inline void asc_sync_pipe(int) {}
inline void local_event(int a, int b, int id, bool send) {
    host::check(id >= EVENT_ID0 && id <= EVENT_ID3);
    bool& active = host::team->local[host::role][a][b][id - EVENT_ID0];
    host::check(active != send);
    active = send;
}
inline void asc_sync_notify(int a, int b, int id) { local_event(a, b, id, true); }
inline void asc_sync_wait(int a, int b, int id) { local_event(a, b, id, false); }
inline void asc_sync_intra_arrive(int, unsigned id) { host::event(id, true); }
inline void asc_sync_intra_wait(int, unsigned id) { host::event(id, false); }
inline unsigned asc_get_sub_block_id() { return host::role - 1; }
inline int64_t asc_get_block_num() { return block_num; }
inline void asc_set_gm2l1_nz_para(uint64_t config) { host::pitch = config >> 32; }
inline void asc_set_l0c_copy_nz_para(int, int, int) {}
inline void asc_copy_gm2l1_nd2nz(uint16_t* dst, uint16_t* src, unsigned stride, asc_load_l2_cache_mode,
                                 unsigned rows, unsigned cols, int, bool) {
    host::check(rows <= host::pitch);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < cols; ++c)
            dst[host::nz(r, c, host::pitch)] = src[r * stride / 2 + c];
}
inline void asc_copy_l12l0a(uint16_t* a, uint16_t* src, unsigned row, unsigned k0, int m, int k, int stride,
                            int dst_stride) {
    host::check(row == 0 && m >= 1 && m <= 4 && k == 8 && stride == m && dst_stride == m);
    const unsigned rows = static_cast<unsigned>(m) * 16;
    for (unsigned i = 0; i < rows; ++i)
        for (int j = 0; j < 128; ++j)
            a[i * 128 + j] = src[host::nz(i, k0 * 16 + j, rows)];
}
template <bool PV>
inline void load_b(uint16_t* b, uint16_t* src, int row, int k0, int n, int k, int stride, int) {
    host::check(!row && n == 8 && k == 8 && stride == 8);
    for (int i = 0; i < 128; ++i)
        for (int j = 0; j < 128; ++j)
            b[i * 128 + j] = src[host::nz(PV ? i : j, k0 * 16 + (PV ? j : i), 128)];
}
#define asc_copy_l12l0b load_b<false>
#define asc_copy_l12l0b_transpose load_b<true>
inline void asc_mmad(float* c, uint16_t* a, uint16_t* b, int m, int k, int n, asc_unit_flag_mode, bool, bool,
                     bool init) {
    if (init)
        std::fill(c, c + m * n, 0.f);
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++) {
            float x = host::fp(a[i * k + p]);
            for (int j = 0; j < n; j++)
                c[i * n + j] += x * host::fp(b[p * n + j]);
        }
}
inline void asc_copy_l0c2ub(float* target, float* src, unsigned cols, unsigned rows, unsigned pitch, int,
                            unsigned lane, asc_dual_dst_mode, asc_unit_flag_mode, asc_quant_mode,
                            asc_relu_pre_mode, bool, bool, bool, bool) {
    auto offset = reinterpret_cast<uint8_t*>(target) - host::team->ub[0];
    host::check(lane < 2 && offset >= 0 &&
                static_cast<size_t>(offset) + ((rows - 1) * pitch + cols) * 4 <= sizeof(host::team->ub[0]));
    auto* out = reinterpret_cast<float*>(host::team->ub[lane] + offset);
    for (unsigned r = 0; r < rows; ++r)
        std::memcpy(out + r * pitch, src + r * cols, cols * 4);
}
inline void asc_copy_ub2l1(void* dst, void* src, int count, int size, int gap, int step) {
    for (int i = 0; i < count; i++)
        std::memcpy(static_cast<uint8_t*>(dst) + i * (size + step) * 32,
                    static_cast<uint16_t*>(src) + i * (size + gap) * 16, size * 32);
}
inline void asc_copy_ub2ub(void* dst, void* src, int count, int size, int src_gap, int dst_gap) {
    for (int i = 0; i < count; i++)
        std::memcpy(static_cast<uint8_t*>(dst) + i * (size + dst_gap) * 32,
                    static_cast<uint8_t*>(src) + i * (size + src_gap) * 32, size * 32);
}
inline void asc_copy_gm2ub_align(float* d, float* s, unsigned bytes) { std::memcpy(d, s, bytes); }
inline void asc_copy_ub2gm_align(float* d, float* s, unsigned bytes) { std::memcpy(d, s, bytes); }
inline vector_bool asc_create_mask_b32(int n) {
    vector_bool m{};
    std::fill_n(m.begin(), n, true);
    return m;
}
inline vector_float splat(float v) {
    vector_float a;
    a.fill(v);
    return a;
}
inline vector_float asc_duplicate_scalar(float v, vector_bool) { return splat(v); }
inline vector_float asc_duplicate(vector_float a, vector_bool) { return splat(a[0]); }
inline vector_float asc_loadalign_brc_elem(float* x) { return splat(*x); }
inline vector_float asc_loadalign(float* x) {
    vector_float a;
    std::copy_n(x, 64, a.begin());
    return a;
}
inline void asc_storealign(float* dst, vector_float a, vector_bool m) {
    for (int i = 0; i < 64; i++)
        if (m[i])
            dst[i] = a[i];
}
inline void asc_storealign_pack(uint32_t* dst, vector_uint32_t a, vector_bool) {
    for (int i = 0; i < 64; i++)
        reinterpret_cast<uint16_t*>(dst)[i] = a[i];
}
inline vector_bfloat16_t asc_float2bfloat16_rn(vector_float a, vector_bool, int) {
    vector_bfloat16_t x;
    for (int i = 0; i < 64; i++)
        x[i] = host::bf(a[i]);
    return x;
}
#define BIN(name, expr)                                                                                      \
    inline vector_float name(vector_float x, vector_float y, vector_bool m) {                                \
        for (int i = 0; i < 64; i++) {                                                                       \
            if (m[i])                                                                                        \
                x[i] = (expr);                                                                               \
        }                                                                                                    \
        return x;                                                                                            \
    }
BIN(asc_add, x[i] + y[i])
BIN(asc_mul, x[i] * y[i])
BIN(asc_sub, x[i] - y[i])
BIN(asc_div, x[i] / y[i])
BIN(asc_max, std::max(x[i], y[i]))
inline vector_float asc_select(vector_float x, vector_float y, vector_bool m) {
    for (int i = 0; i < 64; i++)
        if (m[i])
            y[i] = x[i];
    return y;
}
#undef BIN
inline vector_bool asc_lt(vector_float x, vector_float y, vector_bool m) {
    for (int i = 0; i < 64; i++)
        m[i] = x[i] < y[i];
    return m;
}
inline vector_float asc_reduce_max(vector_float a, vector_bool) {
    return splat(*std::max_element(a.begin(), a.end()));
}
inline vector_float asc_reduce_sum(vector_float a, vector_bool) {
    float z = 0;
    for (float v : a)
        z += v;
    return splat(z);
}
inline vector_float asc_exp(vector_float a, vector_bool) {
    for (float& v : a)
        v = std::exp(v);
    return a;
}

using vector_int32_t = std::array<int32_t, 64>;
inline vector_int32_t asc_loadalign(int32_t* x) {
    vector_int32_t v;
    std::copy_n(x, 64, v.begin());
    return v;
}
inline vector_int32_t asc_duplicate_scalar(int32_t v, vector_bool) {
    vector_int32_t x;
    x.fill(v);
    return x;
}
inline vector_bool asc_lt(vector_int32_t a, vector_int32_t b, vector_bool m) {
    for (int i = 0; i < 64; i++)
        m[i] = a[i] < b[i];
    return m;
}
template <class T> inline void asc_copy_gm2ub_align(T* d, T* s, unsigned bytes) { std::memcpy(d, s, bytes); }
