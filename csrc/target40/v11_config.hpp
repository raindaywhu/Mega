#pragma once
// Default to the v10 lean outer edges. Older runners explicitly pass zero
// for v11 and retain their own outer configuration.
#ifndef MEGA_V10_Q
#define MEGA_V10_Q 1
#endif
#ifndef MEGA_V10_W
#define MEGA_V10_W 64
#endif
#ifndef MEGA_V10_HC
#define MEGA_V10_HC 1
#endif
#include "v10_config.hpp"
#ifndef MEGA_V11_HC
#define MEGA_V11_HC 1
#endif
#ifndef MEGA_V11_QKV
#define MEGA_V11_QKV 1
#endif
#ifndef MEGA_V11_WV
#define MEGA_V11_WV 1
#endif
static_assert(0<=MEGA_V11_HC && MEGA_V11_HC<=2);
static_assert(0<=MEGA_V11_QKV && MEGA_V11_QKV<=2);
static_assert(0<=MEGA_V11_WV && MEGA_V11_WV<=2);
static_assert(!(MEGA_V11_HC || MEGA_V11_QKV || MEGA_V11_WV) ||
              (MEGA_V10_Q==1 && MEGA_V10_W==64 && MEGA_V10_HC==1 && MEGA_V9_SYNC==3));
