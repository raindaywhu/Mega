#pragma once
#include "v9_config.hpp"
// 0 keeps the v9 edge. 1 uses one Q fence, 2 splits the two head waves.
// W selects B64 prefetch or two M32 Wv tiles. HC=1 is output-side only.
#ifndef MEGA_V10_Q
#define MEGA_V10_Q 2
#endif
#ifndef MEGA_V10_W
#define MEGA_V10_W 32
#endif
#ifndef MEGA_V10_HC
#define MEGA_V10_HC 2
#endif
static_assert(MEGA_V10_Q>=0 && MEGA_V10_Q<=2);
static_assert(MEGA_V10_W==0 || MEGA_V10_W==32 || MEGA_V10_W==64);
static_assert(MEGA_V10_HC>=0 && MEGA_V10_HC<=2);
static_assert(MEGA_V9_SYNC==3 || !(MEGA_V10_Q || MEGA_V10_W || MEGA_V10_HC));
