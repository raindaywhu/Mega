#pragma once
// Only the 40-layer translation unit enables these policies. Diagnostic
// entry points compiled alongside it must explicitly opt in at call sites.
#ifndef MEGA_V9_SYNC
#define MEGA_V9_SYNC 3
#endif
#ifndef MEGA_V9_AHEAD
#define MEGA_V9_AHEAD 1
#endif
#ifndef MEGA_V9_PEAKS
#define MEGA_V9_PEAKS 1
#endif
static_assert(MEGA_V9_SYNC>=0 && MEGA_V9_SYNC<=3);
static_assert(MEGA_V9_AHEAD==0 || MEGA_V9_AHEAD==1);
static_assert(MEGA_V9_PEAKS==0 || MEGA_V9_PEAKS==1);
