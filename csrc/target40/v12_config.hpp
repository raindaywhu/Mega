#pragma once
#include "v11_config.hpp"
// 1 joins both MidStored credits, 2 forwards contiguous K ranges.
// QA 1 groups the 32 M2 writers. QA 2 instead uses four M16 writers.
// LEAD holds an initial window of K256 weights in the existing L1 ring.
#ifndef MEGA_V12_WO
#define MEGA_V12_WO 2
#endif
#ifndef MEGA_V12_QA
#define MEGA_V12_QA 1
#endif
#ifndef MEGA_V12_LEAD
#define MEGA_V12_LEAD 4
#endif
static_assert(MEGA_V12_WO>=0 && MEGA_V12_WO<=2);
static_assert(MEGA_V12_QA>=0 && MEGA_V12_QA<=2);
static_assert(MEGA_V12_LEAD==0 || MEGA_V12_LEAD==2 || MEGA_V12_LEAD==4);
static_assert(!MEGA_V12_LEAD || MEGA_V11_WV==1);
static_assert(!MEGA_V12_QA || MEGA_V11_QKV!=0);
static_assert(!(MEGA_V12_WO || MEGA_V12_QA || MEGA_V12_LEAD) ||
              (MEGA_V10_Q==1 && MEGA_V10_W==64 && MEGA_V10_HC==1 && MEGA_V9_SYNC==3));
