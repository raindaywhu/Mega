# Round 3 — PV fixpipe layout trials and 32-row query groups

Environment unchanged: CANN `9.3.0.P253`, `SOC_VERSION=ascend950dt_9582`,
torch `2.13.0+cpu`, torch_npu `2.13.0.post1+dev20261216`, Ascend950DT (32 cube / 64 vector,
UB 253,952 B, L0A/L0B 64 KiB, L0C 256 KiB, L1 512 KiB), `nproc=1`, 8 cards.

Goal metric: Batch 64, Head 64, TopK 512, best plan p50
(**round 2: 289.55 µs**, round 3: **151.93 µs**, −47.53%).

## A. Rejected: three PV fixpipe output layouts

Round 2 profiling showed `aic_fixpipe` at 0.974 pipe ratio. I tried reducing the number
of PV fixpipe sends per tile while preserving the numeric contract.

| variant | change | main case p50 (µs) | Δ vs round 2 |
| --- | --- | ---: | ---: |
| 1 | 2×256-col PV chunks, one send each, no L0B ping-pong | 292.99 | +1.19% |
| 2 | 2×256-col PV chunks + 64-key L0B ping-pong | 292.22 | +0.92% |
| 3 | single 512-col fixpipe send after four 128-col MMADs | 290.91 | +0.47% |

All three passed host pytest (44 passed), NPU smoke and matrix (bit-equal), and
throughput 14/14 (reports `results/20270101T011853Z-40576`,
`results/20270101T012900Z-43837`, `results/20270101T013831Z-53989`), but neither the main
case nor any of the 14 p50s improved. The wider L0C send disturbed the issue/drain schedule
more than the saved fixpipe calls, so the round-2 per-chunk sends were kept. All three
variants were reverted.

## B. Accepted: 32 query rows per team (`group_heads=32`)

Round 2 showed duration scales with the number of teams (8 → 16 rows halved teams and
p50). A 32-row group halves the 64/64/512 team count again (256 → 128 teams, 8 → 4 waves
of 32 resident blocks).

### Layout budget (actual 950DT limits)

| buffer | 32-row budget | limit |
| --- | ---: | ---: |
| UB: scores 2×16 KiB + probs 2×8 KiB + mask/ids 1 KiB + sink 128 B + stats 2×2 KiB + PV 2×64 KiB + state 32×528×4 B | 253,056 B | 253,952 B |
| L1: Q 32 KiB + probs 2×8 KiB + 3×128 KiB KV | 442,368 B | 524,288 B |
| L0C: 10 chunks × 32×128×4 B | 163,840 B | 262,144 B |
| L0A: 2 sides × 32×128×2 B | 16,384 B | 65,536 B |

Changes:
- `MAXR = 32` for paged layout constants; `paged.hpp` derives all UB offsets from
  `MAXR`, `qk_math`/`pv_math` use padded `M = Rows < 16 ? 16 : Rows` (16 for rows 8/16,
  32 for rows 32), probability and query L1 NZ panels use the padded `M` pitch.
- ISA fixes required for M=32 (verified on device):
  - `asc_copy_l12l0a` now passes `src_stride = dst_stride = M/16` fractals; the old
    constant 1 only works for a 16-row pitch.
  - `asc_copy_l0c2ub` `src_stride` must be the padded M (`16` for rows 8/16, `32` for
    rows 32), in 64-byte units. Passing the old constant 16 with M=32 hung the AIC
    (timeout 507014). With `Rows < 16 ? 16 : Rows` all plans run and match.
- Host ISA model: UB 253,952 B, L0C 262,144 B, `asc_copy_l12l0a` m=1/2 with matching
  strides; `mega_paged` and host `runner.cpp` accept `rows=32`; `PagedAttention` allows
  `group_heads in (8, 16, 32)`; `mega/verify.py` adds `h32` variants when heads divide 32
  and a matrix case `(4, 32, 512)`; `tests/test_attention.py` checks 32-row output is
  bit-equal to the 8-row grouping.

### Verification (all on clean rebuild of `host.so` / `mega.so`, no warnings)

- Host pytest: **44 passed** (`/tmp/pt32d.log`).
- Host matrix `--replays 1`: **PASS**, 10 cases / **85 checks**,
  `results/20270101T021326Z-68110/report.json`; max abs error vs dense `0.00205`,
  vs tiled `8.6e-6` (includes `h32_serial/paired/lookahead/streamed/pingpong` for
  `(4, 32, 512)` and all controls).
- NPU smoke: **PASS** `results/20270101T020912Z-65816/report.json`.
- NPU matrix `--replays 5`: **PASS** `results/20270101T020927Z-65976/report.json`,
  including 5 `h32_*` checks for `(4, 32, 512)` (bit-equal across plans/replays).
- NPU throughput: **PASS 14/14** `results/20270101T020950Z-66449/report.json`,
  params `{'suite':'throughput','paged_only':True,'warmup':10,'samples':20,'burst':10,'replays':2,'seed':1024}`;
  `h32` variants added for every 64-head case and checked against dense/tiled.

### Throughput p50 (µs), round 2 vs round 3

| tokens | heads | topk | round 2 best | round 3 best | Δ | round 3 best plan |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 8 | 512 | 38.87 | 39.22 | +0.90% | h8_pingpong |
| 32 | 8 | 512 | 39.99 | 40.55 | +1.39% | h8_pingpong |
| 64 | 8 | 512 | 75.04 | 75.95 | +1.22% | h8_pingpong |
| 128 | 8 | 512 | 159.06 | 159.98 | +0.58% | h8_pingpong |
| 16 | 16 | 512 | 39.45 | 39.77 | +0.81% | h16_pingpong |
| 32 | 16 | 512 | 40.57 | 40.79 | +0.55% | h16_pingpong |
| 64 | 16 | 512 | 76.16 | 76.34 | +0.23% | h16_pingpong |
| 128 | 16 | 512 | 166.93 | 167.13 | +0.12% | h16_pingpong |
| 16 | 64 | 512 | 76.00 | **41.42** | **−45.49%** | h32_pingpong |
| 32 | 64 | 512 | 146.82 | **77.54** | **−47.19%** | h32_pingpong |
| 64 | 64 | 512 | 289.55 | **151.93** | **−47.53%** | h32_pingpong |
| 128 | 64 | 512 | 671.45 | **342.15** | **−49.04%** | h32_pingpong |
| 64 | 16 | 2048 | 283.43 | 284.26 | +0.29% | h16_lookahead |
| 64 | 64 | 2048 | 1112.78 | **561.08** | **−49.58%** | h32_pingpong |

All 64-head cases use `h32_pingpong` and improve 45.5–49.6%. The 8/16-head cases keep
their round-2 plan and vary by +0.1–1.4%, which matches the run-to-run spread; profiling
means for those layouts are slightly lower than round 2.

### Profile (synthetic 64×64×512, pingpong, n=30, `/mnt/shared/c00507245/mega/profile_round3/`)

| variant | duration mean µs | fixpipe µs (ratio) | mac µs | mte1 µs | aiv_scalar µs (ratio) | aiv_mte2 µs | aiv_mte3 µs | aiv_vec µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h8 (Round 2: 567.43) | 566.14 | 556.97 (0.984) | 64.76 | 86.39 | 261.98 (0.467) | 176.81 | 144.08 | 15.22 |
| h16 (Round 2: 288.95) | 287.45 | 279.59 (0.974) | 32.62 | 43.01 | 132.27 (0.466) | 88.10 | 74.41 | 12.54 |
| **h32** | **149.57** | **142.33 (0.954)** | 21.04 | 22.45 | 66.99 (0.461) | 43.58 | 38.29 | 11.15 |

h32 remains fixpipe-bound (ratio 0.954) with AIV scalar still the largest vector pipe
(0.461). The next lever is the AIV scalar/merge path, or moving gather off AIV MTE2.

## C. Round-3 artifacts

- Code: `csrc/dual_bank.asc`, `csrc/paged.hpp`, `tests/host/host_isa.hpp`,
  `tests/host/runner.cpp`, `mega/attention.py`, `mega/verify.py`,
  `tests/test_attention.py`, `docs/round3.md`, `docs/validation.md`.
- Reports: NPU smoke `results/20270101T020912Z-65816/report.json`, NPU matrix
  `results/20270101T020927Z-65976/report.json`, throughput
  `results/20270101T020950Z-66449/report.json`; host matrix
  `results/20270101T021326Z-68110/report.json`.
- Profiling data: `/mnt/shared/c00507245/mega/profile_round3/{h8,h16,h32}/`.
- Local handoff: `handoff/round3/`.
