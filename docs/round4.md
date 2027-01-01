# Round 4 — profiling-driven gather experiments and trailing empty-tile skip

Environment unchanged: CANN `9.3.0.P253`, `SOC_VERSION=ascend950dt_9582`,
torch `2.13.0+cpu`, torch_npu `2.13.0.post1+dev20261216`, Ascend950DT (32 cube / 64 vector,
UB 253,952 B, L0A/L0B 64 KiB, L0C 256 KiB, L1 512 KiB), `nproc=1`, 8 cards.

Goal metric: Batch 64, Head 64, TopK 512, best plan p50
(**round 3: 151.93 µs**, round 4: **137.67 µs**, −9.38%).

## A. Rejected experiments around the gather / fixpipe path

Round 3 profiling still showed `aic_fixpipe` at 0.954 and `aiv_scalar` at 0.461.
Several targeted experiments were profiled on `synthetic(64,64,512,1024)` (`h32`,
pingpong, n=30) before choosing the kept change:

| experiment | change | result | decision |
| --- | --- | --- | --- |
| raw NZ fixpipe | `asc_copy_l0c2ub(enable_nz2nd=false)`, `dst_stride=padded_M*16` | fixpipe busy time unchanged (~143 µs), no gain | rejected |
| split-M dual destination | `DUAL_DST_SPLIT_M` for QK/PV fixpipe | fixpipe busy time unchanged, no gain | rejected |
| L0C→L1 fixpipe | QK/PV fixpipe writes to free L1 instead of UB | fixpipe busy time same; extra L1→UB hop not useful | rejected |
| AIC `asc_copy_gm2l1_nd2nz` gather (depth-3 plans) | AIC MTE2 gathers KV rows directly, AIV1 idle, L1 buffers zeroed once, local MTE2/MTE1 events | duration 302 µs vs 149.57 µs, `aic_scalar` ~93 µs: selected slot runs are mostly length 1, so per-row ND2NZ commands are too fine-grained | rejected |
| panel-first `ub2l1` scatter (Stripe 64) | UB→L1 copies one 64-row panel per call, contiguous writes; invalid rows zero-filled from GM | duration 345 µs, AIV MTE2 139 µs (padding loads + UB strided reads contend); worse on every pipe | rejected |
| larger staging stripe (Stripe 32, row-first scatter) | unchanged row scatter, larger double buffer | ~148.5 µs vs 149.57 µs, within run-to-run spread | not kept |

Diagnostic (not a candidate): deleting AIV1's `asc_copy_ub2l1` scatter entirely dropped
the profiled kernel to ~105 µs, confirming the 128-row UB→L1 scatter is the dominant
AIV1 cost. All layout-preserving alternatives tried above were slower; retaining the
existing scatter was correct.

## B. Accepted: skip a trailing tile whose every slot is masked

The padded slot layout appends rows filled with `-1`; for the throughput shapes
(`topk=512` → width 768 → 6 tiles; `topk=2048` → width 2304 → 18 tiles) the final tile is
entirely empty. Under the existing numeric contract an empty tile has zero mass and zero
numerator, so its QK/PV/softmax/gather work is a no-op.

Implementation:
- At team start AIV0 and AIV1 load the last tile's 128 ids (512 B) into UB and evaluate
  validity with a vector pass (`live_vec`: two vector loads comparing
  `-1 < id < bound`, `bound = tile == 1 ? win_rows : cmp_rows`); host tests use a direct
  scalar scan instead.
- AIV0 writes the 0/1 flag into the first 32 B of that team's output region and signals
  AIC with intra event 0; AIC reads it back before selecting the active tile count.
  AIV1 computes the same flag independently in parallel.
- If the trailing tile is empty, `active = count - 1` for AIC issue and AIV1 `stage_pages`;
  `score_tile`/`value_tile` guard `tile >= count`, `normalize` skips the tile, and
  `accumulate` calls `finalize_empty` (the exact sink/merge finalize with zero current
  mass/numerator) so the FP32 merge order of the remaining tiles is unchanged.
- If the trailing tile is live (e.g. matrix case `(2, 8, 513)`), nothing changes.
- No UB/L1/L0C budget change and no change to `plans.inc` / the five plan issue orders.

Cost of detection/handshake is a few microseconds; hardcoding the skip gave 134.5 µs
profiled, the full implementation gives 137.4 µs median in the quick profiler and
134.78 µs mean in the final profile, so the skip still nets ~10% on the main metric.

### Verification (clean rebuild of `host.so` / `mega.so`, no warnings)

- Host pytest: **44 passed** (`/tmp/pt_r4.log`).
- Host matrix `--replays 1`: **PASS**, 10 cases / **85 checks**,
  `results/20270101T081000Z-93488/report.json`; max abs error vs dense `0.00205`,
  vs tiled `8.6e-6`; all plan checks bit-equal to `h8_serial`.
- NPU smoke: **PASS** `results/20270101T081043Z-95746/report.json`.
- NPU matrix `--replays 5`: **PASS** `results/20270101T081112Z-95916/report.json`,
  covering both empty trailing tiles and the live-tail case `(2, 8, 513)`.
- NPU throughput: **PASS 14/14** `results/20270101T081147Z-96381/report.json`,
  params `{'suite':'throughput','paged_only':True,'warmup':10,'samples':20,'burst':10,'replays':2,'seed':1024}`.

### Throughput p50 (µs), round 3 vs round 4

| tokens | heads | topk | round 3 best | round 4 best | Δ | round 4 best plan |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 8 | 512 | 39.22 | **34.75** | −11.38% | h8_pingpong |
| 32 | 8 | 512 | 40.55 | **35.94** | −11.37% | h8_pingpong |
| 64 | 8 | 512 | 75.95 | **67.05** | −11.72% | h8_pingpong |
| 128 | 8 | 512 | 159.98 | **149.91** | −6.30% | h8_pingpong |
| 16 | 16 | 512 | 39.77 | **35.27** | −11.32% | h16_pingpong |
| 32 | 16 | 512 | 40.79 | **36.33** | −10.94% | h16_pingpong |
| 64 | 16 | 512 | 76.34 | **69.71** | −8.69% | h16_pingpong |
| 128 | 16 | 512 | 167.13 | **149.78** | −10.38% | h16_pingpong |
| 16 | 64 | 512 | 41.42 | **37.72** | −8.93% | h32_pingpong |
| 32 | 64 | 512 | 77.54 | **70.39** | −9.22% | h32_pingpong |
| 64 | 64 | 512 | 151.93 | **137.67** | **−9.38%** | h32_pingpong |
| 128 | 64 | 512 | 342.15 | **312.78** | −8.58% | h32_pingpong |
| 64 | 16 | 2048 | 284.26 | **274.93** | −3.28% | h16_pingpong |
| 64 | 64 | 2048 | 561.08 | **549.81** | −2.01% | h32_lookahead |

All topk-512 cases improve 6.3–11.7% (one of six tiles skipped); topk-2048 improves
2.0–3.3% (one of eighteen tiles skipped). `h16` 64×2048 switches to `h16_pingpong` and
64×64×2048 to `h32_lookahead` by small margins.

### Profile (synthetic 64×64×512, pingpong, n=30, `/mnt/shared/c00507245/mega/profile_round4_final/`)

| variant | duration mean µs | fixpipe µs (ratio) | mac µs | mte1 µs | aiv_scalar µs (ratio) | aiv_mte2 µs | aiv_mte3 µs | aiv_vec µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h8 (R3: 566.14) | 507.36 | 490.05 (0.966) | 54.59 | 71.07 | 231.08 (0.462) | 178.71 | 120.51 | 13.70 |
| h16 (R3: 287.45) | 257.68 | 245.66 (0.955) | 27.55 | 35.62 | 116.30 (0.460) | 88.09 | 62.93 | 11.10 |
| **h32** (R3: 149.57) | **134.78** | 125.23 (0.931) | 17.44 | 18.26 | 59.90 (0.454) | 44.07 | 31.43 | 9.72 |

All pipes shrink by roughly the skipped work; `aiv_mte2` of h32 is flat (44.07 vs
43.58 µs) because the tail-id scan adds a small load while one 128-row KV tile is skipped.
The remaining profile shape is unchanged: fixpipe 0.93, AIV scalar ~0.45.

## C. Round-4 artifacts

- Code: `csrc/paged.hpp` (only source change this round), `docs/round4.md`,
  `docs/validation.md`.
- Reports: NPU smoke `results/20270101T081043Z-95746/report.json`, NPU matrix
  `results/20270101T081112Z-95916/report.json`, throughput
  `results/20270101T081147Z-96381/report.json`; host matrix
  `results/20270101T081000Z-93488/report.json`.
- Profiling data: `/mnt/shared/c00507245/mega/profile_round4_final/{h8,h16,h32}/`;
  profiling script outside the repo at `/mnt/shared/c00507245/mega/profile_round4.py`.
- Local handoff: `handoff/round4/`.
