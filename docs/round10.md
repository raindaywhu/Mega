# Round 10 — 相邻槽位成对合并 gather 与 48/80 混合比例试验

Round 9 后 AIV1 关键路径 profiling：duration 56.70 µs，fixpipe 42.12 µs、vec 20.12 µs、MTE3 12.82 µs、MTE2 12.30 µs、scalar 14.80 µs。Round 10 针对 gather 指令数与 scalar 开销。

## 实验（h64 快速 profiling）

| 变体 | 改动 | h64 duration (mean) | 结论 |
|---|---|---:|---|
| Round 9 | overlap + idsall | 56.70 µs | 基线 |
| **pair (R10)** | 每 2 行检查 `id1 == id0+1`，连续时合并为 2 KiB `gm2ub_align`，否则退回 2×1 KiB | **55.98 µs** | **采纳** |
| pair + unroll 2 | gather 循环 `#pragma unroll 2` | 56.17 µs（median 55.81） | 拒绝（与 pair 在噪声内，保留简单版本） |
| ratio48 | ub2ub 48 行 / panel 80 行（37.5/62.5） | 58.49 µs | 拒绝（vec 降至 18.48 µs，但 MTE1 0.407→0.434、MTE3 12.5→13.6 µs，整体变差） |

pair 版 profiling：fixpipe 41.20 µs、MTE1 22.8 µs、vec 20.13 µs、MTE3 12.50 µs、MTE2 10.44 µs、scalar 10.80 µs。scalar 14.80→10.80 µs、MTE2 12.30→10.44 µs。

## 正确性与性能

- Host：`pytest -q` 45 passed；host matrix PASS。
- NPU：smoke PASS；`verify.sh npu --suite matrix --replays 5` PASS（packed/bit-equal 全通过）。
- 14 组 throughput p50（`report_round10.json`）：

| Batch | Head | TopK | R9 pingpong | **R10 pingpong** | 变化 |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 512 | 59.68 µs | **58.52 µs** | -2.0% |
| 64 | 64 | 2304 | 173.73 µs | **170.04 µs** | -2.1% |
| 64 | 32 | 512 | 106.15 µs | **104.68 µs** | -1.4% |
| 64 | 16 | 512 | 211.83 µs | **207.49 µs** | -2.0% |
| 64 | 8 | 512 | 422.30 µs | **415.30 µs** | -1.7% |
| 16 | 8 | 512 | 27.99 µs | **27.91 µs** | -0.3% |

主指标 Batch64/Head64/TopK512 累计从 301.04 µs（Round 0）降至 **58.52 µs**（约 5.14×）。
