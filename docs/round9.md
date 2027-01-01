# Round 9 — AIV1 阶段流水重叠与槽位批量预取

Round 8 在 Rows=64 双查询半区上把 KV gather/staging 从纯 row-major + 32 次散写（panelrow, 62.2 µs）和纯 UB→UB NZ 转换（ubnzrow, 62.1 µs）改为混合布局（hybridrow, 58.47 µs）。Round 9 继续针对 AIV1 关键路径（hybrid 下 vec=20.13 µs、MTE3=12.53 µs、MTE2=13.30 µs、scalar=14.82 µs，duration=58.47 µs，fixpipe=43.62 µs）。

## 实验

| 变体 | 改动 | h64 duration (mean) | 结论 |
|---|---|---:|---|
| hybridrow (R8) | 基线 | 58.47 µs | 保留 |
| idsall | 全部 tile 的 slot id 预取到 UB（IdTiles=64，32 KiB，单次 FENCE MTE2→S） | 57.87 µs | 采纳 |
| idsall+unroll4 | gather 循环 `#pragma unroll 4` | 58.74 µs | 拒绝（scalar 降到 12.93 µs，但 MTE3 升到 13.25 µs） |
| swap | panel 半区先发、ub2ub 半区后发 | 59.25 µs | 拒绝 |
| overlap (R9) | 保持半区顺序，先排 ub2ub V，再排 panel MTE3，最后才发 bulk ub2l1；让前半区 V 与后半区 panel MTE3 真正重叠 | **56.70 µs** | **采纳** |

overlap 事件顺序（每 tile）：
1. 半区 0：gather → notify MTE2→V → ub2ub NZ → notify V→MTE2(rowfree) → notify V→MTE3(NZ ready)，**不立即发 bulk**；
2. 半区 1：gather → notify MTE2→MTE3 → 32 次 panel 散写到 L1 → notify MTE3→MTE2(rowfree)；
3. 回到半区 0 的 bulk：wait V→MTE3(NZ ready) → 单次 2 KiB burst 写 L1 → notify MTE3→V(NZ free)。

原顺序中 bulk 位于半区 0 末尾且与 V 有依赖，MTE3 FIFO 被 bulk 阻塞，后半区 panel MTE3 无法与前半区 V 重叠；新顺序使固定依赖仍在（host model 顺序语义不变），但硬件 MTE3/V 并行度提高。

overlap profiling：fixpipe 42.12 µs、MTE1 22.7 µs、mac 18.9 µs、vec 20.12 µs、MTE3 12.82 µs、MTE2 12.30 µs、scalar 14.80 µs。

## 正确性与性能

- Host：`pytest -q` 45 passed；`verify.sh host --suite matrix --replays 1` PASS。
- NPU：smoke PASS；`verify.sh npu --suite matrix --replays 5` PASS（含 packed/bit-equal）；`check64.py` 五条路径 maxdiff 0.00034、planbit True。
- 14 组 throughput p50（`report_round9.json`），关键结果：

| Batch | Head | TopK | R8 pingpong | **R9 pingpong** | 变化 |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 512 | 60.79 µs | **59.68 µs** | -1.8% |
| 64 | 64 | 2304 | 185.40 µs | **173.73 µs** | -6.3% |
| 64 | 32 | 512 | 116.44 µs | **106.15 µs** | -8.8% |
| 64 | 16 | 512 | 235.34 µs | **211.83 µs** | -10.0% |
| 64 | 8 | 512 | 474.73 µs | **422.30 µs** | -11.0% |
| 16 | 8 | 512 | 29.59 µs | **27.99 µs** | -5.4% |

主指标 Batch64/Head64/TopK512 从 301.04 µs（Round 0）降至 **59.68 µs**（约 5.04×）。
