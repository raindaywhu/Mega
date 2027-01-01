# Round 26 — 打包路径半区 NZ 转置 + 单次 MTE3 突发，压缩修复流水等待

Round 25（commit `333d43e`）后，打包 MXFP profile 中 `aiv_vec_time`
18.29 µs、`aiv_mte3_time` 20.35 µs、`aic_fixpipe_time` 55.70 µs，
kernel median 73.39 µs；同形状 BF16 主路径 kernel median 55.91 µs。
打包解码向量已不再是主要瓶颈，但 AIV1 仍对两个 64 行半区分别发 32 次
32 B strided `asc_copy_ub2l1` 面板写（每 tile 4096 个小突发），MTE3
碎片化使 KV slot 就绪偏晚。本轮只改打包 staging 的半区 0 布局，恢复
BF16 路径已采用的「UB→UB NZ 转置 + 单次 2 KiB 突发」模式：

- **半区 0 UB→UB 转置**：解码后的 64×512 BF16 row-major 行缓冲
  `Rows=100352` 通过 32 次 `asc_copy_ub2ub` 聚成 NZ 面板缓冲
  `Nz=165888`（复用 Q 上料后的 UB 临时区），再由一次
  `asc_copy_ub2l1`（`D/16` 个 2 KiB 突发）写入 L1 KV ring slot；
  半区 1 继续使用 32 次 strided 面板写；
- **事件协议**：半区 0 转置前等待上一 tile 的 Nz 突发完成
  （`MTE3→V EVENT_ID1`），半区 1 面板写后等待
  `MTE3→V EVENT_ID0` 再复用行缓冲；函数尾部消费最后一个 tile 的
  两个事件，保持跨 team 事件计数平衡；
- BF16 主路径、Dual/non-Dual 逻辑、五计划顺序与数值运算均未改。
  Q 上料、decode、输出反置换继续沿用 Round 25 的 P8' 物理置换。

## 验证

- `build.sh npu` + `build.sh host` 通过。
- Host：`pytest -q` **46 passed**（14.27 s）。
- NPU smoke：`verify.sh npu --device 0 --paged-only` PASS
  （`results/20270101T190507Z-275953/report.json`）。
- NPU matrix：`verify.sh npu --device 0 --paged-only --suite matrix
  --replays 5` PASS（`results/20270101T190528Z-276118/report.json`），
  含 bit-equal 检查。
- 打包路径：5 计划 × 4 宽度组合 × tail 有效/无效共 40 次启动，分别
  在 `group_heads=64`（Dual）、`group_heads=32` 与 `group_heads=8`
  （非 Dual）各跑一轮，**共 120 次全部通过**；计划间 bit-equal，
  maxdiff 0.00191–0.00250，NaN=0（与 Round 25 逐项一致）。
- BF16 主路径、ABI、五计划顺序未改。

## 950DT profiling（64 tokens × 64 heads × topk 512，packed，pingpong，node20 card0）

同一脚本（`profile_r26_hybrid.py`，30 个 kernel 样本）：

| 指标（kernel） | Round 25 | Round 26 | 变化 |
|---|---:|---:|---:|
| duration mean | 73.46 µs | **70.66 µs** | −3.8% |
| duration median | 73.39 µs | **70.52 µs** | −3.9% |
| `aiv_vec_time` mean | 18.29 µs | 27.88 µs | +52.4% |
| `aiv_mte3_time` mean | 20.35 µs | **12.60 µs** | −38.1% |
| `aic_fixpipe_time` mean | 55.70 µs | **52.90 µs** | −5.0% |
| `aiv_scalar_time` mean | 13.56 µs | 13.54 µs | −0.1% |
| `aiv_mte2_time` mean | 11.72 µs | 10.80 µs | −7.9% |

向量侧增加约 9.6 µs（UB→UB NZ 转置），MTE3 释放约 7.8 µs，KV slot
就绪提前使 fixpipe 等待减少约 2.8 µs，净 kernel 缩短约 2.9 µs；打包
MTE3 已降至与 BF16 主路径同形状（12.66 µs）持平。

`packed_bench.py` 单次 Event p50：

| 路径 | Round 25 | Round 26 |
|---|---:|---:|
| BF16 staging | 77.33 µs | 73.46 µs（同机波动） |
| 打包 MXFP | 96.12 µs | **90.37 µs** |
| 打包/BF16 | 1.24× | **1.23×** |

## throughput 14 组 p50（BF16 主路径，final 构建）

`verify.sh npu --device 0 --paged-only --suite throughput --warmup 10
--samples 20 --burst 10 --replays 2` PASS
（`results/20270101T190555Z-276590/report.json`）。本轮仅 `Packed` 模板
实例化改变，BF16 主路径与 Round 25 同机基线差异在 ±0.5% 内（噪声）：

| T | H | TopK | 最低 p50 方案 | p50 (µs) | h16_pingpong (µs) |
|---:|---:|---:|---|---:|---:|
| 16 | 8 | 512 | h8_pingpong | 27.977 | — |
| 32 | 8 | 512 | h8_pingpong | 28.896 | — |
| 64 | 8 | 512 | h8_pingpong | 47.552 | — |
| 128 | 8 | 512 | h8_pingpong | 93.294 | — |
| 16 | 16 | 512 | h16_pingpong | 28.503 | 28.503 |
| 32 | 16 | 512 | h16_pingpong | 29.447 | 29.447 |
| 64 | 16 | 512 | h16_pingpong | 48.684 | 48.684 |
| 128 | 16 | 512 | h16_pingpong | 94.627 | 94.627 |
| 16 | 64 | 512 | h64_pingpong | 31.440 | 95.120 |
| 32 | 64 | 512 | h64_pingpong | 32.469 | 131.279 |
| 64 | 64 | 512 | h64_pingpong | 58.261 | **207.618** |
| 128 | 64 | 512 | h64_pingpong | 113.911 | 411.093 |
| 64 | 16 | 2048 | h16_pingpong | 162.162 | 162.162 |
| 64 | 64 | 2048 | h64_pingpong | 169.869 | 793.332 |

## 已评估未采用

- `paged_diag_r26_nounperm.hpp`：跳过输出反置换，仅用于定位；测得反
  置换约 3.3 µs（vec 1.58 µs），保留正确性不删；
- `paged_r26_dblbuf.hpp`：半区双缓冲行缓冲，profile median 73.64 µs，
  无收益；
- `paged_r26_hybrid2.hpp`：半区 0 NZ 转置 + 双行缓冲 + Q 面板完成事件，
  profile median 70.75 µs，较单缓冲方案无收益且同步更复杂，未采用；
- `asc_mmad_mx` / `asc_transpose` 调研：`asc_mmad_mx` 要求 A/B 两侧
  均为量化 FP8/FP4（含 MX scale），Q 与概率需量化，改变严格数值契约；
  `asc_transpose` 为 16×16 值转置，不适用于本路径的 16 列面板 gather。

## 结论

- 打包半区 0 恢复 NZ UB→UB 转置 + 单次 MTE3 突发，profile kernel
  median 73.39 → **70.52 µs**，`aiv_mte3_time` 20.35 → **12.60 µs**，
  fixpipe 55.70 → **52.90 µs**，packed Event p50 96.12 → **90.37 µs**；
  120 次打包 bit-equal、host 46 项与 NPU smoke/matrix 全部通过，保留。
- 打包 MTE3 已与 BF16 持平，剩余差距主要是 decode/转置向量延迟与 Q
  上料；下一步（Round 27）继续压缩半区 1/转置向量成本与输出反置换，
  并评估原生量化 MMAD 的精度契约边界、推进 Indexer/TopK、投影与单内核
  全融合目标。
