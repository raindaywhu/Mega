# Round 6 — 与社区原生 QSMLA 的同口径基线和尾部 drain 修复

环境不变：CANN `9.3.0.P253`，`SOC_VERSION=ascend950dt_9582`，torch `2.13.0+cpu`，
torch_npu `2.13.0.post1+dev20261216`，Ascend950DT（32 cube / 64 vector，UB 253,952 B，
L0A/L0B 64 KiB，L0C 256 KiB，L1 512 KiB），`nproc=1`，8 卡。本轮在 node16 的同型号
950DT 上完成（设备空闲）。

本轮不改变 kernel 数值契约（保持 BF16 输入、FP32 概率/PV 中间与输出路径，**不**走
会降低精度的 BF16/FP16 fixpipe 中间传输）；按用户确认，最终融合范围覆盖
Indexer/TopK、量化解包、投影等全部阶段。Round 6 先建立社区原生算子的同形状基线。

## A. 公开基线：vLLM-Ascend / CANN 原生 QSMLA

使用容器内已安装的 vLLM-Ascend（commit `4ec488863`）实际调用的原生算子：
`ops.mixed_quant_sparse_flash_mla_metadata` + `ops.mixed_quant_sparse_flash_mla`
（`quant_mode=1`，A5 mixed-quant sparse flash MLA 路径），基准脚本在仓库外
`/mnt/shared/c00507245/mega/bench_native_qsmla.py`。

同口径 fixture 对齐 `synthetic(64, 64, 512, 1024)`：

- `q` TND `[64, 64, 512]` BF16，64 个 query token × 64 heads，`cu_seqlens_q=[0..64]`；
- `ori` 窗口 128 个显式稀疏列，`cmp` 压缩 512 个显式稀疏列，均无 mask；
- `layout_q="TND"`、`layout_kv="PA_BBND"`，block_size=128；页池与 Mega 相同：
  ori 128 页、cmp 320 页；block table `[64,2]` / `[64,5]`；
- `sinks[64]` FP32，`softmax_scale=512**-0.5`；
- 原生量化缓存行格式：ORI FP8（544 B/行：512 B 数据 + 16 个 BF16 scale），
  CMP FP4（320 B/行：256 B packed 数据 + 32 个 BF16 scale）；fixture 使用
  合法有限常量值（FP8 E4M3 1.0、FP4 1.0、scale=1.0）与随机页表/稀疏索引，输出
  `[64,64,512]` BF16、全部 finite、max=1.0；
- 原生单次调用包含混合反量化，Mega 当前是 BF16 缓存严格精度路径；两者精度契约
  和缓存格式不同，因此这是“同形状/同页表/同稀疏列数/同 sink/同窗口”的原生社区
  基线，不是逐 bit 等价的数值基线。
- 原生 metadata 用 `ops.mixed_quant_sparse_flash_mla_metadata` 单独生成；
  attention 的定位用 `torch_npu.profiler` 的 `kernel_details.csv`，事件计时用同一
  warmup=10/samples=20/burst=10 口径，并额外报告 NPU Graph replay p50（引擎实际
  decode 路径会图捕获，避免 Python wrapper 的主机开销）。

### 原生 QSMLA 实测（node16，card 0）

- metadata 生成（主机 wall 含同步）：p50 **59.04 µs**，min 56.23 µs；
- attention 原生 eager wrapper 事件 p50 **669.73 µs**（主机校验 + workspace 分配约
  677 µs/call，占主导）；NPU Graph replay 事件 p50 **29.14 µs**，min 28.57 µs；
- attention kernel duration（profiler，30 个 kernel 样本）：median **24.14 µs**，
  mean 24.31 µs，min 23.62 µs；
- profiling 平均占比：`aic_mac 0.5605`、`aic_mte1 0.5114`、`aic_fixpipe 0.5047`、
  `aiv_vec 0.5659`、`aiv_scalar 0.6683`、`aiv_mte2 0.4813`、`aiv_mte3 0.3901`；
  `aic_fixpipe_time 12.09 µs`、`aiv_scalar_time 15.13 µs`、
  `aiv_mte2_time 10.89 µs`、`aiv_vec_time 12.80 µs`。

### 与 Mega 当前主方案对照（同形状 64×64×512）

| 指标 | Mega Round 6（Clean + tail-drain fix） | 原生 QSMLA quant_mode=1 | 对比 |
| --- | --- | --- | --- |
| 事件 p50（warmup10/samples20/burst10） | **78.733 µs**（h64_pingpong） | 669.73 µs（Python eager，主机开销主导） | 不可用于 kernel 比较 |
| NPU Graph replay 事件 p50 | 无图捕获路径（ctypes 低主机开销，事件 p50≈kernel） | 29.14 µs | 原生 **2.70×** 快 |
| Profiler kernel median | **74.09 µs** | **24.14 µs** | 原生 **3.07×** 快 |
| kernel 内 fixpipe 时间 | 59.51 µs（ratio 0.8056） | 12.09 µs（ratio 0.5047） | 原生 **4.9×** 低 |
| kernel 内 AIV scalar 时间 | 32.02 µs（ratio 0.4520） | 15.13 µs（ratio 0.6683） | 原生 **2.1×** 低 |
| kernel 内 MTE2 时间 | 22.48 µs（ratio 0.3174） | 10.89 µs（ratio 0.4813） | 原生 **2.1×** 低 |
| kernel 内 AIV vec 时间 | 10.51 µs（ratio 0.1483） | 12.80 µs（ratio 0.5659） | 原生反量化开销更高 |
| KV 缓存行 | BF16 1024 B/行（Mega 当前合成） | FP8 544 B/行（ori）+ FP4 320 B/行（cmp） | 原生 KV 读取约 1/3 |
| 输出/中间精度 | BF16 输入，FP32 概率/PV 中间 | 混合量化缓存反量化 + BF16 输出 | 非逐 bit 同精度 |

结论：

1. 社区原生 QSMLA 在这个形状下比 Mega 当前 BF16 kernel 快约 **3.0×**
   （kernel duration 24.14 vs 74.09 µs；图捕获事件 29.14 vs Mega 事件 78.733 µs）。
   差距不是单点小优化：原生 fixpipe 时间只有约 12 µs（Mega 59.5 µs），同时 KV
   MTE2 约减半（量化缓存），AIV 反量化 vec 反而略高（12.8 vs 10.5 µs）。这说明
   Mega 下一步需要同时解决 **FP32 中间结果 fixpipe 搬运量** 和 **BF16→原生量化
   缓存格式/反量化 + 页表路径**，并借助原生算法的 L0C/分块结构减少每 tile 的
   FP32 回写。
2. 原生 eager wrapper 的 670 µs 不是 kernel 性能：其主机开销来自每 call 的 Python
   校验与 workspace `torch.empty`；vLLM 引擎走 NPU Graph 后只剩 29 µs。Mega 的
   ctypes ABI 路径主机开销低，因此 `mega_paged` 事件 p50（78.733 µs）与 profiler
   kernel（74.09 µs）接近。
3. 原生 metadata 生成需另计：单次 wall p50 约 59 µs；实际引擎中按请求/层摊销，
   不能简单加到 attention kernel 上。Mega 当前的 slots 预解析不计入 kernel 事件，
   因此后续做引擎 replay 时需把 metadata/slots 解析放在同一层口径下对比。

## B. 正确性/稳定性修复：Dual 尾块 drain 握手

在干净 Round 5 源码上重跑 host matrix 时复现了主机模型偶发 `mega_paged rc=2
(host protocol)`：`Dual (Rows==64)` 尾部全空 tile 的 `finalize_empty` 在 AIV0 上没有
任何等待，连续两次 `DONE_PAIR (id=7)` 到达；主机功能模型的事件标志不是计数信号量，
偶发触发双重到达断言。修复与 Round 5 结构一致：

- `csrc/paged.hpp` 中 `Dual` 路径对已判定完全不活跃的尾对（`i>>1 >= active`）
  不再让 AIC 等待 `DONE_PAIR`，AIV0 也不再在该尾对发送 `DONE_PAIR`；尾对的
  `Final`/`finalize_empty` 仍按原流程执行，数值与 bit-equal 不变；
- 单半块路径（Rows 8/16/32）不变；未引入任何事件 ID 变化或新 local event。

## C. 验证（`host.so` / `mega.so` 重新编译）

- Host pytest：**45 passed**（16.63 s）。
- Host matrix `--replays 1`：**PASS**，11 组 / 107 检查，
  `results/20270101T123308Z-25995/report.json`（修复后 host matrix 稳定通过；
  修复前干净源码该次矩阵在 `h64_serial` 偶发 rc=2，已验证为上述主机事件模型竞态）。
- NPU smoke：**PASS** `results/20270101T123357Z-29777/report.json`。
- NPU matrix `--replays 2`：**PASS**，
  `results/20270101T123431Z-30249/report.json`（含 `(4,64,512)` h64 与
  `(2,8,513)` live-tail）。
- NPU throughput：**PASS 14/14**，
  `results/20270101T123506Z-30721/report.json`，
  `warmup=10, samples=20, burst=10, replays=2`。

Round 6 基线 14 组吞吐最好 p50（µs，node16）：

| rows/heads/width | best plan | p50 µs |
| --- | --- | --- |
| 16/8/768 | h8_pingpong | 36.080 |
| 32/8/768 | h8_pingpong | 37.484 |
| 64/8/768 | h8_pingpong | 68.746 |
| 128/8/768 | h8_pingpong | 144.625 |
| 16/16/768 | h16_pingpong | 36.231 |
| 32/16/768 | h16_pingpong | 37.334 |
| 64/16/768 | h16_pingpong | 68.799 |
| 128/16/768 | h16_pingpong | 152.766 |
| 16/64/768 | h32_pingpong | 38.596 |
| 32/64/768 | h64_pingpong | 40.471 |
| 64/64/768 | **h64_pingpong** | **78.733**（主指标） |
| 128/64/768 | h64_pingpong | 169.049 |
| 64/16/2304 | h16_pingpong | 278.215 |
| 64/64/2304 | h64_pingpong | 287.391 |

Profiling（clean + tail-drain fix，h64 主形状，`profile_r4test_round6`）：
kernel median **74.09 µs**（mean 74.24，min 72.85），
`aic_fixpipe_ratio 0.8056`（59.51 µs）、`aiv_scalar_ratio 0.4520`（32.02 µs）、
`aiv_mte2_ratio 0.3174`（22.48 µs）、`aiv_mte3_ratio 0.2462`（17.44 µs）、
`aiv_vec_ratio 0.1483`（10.51 µs）。与修复前 `baseline16` 的 median 74.44 µs、
fixpipe 60.03 µs 一致（在噪声内），证明尾块握手修复不影响主路径性能；主指标
事件 p50 78.733 µs 与 77.002 µs（同一 clean 源码另一次测量）约 ±2% 波动。

## D. 下一轮（Round 7）方向

1. 分析原生 QSMLA 的 FP32 fixpipe 仅 12 µs 的原因：重点看其 L0C/PV 归约与
   sparse 分块结构，评估 Mega 在不降低精度的前提下减少每 tile FP32 回写的
   单 kernel 结构（例如全 tile 概率/两阶段归约、L0C 累加/PV 合并与 UB 布局）；
   当前 Mega fixpipe 59.5 µs 是 3× 差距的最大来源。
2. 接入 V4.1 原生量化缓存（MXFP4/MXFP8 语义）与页表/稀疏索引路径，在 AIV1
   做反量化，保持与参考社区实现一致的量化精度；先完成工程接入和逐 plan
   bit-equal/矩阵回归，再用同形状 profiling 对比 24 µs 原生基线。
3. 将 `mega_paged` / `mega_v41` / `DualBank` 的公共路径收敛，并按 profiling
   证据推进全融合（Indexer/TopK、量化解包、投影）；每一轮继续按文档重编、
   跑 host pytest + NPU smoke/matrix、14 组 p50 与 profiling 并记录。
