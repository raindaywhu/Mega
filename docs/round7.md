# Round 7 — AIV1 取数改为 UB 内 NZ 重排 + 大块 UB→L1

环境同 Round 6：CANN `9.3.0.P253`，`SOC_VERSION=ascend950dt_9582`，
torch `2.13.0+cpu`，torch_npu `2.13.0.post1+dev20261216`，
Ascend950DT（32 cube / 64 vector，UB 253,952 B，L0A/L0B 64 KiB，L0C 256 KiB，
L1 512 KiB）。本轮在 node20 的 950DT（设备 0 空闲）完成。

本轮不改变数值契约（BF16 输入、FP32 概率/PV 中间与输出路径），不修改
`plans.inc`、5 个 plan 的 issue 顺序、ABI、页表语义和 bit-equal 关系；仍为
`mega_paged` 单次 `__mix__(1,2)` 启动的单一 kernel。

## A. 根因定位：fixpipe 慢不是 fixpipe 自身搬运量

Round 6 的原生 QSMLA 同口径对照显示 Mega 主形状 74.09 µs，其中
`aic_fixpipe_time 59.51 µs`；但同形状/同 FP32 PV 回写量的原生 kernel
`aic_fixpipe_time` 仅 12.09 µs。本轮先做了三类隔离诊断（均基于干净 Round 6）：

1. **固定 PV 同步方式**：`pvuf0` 把 PV `asc_mmad` 与 `send_fp32` 的
   `ENABLE_UPDATE` 改为 `DISABLE` + `FENCE(PIPE_M,PIPE_FIX)`；
   主形状 73.64→74.55 µs（rows32 也 +1.3 µs），fixpipe 时间几乎不变。排除
   unit-flag 同步开销。
2. **PV 输出几何/双目的**：`comb64` 把 Dual 两半合并成 M64×N64 八块，
   `splitdst64` 再把 PV `asc_copy_l0c2ub` 改成 `DUAL_DST_SPLIT_M` 发到两个
   AIV；主形状 73.64→73.67→73.11 µs，fixpipe 反而 59.41→65.43→64.50 µs。
   排除 L0C 形状与双目的端口假设；同时 `aic_mte1_time` 22.62→18.46→18.28 µs，
   说明减少 AIC 侧 KV 重复读本身有收益，但当时代价被其他等待抵消。
3. **AIV1 的 KV scatter 争用**：原生 AIV 反量化后直接在 UB 写成 NZ 布局，再用
   大块 `ub2l1`；Mega Round 6 则对每个 KV 行发 1 次 `ub2l1(D/16,1,0,N-1)`，
   每 tile 128 行 × 32 个 32 B 小块散写到 L1（共 4096 个 32 B 写块）。此前
   `nostage_l1` / `aicg` 诊断都已显示：去掉这条散写后 `aic_fixpipe_time`
   可从 59 µs 降到约 32 µs。也就是说 `aic_fixpipe_time` 的大部分是在等
   AIV1 MTE3 小散写造成 L1 争用后延迟的 cube/mmad，而不是 fixpipe 端口本身。

## B. 本轮内核改动（`csrc/paged.hpp`、`tests/host/host_isa.hpp`）

AIV1 `stage_pages` 改为“GM 合并读 → UB 行主序 64 行半块 → UB→UB 转 NZ →
大块 UB→L1”：

- UB 中保留两个 64 行行主序缓冲（各 64 KiB）和一个 64 行 NZ 半块缓冲
  （64 KiB），AIV1 总占用 197,632 B（余量约 56 KiB）；原 16 行双 stripe
  缓冲与 padding 行删除。
- 每个 64 行半块：先用原有合并 `asc_copy_gm2ub_align`（连续物理页仍一次读）
  取到行主序缓冲；无效/越界行直接读 `zero` 页补齐，不再用单独 UB padding 行。
- 新增 `asc_copy_ub2ub`（PIPE_V）做行主序→NZ：每半块 32 次调用
  （`D/16` 个 panel，每次 `burst_count=64, burst_len=1, src_gap=31, dst_gap=0`），
  把 512 列 × 64 行的行主序写成 32 个 NZ panel。
- 每个半块只用 **1 次** `asc_copy_ub2l1`（`burst_count=32, burst_len=64, gap=0,
  step=64`）写出 64 KiB 的 NZ 半块到 L1 的目标 tile pitch；每 tile 从 128×32
  个 32 B 散写块变为 2 次 32×2 KiB 大块写。
- MTE2、UB→UB(V)、UB→L1(MTE3) 之间用 local event 做双缓冲重叠；AIV1 自己的
  UB 缓冲（0..197,632 B）与 AIV0 的 `VectorContext` UB 布局互不重叠，事件 ID
  仍限制在既有 0..3 与 intra 5..15 内；`plans.inc`、ABI、plan 顺序不变。
- Host 功能模型同步补齐 `asc_copy_ub2ub`，并把 `asc_copy_ub2l1` 的源指针
  放宽为 `void*`（与设备 C API 一致），语义按 `burst_len/ src_gap / dst_gap`
  的数据块拷贝实现；未引入任何精度变化。

## C. 验证（`host.so` / `mega.so` 重新编译）

- Host pytest：**45 passed**（14.12 s）。
- Host matrix `--replays 1`：**PASS**（11 组 / 包含 h64 的全矩阵检查），
  `results/20270101T135429Z-149424/report.json`。
- NPU smoke：**PASS** `results/20270101T135524Z-152727/report.json`。
- NPU matrix `--replays 5`：**PASS**，
  `results/20270101T135551Z-153197/report.json`（含 h64、h32、h16、h8 与
  live-tail / 空压缩路 / 乱序页等）。
- NPU throughput：**PASS 14/14**，
  `/mnt/shared/c00507245/mega/report_round7.json`，
  `warmup=10, samples=20, burst=10, seed=1024`。

## D. 吞吐结果（14 组 p50，µs）

同一主机/同一口径的 Round 6 p50 取自 `docs/round6.md`（node16，设备 0；
基准保存报告 `report_round5_throughput.json` 的主指标为 76.34 µs，和
Round 6 数值在 ±2% 波动内）。Round 7 为 node20，warmup10/samples20/burst10。

| rows/heads/topk | best plan | Round 6 p50 | Round 7 p50 | 变化 |
| --- | --- | --- | --- | --- |
| 16/8/512 | h8_pingpong | 36.080 | 31.573 | −12.5% |
| 32/8/512 | h8_pingpong | 37.484 | 32.643 | −12.9% |
| 64/8/512 | h8_pingpong | 68.746 | 60.365 | −12.2% |
| 128/8/512 | h8_pingpong | 144.625 | 122.194 | −15.5% |
| 16/16/512 | h16_pingpong | 36.231 | 31.716 | −12.5% |
| 32/16/512 | h16_pingpong | 37.334 | 32.850 | −12.0% |
| 64/16/512 | h16_pingpong | 68.799 | 60.577 | −11.9% |
| 128/16/512 | h16_pingpong | 152.766 | 122.509 | −19.8% |
| 16/64/512 | h64_pingpong | 38.596 | 35.072 | −9.1% |
| 32/64/512 | h64_pingpong | 40.471 | 36.159 | −10.7% |
| **64/64/512** | **h64_pingpong** | **78.733** | **67.832** | **−13.8%** |
| 128/64/512 | h64_pingpong | 169.049 | 137.138 | −18.9% |
| 64/16/2048 | h16_pingpong | 278.215 | 198.329 | −28.7% |
| 64/64/2048 | h64_pingpong | 287.391 | 206.927 | −28.0% |

主指标 **T=64, H=64, TopK=512**：h64_pingpong p50 **67.832 µs**
（p95 69.223 µs；相对 Round 6 文档 78.733 µs **−13.8%**；相对保存报告
76.34 µs −11.1%；相对 Round 4 的 137.67 µs 已 −50.7%）。

## E. Profiling（主形状 64×64×512，h64，quick profiler `profile_r4test64.py`）

| 指标 | Round 6 (`base64`) | Round 7 (`ubnz64`) | 变化 |
| --- | --- | --- | --- |
| kernel median | 73.64 µs | **65.87 µs** | −10.5% |
| `aic_mte1` | 22.62 µs | 16.88 µs | −25.4% |
| `aic_mac` | 19.02 µs | 18.38 µs | −3.4% |
| `aic_fixpipe` | 59.41 µs | 51.22 µs | −13.8% |
| `aiv_vec` | 10.99 µs | 30.82 µs | +20 µs（UB→UB NZ 重排计入 vector pipe） |
| `aiv_scalar` | 33.27 µs | 24.71 µs | −25.7% |
| `aiv_mte2` | 23.40 µs | 22.43 µs | −4.1% |
| `aiv_mte3` | 18.16 µs | **6.21 µs** | **−65.8%** |

解读：本次收益直接来自 AIV1 的 MTE3 散写块减少（MTE3 18.16→6.21 µs）以及
随之下降的 L1 争用（AIC MTE1 22.62→16.88 µs、fixpipe 等待 59.41→51.22 µs）。
代价是 UB→UB 重排增加了 AIV1 vector 时间（`aiv_vec 10.99→30.82 µs`），目前
仍是并行于 AIC 的次要路径；本轮未改变任何计算顺序、没有降低概率/PV 中间精度。

## F. 未采用的 Round 7 候选（已记录，后续可复用）

- `ubnzq`（32 行四分之一块，为双目的腾出 UB 空间）：stage 粒度变细后
  kernel 74.5 µs，慢于 64 行半块 65.87 µs，未采用。
- `ubnz1`（单行主序缓冲 + NZ 缓冲，UB 128 KiB）：缺少重叠后 kernel 85.6 µs，
  未采用。
- `ubnz_dual`（在 ubnz 上进双目的 split-M + 合并 M64×N64 PV，仅 profiling
  诊断，AIV1 尚未消费上半头状态）：kernel 65.14 µs（单目的 ubnz 65.87 µs），
  但 fixpipe 56.77 µs 比单目的的 51.22 µs 更差，只有 `aic_mte1` 因合并 PV
  降到 13.75 µs；说明双目的不是 fixpipe 的瓶颈，且合并 PV 的 8 块串行化抵消了
  MTE1 收益。后续若要拆分 AIV0/AIV1 两半状态，需同时重构软归并和 gather，
  收益尚不明确。
- direct-GM2UB 的 NZ 散射（`nzinub`）：MTE2 从 22 µs 恶化到 >100 µs（32×32 B
  GM 散射读），虽 MTE3 降到约 7 µs、scalar 降到约 12 µs，整体慢到 565 µs，未采用。

## G. 下一轮（Round 8）候选方向

1. 继续压低 `aiv_vec` 的 UB→UB NZ 重排代价：评估一次 `asc_copy_ub2ub` 做多
   panel / 更大 burst，或让两个 AIV 分担 KV NZ 重排（AIV0 当前 scalar 仅约 3 µs、
   vec 约 11 µs 的一半量级），目标不增加 AIC 侧等待。
2. 在 ubnz 的低 L1 争用基础上重测 **M64 合并 QK + M64×N64 PV**（`comb64` 已证明
   MTE1 可再降），并把 Dual 两半状态/AIV1 软归并重构为两个 vector core 各持
   32 头，争取同时消除 fixpipe 等待和 AIV1 的剩余 scalar。
3. 接入原生 MXFP4/MXFP8 缓存与反量化路径（参考 `mixed_quant_sparse_flash_mla.py`
   的 `quant_mode=1` 语义），先把 MTE2 读取量从 BF16 2 B/元素降到原生 1 B/0.5 B
   水平；随后按文档做真实 `mega/replay.py` / vLLM-Ascend 同口径校验。
4. 继续向全融合推进：Indexer/TopK、量化解包、投影等阶段纳入同一单 kernel
   的工程拆分与逐轮验证；每一轮保持 host pytest + host/NPU smoke/matrix（含
   bit-equal）+ 14 组 p50 + profiling 的记录流程。
