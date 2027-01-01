# Round 8 — 逐行取数 + 混合 NZ/panel 写回

环境与 Round 7 相同：CANN `9.3.0.P253`，`SOC_VERSION=ascend950dt_9582`，
torch `2.13.0+cpu`，torch_npu `2.13.0.post1+dev20261216`，
Ascend950DT（32 cube / 64 vector，UB 253,952 B，L0A/L0B 64 KiB，L0C 256 KiB，
L1 512 KiB）。本轮在 node20 的 950DT（设备 0 空闲）完成。

本轮只改 `csrc/paged.hpp` 的 AIV1 `stage_pages`；不修改数值契约、`plans.inc`、
5 个 plan 的 issue 顺序、ABI 与 bit-equal 关系，仍是 `mega_paged` 单次
`__mix__(1,2)` 启动的单一 kernel。`dual_bank.asc`、`tests/host/host_isa.hpp`
保持 Round 7 内容（host 模型已具备 `asc_copy_ub2ub`）。

## A. 动机

Round 7 的 profiling（主形状 64×64×512，h64）表明：

- `aiv_mte3` 已从 18.16 µs 降到 6.21 µs；
- `aic_fixpipe` 仍为 51.22 µs，但拆除 L1 散写后的 `aicg/nostage` 诊断说明
  它主要是等 L1 争用后的 cube；
- 同时 `aiv_vec` 因 UB→UB NZ 重排升至 30.82 µs，`aiv_scalar 24.71 µs`、
  `aiv_mte2 22.43 µs`。AIV1 已经是与 AIC 接近的关键路径。

Round 8 先在干净 Round 7 上做隔离实验（都是主形状 64×64×512，h64）：

| 实验 | 改动 | kernel median | 结论 |
| --- | --- | --- | --- |
| `ubnzrow64` | 去掉页 run 合并，逐行 `gm2ub` | 62.09 µs | AIV scalar 24.7→14.6、MTE2 22.4→14.0 |
| `panelrow64` | 全部 panel 直写 L1（无 UB→UB） | 62.20 µs | vec 10.5、MTE3 18.35、MTE1 28.7 |
| `hybrid64`（合并版） | 半块 UB→UB + 半块 panel 直写 | 63.23 µs | vec 20.1、MTE3 10.9 |
| **`hybridrow64`** | **逐行取数 + 半块 UB→UB/半块 panel** | **58.47 µs** | **本轮采用** |
| `hybridrowub64` | UB→UB 改成逐行调用 | 68.65 µs | 慢，未采用；保留按 panel 调用 |
| `hybridrowpv64` | 上述 + PV `DISABLE`/`FENCE(M,FIX)` | 59.15 µs | fixpipe 43.6→33.2，但 AIV 成为关键，总时长不变；未采用 |
| PV 禁用 unit flag 且不加 FENCE | 诊断 | 触发 AIC L0C ECC 错误 | 证明 PV 必须保留同步；已恢复 |

## B. 本轮内核改动（`csrc/paged.hpp`）

AIV1 `stage_pages` 最终为“逐行 GM 合并读 + 混合写 L1”：

1. **逐行取数**：每个 64 行半块直接对每一行做
   `asc_copy_gm2ub_align(rows+j*D, src, D*2)`；`src` 按 `id < bound` 选
   `cmp/window` 页或 `zero` 页。去掉了 run 合并的 `while` 循环与额外分支；
   虽然 MTE2 调用数略增，但 scalar/MTE2 实测显著下降（见上表）。
2. **半块 0（rows 0..63）**：仍用 Round 7 的 UB→UB NZ 重排（按 panel 的
   `asc_copy_ub2ub`）+ 单次大块 `asc_copy_ub2l1` 写入 L1。
3. **半块 1（rows 64..127）**：不再经过 UB→UB，直接从行主序 UB 由 MTE3
   按 panel 写到 L1：每个 panel 一次
   `asc_copy_ub2l1(L1PanelBase+64*32, rowbase+b*32, 64, 1, D/16-1, 0)`，
   把 64 行、32 B 的源块连续写进该 panel 的 2 KiB 区间。这样 MTE3 的散写
   来源只剩一半，vector 的 UB→UB 重排也只剩一半。
4. 两条路径共用原有的 MTE2→V/MTE2→MTE3 双缓冲事件和 Row0/Row1 缓冲；
   UB 占用仍为 197,632 B（`Row0=1024, Row1=66560, Nz=132096`），
   AIV0 的 `VectorContext` UB 布局与事件 ID 不变。

## C. 验证（`host.so` / `mega.so` 重新编译）

- Host pytest：**45 passed**（14.24 s）。
- Host matrix `--replays 1`：**PASS**（含 h64/h32/h16/h8 全矩阵），
  `results/20270101T141556Z-162827/report.json`。
- NPU smoke：**PASS** `results/20270101T141652Z-165823/report.json`。
- NPU matrix `--replays 5`：**PASS**，
  `results/20270101T141709Z-165988/report.json`。
- NPU throughput：**PASS 14/14**，
  `/mnt/shared/c00507245/mega/report_round8.json`，
  `warmup=10, samples=20, burst=10, seed=1024`。
- 快速正确性：h64 5 个 plan 对 dense reference maxdiff **0.00034**，5 个 plan
  之间 **bit-equal**（maxv=0）。

## D. 吞吐结果（14 组 p50，µs；同机、同口径与 Round 7 对比）

| rows/heads/topk | best plan | Round 7 p50 | Round 8 p50 | 变化 |
| --- | --- | --- | --- | --- |
| 16/8/512 | h8_pingpong | 31.573 | 29.587 | −6.3% |
| 32/8/512 | h8_pingpong | 32.643 | 30.467 | −6.7% |
| 64/8/512 | h8_pingpong | 60.365 | 52.668 | −12.8% |
| 128/8/512 | h8_pingpong | 122.194 | 103.262 | −15.5% |
| 16/16/512 | h16_pingpong | 31.716 | 29.960 | −5.5% |
| 32/16/512 | h16_pingpong | 32.850 | 31.100 | −5.3% |
| 64/16/512 | h16_pingpong | 60.577 | 53.953 | −10.9% |
| 128/16/512 | h16_pingpong | 122.509 | 105.548 | −13.8% |
| 16/64/512 | h64_pingpong | 35.072 | 33.090 | −5.7% |
| 32/64/512 | h64_pingpong | 36.159 | 34.000 | −6.0% |
| **64/64/512** | **h64_pingpong** | **67.832** | **60.787** | **−10.4%** |
| 128/64/512 | h64_pingpong | 137.138 | 120.689 | −12.0% |
| 64/16/2048 | h16_pingpong | 198.329 | 178.246 | −10.1% |
| 64/64/2048 | h64_pingpong | 206.927 | 185.396 | −10.4% |

主指标 **T=64, H=64, TopK=512**：h64_pingpong
**p50 60.787 µs（p95 61.223 µs）**；相对 Round 7 67.832 µs **−10.4%**，
相对 Round 4 的 137.67 µs 已 **−55.8%**。

## E. Profiling（64×64×512，h64，`profile_r4test64.py`）

| 指标 | Round 7 (`ubnz64`) | Round 8 (`hybridrow64`) | 变化 |
| --- | --- | --- | --- |
| kernel median | 65.87 µs | **58.47 µs** | −11.2% |
| `aic_fixpipe` | 51.22 µs | 43.62 µs | −14.8% |
| `aic_mte1` | 16.88 µs | 22.30 µs | +5.4 µs（panel 直写 L1 争用） |
| `aic_mac` | 18.38 µs | 18.93 µs | +3.0% |
| `aiv_vec` | 30.82 µs | **20.13 µs** | −34.7% |
| `aiv_scalar` | 24.71 µs | **14.70 µs** | −40.5% |
| `aiv_mte2` | 22.43 µs | **13.34 µs** | −40.5% |
| `aiv_mte3` | 6.21 µs | 12.39 µs | +6.2 µs（一半直写 panel） |

解读：逐行取数把 scalar 与 MTE2 的页 run 控制开销去掉；混合写回把 vector
重排减半、同时只把一半写回走 MTE3 直写，得到均衡点。剩余主瓶颈是：
`aic_fixpipe` 仍含等待、`aic_mte1` 因 panel 直写有所回升，AIV1 的 vec/MTE3
仍有进一步平衡空间。

## F. 下一轮（Round 9）候选方向

1. **再平衡 NZ/panel 比例**（如 25/75 或按 32 行块混合）并把 UB→UB 与 panel
   直写交错到更细粒度，目标同时降低 `aiv_vec` 与 `aic_mte1` 争用；当前
   0%/50%/100% 三点中 50% 最优，值得验证细粒度曲线。
2. **两 AIV 分担 KV staging / 软归并**：AIV0 当前 vector/scalar 余量仍大，
   AIV1 承担全部 1280 行/block 的取数与写回；把 AIV0 的 UB 状态与 PV 输出
   重构为两个 vector core 各持 32 头（配合 dual-dst split-M），让两边各做
   一半 staging 与一半软归并，是从结构上逼近原生 24 µs 的主方向。
3. **量化 KV 路径**：接入 MXFP4/MXFP8 缓存/页表/反量化语义，把 MTE2 的
   BF16 2 B/元素读取降到原生 1 B/0.5 B 级别；这直接压低 `aiv_mte2` 与
   总搬运量，并可让 HBM 吞吐成为下一阶段收益来源。
4. 继续向单 kernel 全融合推进：Indexer/TopK、量化解包、投影等阶段纳入同一
   `__mix__(1,2)` kernel；保持每轮 host pytest + host/NPU smoke/matrix
   （含 bit-equal）+ 14 组 p50 + profiling 流程。
