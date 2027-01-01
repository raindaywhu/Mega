# Round 5 — Rows64：两个 32 行半块共享一次 KV 搬入

环境不变：CANN `9.3.0.P253`，`SOC_VERSION=ascend950dt_9582`，torch `2.13.0+cpu`，
torch_npu `2.13.0.post1+dev20261216`，Ascend950DT（32 cube / 64 vector，UB 253,952 B，
L0A/L0B 64 KiB，L0C 256 KiB，L1 512 KiB），`nproc=1`，8 卡。同一编译产物完成下列测量。

目标指标：Batch 64、Head 64、TopK 512 最好方案 p50
（round 4：**137.67 µs** → round 5：**76.34 µs**，**−44.55%**；相对起始 round 1 的
301.04 µs 为 −74.6%）。

## A. 思路与实现

Round 4 profiling 已经显示主路径受 fixpipe 依赖链和 AIV1 的 KV gather 限制，而
`aiv_scalar` 仍占 0.45 左右。Round 5 先验证了若干小改动，均没有净收益：

| 实验 | 改动 | 结果 | 决定 |
| --- | --- | --- | --- |
| AIV0 概率散写改成面板形式 | `asc_copy_ub2l1(..., Rows, 1, N/16-1, 0)` | 134.9 → 134.9 µs | 否决 |
| 5HD 转置后单次 L1 写 | `asc_transto5hd_b16` | 144.06 µs（MTE3 降、vector +39 µs、MTE2 升） | 否决 |
| 同 token 头组配对到同一 block | `paged_pairblock` | 133.7 µs（约 −0.8%，噪声内） | 未采用 |
| KV staging stripe 16 → 32 | `paged_stripe32` | 134.6 µs（MTE2 略降、MTE3 略升） | 未采用 |

真正能同时减少 team 数、波数和 KV gather 次数的做法是 **Rows64**：一个 team 处理 64
个 query 行（两个 32 行半块），两个半块共享同一份从 GM 搬进 L1 的 KV tile。

- `csrc/paged.hpp` 以 `Rows == 64` 作为编译期 Dual 路径；`Rows` 仍为 8/16/32 时原
  单半块路径不变。每个半块仍是 32 行，QK/PV 的 L0/L0C 尺寸、`plans.inc` 五种发射
  顺序和 ABI 保持不动。
- AIC 为每个 team 载入两份 Q 到 L1（Q1 放在 `L1KV + 3*KV_BYTES = 442,368`，结束
  475,136 B，仍小于 L1 512 KiB）；`qk_math` 增加 `QBase` 模板参数。`score_tile`/
  `value_tile` 把计划里的两个子 tile 映射成同一 KV tile 的上下半块；只有半块 0 等待
  KV FILLED credit，半块 1 复用同一 L1 tile，半块 1 的 PV 完成后才归还 RELEASED。
- AIV0 仍只有一个标量程序，但保存两份在线状态（每份 32×528 FP32，共 135,168 B）。
  两份状态加上两块 score、共享概率缓冲、两块 PV 结果共 4 个 16 KiB 列块缓冲、双份
  stats/mask/sink，总 UB 为 **247,040 / 253,952 B**（单半块路径仍为 253,056 B）。
  L0C 使用与单半块相同的 4 个 PV 列块位置（每半块 2+4*Slot 区）。
- PV 结果不再整行 32×512 FP32 写 UB，而是 4 个 128 列块（16 KiB）流式发送：AIC 每个
  块发 product 事件（5/6/8/9），AIV0 等事件后做列块归并并回 ack（10–13）；双缓冲
  保证块 2/3 不会覆盖未消费的块 0/1。行级 max/sum 的 alpha/beta 在块开始前用
  `prepare_merge` 一次算好，四个块都用同一组系数，只更新各自的 128 列，因此逐元素
  FP32 运算顺序与单半块 `merge` 完全一致，rank 合并保持 bit-equal。共享概率缓冲在
  `normalize` 结束后用 MTE3→V 同步，下一半块覆盖前等待上一半块 `ub2l1` 完成。
- `prepare_merge`/`merge_chunk` 的系数暂存在共享概率区（2 KiB）；AIV0 仍按 plan 的
  `normalize0/normalize1/accumulate0/accumulate1` 顺序运行。尾部空 tile 仍走
  `finalize_empty`（两个半块各自用自己的 sink 行），drain 计划下 AIC 多等一对
  DONE_PAIR 与 AIV0 的 finalize 对保持平衡。

同时修正了 Round 4 引入的设备侧尾 tile 检测缺陷：`live_vec` 原先只把逐 lane 的
`any` 存到 UB，AIV0/AIV1 却读取 `flag[0]`，只有第 1 lane 有有效槽时才判定尾 tile
有效；当短窗口有效槽不在 lane 0（例如 `tokens=2` 的最后一个请求）时会误跳有效 tile。
现在 `live_vec` 在存储前加 `asc_reduce_max(any, all)` 横向归约。主机模型走
`live_gm` 标量扫描，因此此前的 host bit-equal 没有暴露它；`(4,64,512)` 与
`(2,8,513)` 矩阵用例在板端覆盖两条路径。

## B. 验证（`host.so` / `mega.so` 重新编译）

- Host pytest：**45 passed**（含新增 `test_rows64_shares_kv_across_two_halves`：
  H=64、`group_heads=64` 与 `group_heads=8` 的 8 倍 team 数、五种 plan 全部 bit-equal，
  以及全 `-1` 槽位输出为 0）。
- Host matrix `--replays 1`：**PASS**，11 组 / **107 个检查**，
  `results/20270101T092425Z-116815/report.json`；新增 `(4, 64, 512)` 的
  `h64_*` 组，所有 plan 与 `h8_serial` bit-equal，误差关系不变。
- NPU smoke：**PASS** `results/20270101T092340Z-116344/report.json`。
- NPU matrix `--replays 2`：**PASS**，11 组（含 `(4, 64, 512)` h64 与
  `(2, 8, 513)` live-tail），`results/20270101T092509Z-119696/report.json`。
- NPU throughput：**PASS 14/14**
  `results/20270101T092539Z-120167/report.json`，
  `warmup=10, samples=20, burst=10, replays=2, seed=1024`。
- 额外板端抽查 `synthetic(2,64,0,1024)`：H64 五种 plan 相对主机 serial 参考
  `max_abs < 8e-7`，全空槽位输出全 0。

## C. 吞吐 p50（µs），round 4 vs round 5

| tokens | heads | topk | round 4 best | round 5 best | Δ | round 5 best plan |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 8 | 512 | 34.75 | 35.47 | +2.07% | h8_pingpong |
| 32 | 8 | 512 | 35.94 | 36.56 | +1.73% | h8_pingpong |
| 64 | 8 | 512 | 67.05 | 67.96 | +1.36% | h8_pingpong |
| 128 | 8 | 512 | 149.91 | 144.15 | −3.84% | h8_pingpong |
| 16 | 16 | 512 | 35.27 | 35.55 | +0.79% | h16_pingpong |
| 32 | 16 | 512 | 36.33 | 36.65 | +0.88% | h16_pingpong |
| 64 | 16 | 512 | 69.71 | 68.13 | −2.27% | h16_pingpong |
| 128 | 16 | 512 | 149.78 | 151.69 | +1.28% | h16_pingpong |
| 16 | 64 | 512 | 37.72 | 37.97 | +0.66% | h32_pingpong |
| 32 | 64 | 512 | 70.39 | **39.96** | **−43.23%** | h64_pingpong |
| 64 | 64 | 512 | 137.67 | **76.34** | **−44.55%** | h64_pingpong |
| 128 | 64 | 512 | 312.78 | **167.87** | **−46.33%** | h64_pingpong |
| 64 | 16 | 2048 | 274.93 | 276.96 | +0.74% | h16_pingpong |
| 64 | 64 | 2048 | 549.81 | **284.40** | **−48.27%** | h64_paired |

H64 且并发 ≥32 的四组明显受益：team 数减半、persistent block 波数从 4 波（T=64）
降到 2 波，KV gather 字节数也减半。H64 T=16 只有一组 team，h32 仍以 0.3 µs 胜出；
H64 2048 宽度下 h64_paired 比 h64_pingpong（285.86 µs）快约 1.5 µs。非 H64（H8/H16）
用例在 ±1–4% 内波动，主要来自运行间噪声与 `live_vec` 新增的一次横向归约；不改变这些
形状的最优方案。

## D. Profile（`synthetic(64,64,512)`，pingpong，n=30）

Round 5 的 `h64` 在 `/mnt/shared/c00507245/mega/profile_r4test_r64/`（脚本
`profile_r64test.py`）；Round 4 的 `h32` 对照来自 `profile_round4_final/`。

| variant | duration mean µs | fixpipe µs (ratio) | aiv_scalar µs (ratio) | aiv_mte2 µs (ratio) | aiv_mte3 µs (ratio) | aiv_vec µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| round 4 h32 | 134.78 | 125.23 (0.931) | 59.90 (0.454) | 44.07 | 31.43 | 9.72 |
| **round 5 h64** | **73.72** | 59.16 (0.807) | 32.00 (0.452) | 22.50 (0.318) | 17.49 (0.247) | 10.56 (0.149) |

（quick profiler 中 h64 duration median 73.52 µs、min 72.55；吞吐脚本的 p50 为 76.34 µs，
差异来自预热点数和测量窗口。）fixpipe 不再是 0.93 的满负载，两半块的 KV MTE2/MTE3
成本下降约一半；`aiv_scalar` 绝对时间从 59.9 µs 降到 32 µs 但占比仍约 0.45，PV 块
ack 串行化让 fixpipe 与 AIV0 之间的等待成为下一轮可继续压缩的部分。

## E. Round-5 artifacts

- 源码：`csrc/paged.hpp`（Rows64 layout、共享 KV、PV 列块流式归并、`live_vec` 修正）、
  `csrc/dual_bank.asc`（`qk_math` QBase 模板参数）、`mega/attention.py`
  （允许 `group_heads=64`）、`mega/verify.py`（H%64 时加入 h64 组，矩阵加
  `(4,64,512)`）、`tests/host/runner.cpp`、`tests/test_attention.py`、`docs/round5.md`、
  `docs/validation.md`、`README.md`。
- 报告：NPU smoke `results/20270101T092340Z-116344/report.json`，NPU matrix
  `results/20270101T092509Z-119696/report.json`，NPU throughput
  `results/20270101T092539Z-120167/report.json`，host matrix
  `results/20270101T092425Z-116815/report.json`。
- 性能数据：`/mnt/shared/c00507245/mega/profile_r4test_r64/`；脚本
  `/mnt/shared/c00507245/mega/profile_r64test.py`、`parse_profile_r64.py`。
- 本地交接：`handoff/round5/`。
