# Round 28 — 打包 staging 双缓冲预取，隐藏 GM→UB 延迟

Round 27（commit `1511008`）后，打包 MXFP profile 中
`aiv_vec_time` 26.22 µs、`aiv_mte2_time` 10.80 µs、
`aiv_mte3_time` 12.66 µs、`aic_fixpipe_time` 50.17 µs，kernel median
67.87 µs。打包 decode 每页分两个半区，原实现每半区都先把 `Half`
行从 GM 拉到同一块 `Packed` UB，再做 decode；下一半区（或下一页）
的 64 次 GM→UB 只能等当前 decode 完成并释放 `Packed` 后才能开始，
MTE2 与向量侧串行。本轮只修改 `stage_pages_packed`：

- **双缓冲 `Packed`**：分配 `Packed` 与 `Packed + Half*544` 两块
  （`2 * 34816 = 69632 <= Rows 100352`），任务序列展开为 `2 * n`
  个半区任务，`pb = k & 1` 选择缓冲；
- **预取一个半区**：chunk 开始时先拉取第 0 个半区并 `notify MTE2→V
  EVENT_ID0`；每个任务在 decode 当前半区前等待其 `MTE2→V` 事件
  （`EVENT_ID0/1`），随后立即把下一个半区（下一页或另一个页的半区）
  的 64 行 GM→UB 排入 MTE2，并等待该缓冲上一轮 decode 的
  `V→MTE2` 事件（`EVENT_ID2/3`，仅 `k >= 2`）后发出
  `MTE2→V EVENT_ID0/1`；chunk 尾部按任务数等待残留的 `V→MTE2`
  事件，避免事件跨 chunk 重入；
- **slot 释放等待改挂 MTE3**：原来 `ring_event<false,false>` 在
  MTE2 预取链上等待 AIC 释放槽位，双缓冲后改为在进入半区 0 的
  `ub2l1` 前 `if (i >= Depth) asc_sync_intra_wait(PIPE_MTE3,
  RELEASED + slot)`；半区 1 的 `ring_event<true,false>(slot)` 保留在
  其 32 次 strided 面板写之后。这样下一半区/下一页的 GM 预取可在
  AIC 释放前继续，只有写 L1 时才等待槽位；
- decode 指令、BF16 域 scale gather、半区 0 NZ 转置 + 单次 MTE3
  突发、半区 1 面板写、Q 上料、输出反置换、BF16 主路径、五计划
  顺序与数值契约均未改。UB 预算仍为 `Packed=0, Rows=100352,
  IdTiles=8, IdBase=231424`（静态断言校验双缓冲不越界）。

## 验证

- `build.sh npu` + `build.sh host` 通过。
- Host：`pytest -q` **46 passed**（14.30 s）。
- NPU smoke：`verify.sh npu --device 0 --paged-only` PASS
  （`results/20270101T195103Z-296037/report.json`）。
- NPU matrix：`verify.sh npu --device 0 --suite matrix --replays 5`
  PASS（`results/20270101T195128Z-296508/report.json`），含 bit-equal
  检查（覆盖打包 `packed_serial` / `packed_overlap` 及多 rows/宽度）。
- 打包路径：`packed_check.py`、`packed_check_g32.py`、
  `packed_check_g8.py` 各 5 计划 × 4 宽度组合 × tail 有效/无效共
  40 次启动，**共 120 次全部通过**；计划间 bit-equal，maxdiff 范围与
  Round 27 一致，NaN=0，尾部无效行仍逐位对齐。

## 950DT profiling（64 tokens × 64 heads × topk 512，packed，pingpong，node20 card0）

同一脚本（`profile_r28_dblp.py`，30 个 kernel 样本）：

| 指标（kernel） | Round 27 | Round 28 | 变化 |
|---|---:|---:|---:|
| duration mean | 67.97 µs | **66.30 µs** | −2.5% |
| duration median | 67.87 µs | **66.18 µs** | −2.5% |
| `aiv_vec_time` mean | 26.22 µs | 26.23 µs | +0.0% |
| `aiv_mte2_time` mean | 10.80 µs | 11.69 µs | +8.2%（预取重叠，墙钟不增） |
| `aiv_mte3_time` mean | 12.66 µs | 12.66 µs | 0% |
| `aic_fixpipe_time` mean | 50.17 µs | **49.23 µs** | −1.9% |
| `aiv_scalar_time` mean | 13.52 µs | 14.30 µs | +5.8%（预取指令提前） |

向量侧与 MTE3 基本不变，GM→UB 预取与 decode 重叠后 staging 就绪
提前，fixpipe 等待再缩短约 0.94 µs，净 kernel 缩短约 1.7 µs。

`packed_bench.py` 两次 Event p50：packed **88.76 / 88.76 µs**
（Round 27 为 91.00 / 90.45 µs），BF16 staging 77.27 / 77.19 µs
（Round 27 为 78.65 / 77.54 µs）；packed 路径缩短约 1.7–2.2 µs，
BF16 差异在同机噪声内。

## throughput 14 组 p50（BF16 主路径，final 构建）

`verify.sh npu --device 0 --paged-only --suite throughput --warmup 10
--samples 20 --burst 10 --replays 2` PASS
（`results/20270101T195157Z-296979/report.json`）。本轮仅 `Packed`
staging 改变，BF16 主路径与 Round 27 同机基线差异在 ±0.6% 内（噪声）：

| T | H | TopK | 最低 p50 方案 | p50 (µs) |
|---:|---:|---:|---|---:|
| 16 | 8 | 512 | h8_pingpong | 27.936 |
| 32 | 8 | 512 | h8_pingpong | 28.894 |
| 64 | 8 | 512 | h8_pingpong | 47.660 |
| 128 | 8 | 512 | h8_pingpong | 93.435 |
| 16 | 16 | 512 | h16_pingpong | 28.539 |
| 32 | 16 | 512 | h16_pingpong | 29.635 |
| 64 | 16 | 512 | h16_pingpong | 48.927 |
| 128 | 16 | 512 | h16_pingpong | 94.988 |
| 16 | 64 | 512 | h64_pingpong | 31.513 |
| 32 | 64 | 512 | h64_pingpong | 32.446 |
| 64 | 64 | 512 | h64_pingpong | 58.434 |
| 128 | 64 | 512 | h64_pingpong | 113.832 |
| 64 | 16 | 2048 | h16_pingpong | 162.470 |
| 64 | 64 | 2048 | h64_pingpong | 169.938 |

## 已评估/未采用

同一 30 样本 profile 脚本下与 Round 27 基线 67.87 µs 比较：

- **向量 `asc_scatter` 直接写 NZ 面板**：decode 后以 masked
  `asc_scatter` 直接散布到 NZ 面板，删掉 NZ 转置与 MTE3 strided 面板
  写；duration median **75.64 µs**（`aic_fixpipe` 56.68、`vec` 26.45），
  scatter 的地址计算与分散写导致向量/固定管线明显变慢，rejected；
- **identity 布局（去 Q 预置换与输出反置换）**：FP8 走 256 项 UB
  BF16 表 decode、FP4 加 `asc_intlv` 排成 identity，AIC 直接
  `load_nz`、删除 `prepare_q_rows`/`unpermute_state_vf`；median
  **67.97 µs**（`fixpipe` 53.66、`vec` 26.70、`mte3` 11.99），未超过
  已采用的 66.18 µs；表 decode 与 FP4 重排抵消了删去 Q/输出的收益，
  且会改动 AIC 打包加载路径，未采用；
- **P8 保序查表 decode**：`init_fp8_table_vf` 建立 256 项 BF16 表，
  逐 chunk `unpack_lower/upper` → `asc_gather` → `deintlv` 恢复 P8
  顺序；median **69.18 µs**（`vec` 27.14、`mte3` 13.41），比直接
  FP32→BF16 链慢，rejected；
- **复用 `Nz` 区做半区 1 行缓冲的重叠调度（`dblp2`）**：保持 `Packed`
  双缓冲，同时以 `Nz` 区作为半区 1 的 decode 目标，试图覆盖半区 1
  MTE3 面板写与下一页半区 0 decode；median **66.81 µs**，新增
  `MTE3→V` 等待使向量侧停顿，比 `dblp` 66.18 µs 慢约 0.6 µs，
  rejected；
- **`Rows` 双缓冲**：`Half*D*2 = 65536 B`，`Packed` 双缓冲已占
  69632 B，再双缓冲 `Rows` 超出 253,952 B UB 预算，静态断言不成立，
  未实现；仅保留 `Packed` 双缓冲。

## 结论

- `Packed` GM→UB 双缓冲预取为有效改动：profile kernel median
  67.87 → **66.18 µs**，`aic_fixpipe_time` 50.17 → **49.23 µs**，
  `packed_bench` Event p50 90.45 → **88.76 µs**；120 次打包 bit-equal
  与 Round 27 逐项一致，host 46 项、NPU smoke/matrix 与 14 组吞吐
  通过，保留。
- 下一步（Round 29）继续压缩 FP8 转换/解码与输出反置换、降低向量
  关键路径，并评估 `asc_e4m32float_v2` / BF16 域直接合并、Q 上料与
  AIC↔AIV 同步开销；在建立量化参考与误差界限后评估原生量化
  `asc_mmad_mx` 路径，同时向 Indexer/TopK、量化解包、投影与单内核
  全融合推进。
