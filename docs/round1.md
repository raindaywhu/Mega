# 第一轮 950DT 上板反馈（Round 1）

日期：2026-12-31（UTC，对应本地 2027-01-01 凌晨）
代码：`b75239b`（`feat(ascend): support teams > 32 via persistent team loop in paged kernel`，父提交 `b934093`）
验证卡：a5-20 / 容器 `cy_mega` / 卡 0（`Ascend950DT_9582`，同卡空闲）

## 1. 环境与编译结果

| 项 | 值 |
| --- | --- |
| 设备 | Ascend950DT_9582（Chip Ascend950DT V120，Board IT23HMDB_D22），cube 32 / vector 64，HBM 93952 MB，L2 128 MB，UB 216 KB |
| 驱动 / 固件 | `Version=25.6.rc3.1`，`ascendhal_version=7.35.23`；Firmware 9.2.0.105.200；npu-smi 25.6.rc3.1 |
| CANN | 9.3.0.P253 |
| Python / PyTorch | Python 3.12.13；torch 2.13.0+cpu；torch_npu 2.13.0.post1+dev20261216 |
| 编译器 | host：g++ 12.3.1；NPU：bisheng clang 15.0.5，`--npu-arch=dav-3510` |
| 编译结果 | `build/host.so` 146,280 B，sha256 `c415aac9091eae1dea7175c9adfcdde01967da6b4da58747be93c36b143aa88a`；`build/mega.so` 860,584 B，sha256 `eacc2f9a778be64c5818554e4624cb07a5b29356d2b837793f9b0ae903b69dbb`；均无告警 |
| 主机测试 | `python3 -m pytest -q` → 44 passed in 10.68s |

## 2. 本轮改动（`b75239b`）

| 文件 | 改动 |
| --- | --- |
| `csrc/paged.hpp` | `paged<Plan,Rows>` 增加 `teams` 形参；`block_idx` 改为 `for (team=block_idx; team<teams; team+=block_num)` 循环；新增 `team_boundary()`（各角色 `PIPE_ALL` 排空 + AIC 等 14/14+BANK 并发 15/15+BANK ↔ AIV0/AIV1 发 14 等 15）；使用 `block_num` 内建量 |
| `csrc/dual_bank.asc` | `mega_paged` 增加 `blocks` 参数（校验 `1<=blocks<=teams`），按 `<<<blocks>>>` 启动并向 kernel 传 `teams` |
| `tests/host/host_isa.hpp` | 新增线程局部 `block_num` 和 `asc_get_block_num()` |
| `tests/host/runner.cpp` | `run_teams` → `run_blocks(blocks, …)`，每个模拟 cluster 设置 `block_idx`/`block_num`；`mega_paged` 签名加 `blocks` |
| `mega/attention.py` | `PagedAttention` 以 `blocks=min(teams, 32)` 启动（host_test 用 `min(teams, 2)` 覆盖多轮循环）；`DualBank` 保持原样（NPU 上 teams>32 仍拒绝）；`mega_paged` argtypes/arguments 同步加 `blocks` |

背景：`teams = tokens × heads / group_heads` 超过 32 个共驻留 1C2V block 时，`__mix__(1,2)` 静态启动不会分波调度，此前会等待约 9 分钟后 aicore timeout（`retCode=0x25`，ACL 507014；见 `/root/ascend/log/debug/plog/plog-6517_20261231184652995.log`）。本轮改为 persistent 循环后不再超时。

## 3. 当前测试结果（三个目录均为 `status=0`）

| 套件 | 结果目录 | 结果 |
| --- | --- | --- |
| smoke `--paged-only` | `results/20261231T212514Z-14188/` | PASS |
| matrix `--replays 5` | `results/20261231T212551Z-14558/` | PASS，9 组 / 68 检查，所有方案与 `h8_serial` bit-equal |
| throughput `--paged-only --warmup 10 --samples 20 --burst 10` | `results/20261231T212741Z-14919/` | PASS，14/14 用例，退出码 0 |

throughput p50（µs，`--paged-only`，宽度 512 → 物理 slots 宽 768；2048 → 2304）：

| T | H | p50 最优方案 | 最优 p50 | h8_serial | h8_pingpong | h16_serial | h16_pingpong |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 8 | h8_pingpong | 40.68 | 50.91 | 40.68 | — | — |
| 32 | 8 | h8_pingpong | 41.68 | 51.91 | 41.68 | — | — |
| 64 | 8 | h8_pingpong | 78.15 | 98.66 | 78.15 | — | — |
| 128 | 8 | h8_pingpong | 166.71 | 205.99 | 166.71 | — | — |
| 16 | 16 | h16_pingpong | 40.99 | 51.92 | 41.68 | 51.76 | 40.99 |
| 32 | 16 | h16_pingpong | 42.04 | 98.58 | 78.13 | 52.86 | 42.04 |
| 64 | 16 | h16_pingpong | 78.91 | 191.97 | 150.94 | 100.46 | 78.91 |
| 128 | 16 | h16_pingpong | 176.04 | 405.27 | 325.46 | 219.08 | 176.04 |
| 16 | 64 | h16_pingpong | 78.92 | 191.95 | 151.07 | 100.43 | 78.92 |
| 32 | 64 | h16_pingpong | 152.50 | 378.62 | 296.84 | 195.73 | 152.50 |
| 64 | 64 | h16_pingpong | 301.04 | 752.79 | 589.13 | 387.42 | 301.04 |
| 128 | 64 | h16_pingpong | 706.07 | 1653.86 | 1338.62 | 874.75 | 706.07 |
| 64 | 16 (2048) | h16_pingpong | 296.41 | 695.57 | 572.49 | 360.79 | 296.41 |
| 64 | 64 (2048) | h16_pingpong | 1160.27 | 2785.68 | 2305.10 | 1426.79 | 1160.27 |

## 4. Profiling：Batch 64 / Head 64 / TopK 512

- 输入：`mega.verify.synthetic(64, 64, 512, seed=1024)`，物理 slots 宽 768（`R=3` 对 tile）。
- 工具：`torch_npu.profiler`，`ProfilerLevel.Level1`，`AiCMetrics.PipeUtilization`，`schedule(wait=1, warmup=1, active=3)`，每 step 连续 10 次 `enqueue("pingpong")`；每组采到 30 次同一 kernel，耗时稳定。
- 产物（服务器）：`/mnt/shared/c00507245/mega/profile_round1/h16/` 与 `.../h8/`，各含 `kernel_details.csv`、`op_statistic.csv`、`api_statistic.csv`、`step_trace_time.csv`、`trace_view.json`。

### 4.1 kernel 时延与 PMU 比例（均值，n=30）

| 组 | kernel 实例 | teams | blocks | Duration(µs) | aic_mac_ratio | aic_mte1_ratio | aic_fixpipe_ratio | aiv_vec_ratio | aiv_scalar_ratio | aiv_mte2_ratio | aiv_mte3_ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h16_pingpong | `paged<Plan4,16>` | 256 | 32 | 298.06（297.25–299.76） | 0.107 | 0.135 | 0.975 | 0.043 | 0.445 | 0.216 | 0.256 |
| h8_pingpong | `paged<Plan4,8>` | 512 | 32 | 586.62（585.69–588.30） | 0.106 | 0.135 | 0.985 | 0.026 | 0.447 | 0.223 | 0.242 |

补充列：`aic_mte2_ratio` 0.006/0.004，`aic_scalar_ratio` 0.013/0.011，`cube_utilization(%)` 98.94/99.26，`Block Num` 32，`Mix Block Num` 64。

### 4.2 绝对时间（均值，µs）

| 组 | aicore_time | aiv_time | aic_mac | aic_mte1 | aic_fixpipe | aiv_vec | aiv_scalar | aiv_mte2 | aiv_mte3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h16_pingpong | 297.68 | 294.59 | 31.74 | 40.32 | 290.20 | 12.73 | 131.02 | 63.47 | 75.40 |
| h8_pingpong | 586.26 | 581.98 | 62.17 | 79.09 | 577.38 | 15.38 | 259.95 | 129.71 | 141.02 |

### 4.3 可直接读出的事实

- 同一形状同 `pingpong` 下，`group_heads` 8→16 将 teams 从 512 降到 256，p50 从 589.13 µs 降到 301.04 µs（profiler kernel 时延 586.6→298.1 µs），近似减半；每 team 平均驻留约 36.7–37.3 µs（按 16 波 / 8 波折算）。
- 单波次用例（teams≤32）p50 约 40.7–42.0 µs；超出 32 个 block 后随波次数近似线性增长（如 T=32/64/128, H=8, h8_pingpong：41.68 → 78.15 → 166.71 µs）。
- `pingpong` 在全部 14 个用例中 p50 最低（相对 `serial` 约快 17–24%）。
- 以上 PMU 比例口径见 `kernel_details.csv` 表头（AIC/AIV 分别统计；`aiv_*` 为向量核口径）。AIV1 搬运、AIV0 归并、Cube 等待各自占比请以此表与 trace 为准。

## 5. 复现命令

```bash
cd /mnt/shared/c00507245/mega/Mega
python3 -m pytest -q
bash scripts/verify.sh npu --device 0 --paged-only
bash scripts/verify.sh npu --device 0 --suite matrix --replays 5
bash scripts/verify.sh npu --device 0 --suite throughput --paged-only --warmup 10 --samples 20 --burst 10
```

Profiling 脚本在测试机 `/mnt/shared/c00507245/mega/profile_round1.py`（不在仓库内，避免提交原始数据采集）。

## 6. 说明

- `results/` 在 `.gitignore` 中，三个结果目录保留在测试机；`run.log`、`report.json`、`status` 随本轮反馈另行附带。
- 当前吞吐数字只代表单层 BF16 decode attention 的微测，不包含页表转换、Indexer、量化解包、投影与服务引擎开销；原始上下文 128K/256K 未被模拟。
- `DualBank` 对照入口（`mega_v41`）仍要求 `teams<=32`；本轮没有改动它。
