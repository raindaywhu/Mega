# Mega

**目标**　在昇腾 950DT 上，每个 rank 用一次常驻混合 Kernel 启动，执行 DeepSeek V4.1-Flash 的全部 40 层 Decode 主干。层内覆盖 Attention、MoE 及所需通信，层间在设备端交接状态。高吞吐场景按相同质量和时延限制下的有效输出 token/s/卡验收。

**[v12 投影流水与高吞吐验收](docs/V12.md)**　Wv→O 按连续 K 区间交接，QA 分两段按 M16 取数，Flash→Wv 复用四个 L1 槽，首批提前发射上限从 4 条扩大到 16 条 MAD。默认 pipe 与同源 base 的已识别集合从 460 降至 340。代价包括新增 18880 次成功读票下限和 320 MiB 片上 B 装入量，另有 10 MiB 尺度。以上均为静态分析。用[十四档脚本](scripts/v12.sh)验证实际速度和精度，按[本地 Agent 提示词](rsi/START.md)继续迭代。

**[v11 内部同步与单遍权重流水](docs/V11.md)**　按 B64 的 40 层普通前向计，默认 balanced 合并两路 HC 发布，减少 Q-A 首片集合。与同外层的 v10 lean 相比，已识别集合从 580 降至 460。fine 的行组和列块方案可降至 341，另需至少 33936 次成功读票。Flash→Wv 的两个 M32 复用每个 K256 的权重，O 保持 M64。先用[十一档脚本](scripts/v11.sh)区分提前搬运和提前计算的收益。上述数字为静态计数，实机精度与吞吐待验证。见[本地总控提示词](rsi/START.md)和[工作计划](docs/WORK_PLAN.md)。

**[v10 分块流水与同步复核](docs/V10.md)**　Q 按两组头发布，Flash 每 16 行交接尺度，Wv 可选 M32 或 M64，HC 依赖按读者分区。full 的外层混合、AIV、AIC 集合由 80/100/40 调整到 0/69/0。计入已识别的内部集合后为 700→533。M32 额外请求 2880 MiB 权重，优先对比 lean 的单波和 M64。以上均为源码推导。使用 [十档脚本](scripts/v10.sh) 进行数值检查和八卡 ABBA，按 [本地总控提示词](rsi/START.md) 继续上板。

**[v9 同步和流水实验](docs/V9.md)**　40 层普通前向的外层混合网格汇合从 319 处降到 80 处。计入 100 处 AIV 集合和 40 处 AIC 集合后，仍有 220 处跨组汇合。已接入 Gate 分片交接、POD 退休复用、L20 双路筛选、L14 提前投影和固定批 Engram 窗口。用 [七档脚本](scripts/v9.sh) 单独验证每项。以上为源码计数，950DT 数值与收益待测。

**[v8 代码复核与高吞吐对照](docs/V8_REVIEW.md)**　修复四组 KV 错绑，补齐 HC、Gate、POD 的本地事件回收，增加稀疏双 AIV 分工、连续两步对照、路由和缓存写入检查。

**[v8 主干入口与验收](docs/V8.md)**　[单次启动候选](csrc/target40/backbone_entry.hpp)按真实层型执行 L0–L39，含两次 Engram、三组 C2、L20 的 C1、四次重选、每层 HC、Attention、Gate 和 POD EP8。输入为 embedding，输出为最终归一化隐状态。已做主机回放与局部数值差分。Bisheng 编译、真实权重精度、跨卡重入和吞吐仍待上板。

**自主迭代**　[本地 Agent 提示词](rsi/START.md)和[运行说明](rsi/README.md)面向本地 Claude CLI 与 SSH。优先合编 40 层。独占八卡时加 `--reserved-ep8` 自动跑主干合成回归。单卡回归保留 [L2→L3 数值定位](rsi/l2_l3.md)。继续真实模型、生成和服务吞吐验收。

**[v7 设备候选与实测步骤](docs/V7.md)**　单卡可分开对比去诊断和在线 Top512。独立 EP8 入口把 L2 WoB、mHC、BF16 Gate、W4A4 路由与 FP8 共享专家接到 L3，并执行 L3 专家链。已通过离线差分和参数检查，尚未实机编译和验证。参见[最新总控提示词](rsi/START.md)。

**v6 诊断对照**　[实现与复现](docs/L23_DEVICE.md)覆盖 B64 的 C2 压缩、索引、分页写入、精确 TopK、跨层读取，以及两层 QKV、FlashMLA 和 Wo。L2 从主 Q-B 同时生成 32 个索引头，L3 使用相同的压缩页和选择。两个诊断入口各有一次外层启动。CPU 差分通过，尚待 950DT 合编、数值和 trace。L3 隐状态暂由外部提供。

**设备函数复用**　[设备接入说明](docs/DEVICE_REUSE.md)列出已改造的投影、打分、mHC、Gate、W4A8 对照。新增[原生 POD W4A4 路径和八卡差分](docs/POD_A4W4.md)，路由专家使用 MXFP4，保留 FP8 共享专家与 BF16 Gate。已通过 CPU 参考与主机布局检查，已接入 v7 双层候选，待上板。[上游同步](docs/UPSTREAM_REUSE.md)后默认由控制器生成设备头并送至远端构建。

**设计与约束**　[设计复核与实验顺序](docs/MEGAKERNEL_REVIEW.md)给出高吞吐调度依据。R28 已提取[可复用设备函数](csrc/attention_device.hpp)。RSI 分三步验证 L2→L3，加入[物理核与缓冲依赖检查](rsi/mpmd.py)，分别记录可继续开发的版本和实测领先原生的版本。旧任务请按[迁移说明](rsi/README.md)切换。

**当前进度**　[Round 28](docs/round28.md) 的 H64 静态混合内核已支持直接读取滑窗 MXFP8 与压缩 MXFP4 页。两个 32 头半块共享一次 KV 搬入，AIC 和两个 AIV 分时复用各自的计算资源。B64、H64、TopK512 的 packed 内核 profiler 中位数为 66.18 µs，Event P50 为 88.76 µs。原生比较需要同卡重测。

**本分支**　提供从两路逻辑索引、量化页表到 BF16 输出的配对测试，计入 Mega 的索引转换和输出转换。该接口只验证 Attention 子模块，不能代表一层完整 Decoder 或 40 层主干。

| 入口 | 用途 |
| --- | --- |
| [RSI 任务](rsi/mission.json)和[服务评测协议](rsi/SERVICE.md) | 12 个阶段、跨层回归、同卡配对、失败恢复和持续搜索 |
| [B64 / EP8 设备设计](docs/MegaKernel_B64_EP8.md)和[路由回放](tools/mega_route_replay.py) | 常驻混合入口、资源分时、按专家聚合和分波代价 |
| [全层工作计划](docs/WORK_PLAN.md) | TPOT41 与 PyPTO 源码对照、40 层分工、资源复用、验证和交接 |
| [Round 28 量化对照](docs/R28_TO_LAYER.md) | Attention 子模块的同卡三种子回归及指标边界 |
| [量化入口](mega/packed_decode.py) 和 [配对测试](mega/compare_qsmla.py) | 比较原生 QSMLA、预解析 slots 的量化核心及包含映射和输出转换的 Mega |
| [早期 Attention 设计和源码对比](docs/design.md) | TPOT41、PyPTO 主仓、pypto-lib 与 vLLM-Ascend 的差异，吞吐假设和资源账本 |
| [950DT 验证说明](docs/validation.md) | 编译、正确性、吞吐、真实数据回放、结果反馈 |
| [调度生成器](plans/generate.py) 和 [生成结果](csrc/plans.inc) | 检查依赖，固化五种程序顺序 |
| [设备计算](csrc/paged.hpp) 和 [独立启动](csrc/dual_bank.asc) | AIV1 搬运、AIC 计算、AIV0 归并，无跨组屏障 |
| [调用接口](mega/attention.py) 和 [回放适配](mega/replay.py) | 页表映射、绑定、参考计算、真实数据转换 |
| [验证](mega/verify.py) 和 [离线选型](plans/rank.py) | 同形状对照，在时延预算内选择每批查询吞吐最高的方案 |

## 快速验证

在已加载配套 CANN、torch 和 torch_npu 的隔离测试卡上运行。首条通过后再跑后两条。

```bash
bash scripts/verify.sh npu --device 0 --paged-only
bash scripts/verify.sh npu --device 0 --suite matrix --replays 5
bash scripts/verify.sh npu --device 0 --suite throughput --paged-only --warmup 10 --samples 20 --burst 10
```

每次运行生成独立的 `results/<UTC时间>-<进程号>/`。首次反馈请提供 `status`、`run.log` 和已生成的 `report.json`。不要提交原始请求、KV、模型权重或激活。

只有 CPU 时，需要 Python 3.10+、含 float8 类型的 PyTorch、pytest 和支持 C++17 的 g++。

```bash
python -m pytest -q
bash scripts/verify.sh host --suite matrix --replays 1
```

## 使用固定方案

```python
from mega import PagedAttention, resolve_slots

# 输入按 query 展开，每行一条请求的单步 decode。逻辑索引与物理行号必须区分。
slots = resolve_slots(swa, swa_table, seq_lens, compressed, cmp_table,
                      cmp_lens, logical_indices, topk_lengths=topk_lengths)
op = PagedAttention(q, compressed, swa, slots, sinks, scale=softmax_scale, group_heads=8)
out = op.enqueue("lookahead")
```

`group_heads` 可选 8、16、32 或 64；32 要求头数能被 32 整除（见 `docs/round3.md`），64 要求头数能被 64 整除，由一个 team 内上下两个 32 行半块共享同一份 KV（见 `docs/round5.md`）。

绑定后保持对象和缓冲区存活，在同一设备和流上原位更新输入。下一次启动会覆盖返回的 FP32 输出。默认方案只用于初始调试，生产选型需要按真实并发量和时延预算测试。页表解析位于该启动之前。所有性能表均须注明是否包含这一段开销。
