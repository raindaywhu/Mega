# Mega

面向 Ascend 950DT 和 DeepSeek V4.1-Flash 的**高吞吐 Decode Attention 静态 MPMD 实验**。

第一版把已选压缩 KV 和滑窗 KV 的分页取数、QK、掩码、Softmax、PV、跨块在线合并和 attention sink 放进一次 `__mix__(1,2)` 启动。每组 AIC、AIV0、AIV1 执行不同程序。离线生成器固定发射顺序和缓冲复用，设备按请求读取实际物理行号。多请求并行时，重点比较同一份 KV 服务 8、16 或 32 头的代价。

**调度原则**　优先避免竞争。同一 AIC 或 AIV 在同一时段只承担一项计算，复用资源按依赖分时交接。不同角色之间按 tile 流水。用 `python plans/generate.py --check --show-roles` 查看每个角色的发射顺序，参见[独占与分时复用](docs/DETAILED_DESIGN.md#独占与分时复用)。

**当前阶段**　[第四轮 950DT 板测](docs/round4.md)中，B64、H64、TopK512 的 BF16 核心为 137.67 µs。此值不含分页索引转换和量化解包，尚无同口径原生 QSMLA 实测。本分支包含[尾块修复](docs/validation.md#尾块专项回归)及原生和 Mega 的配对测试。主机功能验证通过，待 950DT 验证。

**量化边界**　沿用社区按算子选精度的方式。CANN 路径读取滑窗 MXFP8、压缩 MXFP4，均带 BF16 scale。当前 `mega_packed` 用独立设备操作解包并调用原 BF16 核心，计入输出转 BF16 的时间。片上融合解包、Indexer／TopK、投影、跨层执行和服务引擎注册尚待实现。

| 入口 | 用途 |
| --- | --- |
| [原生 QSMLA 对照操作手册](docs/QSMLA_AB.md) | 上板先取 native，再跑修复回归和三种子 A/B，附结果解释和故障定位 |
| [工作计划与进度](docs/WORK_PLAN.md) · [实验模板](docs/experiments/TEMPLATE.md) | 四轮结果、未决任务、决策条件、分工和反馈标准 |
| [详细设计](docs/DETAILED_DESIGN.md) | vLLM 和 CANN 的精度与分发、片上资源、调度和融合设计 |
| [配对测试](mega/compare_qsmla.py) · [输入与解包](mega/qsmla_inputs.py) · [统计](plans/qsmla_report.py) | 区分原生、核心、完整 packed 接口和历史复测 |
| [设计和源码对比](docs/design.md) | TPOT41、PyPTO 主仓、pypto-lib 与 vLLM-Ascend 的差异，吞吐假设和资源账本 |
| [950DT 验证说明](docs/validation.md) | 编译、正确性、吞吐、真实数据回放、结果反馈 |
| [调度生成器](plans/generate.py) 和 [生成结果](csrc/plans.inc) | 检查依赖，固化五种程序顺序 |
| [设备入口](csrc/paged.hpp) 和 [计算及启动](csrc/dual_bank.asc) | AIV1 搬运、AIC 计算、AIV0 归并，无跨组屏障 |
| [调用接口](mega/attention.py) 和 [回放适配](mega/replay.py) | 页表映射、绑定、参考计算、真实数据转换 |
| [验证](mega/verify.py) 和 [离线选型](plans/rank.py) | 同形状对照，在时延预算内选择每批查询吞吐最高的方案 |

## 先取原生基线

在已加载目标服务软件栈的 950DT 空闲卡上执行。此命令不编译 Mega。

```bash
bash scripts/qsmla.sh native --device 0 --case full --mode eager --samples 30 --burst 1
```

完成下方正确性验证后用 `bash scripts/qsmla_series.sh 0 both graph 64` 运行三种子配对测试。只用 `native` 和 `mega_packed` 判断同接口差距。详见[测试手册](docs/QSMLA_AB.md)。

## 原核心快速验证

在已加载配套 CANN、torch 和 torch_npu 的隔离测试卡上运行。每一步通过后再继续。

```bash
bash scripts/verify.sh npu --device 0 --paged-only
bash scripts/verify.sh npu --device 0 --suite tail --replays 5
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

`group_heads` 可选 8、16 或 32；32 要求头数能被 32 整除，在 950DT 上会把每个请求的 team 数再减半（见 `docs/round3.md`）。

绑定后保持对象和缓冲区存活，在同一设备和流上原位更新输入。下一次启动会覆盖返回的 FP32 输出。默认方案只用于初始调试，生产选型需要按真实并发量和时延预算测试。页表解析位于该启动之前。所有性能表均须注明是否包含这一段开销。
