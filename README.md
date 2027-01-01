# Mega

面向 Ascend 950DT 和 DeepSeek V4.1-Flash 的**高吞吐 Decode Attention 静态 MPMD 实验**。

第一版把已选压缩 KV 和滑窗 KV 的分页取数、QK、掩码、Softmax、PV、跨块在线合并和 attention sink 放进一次 `__mix__(1,2)` 启动。每组 AIC、AIV0、AIV1 执行不同程序。离线生成器固定发射顺序和缓冲复用，设备按请求读取实际物理行号。多请求并行时，重点比较同一份 KV 服务 8、16 或 32 头的代价。

**状态**　已有 Ascend 设备源码、C ABI、Python 调用、主机功能检查和上板脚本。主线已完成[四轮 950DT 实测](docs/round4.md)，覆盖 10 组矩阵与 14 组吞吐测量。本分支修复了[部分有效尾块的误判](docs/validation.md#尾块专项回归)，该修复待重新上板。`teams > 32` 通过 persistent team 循环分波执行。设备入口使用 BF16 KV。A5 MXFP4／MXFP8 支持离线解包回放。尚未实现设备端混合反量化、Indexer／TopK、投影、跨层执行和服务引擎注册。

| 入口 | 用途 |
| --- | --- |
| [设计和源码对比](docs/design.md) | TPOT41、PyPTO 主仓、pypto-lib 与 vLLM-Ascend 的差异，吞吐假设和资源账本 |
| [950DT 验证说明](docs/validation.md) | 编译、正确性、吞吐、真实数据回放、结果反馈 |
| [调度生成器](plans/generate.py) 和 [生成结果](csrc/plans.inc) | 检查依赖，固化五种程序顺序 |
| [设备入口](csrc/paged.hpp) 和 [计算及启动](csrc/dual_bank.asc) | AIV1 搬运、AIC 计算、AIV0 归并，无跨组屏障 |
| [调用接口](mega/attention.py) 和 [回放适配](mega/replay.py) | 页表映射、绑定、参考计算、真实数据转换 |
| [验证](mega/verify.py) 和 [离线选型](plans/rank.py) | 同形状对照，在时延预算内选择每批查询吞吐最高的方案 |

## 快速验证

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
