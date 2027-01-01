# Mega

面向 Ascend 950DT 和 DeepSeek V4.1-Flash 的**高吞吐 Decode Attention 静态 MPMD 实验**。

**当前进度**　[Round 28](docs/round28.md) 的 H64 静态混合内核已支持直接读取滑窗 MXFP8 与压缩 MXFP4 页。两个 32 头半块共享一次 KV 搬入，AIC 和两个 AIV 分时复用各自的计算资源。B64、H64、TopK512 的 packed 内核 profiler 中位数为 66.18 µs，Event P50 为 88.76 µs。原生比较需要同卡重测。

**本分支**　提供从两路逻辑索引、量化页表到 BF16 输出的配对测试，计入 Mega 的索引转换和输出转换。完整 Attention 层中的投影、缓存更新、Indexer、TopK 和 vLLM 接入仍待验证。详见[上板手册和整层原型计划](docs/R28_TO_LAYER.md)。

| 入口 | 用途 |
| --- | --- |
| [Round 28 量化对照](docs/R28_TO_LAYER.md) | 同卡三种子运行、指标边界和完整 Attention 层实验 |
| [量化入口](mega/packed_decode.py) 和 [配对测试](mega/compare_qsmla.py) | 比较原生 QSMLA、预解析 slots 的量化核心及包含映射和输出转换的 Mega |
| [设计和源码对比](docs/design.md) | TPOT41、PyPTO 主仓、pypto-lib 与 vLLM-Ascend 的差异，吞吐假设和资源账本 |
| [950DT 验证说明](docs/validation.md) | 编译、正确性、吞吐、真实数据回放、结果反馈 |
| [调度生成器](plans/generate.py) 和 [生成结果](csrc/plans.inc) | 检查依赖，固化五种程序顺序 |
| [设备入口](csrc/paged.hpp) 和 [计算及启动](csrc/dual_bank.asc) | AIV1 搬运、AIC 计算、AIV0 归并，无跨组屏障 |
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
