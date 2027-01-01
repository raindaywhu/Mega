# 950DT 上板、对照与反馈

本文验证 BF16 核心与尾块。量化原生基线和完整接口比较见[QSMLA 板测手册](QSMLA_AB.md)。

## 先拿到可靠的正确性结果

请使用隔离的 950DT 测试卡。加载与机器匹配的 CANN 环境，并在配套的 torch / torch_npu 环境运行。需要 Python 3.10+、含 `c_api/asc_simd.h` 的毕昇工具链和 GNU timeout。脚本读取 `ASCEND_HOME_PATH` 或 `ASCEND_TOOLKIT_HOME`。首次验证无需下载模型。

```bash
git clone -b bench/qsmla-950dt https://github.com/raindaywhu/Mega.git
cd Mega
git rev-parse HEAD
npu-smi info
bash scripts/verify.sh npu --device 0 --paged-only
```

这一步先检查生成代码是否一致，再编译 dav-3510 动态库，运行一对 tile 以及多对回绕。仅在上一步成功时继续。

```bash
bash scripts/verify.sh npu --device 0 --suite tail --replays 5
bash scripts/verify.sh npu --device 0 --suite matrix --replays 5
```

- 主路径固定形状，依次验证单槽、双槽、三槽、去除对间同步和 L0 乒乓。本地头数能被 16 或 32 整除时，再用相应头组重复。全矩阵含空压缩路、非整块尾部、乱序页、短窗口、重复回绕及多组。控制路径的 `packed_serial` 和 `packed_overlap` 指预收集的 BF16 数据。
- 每次用 NaN 覆盖输出并重新执行。包含逐元素容差、最大绝对误差、平均绝对误差、相对 L2 和重放一致性。FP32 稠密参考使用 atol/rtol 0.01/0.01，分块 BF16 概率参考使用 0.002/0.003，外部输出用 0.02/0.02。这些为实验筛查阈值。真实模型上线还需逐层误差、logits 和业务质量验证。
- 所有分页方案和 h8_serial 逐位对齐。若不一致，先留存首个失败用例，区分浮点归约差异、漏写、事件复用与真实越界。出现卡死或驱动错误请停止后续性能测试。单次验证 Python 进程的超时为 900 秒，编译单独执行。日志可以定位最后一个启动。
- 编译失败请提供第一条编译错误及上下文、工具链版本和完整编译命令，可用 `bash -x scripts/build.sh npu` 重现。优先核对 `__mix__`、block 编号、Fixpipe 目标、事件编号、向量接口与 L1／UB 分配。主机模型不覆盖这些设备语义。

## 尾块专项回归

在 [Round 4 基线](https://github.com/raindaywhu/Mega/blob/ab298e81ce5faa5d3320d12c2a0bcfea4b051a95/csrc/paged.hpp#L133-L146) 中，两个 64 路向量逐位置取最大值后只读取第 0 路。仅在相对位置 0 或 64 有有效行时才会保留尾块。短滑窗若只在右侧有有效行，可能直接丢掉整段历史。原主机路径用标量遍历，无法暴露此问题。

修复后两个 AIV 都对全部 64 路求最大值，主机也走同一段向量逻辑和事件 0 握手。用 `--suite tail` 单独验证 SWA 与压缩 KV，固定只跑分页路径。每个案例 130 条查询，前 128 条各保留一个有效行，依次覆盖全部偏移，最后两条分别为全负值和全部越界。Q 与 sink 都设为零，SWA 的值向量全为 1，压缩 KV 全为 2。单行有效时输出应分别为 0.5 或 1，两条无效对照应输出 0。五套计划均须通过。此套件仅验正确性。

原 `(2, 8, 513)` 测例的最后一个压缩索引被改成了 -1，两条查询的尾块都为空。现在保留首条查询的末索引，使两条查询分别覆盖保留和跳过。原 `(1, 8, 128)` 的尾块是完整滑窗。标准吞吐形状 K=512 和 K=2048 的补齐尾块均为空，输入保持不变。报告的 `skipped_tail_tiles` 按查询行统计，`qk_pv_mmad_calls` 已扣除跳过的尾块，按实际头组数乘算。

## 吞吐和时延一起比较

```bash
bash scripts/verify.sh npu --device 0 --suite throughput --paged-only --warmup 10 --samples 20 --burst 10 --replays 2
```

固定同一批输入做交错、轮转和逆序测试。T 取 16、32、64、128，本地 H 取 8、16、64，压缩选择宽度 512。另加 T=64、H=16/64、宽度 2048 两例，共 14 组。每组最后一行模拟仅有 17 个滑窗位置的短请求，首行有一个无效索引。其余行取随机压缩位置和完整窗口。这里的 512 和 2048 是选择宽度；128K 或 256K 原始上下文、索引器代价与服务队列均未被模拟。

每个 NPU Event 区间内只从 Python 进入一次本地函数，由 C++ 连续发射 burst 次，同流计时。取每个区间的平均单次微秒数，报告这些样本的 P50 和 P95，以及对应的 T × 10⁶ / 微秒。默认 20 轮得到每方案 40 个样本。**每秒查询行数只代表单层 Attention**。P95 是一组连续启动的平均时延的分位数。单次启动分布请再跑 `--burst 1`。热数据重复、提交空隙与缓存都会影响结果。页表转换、输入准备与主机搬运不在计时区间内。

需要多轮独立结果时，保留同一个编译产物，不要在轮次之间重编译。以下示例在首次上板验证成功后执行。

```bash
set -e
out=$(mktemp -d results/repeat.XXXXXX)
for seed in 1024 1025 1026; do
    timeout -k 15s 900s python -m mega.verify --device 0 --suite throughput --paged-only \
        --warmup 10 --samples 20 --burst 10 --seed "$seed" --output "$out/run-$seed.json"
done
python plans/rank.py "$out"/run-*.json --baseline h8_lookahead \
    --max-p95-ratio 1.00 --min-gain 0.03 > "$out/choices.json"
```

示例要求每一轮相对 h8_lookahead 的 P95 均不增加，吞吐至少提升 3%，再从合格者中选中位时延最低的方案。`null` 表示没有过门槛的方案。阈值可按业务预算调整。选型工具检查版本、二进制、设备名和计时参数，使用者还需保证同卡、同频、同负载且不混用不同工作集。结果只用于下一轮离线配置，运行时不会自行切换。

## 真实 V4.1-Flash 数据

### 入口一　已解析的 BF16 物理行

在本地保存一个纯 tensor 字典，键为 `q`、`compressed`、`swa`、`slots`、`sink`，可加 Python 浮点数 `scale` 和同 Q 形状的 `expected`。详见[数值与接口](design.md#数值与接口)。每行 query 的 TopK 已经过因果和有效长度处理。若手中是逻辑位置，用 `mega.resolve_slots` 转换。输入来自有权用于调试的测试流量。默认不自动采集或发送数据。

```bash
bash scripts/verify.sh host --fixture /tmp/mega-input.pt --paged-only
bash scripts/verify.sh npu --device 0 --fixture /tmp/mega-input.pt --paged-only
```

### 入口二　A5 混合量化的真实输出对齐

在隔离环境运行单步 eager Decode，禁止图捕获。让 vLLM 进程能导入本仓的 mega 包。对照 [qsmla 函数](https://github.com/vllm-project/vllm-ascend/blob/a90d5f488570967222111478e6433c212c327669/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py#L246-L293)，在已取得 `output` 的位置对选定的一层、一个 rank、一次调用执行以下片段，保留原返回值。文件以排他方式创建，需使用本人可读写的独立目录并避免重复进入。

```python
from mega.replay import capture_qsmla

fixture = capture_qsmla(q, ori_kv, cmp_kv, metadata, ori_indices, ori_lengths,
                        cmp_indices, cmp_lengths, sinks, softmax_scale, output)
with open("/tmp/mega-input.pt", "xb") as f:
    torch.save(fixture, f)
```

随后执行入口一的两条命令。若当前分支的变量名、索引语义或缓存布局不同，请先核对源代码。此入口仅接受每请求一个真实 query、有效压缩长度、两路逻辑索引和两路分页缓存。SWA 为 544 字节 MXFP8 E4M3FN，32 元素一组。压缩路为 320 字节 MXFP4 E2M1，16 元素一组。二者行尾均为 BF16 scale。只读取选中的行，CPU 反量化并紧凑重排，保留重复引用。低半字节对应偶数位置这一假设仍需与板端写入样本核对。解包后的真实参考偏差可能包括 MX 舍入和内部计算顺序，先比较 CPU 稠密参考与原生输出。该数据带 `correctness_only` 标志，程序拒绝对其计时。无法直接复用索引器的 E8M0 比例格式。

## 接下来怎样判定有收益

| 问题 | 对照和证据 |
| --- | --- |
| AIV1 被取数限制了吗 | 对比 paired 和 lookahead，记录填槽等待、GM 实际读字节、L2 命中率、MTE2/MTE3 活跃度。分开连续页与离散页 |
| AIC 和 AIV0 真正重叠了吗 | 对比 lookahead 和 streamed 的 QK 开始时刻与上一对 U 结束时刻。再用 pingpong 分离 MTE1 的影响 |
| 合并头有效吗 | 同一 H、T 和输入下比较 h8 与 h16，查活动组数、AIV0 归并时间、Cube 活跃度及尾波。不要跨不同本地头数直接比较吞吐 |
| 应否进入 vLLM | 在相同量化、相同页表、相同因果掩码和相同输出精度下，对原生 QSMLA 测算子及包含索引转换的完整路径。当前 BF16 微测不能替代该步骤 |
| 整机是否受益 | 固定 TP/DP/EP、图模式、MTP 策略与接受率，按并发扫描原生和实验版本。分别统计成功输出 token/s/卡、TPOT 与 TTFT 的 P50/P95/P99、排队和峰值显存。在同等时延约束下比较最大吞吐 |

建议真实业务压测同时覆盖 128K 和 256K 独立会话历史、约 1K 输出，并单列高前缀命中与冷缓存。服务接入、量化等价与跨层融合是后续工作。

## 首轮需要回传

1. Git SHA、950DT 型号、卡数、频率及同卡负载、驱动、CANN、torch、torch_npu 版本。
2. 每次运行的 `status`、`run.log` 和已有的 `report.json`。首次编译失败可能没有 JSON。失败时说明最后成功的计划和首条错误。
3. 成功后提供 3 轮吞吐报告、选型结果和同一形状下的性能时间线，优先 T=64、H=64、选择宽度 512。补充实际业务的本地头数、有效 TopK 分布、可接受 P95 预算。
4. 只回传脱敏指标与日志。保留输入在测试机本地，勿上传原始 KV、激活、权重或用户请求。

主机复核可运行 `python -m pytest -q`、`bash scripts/verify.sh host --suite tail --replays 0` 和 `bash scripts/verify.sh host --suite matrix --replays 1`。主机模型只能检查计算与事件协议，芯片指令、异步可见性和性能请以上板结果为准。
