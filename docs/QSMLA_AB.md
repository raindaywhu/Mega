# 950DT 上的 QSMLA 对照实验

**要回答的问题**　在同一张 950DT 上，64 条请求各 Decode 一个 token，64 个本地 Q 头，滑窗 128 行，压缩 TopK 512 行。给两种实现同一份分页量化 KV、索引、长度、Q 和 sink，到 BF16 输出就绪，哪条路径更快？另报历史 BF16 算子，定位差距。这里不加载模型，也不测整层、整机或投机接受率。

[工作计划](WORK_PLAN.md) · [源码、精度与实现边界](DETAILED_DESIGN.md) · [原核心验证](validation.md) · [交接模板](experiments/TEMPLATE.md)

## 1. 第一次上板

占用一张空闲卡。使用与目标服务相同的 vLLM、vLLM-Ascend 及其 C++ 扩展、torch、torch_npu、cann_ops_transformer 和匹配的 DSL 运行环境。加载 CANN 的 set_env.sh。Mega 还需要 dav-3510 毕昇、asc_simd.h 和 GNU timeout。仅测原生时无需编译 Mega。记录驱动、固件、板型后缀、功率模式、频率、温度和有无其它负载。旧实验的 9.3.0.P253 不保证具备新接口。

```bash
git clone -b bench/qsmla-950dt https://github.com/raindaywhu/Mega.git
cd Mega
git rev-parse HEAD
git status --short
npu-smi info
python -m pip list | grep -Ei 'vllm|torch|cann|dsl'
```

可用 `MEGA_STACK_ID` 记录镜像摘要或软件栈编号，用 `MEGA_CANN_VERSION` 填实际版本。脚本尝试读取 version.info。若结果为 unknown，请在反馈中补全。确认工作区干净，同一组实验不切换卡、不切换代码或镜像。

**先取原生基线**。这一步通过后，即使 Mega 编译失败也能反馈原生满载时间。图模式需要单独测。

```bash
bash scripts/qsmla.sh native --device 0 --case full --mode eager --samples 30 --burst 1
```

**验证尾块修复和多波次正确性**。以下各步遇错停止，保留现场。详见[尾块专项](validation.md#尾块专项回归)。

```bash
bash scripts/verify.sh npu --device 0 --paged-only &&
bash scripts/verify.sh npu --device 0 --suite tail --replays 5 &&
bash scripts/verify.sh npu --device 0 --suite matrix --replays 5
```

**给出配对结果**。先做一次 eager 对照，再运行主实验。series 参数顺序为设备、用例、模式、批量、原始历史长度。默认使用同一份新编译的二进制、三个独立进程，种子 1024、1025、1026。每组 10 次预热、30 轮正反序、每个区间只发一次。图模式失败时单独报告 eager，不能用 eager 填图模式栏。

```bash
bash scripts/qsmla.sh npu --device 0 --case both --mode eager --burst 1 --samples 30 &&
bash scripts/qsmla_series.sh 0 both graph 64
```

主要结果在 `results/series-*/summary.json`。请同时保留目录下各 seed 的 `status`、`run.log` 和 `report.json`。单次实验在 `results/qsmla-*/`。主实验先看 full，再看 r4。若图模式未跑通，另用 `bash scripts/qsmla_series.sh 0 both eager 64` 收集同模式数据。

## 2. 谁和谁比

| 报告字段 | 输入、工作和输出 | 用途 |
| --- | --- | --- |
| `native` | 社区 writer 产生两路 packed KV，按逻辑索引和页表读，vLLM 封装调 CANN 计算，BF16 出 | 本机原生基线 |
| `mega_packed` | 同一份 packed 数据，计入逻辑转物理、gather、查表解码、乘 scale、写 BF16 暂存、生成 slots、Mega 和输出转 BF16 | **当前唯一可与 native 按接口比较的 Mega 路径**。多算子功能实现，尚未融合 |
| `mega_core` | 计时前从同一份量化字节解出 BF16 物理页和 slots，单次 Mega，FP32 出 | 判断只优化解包够不够，不能当作量化路径收益 |
| `legacy_r4` | r4 原始随机 BF16，未经量化，H32 pingpong，C++ 内 repeat，使用当前尾块修复 | 桥接 Round 4，独立计时，不进胜负判断。开启 flush 时不采集 |

KV 写入、索引选择、生成一次可复用的 metadata、CPU 参考、首次 JIT 和图捕获均在计时区间外。该边界假设上游已准备好索引和原生任务表。若部署每步需要重建或等待，另做含准备和等待的块级实验。图下每次 replay 一条完整路径。eager 包括流上可见的主机下发间隙。脚本将 `TASK_QUEUE_ENABLE=0`，保证原始流提交和 PyTorch 操作有序，整机还要在实际服务配置下复测。

| 用例 | B=64 的有效行数 | 说明 |
| --- | --- | --- |
| full | 8,192 + 32,768 | 每行 128+512，短页池，测满负载，单层每批 40,960 个有效 KV |
| r4 | 8,081 + 32,255 | 末请求窗口 17 且无压缩行，首请求 511 个压缩行。复用历史随机序列。短窗口按原生接口左对齐，旧核原始布局由 legacy 复现 |
| long2 | 8,192 + 32,768 | 按 2 倍压缩把选择位置分散到 128K 或 256K 历史的随机页表，测试地址跨度。仅填选中的行，窗口只保留最后两页映射 |

前两组每请求仅分配两页窗口和五页压缩缓存，压缩可见长度 637。它们是算子压力样本，窗口和压缩长度独立构造。long2 不含真实访问局部性、缓存命中行为、实际打分或跨层依赖。B64、256K 时仅压缩 BF16 对照池约 8 GiB，量化池约 2.5 GiB，另有临时区和框架开销。先确认剩余显存。

## 3. 解释结果

- 两条路径共享输入。`logical_sha256` 覆盖 Q、sink、索引、可见长度和页表，`selected_payload_sha256` 覆盖所选量化字节。`checks` 含误差和交叉对照。`phase`、`error` 用于恢复失败现场。完整的成功条件为进程退出码 0、报告通过且各用例通过。
- 每轮轮换首个方案，正序再逆序，每个方案每轮两个 NPU Event 区间。`raw_us` 是每个区间用时除以 burst，P50 用中位数，P95 用最近秩。`burst=10` 是连续发射均值的分位数。单调用尾延迟用 `burst=1`。`query_rows_per_s` 只适用于单层。
- 每个用例读取 `cases[].graph.variants.native.p50_us` 和 `mega_packed.p50_us`。比值 `native_over_mega.mega_packed.p50_us` 等于原生耗时除以 Mega 耗时，大于 1 表示 Mega 较快。以微秒报告绝对差。不要把加速倍数直接写成耗时下降百分比。
- 汇总脚本重新计算原始样本，校验相同软件栈、Git SHA、调度器摘要、二进制、用例配置以及种子不重复。`min_native_over_packed_p50` 是各轮最差加速比。`max_packed_over_native_p95` 越小越好。`enough_for_single_call_screen` 与 `all_runs_faster_with_no_p95_regression` 需同时成立才能通过建议的初筛。还需核实环境字段完整、重复同一实现时的噪声、实流量和服务指标。
- 若原生比核心还快，先查头组重复读、流水和 FIXPIPE 交接。若核心有优势而 packed 反落后，先在 AIV1 合并寻址与解包。两者做差包含布局和缓存变化，不能解释成纯反量化耗时。若结果接近，互换试验时段并增加独立轮数，保留失败种子。

## 4. 复现与扩展

以下命令使用本次构建产物。切换分支、编译选项或 CANN 后先用 npu 重编译。reuse 检查源码时间，正式结论还要对比库摘要。

```bash
# 历史 burst 口径和对应的 interleaved 样本
bash scripts/qsmla.sh reuse --case r4 --mode eager --device 0 --seed 1024 --warmup 10 --samples 20 --burst 10
# 同一份热数据与额外写流量的敏感性，冲刷在 Event 区间外
bash scripts/qsmla.sh reuse --case full --mode graph --burst 1 --samples 30 --flush-mib 256
# 长地址跨度与批量扩展，分别汇总，禁止混算
bash scripts/qsmla_series.sh 0 long2 graph 64 131072
bash scripts/qsmla_series.sh 0 long2 graph 64 262144
for b in 16 32 96 128; do bash scripts/qsmla_series.sh 0 full graph "$b" || break; done
```

`--flush-mib` 是定量的额外写流量，不能保证完全清空 L2。另用 profiler 分析目标 kernel、辅助 kernel、流空隙、GM 读写和等待。不能拿原生的单条 MIX_AIC 记录除以包含多个 kernel 的 Event 时间。原样保存未开 profiler 的基准。

## 5. 故障定位和反馈

| 首个失败点 | 先查什么 | 回传什么 |
| --- | --- | --- |
| setup、编译 | 当前卡型号和核数、CANN 环境、扩展和 CANN 对应版本 | 第一条错误及上下文、版本、命令、status。编译失败可能没有 JSON |
| pack | 两路 writer 注册、slots dtype、行字节和 scale 布局 | 真正异常和两路相对 L2，禁止更换精度后混报 |
| native_metadata、native_preflight | metadata 和 compute 的 schema、mode、长度和布局、DSL 依赖 | schemas、dispatcher 摘要、实际加载版本、首个错误 |
| mega_bridge、correctness | 先看核心，再查物理行、低高半字节、scale 和输出 cast | 用例、seed、各路径首个误差，切勿直接放宽阈值 |
| graph 或压力后 | 原始启动是否被 capture、指针是否稳定、改变 Q 是否生效 | eager 对照、异常、日志。超时或驱动错误停止后续负载 |

仅 CANN 环境允许显式诊断 `bash scripts/qsmla.sh native --backend cann --writer fixture --case full --mode eager --burst 1`。合成字节不模拟社区精确舍入，汇总拒绝该结果。CPU 可运行 `bash scripts/qsmla.sh host --batch 2`，只验证功能。脚本不自动降级。

交接时复制[模板](experiments/TEMPLATE.md)，注明 Git SHA 和受控原始结果位置。日志先去身份、路径和密钥。不要上传请求、激活、页表、KV、模型权重或完整未审查的 profiling 包。
