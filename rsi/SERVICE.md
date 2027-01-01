# 真实服务评测接口

这一步依赖现场模型、卡组、基线服务和质量、时延约束。仓库提供调度与回执验证，现场需要在候选工作区外接入独立的服务评测器。可在控制器推进开发阶段时由本地总控 Agent 同步准备，评测器只读、版本固定，开发会话不能编辑。若缺现场条件，保存开发结果，状态保持 `WAIT_SERVICE_JUDGE`。

## 启用

把评测器和它依赖的配置、数据集版本、拓扑、质量与 SLO 判据一起固定。由总控核对来源、隔离和完整性。启动参数中的 SHA-256 只校验入口脚本本身，依赖项和阈值应由脚本校验。独立分配整组设备，在评测器中完成分布式作业的互斥、超时清理和租约检查。控制器仅对指定逻辑卡加协作锁。启动或恢复时在原命令后追加下列参数，尖括号处换成现场值。

```text
--service-judge /srv/eval/mega_service.py --service-sha256 <64位小写十六进制摘要>
```

如有事先约定的绝对目标，可追加 `--target <有效输出token每秒每卡>`。不提供则持续搜索到预算上限。首次进入 throughput 时冻结评测器和目标。请勿使用 test 目录的模拟回执。

## 调用与输出

服务器在一次性候选源码目录下调用环境内的 Python，每次调用默认评测超时 1800 秒。无父版本和有父版本的调用分别为

```text
python3 -I JUDGE CANDIDATE DEVICE SEED
python3 -I JUDGE CANDIDATE DEVICE SEED INCUMBENT
```

两个源码目录都基于本次固定的 Git SHA 叠加候选文件。评测器独立构建、记录二进制和配置摘要，不复用开发阶段的临时产物。无 INCUMBENT 时 A 为同卡同栈原生 vLLM-Ascend，B 为候选。有 INCUMBENT 时 A 为上一轮保留的实测版本，B 为新候选。胜出后控制器使用同一个 SEED 再调用一次无 INCUMBENT 的评测。两次测量需各自保留独立证据。相同权重、逐算子精度、卡数、并行拓扑、请求、种子和缓存策略。至少两个 ABBA 配对，预热、测量窗口、显著性方法和业务流量权重均在运行前确定。不能事后选取最好批次。

保留同一批设备函数分段启动的诊断版本，独立对照常驻版本，分离单算子差异与跨层融合收益。它不充当原生或最佳版基线。

1. 先做多步数值、质量与依赖核对。检查 HC、Engram、窗口和压缩 KV、重选索引、路由、真实跨 rank 收发与合并、logits、普通生成步及启用 DSpark 时的接受和回滚。检查物理核分时表，无占位、回退或隐含独立启动。
2. 单独采集每个 rank 的实际设备 trace 和层级证据，核对每次目标前向一次启动及 L0–L39 顺序。独立通信 launch 不能算进主干一次启动。记录 embedding、LM Head、草稿、校验、提交、采样及整步总启动数。若主干之外还有独立入口，明确整步未单核。保留复核所需的原始证据，返回脱敏标识。
3. 性能测量关闭调试写回和 profiler。覆盖 B16/32/64/96/128、长上下文和长度混合，区分冷、热缓存和稳态流量。分母为稳态墙钟秒 × 分配卡数，分子仅计最终提交给请求的输出 token。剔除预热、padding、重放、被拒绝或回滚的草稿。固定相同质量和 TTFT/TPOT P95 上限，拒绝队列持续增长的场景。保存逐轮原始数据与最慢 rank 的分析，指标计算、SLO 与显著性判断均由独立评测器负责。

## 候选保留与正式验收

独立评测器先运行开发者未接触的留出用例，包括未公开的长度组合、页表换代、稀疏索引和路由偏斜。留出数据、阈值与未脱敏诊断留在现场。换种子复测开发集不能代替留出集。质量、数值、物理执行、稳态或时延失败时返回 `passed=false`。吞吐低于对照仍应报告合格测量，不能仅因速度低返回失败。

- 首次合格测量固定 workload_id 和 TTFT、TPOT 上限。workload_id 应由独立评测器对权重版本、精度、软件与原生版本、请求分布、服务拓扑、缓存协议、质量及统计方法等取稳定摘要。候选版本、对照类型、轮次种子和样本观测值不计入该 ID。
- 对每组原始正数 [A1,B1,B2,A2] 取 a=(A1+A2)/2，b=(B1+B2)/2。控制器重算 baseline=median(a)、candidate=median(b)，与报告值的相对容差 1e-6。要求 candidate/baseline−1 和 median(b/a−1) 都大于 min_gain，并由独立裁判按预先约定的方法确认显著。配对数下限只用于格式检查，不保证统计功效。预先约定最小样本、噪声门槛和重复搜索后的独立复验。
- 首个合格版本即使慢于原生也作为研发起点。之后须显著超过上版才触发第二次原生测量。未领先原生的进展记录为 SEARCH_PROGRESS，保留 measured_only。显著领先原生才记 SEARCH_BETTER，保留 verified_service。已经领先的版本不能被未通过原生复验的候选覆盖。只有领先原生并且满足指定绝对目标才能结束搜索。
- 举例说明状态转换。原生固定为 100，合格候选依次为 80、90、105，后两次分别显著胜过父版本，最后一次显著胜过原生。三次均保留代码，只有 105 可以声明领先。数字仅为控制器单测输入。

正常评测只输出一行以 `GATE_RESULT=` 开头的紧凑 JSON，退出码 0。整行控制在 128 KiB 内。基础设施故障非零退出。候选未通过时返回 `passed=false`、非空 `evidence` 和脱敏原因，供下一轮定位。通过时必备字段如下。

| 字段 | 约束 |
| --- | --- |
| passed, guards_passed | 合格测量均为布尔真 |
| paired_significant | 布尔值。独立评测器判定显著性，未显著时为 false |
| seed | 与命令行 SEED 一致的整数 |
| abba | 每组四个每卡吞吐原始值组成的二维数组，外层长度等于 proof.pairs |
| proof.workload_id、proof.holdout_passed | 固定非空负载标识、独立留出验证为 true |
| evidence | 非空、可复查的实验标识。实际报告和 trace 留在服务器 |
| baseline_kind | 无 INCUMBENT 时为 vllm_ascend，有则为 incumbent |
| baseline, candidate | 两边同口径的有限正数，按上述分组均值的中位数计算 |
| proof.metric | committed_output_tokens_per_s_per_card |
| proof.pairing, proof.pairs | ABBA，整数至少 2 |
| proof.ttft_p95_ms, proof.tpot_p95_ms | 有限正数，分别不超过 proof.ttft_limit_ms、proof.tpot_limit_ms |
| proof.dp、proof.tp、proof.ep、proof.batch_per_rank | 默认任务分别为整数 8、1、8、64，proof.world_size 为 8。报告每卡 64 活跃请求的主测点。全局 B64 和其他次要批量单列，不得混用 |
| proof.world_size, proof.ranks | 正整数，以及按 rank 从 0 开始排列的等长列表。每项含整数 rank、launches 等于 1、layers 等于完整的 0 至 39 整数列表、非空字符串 trace |
| proof 中的布尔字段 | weights、matched_precision、same_traffic、same_cache、same_topology、multistep_correct、quality、ttft_slo、tpot_slo、stable_queue、no_stubs、no_fallback、no_resource_conflicts、generation_accounted、moe_communication 均须由证据支持且为真 |

[回执校验](campaign.py)检查结构、必要断言与负载一致性，并重算配对收益。它无法从标识符复原真实 trace，也无法代替现场采集和复核。禁止用候选自报的布尔值填充 proof。控制器将完整回执保存在本地 round-*/evidence.json，验收需能凭实验标识和源码摘要回查现场记录。

## v3 原生基线预选

在独立评测器中用同一配置先筛选 CANN 和 FlashMLA+DeepSelect。核对请求、精度、缓存和 SLO，检查 profiler 实际调用与回退。若任一路径在该栈不适用，记录具体原因，结论只覆盖合格路径。用合格路径中每卡最终提交吞吐最高的作为原生对照。把预选报告冻结为单独的产物，不得将其数值用作后续 ABBA 实测值。测当前最佳版与测原生时都返回同一份预选描述。

| proof 新字段 | 要求 |
| --- | --- |
| stack_id、precision_id、moe_backend、survey_id | 非空字符串，定位部署软件、逐算子精度、实际专家后端与预选报告。报告应能还原共享及路由权重、实际输入格式和 MMA |
| native_routed_precision、routed_precision | 当前默认任务均须为 W4A4，分别由原生和候选的实际路由专家运行证据确定 |
| shared_precision、candidate_moe_backend、moe_trace | 逐项为非空字符串，记录共享专家精度、候选后端标识和可复核的实际数据面证据。共享精度随基线冻结。公开版 W4A8 只能用于开发 |
| native_backend | cann 或 flashmla_deepselect，必须属于最快合格路径 |
| baseline_survey | 对象，键恰好为 cann 和 flashmla_deepselect。每项成功时包含 eligible 为 true、可查的 trace 字符串与有限正数 tokens_s_card。无法参加时包含 eligible 为 false 和非空 reason |

控制器会在第一次合格测量后冻结上述字段和预选对象，包括预选分数。切换版本、流量、精度或基线后使用新状态目录。程序只检查回执数据，硬件采集、trace 真实性及资格判定由独立评测器负责。


评测时控制器已经在候选目录及父版本中放入同摘要的 build/reuse。按 rsi/remote.py 的 build_args(..., reuse=True) 从两个源码树分别构建，不能复用某个候选的二进制，也不能重新拉取浮动版本。记录每个产物摘要和实测加载路径。独立验证部署中实际运行的激活与权重量化、路由、共享专家及 EP8。若部署配置与 W4A4 目标不同，单列差异和开发数据，不修改证据来通过门槛。
