# 真实服务评测接口

这一步依赖现场模型、卡组、基线服务和质量、时延约束。仓库提供调度与回执验证，现场需要在候选工作区外接入独立的服务评测器。可在控制器推进开发阶段时由本地总控 Agent 同步准备，评测器只读、版本固定，开发会话不能编辑。若缺现场条件，保存开发结果，状态保持 `WAIT_SERVICE_JUDGE`。

## 启用

把评测器和它依赖的配置、数据集版本、拓扑、质量与 SLO 判据一起固定。由总控核对来源、隔离和完整性。启动参数中的 SHA-256 只校验入口脚本本身，依赖项和阈值应由脚本校验。独立分配整组设备，在评测器中完成分布式作业的互斥、超时清理和租约检查。控制器仅对指定逻辑卡加协作锁。启动或恢复时在原命令后追加下列参数，尖括号处换成现场值。

```text
--service-judge /srv/eval/mega_service.py --service-sha256 <64位小写十六进制摘要>
```

如有事先约定的绝对目标，可追加 `--target <有效输出token每秒每卡>`。不提供则持续搜索到预算上限。首次进入 throughput 时冻结评测器和目标。请勿使用 test 目录的模拟回执。

## 调用与输出

服务器在一次性候选源码目录下调用环境内的 Python，默认评测超时 1800 秒。首次对照和后续挑战分别为

```text
python3 -I JUDGE CANDIDATE DEVICE SEED
python3 -I JUDGE CANDIDATE DEVICE SEED INCUMBENT
```

两个源码目录都基于本次固定的 Git SHA 叠加候选文件。评测器独立构建、记录二进制和配置摘要，不复用开发阶段的临时产物。无 INCUMBENT 时 A 为同卡同栈原生 vLLM-Ascend，B 为候选。首次突破前一直使用原生对照。有 INCUMBENT 时 A 为已验证最佳实现，B 为新候选，继续记录原生锚点以识别漂移。相同权重、逐算子精度、卡数、并行拓扑、请求、种子和缓存策略。至少两个 ABBA 配对，预热、测量窗口、显著性方法和业务流量权重均在运行前确定。不能事后选取最好批次。

保留同一批设备函数分段启动的诊断版本，独立对照常驻版本，分离单算子差异与跨层融合收益。它不充当原生或最佳版基线。

1. 先做多步数值、质量与依赖核对。检查 HC、Engram、窗口和压缩 KV、重选索引、路由、真实跨 rank 收发与合并、logits、普通生成步及启用 DSpark 时的接受和回滚。检查物理核分时表，无占位、回退或隐含独立启动。
2. 单独采集每个 rank 的实际设备 trace 和层级证据，核对每次目标前向一次启动及 L0–L39 顺序。独立通信 launch 不能算进主干一次启动。记录 embedding、LM Head、草稿、校验、提交、采样及整步总启动数。若主干之外还有独立入口，明确整步未单核。保留复核所需的原始证据，返回脱敏标识。
3. 性能测量关闭调试写回和 profiler。覆盖 B16/32/64/96/128、长上下文和长度混合，区分冷、热缓存和稳态流量。分母为稳态墙钟秒 × 分配卡数，分子仅计最终提交给请求的输出 token。剔除预热、padding、重放、被拒绝或回滚的草稿。固定相同质量和 TTFT/TPOT P95 上限，拒绝队列持续增长的场景。保存逐轮原始数据与最慢 rank 的分析，指标计算、SLO 与显著性判断均由独立评测器负责。

正常评测只输出一行以 `GATE_RESULT=` 开头的紧凑 JSON，退出码 0。整行控制在 128 KiB 内。基础设施故障非零退出。候选未通过时返回 `passed=false`、非空 `evidence` 和脱敏原因，供下一轮定位。通过时必备字段如下。

| 字段 | 约束 |
| --- | --- |
| passed, guards_passed, paired_significant | 均为布尔真 |
| evidence | 非空、可复查的实验标识。实际报告和 trace 留在服务器 |
| baseline_kind | 无 INCUMBENT 时为 vllm_ascend，有则为 incumbent |
| baseline, candidate | 两边同口径的有限正数，候选需严格更高 |
| proof.metric | committed_output_tokens_per_s_per_card |
| proof.pairing, proof.pairs | ABBA，整数至少 2 |
| proof.ttft_p95_ms, proof.tpot_p95_ms | 有限正数，分别不超过 proof.ttft_limit_ms、proof.tpot_limit_ms |
| proof.dp、proof.tp、proof.ep、proof.batch_per_rank | 默认任务分别为整数 8、1、8、64，proof.world_size 为 8。报告每卡 64 活跃请求的主测点。全局 B64 和其他次要批量单列，不得混用 |
| proof.world_size, proof.ranks | 正整数，以及按 rank 从 0 开始排列的等长列表。每项含整数 rank、launches 等于 1、layers 等于完整的 0 至 39 整数列表、非空字符串 trace |
| proof 中的布尔字段 | weights、matched_precision、same_traffic、same_cache、same_topology、multistep_correct、quality、ttft_slo、tpot_slo、stable_queue、no_stubs、no_fallback、no_resource_conflicts、generation_accounted、moe_communication 均须由证据支持且为真 |

[回执校验](campaign.py)只检查结构、必要断言和记录数值。它无法从标识符复原真实 trace，也无法代替现场采集和复核。禁止用候选自报的布尔值填充 proof。控制器将完整回执保存在本地 round-*/evidence.json，验收需能凭实验标识和源码摘要回查现场记录。
