# Mega 的自主迭代

目标见[全层工作计划](../docs/WORK_PLAN.md)。在 950DT 上，每个 rank 的一次目标前向只启动一个常驻混合 Kernel，在设备端执行 DeepSeek V4.1-Flash 的 L0–L39，含 Attention、MoE 及所需通信。固定质量、TTFT 和 TPOT 约束，提升**稳态有效提交的输出 token/s/卡**。主干、普通完整生成步、含 DSpark 的生成步分别给出启动记录。不同物理资源可并行，同一 AIC 或 AIV 上的计算必须分时复用。

本目录提供控制器、远端执行器、固定测试、后续任务和验收接口。任务表描述要开发的内容。v12 提供 40 层单启动候选。R28、v6、v7 用于独立回归。验收还需要真实权重和 950DT 证据。

## 从旧任务切换

本版先编译 [v12 整体主干](../docs/V12.md)，默认目录为 `rsi/run-backbone-v12/`。保留旧版 `rsi/run-backbone-v11/`、`rsi/run-backbone-v10/`、`rsi/run-backbone-v9/`、`rsi/run-backbone-v8/`、`rsi/run-l23-v7/`、`rsi/run-l23-v6/`、`rsi/run-pod-v5/`、`rsi/run-reuse-v4/`、`rsi/run-l23-v3/`、`rsi/run-l23-v2/`、`rsi/run-l23/` 和 `rsi/run/` 的候选和回执，不要复制旧 state.json 或沿用旧任务。若旧控制器仍在运行，先通过旧工作树或显式 `python3 rsi/loop.py stop --state rsi/run-l23` 请求停止，状态目录按实际旧任务选择，等待已发起的作业退出再使用同一张卡。新任务中断后一直使用新目录与固定提交续跑。独立工作树可避免正在运行的控制器读到更新中的脚本。

## 给本地 Agent 的入口

本地总控按[交接指令](START.md)在 [Mega Issue #1](https://github.com/raindaywhu/Mega/issues/1) 回传允许公开的实测摘要，先报首次合编和 EP8 结果。每轮查看新增复核建议并引用原评论。无人回复时继续已授权实验。loop.py 自身不会发送 GitHub 评论。使用旧版固定工作树续跑时，可单独阅读新版指令并注明实际测试 SHA。

先读[交接指令](START.md)，在本地终端执行。只需本地有已配置的 Claude CLI、Python 3.10+、Git、OpenSSH。Linux 服务器需要已授权的非交互 SSH、Git、Python 3.10+、g++、CANN、torch 和 torch_npu。只在获准执行生成代码的隔离测试环境运行，使用低权限账号和指定的测试卡。控制器会把源码和诊断摘要交给本地 CLI 配置的模型，确认它们允许交给该服务。不要提供个人目录、令牌、生产数据或凭证。临时目录、工具限制和文件白名单均无法隔离运行中的 C++ 和 Python。

1. 本地和服务器都获取同一版 Mega。优先从干净的 main 执行 `git pull --ff-only origin main`。如有未提交工作或其他分支，使用独立 clone 或 worktree。服务器仓库包含本地完整提交 SHA 即可，控制器用 git archive 取出快照，不切换服务器工作树。Windows 本地建议用较短路径。
2. 核对 SSH 别名、已验证的主机密钥、服务器绝对路径、环境脚本和已分配的逻辑卡号。SSH 固定 BatchMode 和严格主机密钥检查。环境脚本设置 CANN 及 Python 路径，可省略已加载环境的 `--env`。不要凭卡空闲推断已经分配。
3. 在**本地 Mega 根目录**执行下列命令。替换示例参数。Windows 可将 python3 换成实际的 Python 入口。doctor 检查本地 CLI 的可执行路径和服务器编译、设备环境。模型是否能调用、写文件和解析结果需看首轮实测。

```bash
python3 rsi/upstream.py sync
python3 rsi/upstream.py audit
python3 rsi/loop.py doctor --ssh lab950 --repo /srv/test/Mega --env /srv/test/activate.sh --device 0
python3 rsi/loop.py start --ssh lab950 --repo /srv/test/Mega --env /srv/test/activate.sh --device 0 --hours 8 --rounds 50
python3 rsi/loop.py status
```

`start` 在本地后台运行，保证电脑不休眠。受管终端会清理子进程时改用前台 `run` 并由本地进程管理工具托管。两者择一。只出现 PID 不能说明首轮成功。检查控制器进程、`rsi/run-backbone-v12/controller.log` 和 `STATUS.json` 是否持续推进。默认运行目录为本地 `rsi/run-backbone-v12/`，可用 `--state` 指定其他私有目录，在所有命令中保持一致。默认时长 6 小时、总轮次 24，示例的 8 小时和 50 轮只是一批实验预算。每次模型调用默认最多 900 秒，可用 `--turn-seconds` 调整。模型沿用 CLI 配置，也可显式传 `--model` 和 `--claude`。

默认带卡任务会校验[上游锁文件](upstream.lock.json)。同步后请在有 PyTorch 的机器执行 `python3 rsi/upstream_check.py`。首次执行请按[算子复用与上板说明](../docs/UPSTREAM_REUSE.md)完成两种缓存布局回归。参考来自同一 Git 提交，已同步且 audit 合格可复用缓存。规划会话收到关卡索引，另外三个角色分别在独立工作区读取对应源码和测试。开发测试的出处与复核依据都会保留。

如果需要额外参考，可准备独立目录并给 doctor、start 和后续恢复命令加 `--references <本地目录>`。优先选取 [TPOT41 的全层设备函数](../docs/WORK_PLAN.md)、pypto-lib 的模型配置、HC/Engram 与层组实现，以及实际部署版本 vLLM-Ascend 的模型、量化和 Attention 代码。在目录内用 Markdown 注明版本与生效条件。仅收录允许模型阅读的 UTF-8 源码或 Markdown，排除隐藏文件、符号链接和整仓，最多 300 个文件、8 MiB。资料随各会话工作区提供，不作为候选上传到服务器。内容摘要随任务冻结。

## v12 自动编译与回执

默认使用 pipe 候选。先按 [v12 十四档消融](../docs/V12.md) 核对单一配置的 8 份 pipeline、inner、tiles、schedule 及层输出，再独立比较相邻两档。总控在与控制器错开的独占时段运行 scripts/v12.sh，依次做 ep8、golden 和 abba。screen 可串行运行十组单变量对照，首次失败即停。预检和每个开发候选只走当前编译配置。合成筛选不晋级服务关。

首项编译为 csrc/backbone40.asc，后续 develop 保留全部导出，编译相同翻译单元到 build/target40.so。即使单卡诊断能编译，主干编译失败也会返回失败。

仅当 SSH 服务器逻辑 0–7 整组已独占分配时给 start 或 run 加 `--reserved-ep8`。控制器获得八把锁后，在预检和每个开发候选上先跑八进程 40 层合成回归，随后跑原有单卡定位。核对 preflight.json 的 backbone40、evidence.json 内的 v12_smoke 及八份 rank 摘要。单卡模式不会启动 torchrun。切换资源模式须使用新 state，避免混用证据。真实参考、逐 rank trace 和吞吐验收独立执行，合成回执不能晋级为服务结果。


带卡默认任务从锁定源码生成 [设备适配目录](../docs/DEVICE_REUSE.md)，doctor 打印其摘要。第一次 start 或 run 在远端隔离目录先编译 backbone40.so，再依次检查 8 个探针翻译单元，编译 target40.so、pod_ep8.so 和 chain_ep8.so，通过后用分配的卡执行单次和重复调用诊断。主机可选 `python3 rsi/device.py --host-check`。设备预检期间 round 可以保持在 0。检查 STATUS.json 中的 BUILDING_DEVICE_STAGES、preflight、device_sha，并逐个看 preflight.json 中的 builds、packages 和 detail。对当前版本还要核对[跨层检查](../docs/L23_DEVICE.md)的 cross_layer 三项，依次运行 KV、Attention 和 [v7 双路径对照](../docs/V7.md)，失败则记录首个异常。EDGE_PASS 只代表本轮预检的诊断通过，独立探针仍可能有编译错误。develop 从 l2_l3_attn 起复测 v7 的八例，保留原始读回验证。另查 select_probe、chain_ep8、pod_a4_probe 和 packages 中原始头的哈希比较。[独立八卡差分](../docs/POD_A4W4.md)仅在预约整机运行，单卡预检不启动集合通信。纯编译或数值失败交给子会话修复，超时及设备异常遵循下方恢复流程。preflight.json 针对初始提交，修复效果以当前候选的 evidence.json 为准。

每轮从控制器重建同版设备目录，开发者对 build/reuse 或 upstream/ 的本地修改不会送入构建。可修改 csrc/target40/ 内适配器。独立检查器从 l2_l3_attn 起复测 B64 重入，并继续全前缀数值回归。任务表的 reuse 累积指定直接复用目标，device-reuse.json 记录静态调用位置和改写依据。物理调度必须提交 mega/target40/mpmd.json。静态记录仍需独立测试和复核确认实际执行。每卡 W4A8 对照和单次运行记录不能通过目标 W4A4 服务验收。

## 任务如何继续

[默认任务](mission.json)共有 12 个阶段。首轮即要求分配设备。未提供设备时保持在 l2_l3_kv 并报告 WAIT_ASSIGNED_DEVICE。旧 `probe.json` 只供显式诊断。控制器将[实践复核](../docs/MEGAKERNEL_REVIEW.md)、[设备设计](../docs/MegaKernel_B64_EP8.md)、首关检查器、服务协议以及[路由工具](../tools/mega_route_replay.py)自动放入子会话的源码快照。

| 阶段 | 要验证的计算 |
| --- | --- |
| l2_l3_kv | 从真实 C2 压缩和 TopK 开始，验证 L2 发布、L3 读取和独立窗口 |
| l2_l3_attn | 在上述依赖上接入两层投影与真实 Attention |
| l2_l3 | 真实 L2 Full 生产压缩 KV、索引和状态，L3 Reuse 消费。两层各自完成窗口、投影、HC、Attention、共享和路由专家 |
| l0_l3 → l14 → l19_l25 → l37_l39 | 依次运行 L0–3、L13–15、L19–25、L37–39，覆盖 Engram、压缩来源、重选和末层状态 |
| exchange40 → backbone40 | 设备内 EP 收发、按专家整批聚合、代次同步、L0–39 完整数学，逐 rank 采集启动证据 |
| generation → service | embedding、LM Head、采样、草稿、校验、提交与回滚，接 checkpoint 及真实服务。区分分段与全层版本 |
| throughput | 每卡 B64、DP8/TP1/EP8。首轮用原生 vLLM-Ascend，之后先挑战当前最佳候选，胜出再复测原生。未给目标值就在预算内持续搜索 |

每轮启动新 CLI 会话。规划者给出可证伪假设，开发者在[公共协议](develop.md)约定的路径写代码，独立测试者按[首关协议](l2_l3.md)或[后续协议](regression.md)写当前测试。前三关由[固定检查器](l2_l3.py)核对 NPU 观察点和独立 CPU 参考，执行基准、改变 L2、原地址恢复和空压缩，并注入陈旧读数。提交了 `mega/target40/mpmd.json` 时先做静态冲突检查。构建后先跑当前关，倒序复跑前置关，再用相同代码和驱动换种子复测当前关。换种子不能替代独立留出集。独立只读复核可以否决通过，无法覆盖失败。开发阶段均标为 development_only。只能由[独立服务评测](SERVICE.md)设置 service_verified。

吞吐阶段的 `SEARCH_PROGRESS` 保存满足质量、时延和真实执行约束的实测起点或改进版，标记 `measured_only`。超过上版后须再次对比原生，只有显著领先才记 `SEARCH_BETTER` 与 `verified_service`。此前已领先的版本受到保护。看 `accepted.json` 的 scope、metric 和 native_gain 区分进度。现场评测器需按[新协议](SERVICE.md)给出留出集、工作负载 ID、原始 ABBA 数据和种子。收到 `SERVICE_EVIDENCE_INCOMPLETE` 时检查证据与评测配置，保留原始记录和待复测候选。已锁定的脚本或判据如需变化，换新状态。

在仓库根目录执行 `python3 tools/mega_route_replay.py --batch 64 --samples 40 --waves 1 2 4 --tile-m 16` 复核分波代价。真实物理路由留在服务器，使用 `--input` 代替合成输入。估计的权重访问量不能作为实测 HBM 流量或服务收益。

| 本地文件 | 交接时如何使用 |
| --- | --- |
| STATUS.json、controller.log | 看当前阶段、轮号、阻塞和设备任务是否未决 |
| accepted.json、accepted/ | K，最近一次合格的候选，含基线 SHA、轮号、范围和源码。先核对 scope，再从固定 SHA 在独立工作树整理补丁。仅合入所需源码与测试，不带代理片段或运行目录 |
| memory.json、round-*/ | M，保存假设、候选摘要、失败和种子。查 proposal.json、files.json、evidence.json、result.json 还原实验。失败草稿和已接受版本分别保存 |
| policy.json | P，每四轮或连续停滞时提炼带证据轮号的选题规则，供下一轮规划参考，不能修改评测标准 |
| usage.jsonl | 模型返回的各角色用量。未返回价格时不推断费用 |

控制器不会自动把生成的源码推到 GitHub。服务评测一旦启用，基线、评测入口、摘要、设备及目标保持固定。结果应包含实际提交、候选摘要、软件栈、量化、拓扑、负载、证据标识、首个失败层和下一轮假设。

## 暂停和恢复

- `python3 rsi/loop.py stop` 创建 STOP 标记。等待当前调用安全返回。确认要恢复后仅移除本次状态目录中的 STOP，再使用原参数启动。
- `BUDGET_ENDED` 表示本批预算到期。时长按本次进程计，轮数是状态目录的累计上限。如已跑 50 轮，下一批改为 `--rounds 100`。继续使用同一份控制器、任务、资料、设备和状态目录。运行中的基线不会随 main 漂移。
- `BLOCKED_NO_NEW_EVIDENCE` 表示连续 6 次停滞。先看失败签名和复盘，找出缺失的接口、环境或反例，修正实际阻塞再续跑。不要循环提交同一补丁。
- `WAIT_ASSIGNED_DEVICE` 需要提供已分配的逻辑卡。设备锁只协调同一账号下的控制器，不能替代集群分配。设备忙时有限退避。遇到超时、运行异常或状态中有 pending，先核实远端任务已退出且卡健康，仅在核实后使用一次 `--confirm-idle`。不要重置设备或结束其他任务。
- `WAIT_SERVICE_JUDGE` 表示开发阶段已结束，缺独立服务评测。按 [SERVICE.md](SERVICE.md) 接上后用原状态继续。不要伪造证据或跳过该关。
- `PAUSED` 查看 reason 和 controller.log。外层恢复前先排除未决任务。不要删除 state.json 来清空失败。

## 离线自测

Linux 有 Python 3.10+、PyTorch、pytest 和 g++ 时，在完整 Git 仓库根目录执行。

```bash
python3 -m pytest -q
python3 rsi/test/run_tests.py --repo "$PWD"
```

第二条使用模拟 CLI、本地 Bash 代替 SSH，实际用 g++ 编译主机测试。覆盖错误定位、去重、复盘、暂停续跑和模拟吞吐晋级。两条命令均无法证明真实 Claude 服务、950DT 或模型吞吐已通过。
