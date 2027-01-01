# Mega 的自主迭代

目标见[全层工作计划](../docs/WORK_PLAN.md)。在 950DT 上，每个 rank 的一次目标前向只启动一个常驻混合 Kernel，在设备端执行 DeepSeek V4.1-Flash 的 L0–L39，含 Attention、MoE 及所需通信。固定质量、TTFT 和 TPOT 约束，提升**稳态有效提交的输出 token/s/卡**。主干、普通完整生成步、含 DSpark 的生成步分别给出启动记录。不同物理资源可并行，同一 AIC 或 AIV 上的计算必须分时复用。

本目录提供控制器、远端执行器、固定测试、后续任务和验收接口。任务表描述要开发的内容。仓库现有 R28 仅覆盖 Attention 子模块。运行控制器会生成候选源码，不代表已经完成全模型或上板验证。

## 给本地 Agent 的入口

先读[交接指令](START.md)，在本地终端执行。只需本地有已配置的 Claude CLI、Python 3.10+、Git、OpenSSH。Linux 服务器需要已授权的非交互 SSH、Git、Python 3.10+、g++、CANN、torch 和 torch_npu。只在获准执行生成代码的隔离测试环境运行，使用低权限账号和指定的测试卡。控制器会把源码和诊断摘要交给本地 CLI 配置的模型，确认它们允许交给该服务。不要提供个人目录、令牌、生产数据或凭证。临时目录、工具限制和文件白名单均无法隔离运行中的 C++ 和 Python。

1. 本地和服务器都获取同一版 Mega。优先从干净的 main 执行 `git pull --ff-only origin main`。如有未提交工作或其他分支，使用独立 clone 或 worktree。服务器仓库包含本地完整提交 SHA 即可，控制器用 git archive 取出快照，不切换服务器工作树。Windows 本地建议用较短路径。
2. 核对 SSH 别名、已验证的主机密钥、服务器绝对路径、环境脚本和已分配的逻辑卡号。SSH 固定 BatchMode 和严格主机密钥检查。环境脚本设置 CANN 及 Python 路径，可省略已加载环境的 `--env`。不要凭卡空闲推断已经分配。
3. 在**本地 Mega 根目录**执行下列命令。替换示例参数。Windows 可将 python3 换成实际的 Python 入口。doctor 检查本地 CLI 的可执行路径和服务器编译、设备环境。模型是否能调用、写文件和解析结果需看首轮实测。

```bash
python3 rsi/loop.py doctor --ssh lab950 --repo /srv/test/Mega --env /srv/test/activate.sh --device 0
python3 rsi/loop.py start --ssh lab950 --repo /srv/test/Mega --env /srv/test/activate.sh --device 0 --hours 8 --rounds 50
python3 rsi/loop.py status
```

`start` 在本地后台运行，保证电脑不休眠。受管终端会清理子进程时改用前台 `run` 并由本地进程管理工具托管。两者择一。只出现 PID 不能说明首轮成功。检查控制器进程、`rsi/run/controller.log` 和 `STATUS.json` 是否持续推进。默认运行目录为本地 `rsi/run/`，可用 `--state` 指定其他私有目录，在所有命令中保持一致。默认时长 6 小时、总轮次 24，示例的 8 小时和 50 轮只是一批实验预算。每次模型调用默认最多 900 秒，可用 `--turn-seconds` 调整。模型沿用 CLI 配置，也可显式传 `--model` 和 `--claude`。

建议启动前准备独立目录并给 doctor、start 和后续恢复命令加 `--references <本地目录>`。优先选取 [TPOT41 的全层设备函数](../docs/WORK_PLAN.md)、pypto-lib 的模型配置、HC/Engram 与层组实现，以及实际部署版本 vLLM-Ascend 的模型、量化和 Attention 代码。在目录内用 Markdown 注明版本与生效条件。仅收录允许模型阅读的 UTF-8 源码或 Markdown，排除隐藏文件、符号链接和整仓，最多 300 个文件、8 MiB。资料随各会话工作区提供，不作为候选上传到服务器。内容摘要随任务冻结。

## 任务如何继续

[默认任务](mission.json)共有 12 个阶段。不要把只含三项的 `probe.json` 当成完整任务使用。

| 阶段 | 生成和验证内容 | 通过后 |
| --- | --- | --- |
| host40 → device40 → fresh40 | 单 rank 整数代理。主机线程模型、指定卡、换种子重建复测。检查 1C2V 交接、L20 扰动、L24 切换、原地址重放、空 block | 自动切换到 csrc/target40.asc。代理只说明控制流 |
| norm40 | BF16 加权 RMSNorm，5120 维，40 次逐层换权重。B1/17/64 各复用原地址两次。独立 CPU 参考核对每层及最终误差 | 复用设备数学函数，保留调试接口 |
| state40 → attention40 → moe40 | HC、Engram、残差、投影、动态页和索引、量化 Attention、路由、共享及路由专家 | 在同一入口逐段集成。按实际 checkpoint 与社区运行路径逐算子核对量化 |
| exchange40 → backbone40 | 设备内通信、代次同步、L0–39 真实计算、连续多步状态、每 rank trace | 单卡逻辑回放只用于排错。最终要有实际拓扑下的证据 |
| generation → service | embedding、LM Head、采样、草稿、校验、提交与回滚，接 checkpoint 和对照服务，覆盖 B16/32/64/96/128 与长短混合请求 | 先测完整版本相对 vLLM-Ascend 的收益 |
| throughput | 每轮回归数值，再交给[独立服务评测](SERVICE.md)同卡配对。首次胜出后，下一轮挑战已验证的最佳版本 | 未给目标值会持续寻找改进，直到预算用完或出现阻塞。只有指定目标且符合验收才完成整个默认任务 |

本地控制器按轮启动新 CLI 会话。规划者给出可证伪假设和放弃条件，开发者只改候选源码。[开发协议](develop.md)约定了实际设备入口、测试和输出。norm40 使用仓库固定的[数值参考](numerics.py)。后续开发阶段由另一个会话写当前阶段的独立正反例，服务器重跑所有既有数值检查，再由只读会话复核。复核可否决一次通过，无法覆盖失败。开发阶段全部标记为 `development_only`。真实服务评测通过前 `service_verified` 为 false。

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
