# 从上游设备函数到单启动 Decode

目标是 DeepSeek V4.1-Flash、950DT、每卡 B64、DP8/TP1/EP8。每个 rank 在一次混合启动中执行 L0–39 的真实 Attention、专家和通信。最终优化指标为满足质量及 TTFT、TPOT P95 约束时的有效提交输出 token/s/卡。

[v7](V7.md)已接双层链，EP8 需要单独验证。[v6 跨层入口](L23_DEVICE.md)已将 QKV、C2、索引、FlashMLA 与 Wo 接入同一次设备启动的源码。下文保留分阶段排障方法。FlashMLA→Wo 有单启动诊断入口，输入为已经选好的两路 KV。[POD 原生 W4A4](POD_A4W4.md)提供独立 EP8 诊断和可内联的设备函数。其余适配器供下一阶段接入。尚未完成 40 层或确认毕昇编译、950DT 数值与性能。诊断的第二遍用于检测重入，不能记为完成两层计算。

## 在哪里改

| 路径 | 已交付的代码 | 上板先确认什么 |
|---|---|---|
| [rsi/device.py](../rsi/device.py) | 对照锁文件生成 10 个 DeepGEMM 主仓入口、2 个 POD 入口、FlashMLA 设备正文、vLLM 的 3 个 KV 头、DeepSelect BF16 正文、布局测试和 8 个编译探针 | 核对 manifest.json 中每个原文件、改动标志、前后 SHA-256。确认 wheel、CANN、驱动与部署命中路径 |
| [target40.asc](../csrc/target40.asc) | 重入诊断入口构造两套页参数和 FastDivMod，支持一次或两次设备内调用 | 32 组 1C2V，所有核参与，无分组提前退出，保留诊断 ABI |
| [flash_wo.hpp](../csrc/target40/flash_wo.hpp) | 调用 FlashMLA Decode，消费初始化时预置的 EMPTY 事件，等待所有输出和 scale，再直接传给 DeepGEMM Wo | 重点核查每个等待是否有对应的到达、MTE3 可见性、跨阶段重复使用 flag，随后测转置和屏障尾部 |
| [projections.hpp](../csrc/target40/projections.hpp) | 为 QKV 传入显式参数，保留双投影、归一化、量化和 SWA 写入 | Q-A RMS 乘 2、权重是否吸收该倍数、Indexer 的 BF16 或 FP8 输入选择 |
| [index_score.hpp](../csrc/target40/index_score.hpp) | 用上游分页 MQA 的 H32、D128、64/128 行页实例，区分 FP4 和 FP8 tiling | 核对页内布局、metadata、无效行、有效长度。补精确 TopK、跨核合并与逻辑 ID 恢复 |
| [hc.hpp](../csrc/target40/hc.hpp) | B64 的 mHC 双输出和简单 BF16 Gate 特化 | 核对实际路由、物理专家映射、是否需要额外 mask、bias 和不同 K split。共享与路由分支分别处理 |
| [ep8_w4a4.hpp](../csrc/target40/ep8_w4a4.hpp) | POD 双量化 mHC、独立的原生 A4 MegaMoE 与直连布局 | [同版 EP8 诊断](POD_A4W4.md)、MTE 与实际部署模式分别测 |
| [ep8_w4a8.hpp](../csrc/target40/ep8_w4a8.hpp) | 公开版整段 MegaMoE，保留 metadata、供数、双 GEMM、通信、combine 与回收 | 只用于 W4A8 对照。不能把没有 A4 激活的数据面当作部署版 W4A4 |
| [mega/check_reuse.py](../mega/check_reuse.py) | B64 固定 ABI、两路真实量化行、独立解析参考、切换长路的反例 | 仅校验指定形状和合成矩阵，需另测非平凡 RoPE、随机密集权重、checkpoint 和逐 rank trace |

原始版本由 [upstream.lock.json](../rsi/upstream.lock.json) 固定。采用 DeepGEMM-Ascend fd5d22d、POD 5b92e13、FlashMLA 98cea92、vLLM-Ascend 51133d9。构建按原文哈希校验。设备目录在运行时生成，Git 中只保存转换器和自有适配代码。上游原始头的声明和仓库许可证随生成物保留，KV 头标注 CANN Open Software License Agreement Version 2.0。

## 最短复现

在有上游访问权的 Mega 工作树运行。已有相应 Git 对象可在 sync 后追加 --deepgemm、--flashmla、--vllm、--pod 四个本地仓库路径。

```bash
python3 rsi/upstream.py sync
python3 rsi/upstream.py audit
python3 rsi/device.py --host-check
python3 rsi/upstream_check.py
python3 -m pytest -q rsi/test/test_device.py rsi/test/test_pod.py
```

host-check 需要 g++ C++20。主机可核对参数大小、布局和生成文件。目标版本不同或目录中有额外文件时脚本会报错，保留旧目录并使用干净工作树。独立服务器单独执行以下命令时先在服务器同步同版源文件。常规 RSI 路径只需本地同步，控制器会将设备头随 SSH 请求送入临时目录。请使用独占的已分配设备，在服务器有超时监控和异常处置能力的条件下测试。

```bash
bash scripts/build.sh target40
TASK_QUEUE_ENABLE=0 python3 -m mega.check_reuse --device "$DEVICE"
```

手动运行只编译单入口。默认带卡 RSI 会先编译 qkv_wo、flash、score、kv、hc_gate、ep8_control、pod_a4、select 八个探针，再构建 target40.so、pod_ep8.so 和 chain_ep8.so。kv 探针仅检查两个 VF 头是否能一起解析。其他探针检查指定模板，不代表所有量化及分桶组合可用。使用 C++20、dav-3510、禁用 fast-math 并生成资源报告，原 R28 的主机及设备构建仍走原参数。若编译异常先对照 preflight.json 中的实际命令和单项日志，再改相应适配器。独立探针均通过、合编失败时重点查同名符号、参数大小、CANN 头冲突、UB/栈以及指令体积。

### 单入口的正确性边界

[FlashMLA 设备正文](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/ascend_kernels/prefill/sparse/kernel_body.h#L1215) 位于 prefill/sparse，包含 Decode。当前实例为 H64、128 个 SWA 位置、512 个长路位置、sink、Q RoPE、O 共轭 RoPE 与 MXFP8 Cast。最终 Q norm 关闭，前面 Q-A 的 norm 仍需保留。短路页为 128×528 字节，长路页为 64×288 字节。Flash 的 out_sf 指针字段跨后端共用，Ascend 实际以两个 UE8M0 打包成 int16，按 [8,64,B] 存储。Wo 直接引用生产者的 out_fp8 与 out_sf，stride 单位为 int16 元素。Wo 内部的中间张量仍走 GM。

1. 运行一次，检查 Wo 输出，第二块输出的 NaN 哨兵不得改变。
2. 在同一次启动内连续运行两次，复用所有工作区。第二次索引切到另一组符号相反的长路行。读回两个结果，并主动将前一份结果代入第二份参考，必须失败。
3. 同样执行两次，覆盖长路有效长度 0、1、63、64、127、128、511、512。SWA 在本检查中固定 128。输入为每路常值行、不同 head 的非零 Q 和分组 scale。两个投影使用真实矩阵乘，权重为稀疏选择矩阵，CPU 可以独立推导参考。绝对误差上限为 0.012 + 0.071 × |参考值|，只适用该诊断数据。跨层数值和实际模型质量另验。

Flash 独立入口原先在内部初始化 SoC。组合入口初始化一次。Flash 原有的跨核 scale 等待发生在转置前，Wo 必须等转置后的 MTE3 完成。当前适配器先消费返回的环形缓冲信用，再通过每组两条 AIV 完成全网格交接。跨组同步使用 inter ID 3，组内使用空闲或已经回收的 intra ID 3，按完整网格设计。该设计需要在 950DT 验证。若超时，记录最后完成的阶段、rank、物理核、流水、事件、生产代次与等待对象，核实设备健康后才能恢复。不能通过删除等待、跳过空工作核或缩小网格处理超时。小 batch 需要重新设计首项边界与参与者，禁止直接复用固定 B64 的启动参数。

## 子 Agent 怎样用

控制器冻结生成逻辑和上游摘要。每轮开发、测试和复核都能查看 build/reuse、原始重点源码 upstream/ 及 device-preflight.json。服务器重新校验生成目录的包摘要，用控制器持有的副本构建候选与对照。只收集允许的 Mega 适配代码，工作区内对 build/reuse、upstream 和检查器的修改不会上传。验证与搜索使用相同生成物。独立服务评测在候选目录内按相同编译命令构建，不能拿预检产物冒充候选。

先看 [mission.json](../rsi/mission.json) 的 reuse 数组，逐关累积。优先从 csrc/target40.asc 的真实生产路径调用已有适配器。第一关至少接 kv 与 score，下一关增加 qkv、flash、wo，再接 hc、hc_a4、gate。L19–25 增加 sparse_score，exchange40 增加 ep。符号列表见 [device.py](../rsi/device.py) 的 CALLS。阶段的调用位置和改写记录在 device-reuse.json。此项是静态检查，无法证明动态路径和输出使用。独立测试和复核需要排除只在诊断入口调用、死分支和额外发射。

如有不可兼容的设备 ABI 或量化数据面，保留失败证据，在 mega/target40/ports.json 记录必要的改写。从以下示例得到字段格式，实际记录须替换为可查的文件、符号和对照结果。

```json
{
  "ep": {
    "reason": "示例，实际部署需要不同于固定 B64 根的通信视图，补充失败回执",
    "source": "pod/deep_gemm/include/deep_gemm/mega_moe.hpp",
    "file": "csrc/target40/ep8_a4.hpp",
    "symbol": "ep8_a4",
    "differential": "填写实际对照、反例、命令及回执位置"
  }
}
```

若某算子已在生成目录中但不适合直接使用，优先保留其计算片段，仅改造不兼容部分。DeepGEMM 的 get_replicated_args 读取独立 launch 的参数区，改造后显式传入本地参数引用。生产入口需从层表安全加载每层地址和标量，避免把 GM 地址强转成本地引用。QKV 与 Wo 的 kHidden、vf_nd_to_nz 重名已通过独立命名空间隔离。

## 验证与优化次序

- 首先保留完整 32 组 1C2V 流水。公开版 EP8 中 384÷8=48，等待条件 min(48,32)=32。未改协议前只分配 16 组可能死锁。AIC、AIV0、AIV1 在同一时段各自只运行一项计算。通信和阶段回收必须核实远端已消费。空本地 rank 仍参与。
- 预检记录已安装 wheel 的版本和可见头文件，避免直接导入未知包。若 deep_gemm_pod 以源码目录或其他方式部署，额外核对实际加载路径、激活视图、权重、B64 分桶和 profiler。预检比较公开 POD 的原始头与可见安装文件。版本有差异时分环境验证，切勿在两版之间传递裸指针。不能用外部独立发射冒充设备函数。
- 上游布局探针算得 B64 的 mHC 工作区为 53,248 B，公开版 EP8 在最大行数 64、128、512、2048 下每 rank 对齐工作区分别为 250、256、296、456 MiB。按真实容量注册，跨层回收复用，不对仍有读者的状态做地址覆盖。POD 5b92e13 的独立 B64 根为 286 MiB。上述数字为布局计算，不代表设备峰值。
- B64 下 Flash 输出 scale 有效载荷 64 KiB，转置每 16 个 token 一组。先确认等待和四份转置工作的尾部耗时，再测按 Wo 目标布局直写、分块交接、精确 TopK 归并和专家目的端聚合。对照必须包括等价的旋转、量化和 Wo，不拿历史 137.67 μs 直接比较。
- 最终以真实权重和 8 rank 逐步 trace 为准。40 层控制流、单段数值或单轮领先都不构成完成。见 [服务验收](../rsi/SERVICE.md)。
