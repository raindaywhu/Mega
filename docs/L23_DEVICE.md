# Mega RSI v6 · 950DT 上的 L2 Full → L3 Reuse

最终验收仍是 DeepSeek V4.1-Flash 在 DP8、TP1、EP8、每卡 B64 下，每个 rank 一次混合启动完成 L0–39，比较满足质量及 TTFT、TPOT P95 约束时的有效输出 token/s/卡。本轮把上次预选索引的重入诊断推进到两个独立的跨层设备入口。两者各有一次外层发射。代码已做主机差分，设备编译、实际启动次数和吞吐仍要实测。

## 1. 上板先跑什么

优先按 [RSI 交接指令](../rsi/START.md) 从干净工作树启动。新状态目录为 `rsi/run-l23-v6`。控制器冻结源码、构造上游适配目录，自动在同一张已分配卡上依次执行 Flash→Wo 重入、跨层 KV、跨层 Attention。通过预检后仍须独立测试和换种子回归。既有 v5 实验保留其原 SHA、工作树和状态目录。

手动复现时，在有毕昇、torch_npu 和已分配卡的干净仓库根目录执行以下命令。离线服务器可使用同一 SHA 的本地上游缓存，见[同步说明](UPSTREAM_REUSE.md)。旧版生成目录存在时先移动到独立备份目录，构建器会拒绝混用。

```bash
set -euo pipefail
: "${DEVICE:?set DEVICE to the assigned 950DT device index}"
git rev-parse HEAD
python3 rsi/upstream.py sync
python3 rsi/upstream.py audit
python3 rsi/device.py --host-check --build
export TASK_QUEUE_ENABLE=0
python3 -m mega.check_reuse --device "$DEVICE"
python3 -m rsi.l2_l3 "$DEVICE" 804 l2_l3_kv
python3 -m rsi.l2_l3 "$DEVICE" 804 l2_l3_attn
python3 -m rsi.l2_l3 "$DEVICE" 9307 l2_l3_attn
```

每个进程会多次调用被测入口以检查原址重入。统计单次前向时按一次调用截取 trace，排除测试填充、参考计算、D2H 和同步。开发检查的 `DEV_RESULT` 只涵盖合成数据，不能代替 trace。若发生 507011、AICore 超时或设备异常，先停止重试并检查卡状态。记录首个异常、核号、最后一个到达的阶段和事件编号。

| 首个失败位置 | 先查什么 | 回传依据 |
|---|---|---|
| 合编 | qkv_wo_probe 的 36864 列与 BF16 GEMM 特化，score_probe 的 FP4 分支，主文件中的 SIMT 地址空间与 VF 调用 | 构建命令、首条编译错、毕昇版本、设备头摘要、资源报告 |
| Flash→Wo 第二遍 | 返回时剩余事件、scale 转置可见性、输出地址偏移 | 两次输出和首个出错行 |
| KV | 比较 ring、long、index、mapped、used、SWA 的首个差异，分别排查环槽、分组尺度与页跨度 | 种子、case、逻辑行与物理页、首个字节差异 |
| Attention | 对照 Q-B 行距、C2/权重输出、索引 Q 和 scale、mask、位置、sink 与 Wo | 两层误差、首次分歧、恢复结果、单次调用的设备 trace |
| 仅连续运行异常 | 检查 MQA、Flash、Wo、C2 返回时的空槽信号和下一阶段 UB 覆盖 | 连续次数、等待事件、重入前后状态和 trace |

优先回传 `preflight.json` 中的 `builds`、`packages`、`cross_layer`，候选轮次的 `evidence.json`、`device-reuse.json`、`reused-tests.json`、代码 SHA 和环境版本。保留真实失败记录，不上传模型权重或用户输入。

## 2. 两个入口各自证明什么

[mega_kv_pair](../csrc/target40/kv_entry.hpp) 从投影结果切入。每个 AIV 固定处理一个请求，写第 2 层窗口和 C2 状态，生成压缩 KV 与索引 K，之后借用整组 32 个 AIC 和 64 个 AIV 计算分页打分。每个 AIV 再按请求执行精确 TopK，写入有效长度、逻辑行号和物理槽位。第 3 层校验实际映射、从物理页读取首个有效行，并写自己的窗口。只读首行是诊断观察点，全部有效行的消费由第二个入口检查。

[mega_attention_pair](../csrc/target40/attention_entry.hpp) 复用上述公共实现。第 2 层的 C2 投影、索引 Q、权重、压缩页和 TopK 由这一启动内的计算生成。第 3 层不再执行压缩或选索引，两次 Flash 使用相同的 long、mapped 和 used 地址，分别读取各层自己的 Q、窗口和 sink。两个 Wo 分别写出 BF16 [64,5120]。测试会破坏预留中间区，防止漏写后沿用上一步结果。

| 顺序 | 设备计算与存储约定 |
|---|---|
| L2 QKV | [DeepGEMM QKV](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/experimental/v41f_qkv_lora.hpp) 的 36864 列特化，共享 Q-A 和 ×2 归一化。前 32768 列是主 Q，后 4096 列是 32×128 索引 Q。Flash 按 36864 个 BF16 元素跨行。QKV 独占本层 SWA 写入权 |
| C2 与头权重 | [BF16 GEMM](../csrc/target40/c2.hpp) 一次写 [64,1056] FP32。离线将上游的 Wgate、Wkv 顺序换成 Wkv、Wgate，再拼 32 行 weights_proj。环中保持 KV 在前。权重先舍入到 BF16，再乘 1/64。33 个 N tile 对 32 组有尾波，待实测与拆分方案比较 |
| 索引与长路 | [共享 SIMT 实现](../csrc/target40/kv_core.hpp) 在第 32 个槽后回绕。仅完整两行做逐通道 softmax、池化、BF16 舍入和 RMS。wk 读取旋转前 latent 后单独归一化和旋转。长 KV 从同一 latent 另行旋转。索引 G32 用 E8M0，打包遵循 [vLLM 的较小编码中点规则](https://github.com/vllm-project/vllm-ascend/blob/51133d998eea2dbfb16d14cadbcc75c7df652dd5/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py)。长 KV G16 用 E4M3 scale 和最近偶数舍入 |
| 打分和选择 | [分页 MQA](../csrc/target40/index_score.hpp) 读 64 行一页的线性 FP4 数据和独立 scale 区，结果为 BF16。各请求独立维护 512 个胜者，按分数降序、逻辑 ID 升序，使用 32 位 ID。无效位置写 -1。物理页只映射一次，L3 的重新计算只供错误检查 |
| 两次 Flash→Wo | [Flash 与 Wo](../csrc/target40/flash_wo.hpp) 共用输出和 scale 工作区，完成转置并汇合后再读。L3 QKV 使用 32768 列，切回紧凑行距。两层权重和输出地址独立。参考按 FP32 输出做反旋转后转 FP8，提前转 BF16 会改变中点舍入 |

[物理计划](../mega/target40/mpmd.json) 在每个阶段列出依赖和缓冲区代次。[检查器](../rsi/mpmd.py) 展开单 rank 的 32 组 1C2V，将各阶段发布点建模为所有参与者到齐后的完成标记。相同物理核上的计算分时独占。此描述验证的是声明的依赖，实际事件配对、跨核可见性和指令缓存行为必须用设备检查。

[主机元数据](../mega/target40/kv.py) 按每个请求 ceil(压缩行数 / 512) 的前缀和生成 33 对请求号与行偏移。允许将同一长请求切给多个计算组，同一分块只有一个写者。以一条 524288 行和 63 条单行请求为例，固定两请求一组时最重组有 1025 块，新分配每组 33 或 34 块。这里统计的是工作量，不能推算为对应倍数的时延收益。当前按已知长度在发射前生成元数据，服务化还须验证分桶或设备侧生成开销。

## 3. 离线复测与边界

```bash
python3 rsi/upstream.py sync
python3 rsi/upstream_check.py
python3 rsi/mpmd.py mega/target40/mpmd.json
python3 -m pytest -q rsi/test/test_l23_device.py rsi/test/test_device.py
python3 -m pytest -q
```

CPU 需要 PyTorch、pytest 和支持 C++20 的 g++。不安装上游算子包也能复测。未同步锁定文件时，真实上游头文件和函数的可选测试会跳过。主机复用 SIMT 阶段的同一份 C++ 源码，按相位串行执行线程。QKV、C2、MQA、Attention 与 Wo 的 CPU 路径用普通矩阵运算或解码实现，无法模拟真实 Cube 数值和同步。

- 基准、仅扰动 L2、同址恢复、仅滑窗四种情况，检查六个 KV 观察点和两层 Wo。索引必须逐项相等，浮点沿用逐行相对 L2 上限 0.025。将上一轮结果替换到消费端必须报错。
- 连续四步只初始化一次设备缓存。起点含 0、30、126、1022，覆盖残留行、环回绕、长路换页、滑窗换代和 TopK 边界。逐字节检查页尾填充、未写槽和状态。
- 在 CPU 上执行上游实际的分页调度器迭代，检查 32 组无遗漏和重复。另测 131072 行排序、并列、正负零、尾部最大值和错页注入。该长序列测试独立于合成两层前向，未运行等长的 64 请求整批 Attention。

目前使用合成选择矩阵、合成历史、独占页表和外部准备的两层输入。L2 到 L3 只闭合 KV 和选择依赖。L3 隐状态尚未接上 L2 的 mHC、MoE 和残差。该入口只测 FlashMLA 528/288 字节布局。CANN 544/320 字节须走原生适配和独立对照，不能强转。FP4 索引分支也不能代表其他 checkpoint 的索引格式。尚无设备性能或全模型精度结论。

## 4. 通过第一轮上板以后

1. 保留两条诊断入口，独立测试员增加异构 scale、非选择矩阵、真实 RoPE 位置、请求槽复用和部署 checkpoint 的对照。对齐 CANN 独立布局。先排除页布局与事件不匹配，再测开销。
2. 验证 [POD W4A4](POD_A4W4.md) 的原始 32 组角色和 EP8 回收协议。沿同一设备入口接 mHC、BF16 Gate、FP8 共享及 MXFP4 路由专家、通信和残差，关闭 L3 输入注入，逐行验证 hc2 → in3。保留 L3 重算自身 Q 和窗口。
3. 按[任务表](../rsi/mission.json)扩展特殊层和 L0–39。每次加入新设备函数都检查编译资源、事件余量、静态计划和全前缀回归。逐 rank 核对单启动，不能用控制流或多次回放替代。
4. 实测后按最慢 rank 排序瓶颈，优先检查 C2 的第 33 个 tile、wk 的标量点积、全量 logits 往返、bitonic 屏障和全网格等待。每次改一个变量，保留精度和回退证据。最终以同栈原生路径、相同流量和时延约束下的有效输出 token/s/卡决策。

## 5. 当前实测进展（2026-01-02，分支 `rsi-v5-iteration`）

`origin/main` 为 `a36ff5f`；本分支已包含 `bd94e62` 与 `a36ff5f`，`git fetch origin main && git merge origin/main` 为 `Already up to date`。本轮工作提交为 `674bcac`、`0a3f6a8`、`997f22a`、`7650cdd`、`bf92477`，并已推送 `origin/rsi-v5-iteration`。

| 项目 | 命令/环境 | 实测结果 |
| --- | --- | --- |
| 锁定源核对 | `python3 rsi/upstream.py sync && python3 rsi/upstream.py audit`（161 文件锁） | 通过；POD 钉住 `5b92e1354ea343784a65ec564bdd7ff173cd4ca8`，已安装 wheel 来自 `d488218`，差异已记录 |
| 毕昇 POD 编译 | `python3 rsi/device.py --build-pod` | rc=0，生成 `build/pod_ep8.so` |
| EP8 八卡差分 | node16，`TASK_QUEUE_ENABLE=0 torchrun --nproc-per-node=8 --master_port=29761 -m mega.check_pod` | 8 卡全部 rc=0；均匀路由、热点偏斜、零输入 rank、跨轮恢复通过 |
| 跨层 KV | `python3 -u -m rsi.l2_l3 0 804 l2_l3_kv` | rc=0；`cases: 4`, `layers: [2,3]`, `max_relative_l2: 0.0`, `negative_control: true` |
| 跨层 Attention | `python3 -u -m rsi.l2_l3 0 804 l2_l3_attn` | rc=0；`cases: 4`, `layers: [2,3]`, `max_relative_l2: 0.0216`, `negative_control: true` |
| 回归（新种子） | `python3 -u -m rsi.l2_l3 0 9307 l2_l3_attn` | rc=0；`cases: 4`, `max_relative_l2: 0.0231`, `negative_control: true` |
| 主机与设备回归 | `python3 -m pytest -q rsi/test/test_l23_device.py rsi/test/test_device.py rsi/test/test_pod.py` | 26 passed；KV coherence 标记改为设备侧 `KV_VOL`，`index_score` 主机头切片恢复 |
| 探针翻译单元重编 | 毕昇重编 `score_probe`、`hc_gate_probe`、`pod_a4_probe`（`build/reuse`，复用参数） | 3/3 rc=0；修复后的 `kv_core.hpp`/`index_score.hpp` 不再破坏主机与设备共用头 |
| HC→Gate 跨层入口 | `python3 -m mega.target40.hc_gate`（单卡，先跑 `mega_gate_b64` 再跑 `mega_hc_gate_b64`） | rc=0；`new_residual` 2.81e-11、`new_prev_mix` 1.48e-10、`new_post_mix` 7.77e-12、`new_comb_res_mix` 8.77e-11、`y_bf16` 5.96e-10、`y_fp8` 2.27e-08、`y_sf` 0；Gate topk 64 行唯一且与参考一致、ranking 误差 0、weights diff 3.09e-14；重复启动逐字节一致 |
| HC→Gate 回归 | `python3 -m pytest -q rsi/test/test_l23_device.py rsi/test/test_device.py rsi/test/test_pod.py` | 26 passed in 16.21s；新增头文件未破坏主机 ABI 检查 |

本轮修复的设备问题：

1. **KV 动态 UB 大小 0**：`decode_kv` 的第二次启动参数中动态 UB 传 0，改为 `219392` 字节后通过；`248 KiB` 和 `8 KiB` 均会挂起，保留此边界。
2. **FlashMLA 后 SIMT 读表陈旧**：`kv::consume` 在 `flash_wo_b64` 之后读到 host 发布表的旧零缓存行，`LENGTH=0` 导致非法 GM 地址 `R6 + S8*4`（341）。仅用 `volatile` 指针但经 `__builtin_bit_cast` 会被编译器丢弃，最终将 `kv_core.hpp` 的 `kv::ptr` 及表/窗口访问改为真正的非缓存 `LDG.NC`/`STG.NC`，Attention 跨层通过且 KV 回归保持 `0.0`。
3. **mHC comb 批步长**：`host_gm` 之前只写 `stride_batch=0`，导致 `gm_comb_res_mix.batch(sub_m_idx)` 的所有 token 都读 token 0 的组合矩阵；`new_residual` 第 0–7 行正确、8–15 行错误即由此产生。为 `host_gm` 增加 `stride_batch` 参数并按上游 16 设置输入/输出 comb 后，`new_residual` 全行误差降至 2.81e-11。
4. **跨阶段复位残留 intra-block 信用**：HC 结束时在其 0–4（AIC→AIV）和 5–6（AIV→AIC）环标志上保留初始空闲信用；同一内核内接着启动 Gate 时，Gate 的首个 `wait_intra_block` 立即消费旧信用、读到尚未写入的零 `gate_scratch`，表现为所有行 topk 等于仅按 bias 的 topk。新增 `drain_hc_ring_credits()` 在 `hc_b64` 后逐 AIV 等待 0–4、逐 AIC 等待两路 AIV 的 5–6，再进入 Gate；`mega_gate_b64` 与 `mega_hc_gate_b64` 均通过，重复启动逐字节一致。`mega_gate_b64` 保留为独立 Gate 诊断接口。

当前边界：HC→Gate 已在 `build/target40.so` 的 `mega_hc_gate_b64` 中完成单启动跨层差分；L3 的实际 MoE 与残差尚未接入 attention 诊断入口，L3 输入仍是测试注入；40 层单启动、真实权重全模型精度和吞吐尚未验证。下一步沿同一设备入口接 `hc_b64`、`hc_expert_b64`、`gate_b64` 与 `ep8_w4a4`，闭合 `hc2 → in3` 并推进 L0–39。

后续修复提交 `997f22a` 将 KV 的 `volatile` 限定在设备侧（`KV_VOL`），避免主机 ABI 回归；`index_score.hpp` 的头切片与当前 `219392` 字节动态 UB 启动参数恢复主机检查。重建后 `target40.so` 与 `l2_l3_kv`、两版 `l2_l3_attn` 均再次通过。

exit: 0
