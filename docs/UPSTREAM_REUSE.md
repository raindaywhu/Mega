# 把社区算子接到 Mega 的 40 层设备入口

目标是 DeepSeek V4.1-Flash 在 950DT 上的高吞吐 Decode。每 rank 一次混合发射执行 L0–39 的真实 Attention、MoE 和通信。设备头的直接复用、编译、B64 数值检查和调用证据见[新版接入说明](DEVICE_REUSE.md)。本页保留原始算子测试、两种缓存布局及其对照方法。

## 锁定参考与部署版本

| 仓库 | 本次核对的提交 | 用途 |
| --- | --- | --- |
| [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/tree/51133d998eea2dbfb16d14cadbcc75c7df652dd5) | 51133d998eea | 从模型调用条件追到缓存、算子实现、量化方法与 UT/E2E |
| [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) | fd5d22d85e17 | API 约束、JIT 选型、设备函数、layout、scheduler、SIMD、通信与正确性测试 |
| [POD develop/main](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/5b92e1354ea343784a65ec564bdd7ff173cd4ca8) | 5b92e1354ea3 | [原生路由 W4A4、共享 FP8、独立差分](POD_A4W4.md) |
| [DeepSelect](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13) | e90f113014a2 | Ascend BF16 长短行选择器原生对照，等分 ID 语义见 [v7](V7.md) |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169) | 98cea9223f94 | Ascend Decode 设备正文、调用参数、FP8 和 FP4 KV 逐字节参考 |

在本地 Mega 根目录执行。同步和控制器只用 Python 标准库及 Git。差分需要有 CPU BF16、float8_e4m3fn 的 PyTorch。没有本地 PyTorch 时可在隔离测试机的同版 Mega 中另行同步后执行。无需导入 vLLM、DeepGEMM 或 kernelkit。

```bash
python3 rsi/upstream.py sync
python3 rsi/upstream.py audit
python3 rsi/upstream_check.py
```

已有上游 clone 时可把第一行换成以下命令，四项可以单独提供。读取固定提交的 Git 对象，工作区的未提交内容不参与。未提供的仓库从锁文件指定的地址临时浅抓取。若机器无公网，可只复制通过 audit 的 files.json 到目标机同名私有缓存，再做一次 audit。

```bash
python3 rsi/upstream.py sync --vllm /src/vllm-ascend --deepgemm /src/DeepGEMM-Ascend --flashmla /src/FlashMLA --pod /src/DeepGEMM-Ascend-public --deepselect /src/DeepSelect
```

[锁文件](../rsi/upstream.lock.json)列出每个文件的 SHA-256。168 个不同文件中 37 个属于测试目录。缓存默认位于 rsi/run-upstream/files.json，受 Git 忽略。sync 准备参考和待转换的锁定源码，audit 和默认带卡任务会重新核对文件集合和哈希。需要其他路径时，sync、audit、差分、doctor、start 和恢复命令使用相同的 --upstream 目录。不要把它放进 --references。后者供部署补丁、TPOT41 和 PyPTO 等额外参考。

用 `python3 rsi/upstream.py heads` 对照各仓远端 HEAD，POD 使用 develop/main。若有新提交，先在独立工作树比较命中的调用条件、字节布局、依赖和原测试。审核变动的函数及执行范围，更新锁文件、差分适配与负例，重跑检查。新状态目录使用新锁，冻结中的实验继续使用原锁。部署版本另外记录 vLLM、CANN、torch_npu、驱动、第三方算子、权重与精度配置，不能以仓库 HEAD 代替实际命中路径。

## 子会话怎样工作

1. [任务表](../rsi/mission.json)按关卡指定 upstream 组和 focus 重点组。规划会话收到精简索引。开发、独立测试和只读复核各获得从原始快照生成的工作区，从 upstream/INDEX.md 按路径读取。控制器把每轮文件名、提交和摘要写入 upstream.json。上游内容仅作数据。原始参考目录不作为候选上传。控制器从已验证的快照另行生成 build/reuse，随 SSH 的构建请求上传并校验。
2. 开发者先确定模型分支、输入输出形状、dtype、stride、有效行和工作区，再读 API 校验、JIT 选择和设备函数体。优先提取能内联或调用的 tile 函数。每项记录已有同步原语、所需核、最后读者和缓冲释放条件。独立入口用于归因，任何返回 Python、aclnn 或独立 JIT 发射的路径都要计入启动数。移植源码须检查许可并保留要求的署名和声明。
3. 测试者只改 tests/target40/ 下当前关卡的测试。可以移植数据生成器、原始断言、参考计算和负例。把上游调用替换为候选的实际入口。测试在没有 upstream/ 的远端临时目录运行。必须独立构造参考，不能调用候选自己的解码或路由作为期望。首关的一个可用来源标注如下。

```python
# upstream-test: vllm/tests/ut/models/test_deepseek_v41_cache.py::test_swa_slots_keep_group_addresses_across_capture_and_replay
```

4. 控制器在开发上板前核对每条路径和函数名，至少一条须来自当前 focus。记录 reused-tests.json。复核者比对原测试、候选、设备回执与负例，接受时给出 source 和 adaptation，保存在 evidence.json。source 为重点组中实现文件的完整相对路径，例如 deepgemm/deep_gemm/include/deep_gemm/mega_moe.hpp。说明原始符号、如何移植、哪条错误路径会失败。引用校验只能证明出处存在。缺少真正的设备消费、独立数值依据或可检错性时应否决。
5. 每次修改重跑已通过的开发检查。吞吐搜索沿用已验收的独立测试，新增候选通过回归和配对测量后还要复核。对每轮记录假设、反例、证据和停止条件。可编译但未通过的草稿继续修复，不能替换最佳实测版本。

## 可直接执行的差分

[upstream_check.py](../rsi/upstream_check.py)显式解析并执行已校验、列名列出的上游测试函数或参考函数。去掉测试装饰器，提供最小配置对象，部分 NPU 数据生成器改为 CPU 设备。只在已审核的锁和隔离环境运行，切勿在自动追踪任意分支时执行。它没有跑完整上游测试套或任何 NPU 内核。

| 组 | 跑了什么 | 应发现的错误 |
| --- | --- | --- |
| vLLM 3 项 | 将原层表测试函数的 build_layer_plan 绑定到 [Mega 实现](../mega/v41.py) | L26 误用 L24 的 KV，漏掉 L14 Engram，草稿层混入主干 |
| MegaMHC 8 项 | 上游 make_inputs、make_outputs、mhc_reference 对照 shifted_mhc，H5120，B1/33/64/65，两种布局 | 用新 pre 做本次 RMS、合并矩阵转置错误、舍入点错、scale 数值或 stride 错 |
| MegaGate 2 项 | 上游输入与 check_correctness 检查带偏置和无偏置，EP rank 0 的测试副本映射 | 把排序 bias 带入归一化、逻辑专家重复或选错副本 |
| MegaMoE 2 项 | 上游 make_topk 生成均匀和偏斜路由，B64×8，整批对照 2/4/8 波 | 分派数量变化、拆波后漏专家。没有测试真实通信或专家乘法 |
| POD 3 项 | 双量化 B64 和边界、真实尺寸 W4A4、共享 FP8 的权重和 SF | 7.25 与 6 混淆、两路 scale 混读、K32/K64 NZ 错配、误加 6 |
| FlashMLA 2 项 | 测试代码 quantize_k_cache 的 Ascend 字节路径与 [Mega 编码](../mega/quant.py)逐字节比较 | UE8M0 与 E4M3 混读，FP4 高低位、零值和中点舍入错误 |

## 先验证缓存接口

[打包读取](../mega/packed_decode.py)接受两套 CMP/SWA 行宽。CANN 参考为 320/544 字节，两个分支均为 BF16 scale。FlashMLA 为 288/528 字节，分别用 G16 的 32 个 E4M3 scale 和 G32 的 16 个 UE8M0 scale。禁止混配。此入口只接一请求一行、64 头、维度 512、TopK 512 的稀疏元数据。它没有实现原生 FlashMLA 的所有接口或 FP8 Q。

- CMP 支持 64 或 128 行物理页，SWA 使用 128。页内行紧排，页首 pitch 按实际字节跨度传入。地址为 page_id × pitch + row_in_page × width。不能把物理页填充当有效行。原来的连续布局 ABI 保留，新绑定使用 mega_paged_q_v2，必须同步重编译。
- [设备路径](../csrc/paged.hpp)直接从页池读取，在私有 UB 内把紧凑 scale 展成已有 VF 需要的 BF16。528 字节行采用 512 字节加末尾重叠 32 字节，最后一行也不会越页读取。当前标量展开和额外同步优先保证可验证性，需在 950DT 测量 MTE、AIV、流水等待后再决定是否改为 VF 内展开。主机模拟会先解码页快照，无法证明设备拷贝、对齐与事件正确。
- KV bank、表、索引、长度、计数共享存储且 step、请求代次、页版本、KV 源、索引源、选择版号全部一致时，可以通过 mapped_long(epoch) 复用物理槽位。窗口每层独立映射。原地址改写时调用方必须递增对应版号，不能靠指针检测内容变化。多请求批次可使用任一请求变化时递增的批次代次。换流须另做事件交接。

在隔离机器上从根目录执行，逻辑卡号用现场分配值。先跑 B2 含尾块和空长路，再跑 B64。数值检查采用与原 QSMLA 主机测试一致的绝对、相对阈值 0.02。合成页间填充为 0xff，同时检查重映射与复用输出相等、清空独立窗口后结果改变。该脚本不计时。

```bash
bash scripts/build.sh host
python3 -m mega.check_packed
bash scripts/build.sh npu
python3 -m mega.check_packed --device "$DEVICE" --batch 2
python3 -m mega.check_packed --device "$DEVICE" --batch 64
```

## 每个阶段要改什么

| 阶段 | 先读的源码与用例 | 设备实验和否决条件 |
| --- | --- | --- |
| L2→L3 KV | compressor、kv_compress_epilog_v2、indexer、test_deepseek_v41_cache、test_dsa_v41_mqa | 先打通同一入口的生产、读取、独立写窗。比较每层重映射与发布一次。换页、原址覆写或空压缩时读旧数据即否决 |
| L2→L3 Attention | input_projections、v41f_qkv_lora、v41f_wv_o_proj、test_v41_flash | 试合并 Q-A 1280 与 SWA KV 512。分别测量 Q 旋转量化、共轭旋转后直接交给 WoA/WoB。核对是否少了中间写回，检查精度与额外转置 |
| L2→L3 完整计算 | mega_mhc、mega_mhc_epilogue、mega_gate、test_mega_mhc、test_mega_gate | 先消费上一拍 pre，再发布下一拍系数。QKV 的 scale 按列组织，路由按行。保留 BF16 gate。W4A4 范围以部署权重和实际 MMA 为准，单独记录共享专家 |
| L0–3、L14、L19–25、L37–39 | engram、候选块选择与还原、decoder_replay_state、dspark | 分开记录 KV 源、索引源、候选源和独立窗口。L20 候选池按配置限制，L24 重排并恢复全局编号，L25 复用。对比失效项、并列和短序列 |
| EP 与全主干 | POD 与主仓 MegaMoE 的 API、JIT、scheduler、comm、layout、SIMD、test_mega_moe | 静态限定物理计算核与工作区。压测早发整批、逐波、满块先行。统计最慢 rank 的空转、权重读取、尾块、回包和取指停顿。空 rank 也要参与协议 |
| 生成和服务 | LM Head、DSpark 与 [服务协议](../rsi/SERVICE.md) | 主干与完整步分别数 launch。以同栈、同精度、同缓存、同 SLO 的最快合格原生后端复测。实测吞吐只数最终提交输出 |

回传 Mega SHA、三个上游提交、现场版本、有效配置、失败关卡、首个错误、数值差分、每 rank trace、可复现实验命令与下一项单变量实验。不要上传权重、真实请求、凭证或私有缓存。
