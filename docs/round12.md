# Round 12 — 原生 MXFP4/MXFP8 行格式的 host 参考与页表回放闭环

本轮不改设备 kernel（Round 10 的 `09dfed0` 仍是性能最优，内核源保持
`csrc/paged.hpp` + `csrc/dual_bank.asc` 未变），先把原生量化路径的
**语义与校验底座**落地，为后续 AIV1 原生解包/mgel 提供唯一权威参考。

## 新增

- `mega/quant.py`
  - `unpack_rows(payload)`：从 `mega/replay.py` 提升为正式参考解码器
    （`replay.py` 现在直接复用），支持宽度 320（256 B E2M1 低/高 nibble +
    32 个 BF16 G16 scale）与 544（512 B E4M3FN + 16 个 BF16 G32 scale）。
  - `quantize_rows(values, width)`：确定性测试编码器，按组取 2 的幂 scale
    （MXFP4 限幅 6、MXFP8 限幅 448），E2M1 最近格点舍入并保留符号位，输出
    小端打包行；用于生成可复现的量化页池。
  - `dequant_pages(cache, width)`：按页池形状 `[pages, page, 1, width]`
    解码为 BF16 页池。
  - `materialize_packed(compressed, swa, slots)`：打包页池按物理 slot 取行、
    处理无效 slot 和 SWA/压缩两类 bank，与 `attention.materialize` 逐位一致。

## 验证

- 新增 `tests/test_attention.py::test_packed_page_roundtrip_matches_bf16_kernel`：
  合成页池 → MXFP4 压缩路 + MXFP8 SWA 路量化打包 → `materialize_packed`
  与 `materialize(dequant_pages)` **DV 报告逐位相等** → 解码后的 BF16 页池
  经 `PagedAttention` 单次 host kernel 输出与 `dense_reference` 在
  atol/rtol 0.01 内一致。
- host `pytest -q`：**46 passed**（新增 1 项，旧 45 项全部保持）。
- 本轮无设备源变更，NPU Round 10 的 smoke/matrix/14 组 p50 结论继续有效；
  远端 NPU 产物仍是 Round 10 源码编译结果并已通过 `check64.py` 五路径
  bit-equal。

## 下一轮

- 在 AIV1 staging 中新增“原生打包页→UB/寄存器解包→L1 NZ”模式，先用本模块
  生成的 320/544 行做小矩阵位精确比对，再接入 `mega_paged` 缓存宽度参数，
  保持单 kernel 启动与五计划顺序不变。
