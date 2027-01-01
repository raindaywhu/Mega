# Round 15 — 打包页池接入 attention host 参考路径

本轮未改设备 kernel/ABI/五计划；把 Round 12-14 的 MXFP4/MXFP8 打包页语义
正式接入 Python attention 参考入口，使真实打包页布局、页表映射与
`PagedAttention` host kernel 形成闭环。

## 变更

- `mega/attention.py`
  - `_packed(cache)` 识别 `uint8 [pages, page, 1, 320|544]`；`_map_slots`
    按打包宽度计算物理行容量，仍拒绝宽度 512 的原始字节重解释。
  - `materialize()` 对打包页直接调用 `quant.materialize_packed` 并复用
    `pack_selected`，输出与 BF16 路径同形的 `(kv, mask)`。
  - `PagedAttention.__init__` 在 `host_test=True` 时接受打包页池，经
    `quant.dequant_pages` 精确解码为 BF16 后再绑定现有单一 host kernel；
    NPU 原生打包缓存路径在设备侧未实现前显式拒绝，不做隐式回退。
- `tests/test_attention.py`
  - `test_packed_page_roundtrip_matches_bf16_kernel` 增加
    `materialize(packed_pages)` 逐位比较，以及直接传打包页池给
    `PagedAttention(host_test=True)` 与解码后调用结果 `torch.equal`。
  - 旧破坏性用例改为验证宽度 512 的 uint8 页池仍被拒绝。

## 验证

- host `pytest -q`：**46 passed**（14.27 s）。
- 覆盖：MXFP4 压缩 bank + MXFP8 SWA bank 打包 → 页表 slot 映射 →
  `materialize` / `PagedAttention` host 输出与 BF16 路径逐位一致。
- 设备 kernel、Round 10 性能结论（p50 58.52 µs）与 NPU 产物均未改变。

## 寄存器向量解包调研补充

`asc_loadalign` / `asc_storealign`、`asc_e4m32float` / `asc_e2m1x22bfloat16`
四分之一寄存器读取按索引 `0,4,8,...` 的离散方式取数，输出 `vector_float`
/ `vector_bfloat16_t`；要在 L1 NZ/UB 中还原连续特征序，需再经过四路
lane 交织或等价的 `permute` 组合。下一步需先确认可用的 interleave/zip
组合（或在 AIV1 staging 中直接保持离散布局供后续 scale/写回使用），再做
位精确向量探针，不能直接按连续 64 元素假设实现。
