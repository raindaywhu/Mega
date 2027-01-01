# Round 22 — 批量多行向量解码

Round 21 的打包路径 p50 为 224.75 µs（BF16 同脚本 78.79 µs），profile 显示
`aiv_vec_time 99.8 µs`；产出为每半块 64 次独立 `decode_*_row_vf` 调用，
每行重复建立 mask / arange / even 常量并有 64 次 VF 调用开销。

本轮将 `decode_fp8_row_vf` / `decode_fp4_row_vf` 改为
`decode_fp8_rows_vf` / `decode_fp4_rows_vf`：在一次 `__simd_vf__` 调用内
循环 64 行（行指针步进 544/256/512 与 320/64/512），常量只建立一次；
`stage_pages_packed` 每半块只调用一次解码 VF。

## 950DT 吞吐（64 tokens × 64 heads × topk 512，pingpong，单次 Event p50）

| 路径 | p50 µs | p10 | p90 |
|---|---:|---:|---:|
| BF16 staging（同脚本对照） | 78.15 | 77.09 | 80.67 |
| Round 21 逐行 VF 调用 | 224.75 | 223.73 | 225.69 |
| Round 22 批量 64 行 VF | **207.09** | 206.03 | 208.33 |

打包路径再降 7.9%（累计相对 Round 20 的 726.85 µs 降 3.51×），
仍为 BF16 的 2.65×；剩余开销是向量解码指令数本身。

## 验证

- 5 计划 × 4 宽度组合 × tail 有效/无效共 40 次启动通过：计划间 bit-equal，
  maxdiff 0.00191–0.00250，NaN=0（与 Round 21 完全一致）。
- `build.sh npu` 通过；`build.sh host` + `pytest -q` **46 passed**。
- BF16 主路径/ABI/五计划未改。
