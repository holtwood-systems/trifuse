# 2026-11-29 RTX 4090 Gated MLP 默认 tile A/B

本目录记录 `fused_gated_mlp` 默认 tile 调整的配对 A/B。测量时显式设置
`PYTHONPATH` 指向被测源码目录，避免误测 site-packages 中已安装副本。

## 环境与方法

- GPU：NVIDIA GeForce RTX 4090；torch 2.7.1+cu128；Triton 3.3.1；Python 3.11.13
- base：`77c3c1c` 旧默认 `32×64×32 / 4 warps`
- opt：fp16/bf16 新默认 `128×128×64 / 8 warps`；fp32 默认仍保留旧小 tile
- shape：`(batch, seq, hidden, intermediate)` 为 `(1|4, 128|512, 4096, 11264)`
- 每个 shape：warmup 10、计时 50，重复两轮交替测量；正确性均通过
- 原始记录：`ab-results.jsonl`

## 结果摘要（两轮范围）

| shape | base TFLOPS | opt TFLOPS | 约速比 |
|---|---:|---:|---:|
| `(1,128,4096,11264)` | 30.79–30.81 | 87.34–87.61 | 2.84× |
| `(1,512,4096,11264)` | 29.82–29.92 | 118.24–118.77 | 3.96× |
| `(4,128,4096,11264)` | 30.15–30.31 | 117.86–118.28 | 3.91× |
| `(4,512,4096,11264)` | 20.34–20.37 | 131.17–132.22 | 6.47× |

## 边界

- 这是 sm_89/torch 2.7.1 上的默认参数修正，不声称跨 GPU 最优。
- fp32 大 tile 在 sm_89 上需要 196608B shared memory、超过 101376B 上限；因此 fp32
  默认保留旧 tile。该启动失败由 `test_fp32_precision_matches_fp64_reference` 暴露。
- 本轮曾检查权重 shared-memory 访问布局；在正确测量路径下它不是主要瓶颈，未采纳。
