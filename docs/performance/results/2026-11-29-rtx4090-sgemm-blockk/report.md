# 2026-11-29 RTX 4090 SGEMM BLOCK_K 默认审计

本目录记录 `sgemm` 默认 `BLOCK_K` 的 tile sweep 与配对复测。测量显式设置 `PYTHONPATH` 指向被测源码目录。

## 环境与方法

- GPU：NVIDIA GeForce RTX 4090；torch 2.7.1+cu128；Triton 3.3.1；Python 3.11.13
- dtype：fp16；`BLOCK_M=BLOCK_N=64`；比较默认旧值 `BLOCK_K=32` 与候选 `BLOCK_K=64`
- 原始记录：`config-sweep.json`、`bk32-vs-bk64.json`

## 结论

`BLOCK_K=64` 在 K 较大的 GEMM 上稳定更快：

| shape `(M,N,K)` | BK32 TFLOPS | BK64 TFLOPS | 变化 |
|---|---:|---:|---:|
| `(128,11264,4096)` | 105.0 | 106.5 | +1.4% |
| `(512,11264,4096)` | 133.3 | 143.5 | +7.7% |
| `(1024,1024,1024)` | 51.0 | 51.1 | +0.3% |
| `(4096,4096,4096)` | 144.8 | 148.1 | +2.3% |

因此 fp16/bf16 默认改为 `BLOCK_K=64`。更激进的 `BLOCK_M/N` 组合没有跨 shape 一致优势；例如 `(128,64,32)` 只在 square 4096 更好，但在小 M LLM shape 更差，未采纳。

## 边界

- fp32 输入 shared memory 占用翻倍；为避免老旧/低 shared-memory GPU 启动失败，fp32 默认仍保留 `BLOCK_K=32`。
- 1024³ 已接近 launch/小问题尺寸地板，差异不代表大 GEMM。
- 本审计只覆盖 sm_89/torch 2.7.1，不声称跨 GPU 最优。
