# 2026-11-29 RTX 4090 RMSNorm+RoPE pair 展平 A/B

本目录记录 `fused_rmsnorm_rope` 将跨 head 的 RoPE pair 展平后的配对 A/B。测量显式设置 `PYTHONPATH` 指向被测源码目录。

## 环境与方法

- GPU：NVIDIA GeForce RTX 4090；torch 2.7.1+cu128；Triton 3.3.1；Python 3.11.13
- base：旧 per-head/half-head 循环，默认有效 `BLOCK_SIZE=32`
- opt：跨 head 展平 pair 索引，默认 `BLOCK_SIZE=256`
- dtype：fp16；head_dim=64；warmup 10、计时 100，两轮交替测量
- 原始记录：`ab-results.jsonl`；完整测试：`pytest-full.log`

## 结果摘要（两轮范围）

| shape | base latency / 逻辑带宽 | opt latency / 逻辑带宽 | 约速比 |
|---|---:|---:|---:|
| `(1,128,4096)` | 0.0571–0.0572 ms / 36.7 GB/s | 0.0549–0.0557 ms / 37.7–38.2 GB/s | 1.04× |
| `(1,512,4096)` | 0.0573–0.0577 ms / 145.4–146.4 GB/s | 0.0556–0.0561 ms / 149.4–150.7 GB/s | 1.03× |
| `(4,512,4096)` | 0.0944–0.0954 ms / 351.8–355.3 GB/s | 0.0549–0.0554 ms / 606.0–611.5 GB/s | 1.72× |
| `(8,2048,4096)` | 0.774–0.775 ms / 346.5–346.7 GB/s | 0.293 ms / 914.8 GB/s | 2.64× |
| `(8,512,2048)` | 0.0828–0.0829 ms / 404.5–405.4 GB/s | 0.0551–0.0560 ms / 599.7–608.7 GB/s | 1.49× |

## 解释与边界

旧 kernel 在 `head_dim=64` 时每个 head 只处理 32 个 pair 元素，默认 4 warps 的大部分 lane 空转；新 kernel 把 `pair_cols` 映射到 `(head_idx, dim_idx)`，让同一 block 跨 head 覆盖更多有效 lane。小 shape 已接近 launch 地板，因此提升很小。

这里的 GB/s 是仓库 `elementwise` 逻辑 bytes 模型（输入一次 + 输出一次），不是实测 DRAM traffic；两阶段 RMSNorm 的第二次输入读取可能由 cache 覆盖。完整 pytest：**133/133 passed**。
