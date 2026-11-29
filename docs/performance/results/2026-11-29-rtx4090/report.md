# 2026-11-29 RTX 4090 bf16 SGEMM oracle 修复验证快照

本目录记录 `test_sgemm_bf16` oracle 修复后的 RTX 4090 验证。它不是性能优化声明；
benchmark 数字只用于确认两条公开 kernel 路径在同机仍可运行且结果正确。

## 环境

| 项 | 值 |
|---|---|
| commit | `77c3c1c`（`test(sgemm): bf16 改用 fp32 累加 oracle`） |
| GPU | NVIDIA GeForce RTX 4090（24564 MiB，驱动 570.86.10） |
| CUDA | 12.8（torch 自带 runtime） |
| PyTorch | 2.7.1+cu128 |
| Triton | 3.3.1 |
| Python / pytest | 3.11.13 / 9.2.0 |
| 源码传输 | `git archive HEAD` 解包到远端干净目录，非本地构建产物拷贝 |

完整环境见 `environment.txt`。

## 原始报告（本目录）

- `pytest-full.log`：`python -m pytest tests/ -q` 全量输出
- `bf16-oracle-diagnostic.txt`：旧 `torch.mm` bf16 oracle 与 fp32 累加 oracle 的逐元素对照
- `rmsnorm_rope_benchmark.txt` / `.json` / `.stdout.txt`：`python -m tests.benchmarks.bench_rmsnorm_rope`
- `gated_mlp_benchmark.txt` / `.json` / `.stdout.txt`：`python -m tests.benchmarks.bench_gated_mlp`

## bf16 oracle 诊断

固定测试 shape `(32×128) @ (128×48)`、seed 2：

- Triton SGEMM 对 `round-to-bf16(fp32 accumulation)`：**1/1536** 个元素不同，最大差 0.001953125；
- `torch.mm` bf16 对同一舍入后 fp32 参考：**558/1536** 个元素不同，最大差 0.25；
- 旧测试 oracle（`torch.mm` bf16）下 Triton 有 32 个元素越过 `rtol=atol=1e-2`；
- 新测试 oracle（fp32 累加）下越界元素为 **0**。

因此 2026-11-06 记录在案的失败不是 Triton kernel 相对 fp32 累加语义的回归，
而是把后端相关的 `torch.mm` bf16 实现误用为正确性 oracle。修复只改测试参照，
不改 kernel 的输入 dtype、fp32 accumulator 或 bf16 输出契约。

## 测试

**133 passed / 0 failed**（7.06 s）。同一 torch/Triton/CUDA 组合下，2026-11-06
基线的唯一失败 `test_sgemm_bf16` 已通过。

## benchmark 摘要

### RMSNorm+RoPE（18 个 shape）

- 正确性 18/18；
- latency 0.056–0.740 ms；
- 最大 shape `(8, 2048, 4096)`：0.740 ms、**362.6 GB/s**；
- 本次全局最高带宽 **437.5 GB/s**（`(4, 2048, 2048)`）。

### Gated MLP（8 个 shape）

- 正确性 8/8；
- latency 0.766–18.790 ms；
- 最高 **30.8 TFLOPS**；
- 最大 shape `(4, 512, 4096, 11264)`：18.790 ms、20.1 TFLOPS、13.2 GB/s。

## 边界

- 单 GPU、单次运行；benchmark 仅保留原始样本，不宣称相对 2026-11-06 的性能变化；
- RTX 5070 Ti 的 2026-11-10 报告仍是另一组硬件/驱动/toolchain 证据，不能与本报告混用；
- bf16 oracle 修复证明的是测试语义修正，不是 SGEMM kernel 性能或逐 bit 后端兼容性改进；
- `torch.mm` bf16 仍可作为后端兼容性对照，但不能再作为跨硬件正确性 oracle。
