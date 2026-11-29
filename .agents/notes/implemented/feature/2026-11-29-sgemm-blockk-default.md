# Agent Note: SGEMM 按 dtype 选择默认 BLOCK_K

Status: implemented

## Problem

`sgemm` 旧默认 `BLOCK_K=32` 在 fp16/bf16 tensor-core 路径上没有充分利用 K 维 pipeline。RTX 4090 sweep 显示，K 较大的 LLM shape 下 `BLOCK_K=64` 稳定更快；但 fp32 输入会使 shared memory 占用翻倍，不能无条件套用同一默认。

## Decision

`sgemm` 的 `BLOCK_K` 默认值按输入 dtype 选择：fp16/bf16 默认 64，fp32 默认 32。`BLOCK_M=BLOCK_N=64` 不变，显式传入 `BLOCK_K` 时仍尊重调用方。

## Alternatives considered

- **所有 dtype 都用 `BLOCK_K=64`** — 实现最简单；但 fp32 shared memory 占用翻倍，在较低 shared-memory GPU 上有启动失败风险，否决。
- **同时改 `BLOCK_M/BLOCK_N`** — square 4096 上 `(128,64,32)` 更快；但它在小 M LLM shape 更差，没有跨 shape 一致优势，否决。
- **保持旧默认** — 最保守；但会放弃稳定复测的 2–8% 免费性能，否决。

## Consequences

- **收益**：RTX 4090 fp16 复测中，`(512,11264,4096)` 从约 133.3 提升到 143.5 TFLOPS，square 4096 从约 144.8 提升到 148.1 TFLOPS，小 M 与 1024³ 基本不回归。
- **代价与已知上限**：默认值仍不是跨 shape 最优；SGEMM 是教学/参考 kernel，不引入复杂启发式或运行时 autotune。

## Verification

远端 RTX 4090：`pytest tests/test_sgemm.py tests/test_torch_library.py -q` 29/29 通过；原始 sweep 与配对复测归档在 `docs/performance/results/2026-11-29-rtx4090-sgemm-blockk/`。
