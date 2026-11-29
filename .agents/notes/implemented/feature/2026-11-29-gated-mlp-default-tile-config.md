# Agent Note: Gated MLP 默认 tile 按 dtype 分档

Status: implemented

## Problem

`fused_gated_mlp` 的旧默认 tile `32×64×32 / 4 warps` 在 LLM shape 上过小。固定 `(M=512,N=11264,K=4096)` 的 RTX 4090 扫描显示，仅放大 tile 就能把 fp16 稳态性能从约 30 TFLOPS 提升到 118 TFLOPS；但同一套大 tile 用于 fp32 会需要 196608B shared memory，超过 sm_89 当前 101376B 上限并启动失败。

## Decision

公开 kernel 的 tile 参数默认值按输入 dtype 分档：fp16/bf16 默认 `BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8, num_stages=3`；fp32 默认保留旧的 `32×64×32 / 4 warps / 3 stages`。显式传入参数时仍完全尊重调用方，autotuner 搜索空间不变。

## Alternatives considered

- **fp16/fp32 共用中等 tile** — 最简单且可能兼容更多 GPU；但 fp16 LLM shape 只能达到约 76 TFLOPS，浪费约三分之一的已测性能，否决。
- **只改 shared memory 访问布局** — 理论上能改善转置权重读取；修正测量路径后的对照显示它不是本轮瓶颈，且增加 `tl.trans` 复杂度，否决。
- **运行时全量 autotune** — 能按硬件找更优点；但首次调用编译和测量成本高，还会引入缓存失效问题。本仓已有显式 autotuner，默认参数只应提供安全的强基线。

## Consequences

- **收益**：RTX 4090 正确 `PYTHONPATH` 对照中，fp16 默认路径四个 benchmark shape 从 20.3–30.8 TFLOPS 提升到 87.3–132.2 TFLOPS（约 2.8×–6.5×），正确性全部通过。
- **代价与已知上限**：默认值按 sm_89/RTX 4090 证据调优，不保证是所有 GPU 的最优 tile；fp32 为了 shared memory 兼容仍走保守 tile。小 shape 会使用同样的 fp16 大 tile，绝对延迟很小，未作为优化目标。

## Verification

远端 RTX 4090 上运行：`pytest tests/test_gated_mlp.py tests/test_compute_gated_mlp.py tests/test_torch_library.py -q` 22/22 通过。两轮配对 A/B 原始结果归档在 `docs/performance/results/2026-11-29-rtx4090-gated-mlp-tiles/`。
