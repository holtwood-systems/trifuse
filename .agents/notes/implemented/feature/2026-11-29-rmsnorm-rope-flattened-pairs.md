# Agent Note: RMSNorm+RoPE 跨 head 展平 pair 索引

Status: implemented

## Problem

旧 `fused_rmsnorm_rope` kernel 对每个 head 单独循环 half-head pair。典型 `head_dim=64` 时每次只处理 32 个元素，而 Triton 默认 4 warps 有 128 条 lane，大量 lane 空转；`hidden_dim=4096` 时每个 row 还要嵌套循环 64 个 head。RTX 4090 上最大 benchmark shape 只有约 346 GB/s 逻辑带宽。

## Decision

kernel 把所有 head 的 RoPE pair 展平成单一索引空间：`pair_cols → (head_idx, dim_idx)`，每个 program 仍以 row 为单位，但一个 block 可同时覆盖多个 head 的 pair。fp16/fp32 都使用同一实现；默认 `BLOCK_SIZE` 从按 half-head 收缩改为固定 256，仍允许调用方显式覆盖。

## Alternatives considered

- **保留 per-head 循环，只调大 BLOCK_SIZE** — 改动最小；但 `mask = cols < half_head` 会让 32 以外的 lane 全部浪费，无法解决根本问题，否决。
- **把整行缓存进寄存器以避免第二次读 x** — 理论 traffic 更低；但 hidden_dim 可变且会显著增加寄存器压力，当前两阶段读中小 row 可由 cache 覆盖，复杂度高，否决。
- **按硬件 autotune 默认值** — 能更精细；但首次调用成本高。显式 autotuner 仍保留，默认 tile 只提供强基线。

## Consequences

- **收益**：RTX 4090 配对 A/B 中，大 shape `(8,2048,4096)` 从约 346 GB/s 提升到约 915 GB/s 逻辑带宽（约 2.64×）；`(4,512,4096)` 从约 352–355 GB/s 提升到约 606–612 GB/s。
- **代价与已知上限**：pair 展平引入向量整数除法/取模；实测收益远大于该开销。小 shape 已接近 launch 地板，提升很小。逻辑 bytes 模型仍不是实测 DRAM traffic。

## Verification

远端 RTX 4090：`pytest tests/test_rmsnorm_rope.py tests/test_compute_rmsnorm.py tests/test_compute_rope.py -q` 28/28 通过；完整 `pytest tests/ -q` 133/133 通过。A/B 原始结果归档在 `docs/performance/results/2026-11-29-rtx4090-rmsnorm-rope-pairs/`。
