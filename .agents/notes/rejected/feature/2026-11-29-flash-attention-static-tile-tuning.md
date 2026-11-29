# Agent Note: FlashAttention 静态 tile 调优

Status: rejected — tile sweep 没有跨 shape、head_dim 与 causal 模式一致占优的配置，静态调优会把参考实现复杂化

## Problem

`flash_attention` 当前固定 `64×64` tile，在 RTX 4090 上比 PyTorch SDPA 慢约 1.38×–2.41×。需要判断是否能像 Gated MLP 一样通过静态 tile 默认值获得无分支收益。

## Proposal

曾考虑把默认 tile 改成 `(128,64)` 或引入固定 shape 启发式，以缩小与 SDPA 的差距。

## Alternatives considered

- **改默认 `(128,64,4 warps)`** — 在长序列 non-causal 下最高约 22% 收益；但 head_dim=128 causal 严重退化，且 causal 长序列收益不稳定，否决。
- **按 shape/causal/head_dim 分支** — 可以贴合本次测量；但本质是用四个点过拟合 RTX 4090，会把正确性参考实现变成难维护的性能启发式，否决。
- **保持现状** — 接受与 SDPA 的差距，保留简单、可审计、跨 causal/head_dim 稳定的参考实现；采纳。

## Evidence

原始测量归档在 `docs/performance/results/2026-11-29-rtx4090-flash-attention-audit/`。较大 `BLOCK_N` 在 head_dim=128 时还会超出 sm_89 shared memory 上限。该否决只针对静态 tile 调优，不排除未来用独立 autotuner 或 cuflash 侧优化生产性能。
