# 2026-11-29 RTX 4090 FlashAttention 审计：不采纳静态 tile 调优

本目录记录 `flash_attention` 与 PyTorch SDPA 的性能边界，以及静态 tile 调优为何未采纳。测量显式设置 `PYTHONPATH` 指向被测源码目录。

## 环境与方法

- GPU：NVIDIA GeForce RTX 4090；torch 2.7.1+cu128；Triton 3.3.1；Python 3.11.13
- dtype：fp16；比较 causal/non-causal；正确性以 SDPA 为参照（2e-2）
- 原始记录：`sdpa-comparison.json`、`tile-sweep.json`

## SDPA 边界

当前 Triton 参考实现全部正确，但比 SDPA 慢约 **1.38×–2.41×**。这与仓库定位一致：本实现是 cuflash 的独立正确性参考，不是生产级 FlashAttention 替代品。

## tile sweep 结论

没有跨 shape、head_dim 与 causal 模式一致占优的静态配置：

- `(128,64,4,3)` 在 `(2,32,2048,64)` non-causal 从约 0.707 ms 改善到 0.577 ms；
- 但同一配置在 `(2,16,1024,128)` causal 从约 0.148 ms 退化到 0.262 ms；
- `(64,128)` / `(128,128)` 在 head_dim=128、num_stages=3 下需要 163840B shared memory，超过 sm_89 101376B 上限；
- 小 shape 多数配置已接近 launch 地板，差异噪声占比高。

因此保留现有固定 `64×64` tile，不引入按 shape/causal/head_dim 分支的过拟合启发式。

## 边界

- 本审计只覆盖 sm_89/torch 2.7.1 与所列 shape。
- 不把 SDPA 差距解释为缺陷；若目标是生产 attention 性能，应使用 SDPA/FlashInfer 或 cuflash 的优化实现。
