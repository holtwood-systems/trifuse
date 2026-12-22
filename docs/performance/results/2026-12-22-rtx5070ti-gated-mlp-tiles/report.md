# 2026-12-22 RTX 5070 Ti gated_mlp sm_120 tile 重调优（配对证据）

本目录记录 `fused_gated_mlp` fp16 默认 tile 在 sm_120 上的重调优证据与根因分析。
**核心结论：同日归档的 0.84x 回归的主因是 tile 配置（`128×128` 双累加器
寄存器压力），不是"Triton codegen 打不过 cuBLAS"；`128×64` 在全部实测形状
上稳定优于现役默认，且最优 tile 形状随 GPU 代际变化——生产实现已按计算能力
分档（sm_120 → `128×64`，其余架构保持 sm_89 验证过的 `128×128`）。**

## 环境

见 `environment.txt`。RTX 5070 Ti（sm_120）、torch 2.15.0+cu132、triton 3.9.0。
测量时钟无法锁定（无 root），sm clock 实测在 2467–3090 MHz 间漂移，
因此全部关键比较使用**轮内 back-to-back 配对比率**（比率对时钟状态近似不变），
每形状 8 轮取 median/min/max，原始记录 `paired-evidence.jsonl`。

## 方法学要点

无锁频条件下跨轮墙钟绝对值漂移可达 20–50%（单轮 default 曾测出 38.7–58.1ms
跨度），跨轮直接比较中位数会被时钟污染。配对比率法让每轮内各变体共享近似
相同时钟状态，比率跨轮稳定（下表 min/max 可见残余噪声主要来自时钟切换
恰好落在某个变体测量窗口内的少数轮次）。

## 配对测量结果（median，原始数据 `paired-evidence.jsonl`）

| 形状 | 现役默认 `128×128` | 新 `128×64` | 配对提速比 |
|---|---:|---:|---:|
| bench LLaMA-like（B8 S2048 H4096 I11008） | 55.710 ms | 47.478 ms | **1.181x**（min 1.110, max 1.200） |
| example demo（B4 S512 H1024 I2816） | 0.524 ms | 0.447 ms | **1.170x**（min 1.115） |
| decode-like M=1（B1 S1 H4096 I11008） | 0.605 ms | 0.455 ms | **1.346x**（min 1.055） |

bench 形状上与非融合参考（cuBLAS fp16 `linear×2 + silu + mul`）的关系：

| 对比 | paired median |
|---|---|
| 现役默认 vs ref | 0.831x（复现同日归档的 0.84x 回归） |
| 新 `128×64` vs ref | 0.977x ≈ 打平 |

落选候选：`-M256-N64` 在 bench 形状与 `128×64` 相当（部分轮次略优），但在
decode-like M=1 形状**退化为 0.811x**，违反"安全强基线"原则，否决；
`64×64×32/4w/s4` 等小 tile 在大形状严重退化（>2x），否决。

## 根因分析（三层归因）

1. **不是 Triton codegen 弱**：cuBLAS 本机实测天花板仅 70–74 TFLOPS
   （8192³ fp16 大方阵），而新配置下 fused kernel 有效算力与之同量级——
   GEMM 效率本身已接近 cuBLAS。同日报告原文"Triton 3.9 的 GEMM codegen
   尚打不过 cuBLAS"的表述被本轮证据修正：差距主要在配置而非 codegen。
2. **`128×128` 配置的代价在 sm_120 上更重**：双累加器 `2×128×128` fp32
   寄存器占用高，限制 occupancy 与流水；`128×64` 减轻一半 N 向压力，
   全部实测形状受益。sm_89 归档证据（`2026-11-29-rtx4090-gated-mlp-tiles`）
   显示 `128×128` 在 4090 上可达 87–132 TFLOPS——两代最优 tile 不同，
   这正是"性能声明绑定硬件"的又一实例。
3. **融合收益存在结构性上限**：本形状是纯 compute-bound（2.95 TFLOP vs
   最低流量 ~0.67GB，算力墙约 40ms vs 带宽墙 <1ms），融合省下的胶水流量
   （约 1–2ms）占比很小；而 decode-like 小 M 形状权重流量主导且融合并不
   减少权重读取。因此本形状上 fused 天花板就是"与 cuBLAS+glue 打平"，
   验证了 0.977x 的测量结果。融合的真实主场是 elementwise 胶水占比高的
   kernel（rmsnorm_rope 16.73x 即为例证）与 launch-overhead 敏感的小形状。

## 生产改动

`trifuse/kernels/gated_mlp.py`：fp16/bf16 默认 tile 按计算能力分档——
`cc == (12, 0)` 时 `BLOCK_N=64`，其余架构保持 `BLOCK_N=128`（sm_89 已验证
最优，本机无法复测 4090，不动其证据基础）。`BLOCK_M=128`、`BLOCK_K=64`、
warps/stages 不变；显式传参行为不变；fp32 路径不变。

## 正确性

`pytest tests/test_gated_mlp.py tests/test_compute_gated_mlp.py
tests/test_torch_library.py` 22/22 通过（改动后、sm_120 本机）。

## 边界

- 全部数字为 RTX 5070 Ti 单 GPU、triton 3.9、无锁频下的配对统计；绝对值
  随时钟漂移，比率稳健。
- 其他架构（sm_90/100/121 等）无证据，维持保守默认；重访条件：获得相应
  硬件后复测，或 Triton 大版本升级后重测 codegen 差距。
- grouped tile ordering（GROUP_M）在原型中验证为**中性**（compute-bound
  形状 L2 调度无关痛痒），未采纳进生产；EVEN_K 特化与索引扁平化有机制
  收益理由但本轮未分离出可复现收益，列为未来方向而非结论。
- decode-like M=1 测量用于 tile 选择，不构成生产 decode  serving 延迟声明。
