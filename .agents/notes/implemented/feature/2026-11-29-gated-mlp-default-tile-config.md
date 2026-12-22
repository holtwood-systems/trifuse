# Agent Note: Gated MLP 默认 tile 按 dtype 与计算能力分档

Status: implemented

## Problem

`fused_gated_mlp` 的旧默认 tile `32×64×32 / 4 warps` 在 LLM shape 上过小。固定 `(M=512,N=11264,K=4096)` 的 RTX 4090 扫描显示，仅放大 tile 就能把 fp16 稳态性能从约 30 TFLOPS 提升到 118 TFLOPS；但同一套大 tile 用于 fp32 会需要 196608B shared memory，超过 sm_89 当前 101376B 上限并启动失败。

2026-12-22 更新：sm_120（RTX 5070 Ti）上 `128×128` fp16 tile 复现出 0.83x 的
非融合对照回归；配对测量表明两代 GPU 的最优 tile 形状不同，单一默认无法
同时最优。

## Decision

公开 kernel 的 tile 参数默认值按输入 dtype 与设备计算能力分档：

- fp16/bf16：`BLOCK_M=128, BLOCK_K=64, num_warps=8, num_stages=3`；
  `BLOCK_N` 在 `cc == (12, 0)`（Blackwell 消费级）取 **64**，其余架构取 **128**。
- fp32：保留旧的 `32×64×32 / 4 warps / 3 stages`（shared memory 兼容）。

显式传入参数时仍完全尊重调用方，autotuner 搜索空间不变。

## Alternatives considered

- **fp16/fp32 共用中等 tile** — 最简单且可能兼容更多 GPU；但 fp16 LLM shape 只能达到约 76 TFLOPS，浪费约三分之一的已测性能，否决。
- **只改 shared memory 访问布局** — 理论上能改善转置权重读取；修正测量路径后的对照显示它不是本轮瓶颈，且增加 `tl.trans` 复杂度，否决。
- **运行时全量 autotune** — 能按硬件找更优点；但首次调用编译和测量成本高，还会引入缓存失效问题。本仓已有显式 autotuner，默认参数只应提供安全的强基线。
- **sm_120 上统一改用 `128×64` 并放弃 `128×128`**（2026-12-22 增补）—
  测量上 `128×64` 在 sm_120 全胜，但 sm_89 的 87–132 TFLOPS 证据建立在
  `128×128` 上且本机无法复测 4090（机器已回收）；改动无证据基础架构的
  已验证行为违反证据纪律，否决，改为按 cc 分档。
- **sm_120 走 `-M256-N64`**（2026-12-22 增补）— bench 形状与 `128×64` 相当
  甚至略优，但 decode-like M=1 形状退化 0.811x，违反安全强基线原则，否决。
- **grouped tile ordering / EVEN_K 特化**（2026-12-22 增补）— 原型验证
  grouping 对 compute-bound 形状为中性；EVEN_K 未分离出可复现收益，
  列为未来方向，本轮不采纳。

## Consequences

- **收益**：RTX 4090 正确 `PYTHONPATH` 对照中，fp16 默认路径四个 benchmark shape 从 20.3–30.8 TFLOPS 提升到 87.3–132.2 TFLOPS（约 2.8×–6.5×），正确性全部通过。
- **收益（2026-12-22 增补）**：sm_120 全部实测形状配对提速——bench LLaMA
  形状 1.181x（min 1.110）、example demo 1.170x、decode-like M=1 1.346x；
  bench 形状与非融合 cuBLAS 参考从 0.83x 回归变为 0.977x 打平。根因修正：
  回归主因是 tile 配置而非 Triton codegen（cuBLAS 本机天花板实测仅
  70–74 TFLOPS，新配置 fused 有效算力同量级）；融合在该 compute-bound
  形状存在结构性收益上限（胶水流量占比小、权重流量不可融合消除），
  打平即天花板。证据：`docs/performance/results/2026-12-22-rtx5070ti-gated-mlp-tiles/`。
- **代价与已知上限**：默认值按 sm_89/RTX 4090 与 sm_120/RTX 5070 Ti 两代
  证据分档，不保证其他架构（sm_90/100/121 等）最优——这些架构维持
  `BLOCK_N=128` 保守默认。fp32 为了 shared memory 兼容仍走保守 tile。
  小 shape 会使用同样的 fp16 大 tile，绝对延迟很小，未作为优化目标。
  重访条件：获得其他架构硬件复测；Triton 大版本升级后重测 codegen 差距。

## Verification

远端 RTX 4090 上运行：`pytest tests/test_gated_mlp.py tests/test_compute_gated_mlp.py tests/test_torch_library.py -q` 22/22 通过。两轮配对 A/B 原始结果归档在 `docs/performance/results/2026-11-29-rtx4090-gated-mlp-tiles/`。

2026-12-22 sm_120 增补：本机同三测试文件 22/22 通过；配对证据（8 轮交替、
轮内 back-to-back 比率法对抗无锁频时钟漂移）归档在
`docs/performance/results/2026-12-22-rtx5070ti-gated-mlp-tiles/`。
