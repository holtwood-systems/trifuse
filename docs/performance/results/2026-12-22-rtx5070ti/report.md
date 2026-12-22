# 2026-12-22 RTX 5070 Ti sm_120 快照：跨代硬件结论分化

本目录记录 trifuse 两条公开 kernel 路径在 RTX 5070 Ti（Blackwell, sm_120）上的
正确性与 benchmark 快照。**核心价值是一个反向发现：gated_mlp 融合 kernel 在
sm_120 上慢于未融合参考（0.84x），与 RTX 4090 归档报告的正收益结论相反。**

## 环境

| 项 | 值 |
|---|---|
| commit | 当前 master（2026-12-22） |
| GPU | NVIDIA GeForce RTX 5070 Ti（16303 MiB，驱动 616.56） |
| CUDA | 13.3（nvcc）/ torch 自带 runtime cu132 |
| PyTorch | 2.15.0+cu132 |
| Triton | 3.9.0 |
| Python | 3.12（user-site，torch 环境经 wheel RECORD 逐文件核对） |

完整环境见 `environment.txt`。

## 原始报告（本目录）

- `gated_mlp_benchmark.stdout.txt`：`PYTHONPATH=. python3 examples/gated_mlp_example.py` 全量输出
- `rmsnorm_rope_benchmark.stdout.txt`：`PYTHONPATH=. python3 examples/rmsnorm_rope_example.py` 全量输出

## benchmark 摘要

| kernel | fused | unfused 参考 | speedup | 正确性 |
|---|---|---|---|---|
| rmsnorm_rope（batch 8, seq 2048, hidden 4096 语境） | 0.360 ms | 6.019 ms | **16.73x** | 通过 |
| gated_mlp（batch 8, seq 2048, hidden 4096, inter 11008） | 38.662 ms | 32.406 ms | **0.84x** | 通过（SwiGLU/GeGLU/MLP 块均 ✓） |

## 分析：为什么两条 kernel 结论相反

- **rmsnorm_rope 是融合的主场**：纯 elementwise/归一化胶水，融合消除多次显存往返，
  大比分获胜——与硬件代际无关的结构性收益。
- **gated_mlp 的成本主体是三个 GEMM**。未融合参考走 cuBLAS（NVIDIA 对每代
  架构手工调优），融合路径的 GEMM 由 Triton 生成。sm_120（Blackwell 消费级）
  上 Triton 3.9 的 GEMM codegen 尚打不过 cuBLAS，融合省下的胶水时间抵不上
  GEMM 差距。RTX 4090（Ada, sm_89）归档报告中融合为正收益，说明该结论
  **随 GPU 代际反转**——性能声明必须绑定硬件与 toolchain，这也是本仓证据
  格式一贯标注边界的原因。

## 边界

- 单 GPU 单 toolchain（triton 3.9）单形状集；不外推到其他 batch/seq/hidden 组合。
- 0.84x 不代表 kernel 有正确性问题（正确性全部通过），也不代表未来 Triton
  版本在 sm_120 上不能翻盘——toolchain 升级后值得重测。
- example 脚本的 unfused 参考包含 cuBLAS GEMM，对照是公平的（两条路径的
  GEMM 工作量相同），但计时含 Python 调度开销，绝对值不代表生产 serving 延迟。
