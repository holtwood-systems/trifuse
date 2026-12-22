# trifuse

trifuse 是一个小型 Triton 算子仓库，用几条 Transformer 推理路径练习算子融合、差分测试和 `torch.library` 集成。它的目标不是堆 kernel 数量，而是让每个保留的 kernel 都有独立参考实现、边界测试和真实 GPU 验证。

项目状态：**stable**（当前版本 `2.0.1`）。新功能暂停，继续维护正确性、兼容性和可复现验证。

## 包含的算子

- `fused_rmsnorm_rope`：融合 RMSNorm 与 RoPE
- `fused_gated_mlp`：标准 SwiGLU/GeGLU，计算公式为 `activation(gate_proj(x)) * up_proj(x)`，不包含 down projection
- `flash_attention`：带 online softmax 的 FlashAttention 前向，支持 causal mask
- `sgemm`：基础 SGEMM/BF16 验证路径

仓库还包含 NumPy/PyTorch 参考实现、输入契约、benchmark 和 `torch.ops.trifuse.*` 注册。`trifuse.autotuner` 是 experimental 内部模块——它未接入任何 kernel 的 dispatch，不在包根公共面导出，按需显式导入即可，接口随时可能变化。旧版假 FP8 路径已经删除：它实际只是存储在 `uint8` 中的线性量化，不是真 E4M3。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

运行 Triton kernel 需要 NVIDIA GPU、CUDA 版 PyTorch 和 Triton。CPU 环境仍可运行参考实现、输入契约和打包检查；GPU 测试在无 CUDA 时会明确 skip，不会伪装成通过。

## 快速示例

```python
import torch
from trifuse import flash_attention, fused_gated_mlp

x = torch.randn(2, 128, 4096, device="cuda", dtype=torch.float16)
gate_weight = torch.randn(11008, 4096, device="cuda", dtype=torch.float16)
up_weight = torch.randn_like(gate_weight)

mlp_output = fused_gated_mlp(x, gate_weight, up_weight, activation="silu")

q = torch.randn(2, 32, 128, 128, device="cuda", dtype=torch.float16)
k = torch.randn_like(q)
v = torch.randn_like(q)
attention_output = flash_attention(q, k, v, causal=True)
```

更完整的例子见：

- [`examples/rmsnorm_rope_example.py`](examples/rmsnorm_rope_example.py)
- [`examples/gated_mlp_example.py`](examples/gated_mlp_example.py)

## torch.library

`import trifuse` 会把公开 kernel 注册到 `torch.ops.trifuse.*`：

```python
import torch
import trifuse

c = torch.ops.trifuse.sgemm(a, b)
out = torch.ops.trifuse.fused_rmsnorm_rope(x, weight, cos, sin)
out = torch.ops.trifuse.fused_gated_mlp(x, gate_weight, up_weight, activation="silu")
```

实现使用 `torch.library.custom_op + register_fake`：`custom_op` 负责 eager 执行，`register_fake` 提供 shape 推断，便于接入 `torch.compile` 和 `torch.export`。所有 op 只接受 CUDA 张量。

## 验证

```bash
ruff format --check .
ruff check .
mypy trifuse --ignore-missing-imports
pytest -q
python -m build
```

数值测试会把 Triton 结果与独立 NumPy/PyTorch 参考实现对比。`BenchmarkSuite` 在数值验证失败时拒绝计时，避免把错误实现的速度写成结果。

若本机 torch 安装损坏（旧版本卸载不完整残留 legacy `torch/_inductor/kernel/flex_attention.py`），Inductor 初始化会因模板重复注册失败。`test_torch_compile_smoke` 对此类环境污染响亮失败并附修复指引，不做豁免——compile 覆盖要求真实通过。诊断方法与修复记录见 `.agents/notes/implemented/testing/2026-12-22-inductor-conflict-env-corruption-diagnosis.md`。

## 性能结果

最新的 RTX 4090 结果包见 [`docs/performance/results/2026-11-29-rtx4090/report.md`](docs/performance/results/2026-11-29-rtx4090/report.md)。这次运行 pytest 133/133 通过，并记录了 bf16 SGEMM oracle 的修正；该快照中 `fused_rmsnorm_rope` 最大 shape 的逻辑带宽为 362.6 GB/s。随后的配对优化 A/B（[`rmsnorm-rope-pairs` 报告](docs/performance/results/2026-11-29-rtx4090-rmsnorm-rope-pairs/report.md)）把 `(8,2048,4096)` 优化到 914.8 GB/s（2.64×），`fused_gated_mlp` 配对 A/B 峰值为 132.2 TFLOPS。

这些数字绑定固定 GPU、Torch/Triton 版本、shape 和统计口径。逻辑带宽不是硬件计数器，benchmark 均值也包含 Python/launch 开销；引用前请读结果包里的完整说明。

## 项目边界

trifuse 不承担 CUDA C++ 教学、完整推理运行时或 serving 控制面：

- CUDA 基础：[cuda-foundations](https://github.com/holtwood-systems/cuda-foundations)
- CUDA FlashAttention 深挖：[cuflash](https://github.com/holtwood-systems/cuflash)
- 推理运行时：[tiny-llm](https://github.com/holtwood-systems/tiny-llm)
- serving 控制面：[paged-serving](https://github.com/holtwood-systems/paged-serving)

新 kernel 只有在有独立参考实现、边界测试和真实 GPU 验证计划时才会进入主分支。

## License

[MIT](LICENSE)
