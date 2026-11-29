# Agent Note: bf16 SGEMM 使用 fp32 累加参考作 oracle

Status: implemented

## Problem

`test_sgemm_bf16` 在 RTX 4090 / torch 2.7.1+cu128 / Triton 3.3.1 上稳定失败，
但同一测试在 RTX 5070 Ti / torch 2.11 / Triton 3.6 上通过。2026-11-29 的逐元素
诊断显示，Triton kernel 的 fp32 accumulator 反而比 `torch.mm` 的 bf16 后端更接近
fp32 累加参考：与 `round-to-bf16(fp32 accumulation)` 相比，Triton 只有
1/1536 个元素不同，而 `torch.mm` bf16 有 558/1536 个元素不同。继续把
`torch.mm` bf16 当 oracle，测量的是后端实现差异，不是 kernel 是否正确。

## Decision

`test_sgemm_bf16` 的正确性参照改为 `a.float() @ b.float()` 的 fp32 累加结果，
比较时仍允许 bf16 输出舍入所需的 `rtol=atol=1e-2`。kernel 实现不改：输入保持
bf16，累加保持 fp32，输出仍舍入为 bf16。

## Alternatives considered

- **继续用 `torch.mm` bf16 作 oracle** — 与用户最常用的 PyTorch 行为一致；
  但它在 sm_89/torch 2.7.1 上自身远离 fp32 累加参考，而且跨 GPU/驱动不稳定，
  会把更准确的实现误判为失败，否决。
- **只放宽容差** — 改动最小；但会同时掩盖真实 kernel 回归，也没有解释为什么
  同一测试跨环境漂移，否决。
- **修改 kernel 去逐 bit 模仿 torch.mm** — 表面上能消除差异；但这会把
  cuBLAS/后端舍入顺序耦合进教学仓库，还可能降低数值质量，否决。

## Consequences

- **收益**：bf16 测试跨后端稳定，且 oracle 语义与 kernel 文档一致（fp32 累加、
  bf16 存储）；RTX 4090 的全量 pytest 从 132/133 变为 133/133。
- **代价与已知上限**：测试不再检查与 torch.mm bf16 的逐 bit 后端一致性；若用户
  需要复刻某个 PyTorch 后端的行为，必须另写明确标注后端与硬件的兼容性测试。

## Verification

RTX 4090（torch 2.7.1+cu128）诊断写入
`docs/performance/results/2026-11-29-rtx4090/bf16-oracle-diagnostic.txt`：
旧 oracle 32 个越界元素，新 oracle 0 个越界元素。`pytest tests/ -q`
133/133 通过；`ruff format --check tests/test_sgemm.py`、`ruff check
tests/test_sgemm.py` 与 `mypy trifuse --ignore-missing-imports` 均通过。
