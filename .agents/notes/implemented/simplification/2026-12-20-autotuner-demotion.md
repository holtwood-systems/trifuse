# Agent Note: autotuner 降级为 experimental 内部模块

Status: implemented

## Problem

跨仓对抗性审查（2026-12-20）确认：`trifuse.autotuner`（469 行）在包根公共面
导出（`TritonAutoTuner`/`ConfigCache`/`RMSNORM_ROPE_CONFIGS`/`GATED_MLP_CONFIGS`）
并在 README 中被列为仓库能力，但它没有接入任何 kernel 的 dispatch——唯一的
使用方是它自己的测试，portfolio 证据索引也明确标注"autotuner 未启用"。
无消费者的公共面是持续的兼容承诺与认知噪音。

## Decision

autotuner 降级为 experimental 内部模块：

1. 从包根 `trifuse/__init__.py` 移除全部 4 个 autotuner 符号的导入与 `__all__`
   导出；
2. `trifuse/autotuner/__init__.py` 文档字符串标注 experimental、未接入 dispatch、
   接口随时可能变化；
3. README 主叙事同步：不再把 autotuner 列为仓库能力，注明其 experimental
   性质与显式导入方式。

模块本体与测试保留（`trifuse.autotuner` 仍可显式导入，测试本就全部经由
子模块路径导入，不受影响）。不删除代码——config 搜索与缓存逻辑本身实现完整，
未来若接入 dispatch 可复用。

## Alternatives considered

- **接入 kernel dispatch 兑现公共面**——工作量最大且收益存疑：现有 kernel 的
  配置已经过 benchmark 验证，autotuner 接入会增加运行时调优的复杂度和不确定性；
  stable 状态仓不应新增这种活跃面，否决。
- **整体删除 autotuner**——实现完整、测试齐备，删除损失了未来可复用的资产；
  且证据/负结果纪律要求保留"试过什么"的痕迹，否决。
- **保留公共面不变**——继续为一个零消费者模块承诺向后兼容，正是审查确认的
  问题本身，否决。

## Consequences

- **收益**：包根公共面收缩到真实能力；README 不再为未启用机制背书；未来重构
  autotuner 内部无需考虑外部兼容。
- **代价与已知上限**：理论上 breaking change——若有人在用
  `from trifuse import TritonAutoTuner`，升级后会断。本仓为 stable 学习仓、
  无下游消费者证据，且语义化版本下应在下个 minor/major 说明；缓解：
  子模块路径 `trifuse.autotuner` 导入始终可用。重访条件：出现真实下游使用者，
  或 autotuner 接入 dispatch 时应重新评估公共面。

## Verification

`python3 -m py_compile trifuse/__init__.py trifuse/autotuner/__init__.py` 通过；
`trifuse/__init__.py` 中 autotuner 引用清零；`tests/test_autotuner.py` 全部
经由 `trifuse.autotuner.*` 子模块路径导入，不受包根导出变化影响；
本地无 torch/CUDA 未跑测试套件，改动仅限导出表面与文档。
