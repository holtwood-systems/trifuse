# Agent Note: 证据归档脚本排除出 ruff 格式/检查门禁

Status: implemented

## Problem

`docs/performance/results/` 是测量证据归档：报告、JSONL 原始数据与产生它们的
探针脚本按测量现场原样归档。2026-12-22 的 gated-mlp tile 证据包首次包含
Python 探针脚本，CI 的 `ruff format --check .` 与 `ruff check .` 对这批
一次性测量脚本报格式与 lint 违规（E401/I001/E741），master CI 转红，
后续 lint/typecheck/test 全部未能执行。

证据脚本与生产代码的质量目标不同：

- 它们是单次测量现场的记录，价值在于「当时就是这么跑的」，含机器相关的
  路径与即席变量名；按 lint 标准改写（重命名变量、重排 import）会让归档
  脚本失真，而改格式本身不产生任何收益——这些脚本不进包、不被 import；
- 要求测量现场先过 lint 再归档，会在 GPU 测量机上制造与 tiny-llm
  clang-format 相同的「本地无门禁、CI 才发现」反馈环，必然复发。

tiny-llm 的 clang-format 门禁早已排除 `./docs/*`，本仓此前只因证据包
没有 Python 文件而从未需要这个决定。

## Decision

`pyproject.toml` 的 `[tool.ruff]` 增加 `extend-exclude = ["docs/performance/results"]`：
证据归档目录整体排除出 ruff 格式与 lint 门禁（用 `extend-exclude` 而非
`exclude`，保留 ruff 内建默认排除）。`docs/` 下其他位置目前没有 Python
文件；若未来出现文档内示例代码，仍受门禁约束。生产代码（`trifuse/`、
`tests/`、`examples/`、`benchmarks`）门禁不变。

## Alternatives considered

- **就地格式化并 lint 修复证据脚本** — 门禁覆盖最大；但每次证据归档都要
  在测量机上先过 lint（测量机无此习惯，复发率高），且 E741 类改写会让
  归档脚本偏离测量现场原文，削弱证据的「原样」属性。
- **只排除 format 不排除 lint** — ruff 不支持按目录拆分两种门禁粒度；
  且对归档脚本来说两类改写同样不受欢迎。

## Consequences

- **收益**：CI 恢复绿色且该事故类型不会复发；证据归档保持原样纪律，
  与 tiny-llm 的 docs 排除先例一致。
- **代价**：证据脚本不再受 lint 约束，其中存在的坏味道（如硬编码绝对
  路径）不会被自动发现；缓解依赖报告本身的复现命令披露，而非脚本
  可直接重跑。

## Verification

`ruff format --check .` 与 `ruff check .`（ruff 0.14.14）在排除后通过；
`pyproject.toml` 非 Python 代码不受门禁影响。
