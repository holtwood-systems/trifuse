# Agent Note: Inductor 模板冲突实为本地环境污染——探测转硬失败、移除 xfail

Status: implemented

## Problem

[上一篇笔记](../../archived/testing/2026-12-22-upstream-inductor-template-conflict-xfail.md)
把 `torch.compile` 初始化时的 `duplicate template name` 诊断为"上游 torch
`2.15.0+cu132` 打包/注册缺陷"，并据此对 `test_torch_compile_smoke` 施加 strict
xfail。该诊断是**错误的**。2026-12-22 复核决定性证据：

- legacy `torch/_inductor/kernel/flex_attention.py` **不在** torch 2.15.0 wheel
  的 `torch-2.15.0.dist-info/RECORD` 中（0 匹配）——wheel RECORD 是安装内容
  的权威清单，该文件不是当前 wheel 装入的；
- 它在 `torch-2.8.0+cu128.dist-info` 的 RECORD 中（1 匹配），且该旧 dist-info
  目录本不应存在——pip 正常升级会整体移除旧 dist-info；
- 同类残留在 `torch/` 下共 253 个文件（含 onnx legacy 模块、旧 protoc），
  `triton/` 下另有 55 个（triton 3.4.0 残留，triton 同样双 dist-info 并存）。

结论：旧版本卸载不完整的残留文件与新布局 `flex/` 包并存导致模板重复注册，
是本地环境污染而非上游缺陷。若按原诊断上报 PyTorch，会被作为环境问题直接
关闭。清理残留后，不含 trifuse 的最小 `torch.compile`（`x + 1`）立即通过。

## Decision

- 环境治理：删除 `torch/`、`triton/` 下不在当前 wheel RECORD 中的全部残留
  文件（torch 253 + triton 55）、孤儿 `.pyc` 与旧 dist-info 目录；修复后
  `test_torch_compile_smoke` 真正通过（1 passed，非 xfail）。
- 测试机制：移除 strict xfail——它服务的前提（上游缺陷）不存在。保留冲突
  探测但改为**可操作的硬失败**：环境污染应响亮报错并指导修复（提示用
  RECORD 核对残留），而不是静默豁免丧失 compile 覆盖。
- 旧笔记归档保留（不改正文），其诊断错误由本篇纠正并互链。
- 不在 trifuse 中加固对坏环境的运行时容忍：产品代码不为损坏的安装买单。

## Alternatives considered

- **保留 strict xfail 不动** — 零改动；但它会持续把环境污染翻译成"覆盖率
  静默缺失"，与证据文化相反，且存在的前提（上游缺陷）已证伪。
- **完全删除探测，让原始 AssertionError 直接失败** — 最简单；但原始错误
  看起来仍然像上游缺陷，未来遇到者（含 CI 排查）要重新走一遍诊断弯路。
  探测翻译为可操作 message 的成本只是几行。
- **上报 PyTorch 建议 pip/打包层面防残留** — 卸载残留是 pip 使用方式
  （中断、force、手工拷贝）的结果而非 torch wheel 缺陷，无可上报的具体
  缺陷；本机 pip 清单已无重复 dist-info。
- **不重装 torch 全量 wheel** — 考虑过；但残留文件精确可计算（RECORD 差集），
  定点清理比重下数 GB wheel 更快且同样彻底，已在导入与 compile 验证通过。

## Consequences

- **收益**：compile 覆盖真实恢复（pytest 从 132 passed/1 xfailed 变为
  133 passed，无豁免项）；环境损坏再发时失败响亮且自带修复指引；
  纠正了可能误导上报的错误诊断。
- **代价**：坏环境下测试硬失败——这是设计意图；本机 `~/.local` site-packages
  被定点清理（用户授权），若其他项目隐式依赖 torch 2.8 时代已移除模块
  （如 `torch.onnx._internal.onnxruntime`）会暴露报错，但那种依赖本身即坏。
- **教训**：诊断"上游缺陷"前先用 wheel RECORD 核对文件归属——pip user-site
  长年累月升级极易残留，凡"上游 bug"假说都应先排除本地环境污染。
- **验证**：`python -c 'import torch'` 与最小 compile 脚本通过；全量 pytest
  133 passed 无 xfail；`site-packages` 无重复 dist-info。
