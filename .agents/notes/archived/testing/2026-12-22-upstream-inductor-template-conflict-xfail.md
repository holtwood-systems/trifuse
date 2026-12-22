# Agent Note: torch.compile smoke 对上游模板注册冲突使用 strict xfail

Status: implemented

## Problem

torch `2.15.0+cu132` / Triton `3.9.0` 的本地安装在进入任何 trifuse 编译之前就会
初始化失败：`torch._inductor.kernel.__init__` 先导入新布局的
`torch._inductor.kernel.flex.flex_attention`，随后 `lowering.import_submodule`
又导入 legacy 布局的 `torch._inductor.kernel.flex_attention`。两套实现都用
`flex_attention` 等名字注册 Triton template，但 source hash 不同，因此 PyTorch
抛出 `AssertionError: duplicate template name`。不含 trifuse 的最小
`torch.compile` 脚本可以复现同一失败；如果按普通失败处理，会把上游打包/注册
缺陷误报成 trifuse 的 `torch.library` 集成回归。

## Decision

`tests/test_torch_library.py` 在 CUDA 可用时探测 `torch._inductor.compile_fx`
是否以精确的 `AssertionError("duplicate template name")` 初始化失败。只有命中
这个上游冲突时，`test_torch_compile_smoke` 才使用 `strict=True` 的 xfail；
未命中探测时，其他异常和 trifuse 自身编译失败仍按普通失败处理。上游修复后，
该测试若意外通过会以 strict XPASS 失败，强制移除豁免并恢复完整 compile 覆盖。

## Alternatives considered

- **保持原测试不变** — 最能避免掩盖问题；但受影响环境连最小 torch.compile
  都无法初始化，测试失败不携带任何 trifuse 信号，会让本地稳定基线长期红色，
  否决。
- **无条件 skip 或改用 `backend="aot_eager"`** — 最容易转绿；但会永久削弱
  torch.compile smoke，而且无法在上游修复后自动提醒恢复默认 Inductor 覆盖，
  否决。
- **修改本机 site-packages 或在 trifuse 中 monkeypatch PyTorch** — 能绕过当前
  机器；但会篡改上游包、掩盖真实版本行为，并把不属于 trifuse 的兼容逻辑引入
  产品代码，否决。
- **收紧 torch 依赖版本** — 可以避免声明支持受影响构建；但 torch 的 CUDA wheel
  与平台强绑定，仓库没有足够跨版本 CI 证据来定义新的支持矩阵，否决。

## Consequences

- **收益**：受影响环境的 pytest 从 132 passed / 1 failed 变为 132 passed /
  1 xfailed，失败信号重新聚焦于 trifuse 自身；健康环境仍执行完整 compile
  smoke，strict xfail 提供移除豁免的自动提醒。
- **代价与已知上限**：命中豁免时没有 trifuse 的 Inductor 编译覆盖，不能把
  xfail 解读为 compile 通过；豁免只识别精确错误字符串，若上游换成其他错误
  形式，测试仍会失败并需要重新诊断。若未来建立跨 torch 版本 CI，应以真实
  编译矩阵替代这个单点豁免。

## Verification

最小复现不导入 trifuse，仅定义并调用 `@torch.compile` 的 `x + 1`，仍在
`torch._inductor.kernel.flex_attention` 的 `TritonTemplate` 注册处抛出
`duplicate template name`。本机 RTX 5070 Ti / Python 3.12.3 /
torch `2.15.0+cu132` / Triton `3.9.0` 下，
`pytest tests/test_torch_library.py::test_torch_compile_smoke -q` 输出
`1 xfailed`；全量 `pytest -q` 为 132 passed / 1 xfailed / 1 warning。
`ruff format --check .`、`ruff check .`、`mypy trifuse --ignore-missing-imports`、
`python -m build` 与 `npm run verify-notes`（15 篇）均通过。
