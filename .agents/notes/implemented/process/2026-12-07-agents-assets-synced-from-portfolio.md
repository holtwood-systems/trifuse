# Agent Note: 共享 agent 资产改为 portfolio agents-block 生成的受管副本

Status: implemented

## Problem

本仓 `.agents/skills/` 下的三个写作 skill、`scripts/` 下的笔记校验脚本、`verify-notes` workflow 与 `AGENTS.md` 的笔记纪律段落，是从同一份模板手工复制进各仓、各自维护的副本：没有源，没有锁文件，漂移不报错。到 2026-12-07，`write-notes-like-deepseek` 在组织里有 3 个版本、`documentation-writer` 2 个版本。本仓的副本与多数仓一致，但没有任何机制保持这一点。

## Decision

这些资产以 `holtwood-systems/portfolio` 的 `agents-block/` 为唯一权威源，本仓保存**生成的受管副本**：

- `.agents/skills/{documentation-writer,write-notes-like-deepseek,writing-for-agents}/`，整个目录受管；
- `scripts/` 下的笔记校验脚本与守门脚本 `verify-agents-sync.ts`；
- `.github/workflows/verify-notes.yml`，默认分支名按本仓渲染；
- `AGENTS.md` 里 `<!-- BEGIN agents-block … -->` 与 `<!-- END … -->` 之间的两节：笔记纪律、写文档。

`.agents/agents-block.lock.json` 记录每个副本的 SHA-256；`verify-notes` 作业与 `npm run verify-notes`
末尾运行 `scripts/verify-agents-sync.ts`，副本与锁文件不一致即失败。要改内容，改 `agents-block/` 的源，
再在那边运行 `node agents-block/sync.mjs`；在副本上直接改会被下一次同步覆盖，CI 也会先报红。
哨兵之外的 `AGENTS.md` 内容、这三个目录之外的 skill、`scripts/` 里的其他脚本仍由本仓维护。
可运行的校验命令入口仍以[完整交付命令](2026-10-04-delivered-note-commands.md)为准。

## Alternatives considered

- **继续各仓手工维护副本** — 零工具成本，改哪个仓就只动哪个仓；但漂移静默发生，同一个 skill
  已经有三种内容，而且没有任何检查会提示。
- **各仓用软链接或 git submodule 指向 portfolio** — 源只有一份，无需同步步骤；但仓库不再自包含，
  云端克隆、CI 与别的机器读不到规则，submodule 还给每次克隆增加一步。
- **把分发收进个人 skills kit** — 与个人通用 skill 共用安装工具；但 kit 只承接与组织无关的通用层，
  这些资产只在 holtwood-systems 内有意义。

## Consequences

- **收益**：8 个仓的共享 agent 资产逐字一致，手改副本有了机械检查。
- **代价**：改一处共享内容要同批更新 8 个仓；`AGENTS.md` 的那两节只能在 portfolio 改。
- **已知上限**：各仓 CI 只守"本仓副本与锁文件一致"；"源改了、各仓有没有跟上"目前靠 portfolio 的
  一项不阻塞报告与本地 `node agents-block/sync.mjs --check`。

## Verification

`npm run verify-notes` 通过：树、格式、归档封印三线校验与归档工具的 40 项测试全部通过；
`scripts/verify-agents-sync.ts` 报告 26 个受管文件、规则块与 npm script 与锁文件一致。
