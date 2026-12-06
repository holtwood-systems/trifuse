/**
 * Verify that the agent assets generated from holtwood-systems/portfolio/agents-block match the lock file.
 * Run from the repository root: npx tsx scripts/verify-agents-sync.ts
 *
 * This file is itself a synced copy. Change it in portfolio/agents-block/tools/, then run
 * `node agents-block/sync.mjs` there; an edit made here fails this check.
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const LOCK_REL = ".agents/agents-block.lock.json";
const SOURCE = "holtwood-systems/portfolio/agents-block";
const BEGIN = `<!-- BEGIN agents-block: ${SOURCE}/block.md -->`;
const END = `<!-- END agents-block: ${SOURCE}/block.md -->`;

interface Lock {
  source: string;
  block: { path: string; sha256: string };
  managedDirs: string[];
  npmScripts: Record<string, string>;
  files: Record<string, string>;
}

const root = process.cwd();
const sha256 = (data: string | Buffer) => createHash("sha256").update(data).digest("hex");
const errors: string[] = [];

function walk(dir: string, base = dir, out: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) walk(full, base, out);
    else out.push(relative(base, full).replace(/\\/g, "/"));
  }
  return out;
}

const lockPath = join(root, LOCK_REL);
if (!existsSync(lockPath)) {
  console.error(`✗ ${LOCK_REL} not found; this repository is not synced from ${SOURCE}`);
  process.exit(1);
}
const lock = JSON.parse(readFileSync(lockPath, "utf8")) as Lock;
if (lock.source !== SOURCE) errors.push(`${LOCK_REL}: unexpected source "${lock.source}"`);

let checked = 0;
for (const [rel, expected] of Object.entries(lock.files).sort()) {
  const full = join(root, rel);
  if (!existsSync(full)) { errors.push(`${rel}: missing`); continue; }
  checked += 1;
  if (sha256(readFileSync(full)) !== expected) {
    errors.push(`${rel}: differs from the lock file (edited here, or the source changed without a re-sync)`);
  }
}

for (const dir of lock.managedDirs) {
  const full = join(root, dir);
  if (!existsSync(full)) { errors.push(`${dir}: managed directory is missing`); continue; }
  for (const rel of walk(full)) {
    const path = `${dir}/${rel}`;
    if (!(path in lock.files)) errors.push(`${path}: not in the lock file (added by hand inside a managed directory)`);
  }
}

const pkgPath = join(root, "package.json");
for (const [name, expected] of Object.entries(lock.npmScripts)) {
  const actual = existsSync(pkgPath) ? JSON.parse(readFileSync(pkgPath, "utf8")).scripts?.[name] : undefined;
  if (actual !== expected) errors.push(`package.json: scripts["${name}"] differs from the lock file`);
}

const agentsPath = join(root, lock.block.path);
if (!existsSync(agentsPath)) errors.push(`${lock.block.path}: missing`);
else {
  const text = readFileSync(agentsPath, "utf8");
  const begin = text.indexOf(BEGIN);
  const end = begin === -1 ? -1 : text.indexOf(END, begin);
  if (begin === -1 || end === -1) errors.push(`${lock.block.path}: rule block sentinels not found`);
  else if (sha256(`${text.slice(begin, end + END.length)}\n`) !== lock.block.sha256) {
    errors.push(`${lock.block.path}: rule block differs from the lock file`);
  }
}

if (errors.length > 0) {
  for (const error of errors) console.error(`✗ ${error}`);
  console.error(`✗ ${errors.length} problem(s); change the source in ${SOURCE}, then run \`node agents-block/sync.mjs\``);
  process.exit(1);
}
console.log(`ok: ${checked} file(s), rule block and npm script(s) match ${LOCK_REL} (${SOURCE})`);
