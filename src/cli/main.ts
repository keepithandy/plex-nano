#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { detectProjectRoot, ProjectDetectionError } from '../repo/detect.js';

const help = `Plex v0.1.0

Usage:
  plex              Open the local coding dashboard
  plex --legacy     Open the original 600M dashboard
  plex --help
  plex --version
  plex [--repo <directory>] "<implementation request>"

Options:
  -h, --help      Show this help
  -v, --version   Show the version
  --repo <path>   Use this directory as the project boundary

Legacy TypeScript scaffolding status: P1-10 proposed buffers and unified diffs.
This executable is retained for compatibility and is not the current Plex Nano model interface.
Current Plex Nano model/research commands live in the Python training workspace; from the repository root:
  uv run --project training python -m plex_training.cli --help
  uv run --project training python -m plex_training.cli environment
Implementation requests are not available in this legacy CLI.
`;

function openDashboard(legacy = false): number {
  if (!legacy && process.platform === 'win32') {
    const distro = process.env.PLEX_P7_DISTRO || 'Ubuntu';
    const root = process.env.PLEX_P7_ROOT || '/home/quali/plex-7b';
    const result = spawnSync('wsl.exe', ['-d', distro, '--', 'bash', `${root}/scripts/start-plex7b.sh`, root], { stdio: 'inherit' });
    if (result.error) console.error(`Plex 7B: ${result.error.message}`);
    return result.status ?? 1;
  }
  const script = fileURLToPath(new URL('../../scripts/PlexLocal.py', import.meta.url));
  const launchers: [string, ...string[]][] = process.platform === 'win32'
    ? [['python'], ['py', '-3']]
    : [['python3'], ['python']];

  for (const [program, ...args] of launchers) {
    const result = spawnSync(program, [...args, script, legacy ? '--legacy' : '--p7'], { stdio: 'inherit' });
    if ((result.error as NodeJS.ErrnoException | undefined)?.code === 'ENOENT') continue;
    if (process.platform === 'win32' && program === 'python' && result.status === 9009) continue;
    if (result.error) console.error(`Plex: ${result.error.message}`);
    return result.status ?? 1;
  }
  console.error('Plex dashboard requires Python 3. Install Python and reopen your terminal.');
  return 1;
}

async function main(): Promise<number> {
  if (process.argv.length === 2) return openDashboard();
  if (process.argv.slice(2).join(' ') === '--legacy') return openDashboard(true);
  let args: ReturnType<typeof parseArgs>;
  try {
    args = parseArgs({
      options: {
        help: { type: 'boolean', short: 'h' },
        version: { type: 'boolean', short: 'v' },
        repo: { type: 'string' },
      },
      allowPositionals: true,
      strict: true,
    });
  } catch (error) {
    console.error(`Plex: ${error instanceof Error ? error.message : 'Invalid arguments'}`);
    console.error('Run plex --help for usage.');
    return 2;
  }

  if (args.values.help) {
    console.log(help);
    return 0;
  }
  if (args.values.version) {
    console.log('Plex v0.1.0');
    return 0;
  }
  if (args.positionals.length === 0) {
    console.log(help);
    return 0;
  }
  if (args.positionals.length !== 1 || !args.positionals[0]?.trim()) {
    console.error('Plex: provide one nonempty implementation request in quotes.');
    return 2;
  }

  try {
    const repo = args.values.repo as string | undefined;
    const project = await detectProjectRoot({ cwd: process.cwd(), ...(repo !== undefined ? { repo } : {}) });
    console.log(`Repository: ${project.root}`);
    console.log(`Detection: ${project.source}; ${project.selection}`);
    if (project.note) console.log(project.note);
    // Keep help/version startup independent of scanner dependencies.
    const { scanProject } = await import('../repo/scan.js');
    const manifest = await scanProject(project);
    console.log(`Source files: ${manifest.files.length}`);
    for (const file of manifest.files) console.log(`  ${file.path} (${file.sizeBytes} bytes)`);
    const { rankCandidates } = await import('../repo/rank.js');
    const ranking = await rankCandidates(args.positionals[0]!, manifest);
    console.log('Candidate ranking:');
    for (const [index, candidate] of ranking.candidates.slice(0, 10).entries()) {
      console.log(`  ${index + 1}. ${candidate.path} — ${candidate.score} points`);
      for (const reason of candidate.reasons) console.log(`     +${reason.points} ${reason.detail}`);
    }
    if (ranking.status === 'insufficient_context') {
      console.error(`Plex: INSUFFICIENT CONTEXT — ${ranking.reason}`);
      return 1;
    }
    console.log(`Selected: ${ranking.selectedPaths.join(', ')}`);
    const { buildContext } = await import('../context/build.js');
    const context = await buildContext(args.positionals[0]!, manifest, ranking);
    console.log(`Context: ${context.snapshots.length} file; estimated input ${context.budget.inputTokens}/${context.budget.inputLimitTokens} tokens`);
    console.log('Runtime token verification: pending');
    for (const snapshot of context.snapshots) console.log(`Snapshot: ${snapshot.path}; SHA-256 ${snapshot.sha256}`);
  } catch (error) {
    if (error instanceof Error && error.name === 'ContextError'
      && ['budget_exceeded', 'insufficient_context'].includes((error as Error & { code: string }).code)) {
      console.error(`Plex: INSUFFICIENT CONTEXT — ${error.message}`);
      return 1;
    }
    const scannerError = error instanceof Error && ['RepositoryScanError', 'RankingError', 'ContextError'].includes(error.name);
    console.error(`Plex: ${error instanceof ProjectDetectionError || scannerError ? error.message : 'Project discovery failed.'}`);
    return 1;
  }

  console.error('Plex: implementation requests are not available yet.');
  return 1;
}

process.exitCode = await main();
