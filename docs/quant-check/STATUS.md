# Quant check · status log

## Rules for every phase

- **Commit as you go:** one commit for each finished, tested unit of work (build script, a C++ tool, a module with its tests, a results file). Never save it all for one big commit at the end of a phase. Run the relevant tests before each commit.
- **Message:** one line `type(scope): subject` (feat, fix, test, docs, build, chore, refactor), then a short body of bullets, one change each.
- **Staging:** check `git status`, then stage explicit paths (`git add <paths>`), never `git add -A` or `git add .`. Never stage `third_party/`, `build/`, `cache/`, `runs/`, `node_modules/`, `dist/`, `.empryo/`, GGUFs or other large binaries. Keep committed files small; summaries go to `docs/results/quant-check/`.
- **Parallel phases** (5a validate, 5b viewer) commit only their own paths. If `.git/index.lock` exists, wait and retry.
- **Never** push, amend or rewrite earlier commits, reset, rebase, or use `--no-verify`.
- Keep this rules section at the top; append phase sections below.

## Phase log
