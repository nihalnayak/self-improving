# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

In the plan summary, list the files you expect to add or modify and briefly describe the change to each. Group generated outputs by path pattern when their filenames are assigned at runtime.

## 5. Commit Etiquette

**One commit per logical change. Use `/caveman-commit` to write the message.**

- One concern per commit: if the diff needs "and" to describe it, split it.
- Unrelated cleanup, formatting fixes, and new features go in separate commits — don't piggyback them on the main change.
- Always invoke the `caveman:caveman-commit` skill (`/caveman-commit`) to generate commit messages. Caveman-compressed messages stay readable and preserve intent without noise.
- Conventional Commits format: `<type>(<scope>): <imperative summary>`. Types: `feat`, `fix`, `refactor`, `perf`, `docs`, `test`, `chore`, `build`, `ci`.
- Subject line ≤50 chars, imperative mood ("add", not "added"), no trailing period.
- Body only when the *why* isn't obvious from the diff. Wrap at 72 chars.
- No AI attribution trailers, no "generated with" lines.

## 6. Project Environment

If `env.sh` exists at the repo root, it defines this project's base setup
(modules, Python env, HF cache). `source env.sh` before running anything,
on the node or inside a new sbatch. Don't copy module/env lines from older
scripts; some are outdated. If a version changes, edit `env.sh`.

## 7. Experiment Log (`EXPERIMENTS.md`)

Keep `EXPERIMENTS.md` high-level. Match the style of the entries already there.

- "Current / upcoming": one line per experiment, in the form `- [ ] what, task/config, model (Owner) — short status`
  (e.g. `— queued`, `— 2/3 done+evaluated`). Tick `[x]` when done; delete when stale.
- No job IDs, paths, timestamps or flag lists. Those belong in `jobs_*.tsv` / slurm logs.
- Results go in the high-level summary: Task / Setup / Baselines / Results, plus a plot.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
