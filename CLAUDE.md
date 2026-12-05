@AGENTS.md

## Claude Code notes

- New to the project? Read `docs/HANDOFF.md` first: what this is, who's who, what's verified, every decision and who made it.
- `AGENTS.md` above is the single source of rules for every agent. Change rules there, not here.
- Machine-specific notes live in `CLAUDE.local.md`, which is not committed (template: `CLAUDE.local.md.example`).
- Keep sessions cheap: one task per session, from `docs/TASKS.md`. Read `PROGRESS.md` and `git log --oneline -20` to catch up instead of re-reading the whole repo. Open only the files the task touches.
