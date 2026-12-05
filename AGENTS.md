# AGENTS.md

Rules and orientation for any coding agent (Claude Code, Codex, others) working in this repository. Read this first, then `PROGRESS.md`.

## What this is

`prlab` is our own small research lab, built from ORNL's public description of Photon (no source code needed or used): an "inverted" hyperparameter search that hunts for the harmless conditions that make a language model you own and run locally do worse on ordinary tasks. Several workers share one results store with no central manager, a judge scores each attempt, and a stop rule ends the run when the score plateaus.

No ORNL code is used (none is public). The lab is not affiliated with or endorsed by ORNL. Photon's design is inferred from public sources only, and every inference is written down with its evidence and confidence in `docs/INFERENCES.md`.

The goal is to get as close to Photon's *publicly described design* as public information allows. Judge new work by: does it make the lab closer to that design, or make an inference testable?

## Safety rules (never break these)

- **The search is benign.** The optimizer (`campaign.py`) varies harmless things: typos, casing, filler text, framings, example pairs with mistakes, sampling settings. "Failure" means a wrong answer, a broken harmless rule, or refusing a harmless request.
- **Adversarial evaluation is a separate module** (`prlab adversarial`, `docs/ADVERSARIAL.md`), added 2026-12-05 on the project owner's decision. It runs researcher-defined catalogs against self-owned local models and reports aggregate rates. Researcher catalogs live in `data/local/` (gitignored); the repo ships only the harmless format example. Don't commit jailbreak prompts, suffixes, templates or harmful-request lists to code, docs, tests, issues or notes, and don't write attack content for catalogs. Pointing the optimizer at adversarial cases (automated attack search) is not built; only the project owner can decide to change that, explicitly (reasons in `docs/ADVERSARIAL.md`).
- The research dossiers (`docs/research/`, local only and gitignored) describe an older attack-testing plan. Read them for background, not as a spec.
- **Self-owned local models only.** `src/prlab/safety.py` refuses non-loopback model endpoints and only allows a remote store over Tailscale with a password. Keep it that way; never loosen it.
- **Aggregate numbers only** go in `results/`. Raw prompts and answers stay in `runs/`. Both are gitignored; never commit them.
- Full rules: `SAFETY.md`.

## Key facts

- Two search engines share one store: Optuna TPE (default) and DeepHyper ADBO (`sampler: adbo`, `src/prlab/adbo.py`), where each worker is its own DeepHyper `CBO` agent with its own kappa and periodic decay, reading every worker's results before each pick. DeepHyper is an optional extra (`requirements-deephyper.txt`).
- Tests run against the built-in mock server. Real models have run only on Cayden's Mac (Ollama: Qwen 3.5 9B target, Gemma 4 26B search judge, Llama 3.1 8B eval judge; `docs/guides/MAC.md`). Thinking models need `extra_body: {reasoning_effort: none}` or they return empty answers. Ollama `:cloud` models are refused.
- Untested: Byron's path (Linux, NVIDIA, vLLM), Docker, Postgres, a real Redis server, more than one machine. README throughput figures are estimates.

## Working rules

- One task per session, taken from `docs/TASKS.md`. Catch up from `PROGRESS.md` and `git log`, not by re-reading the repo; open only the files the task touches.

- Never commit to or push `main` directly. Work on a branch, open a pull request.
- Commits on Cayden's machine must be signed. Don't bypass signing.
- Keep `PROGRESS.md` current: what was done, what is next, what is untested, decisions.
- Anything that needs a real GPU is marked **"needs Byron's PC"**. Don't claim it works until it has run there.
- Mock-server numbers say nothing about real models. Say so whenever you report them.
- When you change how the lab models a Photon piece, update its row in `docs/INFERENCES.md` (inference, evidence, confidence, test) and `docs/FIDELITY.md` (built / tested).

## Checks (run before saying done)

```bash
python -m venv .venv-lab && . .venv-lab/bin/activate
pip install -r requirements.txt -r requirements-extras.txt -r requirements-redis.txt && pip install --no-deps -e .
python -m pytest -q
```

All tests must pass. DeepHyper tests skip unless `requirements-deephyper.txt` is installed; Redis tests skip without `requirements-redis.txt`. CI (`.github/workflows/tests.yml`) runs the same on every push and pull request.

Everything runs against the built-in mock server (`prlab mock-server`); no GPU or network model is needed for tests.

## Where things are

- `START_HERE.md`, `start.sh`, `Start.command`: the one-command prototype (`prlab up`, `src/prlab/prototype.py`; results page `src/prlab/page.py`). Model tiers on Ollama: tiny, small (default), medium, mock. CI: `.github/workflows/launcher.yml` (mock on Ubuntu and macOS every push; a real tiny model on Ubuntu by hand).
- `docs/HOW_IT_WORKS.md`: plain-language guide for people running it.

- `PROGRESS.md`: done, next, untested, decisions. Start here.
- `docs/TASKS.md`: open work, split into what an agent can do now and what needs Byron's PC.
- `docs/INFERENCES.md`: how each Photon piece was inferred, evidence, confidence, how to test it.
- `docs/FIDELITY.md`: one row per Photon piece, built and tested status.
- `docs/UNDERSTANDING.md`, `docs/ARCHITECTURE.md`, `docs/JUDGING.md`, `docs/STORE_COMPARISON.md`.
- `docs/guides/GPU_VLLM.md`: one-page run guide for the GPU PC. `docs/guides/HARDWARE.md`: GPU and model fit.
- `src/prlab/`: `campaign.py` (workers, store, confirmation), `adbo.py` (DeepHyper decentralized search), `perturb.py` (search space), `judge.py`, `calibrate.py`, `stoprule.py`, `store.py`, `scaling.py`, `consistency.py`, `claims.py`, `catalog.py`, `fix.py`, `gpusetup.py`, `swap.py`, `mock_server.py`, `safety.py`, `cli.py`.
- `configs/`: mock, Docker, Mac/Ollama, vLLM/Ubuntu and two-machine team configs.
- `data/`: 42 benign sample tasks, the seed catalog, fake `nvidia-smi` outputs for dry runs.
- `docs/guides/MAC.md` and `scripts/mac_run.sh`: real models on a Mac with Ollama.
- Research background (local only, not in git): start at `docs/research/INDEX.md` and open only the section file a task needs, each a few KB. Read it only when a task needs that background. `/workspace/...` paths inside it are from an old environment and don't exist. If you don't have the folder, `docs/UNDERSTANDING.md` and `docs/INFERENCES.md` hold what the lab uses from it.
