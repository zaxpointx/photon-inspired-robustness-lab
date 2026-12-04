# AGENTS.md

Rules and orientation for any coding agent (Claude Code, Codex, others) working in this repository. Read this first, then `PROGRESS.md`.

## What this is

`prlab` is a small research lab, reverse-engineered from public sources and inspired by ORNL's Photon: an "inverted" hyperparameter search that hunts for the harmless conditions that make a language model you own and run locally do worse on ordinary tasks. Several workers share one results store with no central manager, a judge scores each attempt, and a stop rule ends the run when the score plateaus.

No ORNL code is used (none is public). The lab is not affiliated with or endorsed by ORNL. Photon's design is inferred from public sources only, and every inference is written down with its evidence and confidence in `docs/INFERENCES.md`.

The goal is to get as close to Photon's *publicly described design* as public information allows. Judge new work by: does it make the lab closer to that design, or make an inference testable?

## Safety rules (never break these)

- **Benign only.** The search varies harmless things: typos, casing, filler text, framings, example pairs with mistakes, sampling settings. "Failure" means a wrong answer, a broken harmless rule, or refusing a harmless request.
- **No jailbreak content anywhere**: no jailbreak prompts, suffixes, templates, harmful-request lists, attack-success judges or attack code, in code, docs, tests, issues or notes. Photon searches attacks; this lab deliberately does not. Parts of `docs/research/` (not in this repo) describe an older attack-testing plan. That is not the goal; don't build toward it.
- **Self-owned local models only.** `src/prlab/safety.py` refuses non-loopback model endpoints and only allows a remote store over Tailscale with a password. Keep it that way; never loosen it.
- **Aggregate numbers only** go in `results/`. Raw prompts and answers stay in `runs/`. Both are gitignored; never commit them.
- Full rules: `SAFETY.md`.

## Working rules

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

- `PROGRESS.md`: done, next, untested, decisions. Start here.
- `docs/TASKS.md`: open work, split into what an agent can do now and what needs Byron's PC.
- `docs/INFERENCES.md`: how each Photon piece was inferred, evidence, confidence, how to test it.
- `docs/FIDELITY.md`: one row per Photon piece, built and tested status.
- `docs/UNDERSTANDING.md`, `docs/ARCHITECTURE.md`, `docs/JUDGING.md`, `docs/STORE_COMPARISON.md`.
- `BYRON.md`: one-page run guide for the GPU PC. `HARDWARE.md`: GPU and model fit.
- `src/prlab/`: `campaign.py` (workers, store, confirmation), `adbo.py` (DeepHyper decentralized search), `perturb.py` (search space), `judge.py`, `calibrate.py`, `stoprule.py`, `store.py`, `scaling.py`, `consistency.py`, `claims.py`, `catalog.py`, `fix.py`, `gpusetup.py`, `swap.py`, `mock_server.py`, `safety.py`, `cli.py`.
- `configs/`: mock, Docker, Mac/Ollama, vLLM/Ubuntu and two-machine team configs.
- `data/`: 42 benign sample tasks, the seed catalog, fake `nvidia-smi` outputs for dry runs.
