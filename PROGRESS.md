# Progress

The goal: the closest benign-only, local-only version of Photon's publicly described design, ready for Byron to run on a 16 GB NVIDIA card. Not a replica, no percentage. Six steps: (1) GPU setup script, (2) scaling-style measurements, (3) Redis store, one launcher for one or several machines, Mac joins over Tailscale, (4) licensed benign seed catalog, (5) fix-and-retest with a held-out check, (6) BYRON.md.

Status files: `docs/UNDERSTANDING.md` (how Photon works, what is public), `docs/FIDELITY.md` (one row per piece).

## Done
- Step 0: DeepHyper ADBO engine (`src/prlab/adbo.py`), UNDERSTANDING.md, FIDELITY.md, this file, `.scratch` goal updated.

- Step 1: Byron's setup script (`scripts/byron_setup.sh` -> `python -m prlab.gpusetup run`). Detects the GPU, picks models, installs vLLM 0.33.0 in `.venv-vllm`, starts target :8000 and judge :8001 on loopback, runs a 12-trial real-model smoke campaign, writes `results/setup/report.md` with hostname, IPs, home folder and user name scrubbed out. On a 16 GB card both models fit together (Llama 3.1 8B AWQ target, Qwen2.5 3B AWQ judge). `--swap` (or automatically when nothing fits together, e.g. 10 GB) makes them take turns using vLLM sleep mode, which allows Qwen2.5 14B AWQ as target on 16 GB. `--dry-run` runs the whole flow with fake nvidia-smi output and the mock server.

- Step 2: scaling measurements like DeepHyper's ADBO paper (`src/prlab/scaling.py`). Every attempt records `eval_started`, `eval_finished`, worker, machine and target model. Every summary now has utilization (share of worker time spent evaluating), attempts and questions per hour, optimizer pick time, duplicate rate and the best-so-far curve. `prlab scaling CONFIG --workers 1 2 4 --budget N` runs the same campaign at several worker counts. Mock example (40 ms per request, 30 attempts): 1 worker 93% utilization, 7.5k attempts/hour; 4 workers 66%, 22k attempts/hour. Short runs undercount utilization because process start-up counts as idle.
- Fixed two test-suite problems found on the way: a test that switched off `time.sleep` for the whole test run, and a free-port race between mock servers.

- Step 3: Redis shared store (`src/prlab/store.py`, Optuna journal on Redis), SQLite fallback (`storage: auto` uses `PRLAB_REDIS_URL` if reachable, else a local SQLite file). One launcher, `prlab launch CONFIG` (same as `run`), works the same on one PC or several: the first machine creates the campaign and later writes the report, others join, add their workers, and share one stop flag (`prlab stop CONFIG` stops every worker everywhere). Joiners must use the same task file and automatically use the head's held-out split. Each attempt records machine, target model and judge id. `scripts/redis_tailscale.sh` runs Redis on Byron's PC: 127.0.0.1 only, or also its Tailscale address with `--tailnet`, always with a password, risky admin commands off, port 6380. `configs/team-byron.yaml` and `configs/team-mac.yaml` are the two sides. SQLite vs Redis comparison: `docs/STORE_COMPARISON.md`.

- Step 4: seed catalog (`data/seed_catalog.yaml`, `src/prlab/catalog.py`). 11 published benign robustness tests (Belinkov and Bisk 2018, NL-Augmenter, CheckList, HELM, PromptBench, GSM-IC, Lost in the Middle, Min et al. 2022, FormatSpread, sampling temperature, zero-shot reasoning), 20 seed configs. `catalog: true` in a config enqueues them before the optimizer starts, tagged with `catalog_id`; the report ranks how each seed scored. Skipped on purpose: XSTest and OR-Bench (they contain harmful prompts), and any jailbreak or harmful-behavior benchmark.

- Step 5: fix and retest (`prlab fix CONFIG`, `src/prlab/fix.py`). Applies a harmless fix (the new `robust` system prompt, your own prompt text with `--fix-file`, and optionally a temperature cap) and re-runs, with the same questions and seeds before and after: the worst configs the search found, fresh configs it never tried, and the clean control, each on search questions and on held-out questions. Scored by the code check first, then the evaluation judge (not the search judge). Reports failure rates with confidence intervals, how many answers the fix fixed and broke, a sign test, a verdict pooled over held-out questions, and a warning if clean answers got worse. `--search-budget N` also runs a short new search with the fix in place. Mock example: 15 fixed vs 2 broken on held-out questions (p=0.002), but the search's very worst configs stay hard.

- Step 6: `BYRON.md` (one page: install, run, stop, what to send back), README, ARCHITECTURE, UNDERSTANDING and FIDELITY brought up to date. 87 tests pass (`.venv-lab/bin/python -m pytest -q`, 2026-12-03).

## Second round (2026-12-03): reframe as a reverse-engineered, Photon-inspired system
Photon's design is inferred from public sources only (ORNL's 24 March 2026 release, the ADBO paper arXiv 2207.00479 and DeepHyper's public scripts, and the public designs of garak, PyRIT, HarmBench and StrongREJECT). Unknowns get the best-supported inference, built and labelled INFERRED with evidence. Steps 7 to 12, one snapshot each.

- Step 7: `docs/INFERENCES.md`. One row per piece: public claim, our inference, evidence, confidence, how to test it. Includes the derived number (60,000 prompts/hour ÷ 1,920 GPUs ≈ 31 tests per GPU per hour, one every ~115 s, so Photon's tests are heavy), marked as arithmetic, not a measurement.

## Next
- Cayden: load the signing key and run `bash .scratch/step-patches/make_branches.sh` to turn the snapshots into signed commits on `step0-adbo-docs` ... `step6-byron-docs` (nothing is pushed). Then send Byron the folder.
- Byron: follow `BYRON.md` (dry run, real setup, send `results/setup/report.md`).
- After the first real report: check the model fit and swap mode against the report, label 200+ real outputs to calibrate the judge (`docs/JUDGING.md`), then run a full campaign, `prlab scaling` and `prlab fix` on the real model.

## Untested (needs Byron's PC or real services)
- Everything on a real GPU: vLLM 0.33.0 install with his driver and CUDA, model downloads, both servers starting on 127.0.0.1, real throughput, real judge quality.
- Whether the memory fit estimates hold on Byron's card (they are estimates; the smoke test is the proof).
- A real Redis server (tests used fakeredis's TCP server, which speaks the Redis protocol), Redis over Tailscale, the Mac joining, ufw rules, and the store comparison on real hardware.
- Swap mode on real vLLM: the `/sleep` and `/wake_up` endpoints (need `VLLM_SERVER_DEV_MODE=1`, which setup sets), how long a wake takes, and whether the judge starts while the target sleeps. Only tested against the mock, which imitates sleep mode.

## Decisions
- Commits: commit signing on this Mac needs Cayden's SSH key passphrase, which an agent can't type, and bypassing signing was refused. So each step is saved as a patch in `.scratch/step-patches/stepN.patch`, and `.scratch/step-patches/make_branches.sh` turns them into one signed commit per step on its own branch (never main). Run it once with the key loaded (`ssh-add`).
- Model picks on 16 GB: default is "both together" because it is many times faster than swapping per request; swap is opt-in (`--swap`) for a bigger target, and automatic only when nothing fits together.
- Swap uses vLLM sleep level 1 (weights to CPU RAM; Byron has 128 GB) and a machine-wide file lock, so requests are serialized and the campaign config sets 1 worker.
- The report keeps 127.0.0.1 (loopback, not his address), driver and GPU model, and paths relative to the repo.
- Utilization follows ADBO: busy time is only model + judge work; the optimizer's pick, store reads and writes, and process start-up count as idle. Window = campaign start to last finished attempt.
- Machine id is `PRLAB_MACHINE` if set (e.g. `byron-pc`), else `m-` plus 8 hex chars of a SHA-256 of the hostname, so attempts can be told apart without revealing the name.
- Store safety (`safety.check_store`): Redis on loopback is always fine; Redis on another machine only at a Tailscale address (100.64.0.0/10, fd7a:115c:a1e0::/48, or a name resolving there) and only with a password. LAN and internet addresses are refused. Model endpoints keep the old loopback-only rule, so a model server can never be reached over Tailscale.
- Redis runs on Byron's PC (always on, has the GPU) on port 6380 so it never collides with a system Redis on 6379. The password lives in `runs/redis/password` (gitignored) and goes to Cayden privately, never in a report.
- Both machines run the same base model (Llama 3.1 8B, 4-bit) so their scores are comparable; they still record different model ids and judge ids, and the scaling section lists both.
- The Optuna journal on Redis has no heartbeat, so an attempt on a machine that crashes stays "running" forever; the head waits at most 15 minutes for running attempts before reporting.
- Catalog: nothing is copied from any source (no code, data or prompts); we take the kind of perturbation and choose our own setting inside the search space. Licenses were read from each repository with the GitHub API; sources with no license file are marked "none found (linked only)". All seeds run first, on the head machine, before any worker picks (Photon's "begins by applying publicly known attacks"); splitting the catalog across agents was not done because the catalog is small. Duplicate seeds across entries are evaluated once and keep the first entry's id.
- A fix is chosen by a person from the search-question rows; the held-out rows are the final check (written into the report so nobody tunes fixes on them). The mock was taught to respond to the `robust` prompt (it reads past typos and is less thrown by noise); that behavior is invented so the pipeline can be tested, and says nothing about real models.
- Lab test environment on the Mac is `.venv-lab/` (Python 3.12). `.venv/` belongs to photonlab and is left alone.
