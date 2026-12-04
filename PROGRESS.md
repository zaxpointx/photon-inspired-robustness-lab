# Progress

The goal: the closest benign-only, local-only version of Photon's publicly described design, ready for Byron to run on a 16 GB NVIDIA card. Not a replica, no percentage. Six steps: (1) GPU setup script, (2) scaling-style measurements, (3) Redis store, one launcher for one or several machines, Mac joins over Tailscale, (4) licensed benign seed catalog, (5) fix-and-retest with a held-out check, (6) BYRON.md.

Status files: `docs/UNDERSTANDING.md` (how Photon works, what is public), `docs/FIDELITY.md` (one row per piece).

## Done
- Step 0: DeepHyper ADBO engine (`src/prlab/adbo.py`), UNDERSTANDING.md, FIDELITY.md, this file, `.scratch` goal updated.

- Step 1: Byron's setup script (`scripts/byron_setup.sh` -> `python -m prlab.gpusetup run`). Detects the GPU, picks models, installs vLLM 0.33.0 in `.venv-vllm`, starts target :8000 and judge :8001 on loopback, runs a 12-trial real-model smoke campaign, writes `results/setup/report.md` with hostname, IPs, home folder and user name scrubbed out. On a 16 GB card both models fit together (Llama 3.1 8B AWQ target, Qwen2.5 3B AWQ judge). `--swap` (or automatically when nothing fits together, e.g. 10 GB) makes them take turns using vLLM sleep mode, which allows Qwen2.5 14B AWQ as target on 16 GB. `--dry-run` runs the whole flow with fake nvidia-smi output and the mock server.

- Step 2: scaling measurements like DeepHyper's ADBO paper (`src/prlab/scaling.py`). Every attempt records `eval_started`, `eval_finished`, worker, machine and target model. Every summary now has utilization (share of worker time spent evaluating), attempts and questions per hour, optimizer pick time, duplicate rate and the best-so-far curve. `prlab scaling CONFIG --workers 1 2 4 --budget N` runs the same campaign at several worker counts. Mock example (40 ms per request, 30 attempts): 1 worker 93% utilization, 7.5k attempts/hour; 4 workers 66%, 22k attempts/hour. Short runs undercount utilization because process start-up counts as idle.
- Fixed two test-suite problems found on the way: a test that switched off `time.sleep` for the whole test run, and a free-port race between mock servers.

## Next
- Step 3: Redis shared store, SQLite fallback, one launcher, Mac over Tailscale.

## Untested (needs Byron's PC or real services)
- Everything on a real GPU: vLLM install, model downloads, real throughput, real judge quality.
- Whether the memory fit estimates hold on Byron's card (they are estimates; the smoke test is the proof).
- Swap mode on real vLLM: the `/sleep` and `/wake_up` endpoints (need `VLLM_SERVER_DEV_MODE=1`, which setup sets), how long a wake takes, and whether the judge starts while the target sleeps. Only tested against the mock, which imitates sleep mode.

## Decisions
- Commits: commit signing on this Mac needs Cayden's SSH key passphrase, which an agent can't type, and bypassing signing was refused. So each step is saved as a patch in `.scratch/step-patches/stepN.patch`, and `.scratch/step-patches/make_branches.sh` turns them into one signed commit per step on its own branch (never main). Run it once with the key loaded (`ssh-add`).
- Model picks on 16 GB: default is "both together" because it is many times faster than swapping per request; swap is opt-in (`--swap`) for a bigger target, and automatic only when nothing fits together.
- Swap uses vLLM sleep level 1 (weights to CPU RAM; Byron has 128 GB) and a machine-wide file lock, so requests are serialized and the campaign config sets 1 worker.
- The report keeps 127.0.0.1 (loopback, not his address), driver and GPU model, and paths relative to the repo.
- Utilization follows ADBO: busy time is only model + judge work; the optimizer's pick, store reads and writes, and process start-up count as idle. Window = campaign start to last finished attempt.
- Machine id is `PRLAB_MACHINE` if set (e.g. `byron-pc`), else `m-` plus 8 hex chars of a SHA-256 of the hostname, so attempts can be told apart without revealing the name.
- Lab test environment on the Mac is `.venv-lab/` (Python 3.12). `.venv/` belongs to photonlab and is left alone.
