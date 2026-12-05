# Byron: running the lab on your PC

This is a small research tool that tests how well a language model running on your own GPU copes with harmless messy input (typos, extra text, wrong examples) and finds the settings where it does worst. Everything runs on your machine. Nothing goes to the internet except downloading the models and tools the first time. It is benign by design: no harmful prompts anywhere.

## Fastest way to see it work (15 to 30 minutes)
In the folder, run `./start.sh`. It installs what it needs (Python packages, and Ollama if you say yes), downloads three small models (about 7 GB), runs a short search and opens a results page. It uses your NVIDIA card through Ollama automatically. Details and options: `START_HERE.md`. How it all works: `docs/HOW_IT_WORKS.md`.

Everything below is the research path: vLLM, bigger models picked for your 16 GB card, swap mode and the scaling measurements.

## You need
- Ubuntu with the NVIDIA driver working (`nvidia-smi` prints your card). If not: `sudo ubuntu-drivers install`, then reboot.
- About 45 GB of free disk and an internet connection for the first run.
- The `photon` folder Cayden sent you. Open a terminal inside it.

## Install and test (about 30 to 60 minutes, mostly downloads)
1. Check the script itself first (2 minutes, installs nothing big, uses a fake GPU):
   `bash scripts/byron_setup.sh --dry-run`
   It should end with `Result: PASSED`.
2. The real setup:
   `bash scripts/byron_setup.sh`
   It finds your GPU, picks two models that fit in 16 GB, installs vLLM in its own folder, starts both models, asks them a few questions, runs a 12-attempt test campaign, and stops the models again.
3. If it says `Result: PASSED`, you are done with setup. If it says `FAILED`, send the report anyway; it says which step broke.

## Run a real campaign (a few hours; leave it alone while it runs)
1. Start the models and keep them up: `bash scripts/byron_setup.sh --keep-running`
2. Start the search: `.venv/bin/prlab launch configs/generated/byron-gpu.yaml`
3. When it finishes, check its numbers hang together: `.venv/bin/prlab consistency configs/generated/byron-gpu.yaml` (a minute, no model calls)
4. Then try the fix: `.venv/bin/prlab fix configs/generated/byron-gpu.yaml --search-budget 60`
5. Optional, measures speed with more workers: `.venv/bin/prlab scaling configs/generated/byron-gpu.yaml --workers 1 2 4 8 --budget 40`

## Watch it while it runs
- From any machine in the run: `.venv/bin/prlab fleet configs/generated/byron-gpu.yaml`. It reads the shared store and shows, per machine and per worker, how many attempts are complete, running and failed, how many questions were sent, the mean attempt time, and when each was last seen. An attempt stuck longer than a few minutes (a crashed worker) is flagged; Optuna's heartbeat lets another worker retry it. Add `--json` for a script.

## Stop
- Stop a campaign cleanly (finishes the current attempt): `.venv/bin/prlab stop configs/generated/byron-gpu.yaml`. Ctrl-C also works.
- Stop the models: `.venv/bin/python -m prlab.gpusetup stop`
- If you started the shared store for Cayden's Mac: `bash scripts/redis_tailscale.sh stop`

## What to send back to Cayden
- `results/setup/report.md` (always). It leaves out your hostname, IP addresses and user name on purpose.
- After a campaign: everything in `results/<campaign name>/` (`summary.md`, `consistency.md`, `fix-*.md`) and `results/scaling-*/scaling.md`. These hold only numbers.
- Do **not** send `runs/` (raw questions and answers), `logs/`, or anything in `runs/redis/`.

## Only if Cayden's Mac should join (later)
You need Tailscale on both machines. Then `sudo apt install redis-server`, `bash scripts/redis_tailscale.sh start --tailnet`, and follow what it prints. It listens only on this PC and its Tailscale address, always with a password; send that password to Cayden privately, never in a report. Then run `.venv/bin/prlab launch configs/team-byron.yaml` here while Cayden runs the Mac side.

Optional extra judge: install Ollama (`curl -fsSL https://ollama.com/install.sh | sh`), run `ollama pull gemma3:4b`, then re-run setup.
