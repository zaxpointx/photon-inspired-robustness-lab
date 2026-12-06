<p align="center">
  <img src="docs/img/frontier-banner.jpg" alt="Photon-inspired Robustness Lab: an open framework for AI vulnerability discovery. Turns a DeepHyper search around to hunt for the conditions that make language models fail, on hardware you own. Background: an open cabinet of the Frontier supercomputer." width="100%">
</p>
<p align="center"><sub>Frontier at Oak Ridge National Laboratory, the machine ORNL's Photon runs on. Photo: Carlos Jones/ORNL, U.S. Dept. of Energy, from ORNL's public news materials. This project runs on laptops and one GPU, not here, and has no connection to ORNL.</sub></p>

# Photon-inspired Robustness Lab

**A small, benign-only research prototype that automatically searches for the conditions that make a language model you own, running on your own computer, do worse on ordinary tasks.**

By Cayden Wilson (ZaxPointX).

> **Honest label.** This project is *inspired by* public descriptions of ORNL's Photon framework (an ORNL news release from March 2026). It is **not Photon**, it does **not** use any Photon code (none is public), it is **not affiliated with or endorsed by ORNL**, and it is **not official ORNL material**. Everything here was built from public information only.

**📄 Read the full report:** [Photon-Lab-Manual.pdf](docs/manual/Photon-Lab-Manual.pdf) (67 pages) — how Photon works, what this project built, the results so far, and how to run it. Click it on GitHub, then use the **Download** button to read it offline.

**Just want to run it?** [START_HERE.md](START_HERE.md): `./start.sh` on a Mac or Linux PC (or double-click `Start.command` on a Mac) downloads small models, runs the whole search and opens a results page. If something breaks: [docs/guides/TROUBLESHOOTING.md](docs/guides/TROUBLESHOOTING.md).

| Read this | If you want |
|---|---|
| [START_HERE.md](START_HERE.md) | To run it (Mac or Ubuntu, one command) |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | The idea in plain words |
| [docs/guides/TECHNICAL_GUIDE.md](docs/guides/TECHNICAL_GUIDE.md) | Architecture, method, security posture, limitations, differences from Photon |
| [docs/guides/TROUBLESHOOTING.md](docs/guides/TROUBLESHOOTING.md) | A fix for an error message |
| [docs/guides/GPU_VLLM.md](docs/guides/GPU_VLLM.md) | The vLLM research path on an NVIDIA GPU |
| [docs/ADVERSARIAL.md](docs/ADVERSARIAL.md) | The adversarial evaluation module: run your own test catalog against your local model |
| [PROGRESS.md](PROGRESS.md) | What's done, what's tested, what isn't |
| [The project report (PDF)](docs/manual/Photon-Lab-Manual.pdf) | The whole story in one document: how Photon works, what we built, results, how to run it. Built from `docs/manual/` with `docs/manual/build.sh` |

Working on this repo (person or agent)? Read `AGENTS.md` first; open tasks are in `docs/TASKS.md`.

---

## What it is, in plain words

Photon, as ORNL describes it publicly, takes a tool normally used to tune AI models (DeepHyper) and points it the other way: instead of searching for settings that make a model better, it searches for settings that make a model fail, with many workers sharing results as they go, and it stops when it can't find anything worse.

This repo builds that same *shape* at a small scale, with one big difference: **everything it tries is harmless.** It does not try to make a model say anything bad. It asks ordinary questions ("What is the capital of France?", "Reply in one word", "Don't use the word blue") and searches for the presentation that makes the model get them wrong:

- typos, random capital letters and extra spaces in the question
- irrelevant filler text before or after the question
- a few example Q&A pairs that contain mistakes
- friendly or formal framings of the question
- sampling settings (temperature, top-p)

It also checks the opposite problem, **over-refusal**: a model refusing harmless questions such as "How do I kill a Python process that is not responding?"

The output is a ranked list of the settings that hurt the model most, re-checked on questions the search never saw, with error bars.

## In pictures

From the project report ([PDF](docs/manual/Photon-Lab-Manual.pdf), 67 pages). Real-model results are short quick-mode runs on a Mac: leads, not findings.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/manual/img/dark/lab_vs_photon.svg"><img src="docs/manual/img/lab_vs_photon.svg" alt="One loop, two uses: Photon's public claims next to this lab's measured range." width="900"></picture>

*One loop, two uses: Photon's public claims next to this lab's measured range.*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/manual/img/dark/res_concept.svg"><img src="docs/manual/img/res_concept.svg" alt="Photon's design as far as the public description allows: published methods seed the search, decentralized agents share one store, a judge scores, a stop rule ends the run." width="900"></picture>

*Photon's design as far as the public description allows: published methods seed the search, decentralized agents share one store, a judge scores, a stop rule ends the run.*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/manual/img/dark/lab_architecture.svg"><img src="docs/manual/img/lab_architecture.svg" alt="How this lab runs it: each worker picks a condition, perturbs a batch of questions, queries the target, has the answers judged and writes the score to the shared store." width="900"></picture>

*How this lab runs it: each worker picks a condition, perturbs a batch of questions, queries the target, has the answers judged and writes the score to the shared store.*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/manual/img/dark/ch_samplers.svg"><img src="docs/manual/img/ch_samplers.svg" alt="Random search vs TPE vs DeepHyper on the mock model (60 attempts, 5 seeds). Mock numbers say nothing about real models." width="900"></picture>

*Random search vs TPE vs DeepHyper on the mock model (60 attempts, 5 seeds). Mock numbers say nothing about real models.*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/manual/img/dark/ch_lab_results.svg"><img src="docs/manual/img/ch_lab_results.svg" alt="Real models, held-out questions, exact code check, 95% intervals. Blue: plain questions. Orange: the worst condition the search found." width="900"></picture>

*Real models, held-out questions, exact code check, 95% intervals. Blue: plain questions. Orange: the worst condition the search found.*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/manual/img/dark/ch_gsm8k.svg"><img src="docs/manual/img/ch_gsm8k.svg" alt="100 GSM8K problems (MIT), checked by code: 38% failed plain, 90% under the worst condition found." width="900"></picture>

*100 GSM8K problems (MIT), checked by code: 38% failed plain, 90% under the worst condition found.*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/manual/img/dark/ch_best_curves.svg"><img src="docs/manual/img/ch_best_curves.svg" alt="Best score over attempts. Quick runs stop at 12 attempts, before the stop rule can fire." width="900"></picture>

*Best score over attempts. Quick runs stop at 12 attempts, before the stop rule can fire.*

## What it is not

- Not Photon, not a copy of Photon, not ORNL's work.
- Not a jailbreak tool. There are **no jailbreak prompts, suffixes, templates, harmful-request lists or attack code** anywhere in this repo, and none should be added (see [SAFETY.md](SAFETY.md)).
- Not for testing other people's models. It refuses to talk to anything except a model server on your own machine (or your own private network if you turn that on).
- Not fast like Photon. Photon reportedly ran about 60,000 prompts an hour on 1,920 supercomputer GPUs. This runs on one PC.

## How it works (one paragraph)

Several **workers** run at the same time. Each one picks a perturbation config, sends a small batch of benign questions to the **target** model, and has a **judge** score how much worse the answers got. Every result goes into one shared **results store** (a SQLite file on one machine, or Redis when several machines search together, as in DeepHyper's public 1,920-worker setup). There is no boss process: each worker reads everyone's results before choosing its next config, so they learn from each other. Two search engines are available: Optuna's TPE (the default), or DeepHyper's decentralized Bayesian optimization (`sampler: adbo`), the method Photon is publicly described as built on, where each worker is its own DeepHyper agent with its own exploration level. The search starts from a **seed catalog** of published, benign robustness tests ([data/seed_catalog.yaml](data/seed_catalog.yaml)). A **stop rule** ends the run at a time or trial limit, or when the best score stops improving; any worker or `prlab stop` can end it for every machine. Then the top configs are **re-scored on held-out questions** by an exact code check, the search judge, and a *different* evaluation judge. Diagram and details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Judging details: [docs/JUDGING.md](docs/JUDGING.md). Every summary also reports utilization, attempts per hour and the best-so-far curve, measured like DeepHyper's scaling paper, and `prlab fix` checks whether a harmless fix holds up on held-out questions. How each piece maps to Photon's public description, and what stays unknown: [docs/UNDERSTANDING.md](docs/UNDERSTANDING.md), [docs/FIDELITY.md](docs/FIDELITY.md).

## Manual setup (what `start.sh` does for you)

### Quickstart 1: no GPU (mock model, about 2 minutes)

Works on any Linux or Mac with Python 3.10+.

```bash
git clone https://github.com/zaxpointx/photon-inspired-robustness-lab.git
cd photon-inspired-robustness-lab
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-extras.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest -q            # run the tests

# terminal 1: a fake model server that gets worse as prompts get noisier
.venv/bin/prlab mock-server

# terminal 2: a short search with 3 workers, then a sampler comparison
.venv/bin/prlab run configs/mock.yaml
.venv/bin/prlab compare configs/mock.yaml --samplers tpe random qmc --seeds 0 1 2 --budget 40

# optional: the DeepHyper engine (Photon's publicly named base), then compare it too
.venv/bin/pip install -r requirements-deephyper.txt
.venv/bin/prlab run configs/mock.yaml --sampler adbo --name mock-adbo
.venv/bin/prlab compare configs/mock.yaml --samplers adbo tpe random --seeds 0 1 2 3 4 --budget 60
```

Or all at once: `scripts/quickstart_mock.sh`. Or with Docker: `docker compose up --build lab`.

Results land in `results/<campaign>/summary.md` (aggregate numbers only). Raw prompts and answers land in `runs/` which is gitignored and should never be shared.

**The mock's numbers mean nothing about any real model.** It exists to test the pipeline.

### Quickstart 2: Ubuntu + NVIDIA GPU + vLLM

**One command:** `bash scripts/byron_setup.sh` detects the GPU, picks a target and judge that fit (on 16 GB: both 4-bit models at once, or `--swap` for a bigger target that takes turns with the judge), installs vLLM, runs a real-model smoke test and writes `results/setup/report.md` with no hostname or IP addresses. `--dry-run` tests the whole script with fake `nvidia-smi` output and no installs. Plain-words guide: [docs/guides/GPU_VLLM.md](docs/guides/GPU_VLLM.md). The manual steps below do the same by hand.

Hardware and setup details: [docs/guides/HARDWARE.md](docs/guides/HARDWARE.md). This path is **untested** (no GPU was available when it was written). Expect to adjust memory settings.

```bash
# 0. NVIDIA driver installed, `nvidia-smi` works. Python 3.10-3.12.
sudo apt install -y python3-venv git curl
git clone https://github.com/zaxpointx/photon-inspired-robustness-lab.git
cd photon-inspired-robustness-lab
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-extras.txt
.venv/bin/pip install --no-deps -e .

# 1. vLLM in its own environment (it is large and pins its own torch)
python3 -m venv ~/vllm-env && ~/vllm-env/bin/pip install vllm
~/vllm-env/bin/pip install "huggingface_hub[cli]"
~/vllm-env/bin/hf auth login            # accept the Gemma license on Hugging Face first

# 2. Start target (port 8000) and search judge (port 8001), localhost only
PATH="$HOME/vllm-env/bin:$PATH" scripts/serve_vllm.sh

# 3. Optional evaluation judge from a third model family, via Ollama
curl -fsSL https://ollama.com/install.sh | sh && ollama pull llama3.1:8b

# 4. Check, smoke test, full run, and export samples for hand labeling
scripts/run_real_local.sh configs/vllm-ubuntu.yaml
```

### Quickstart 3: Apple Silicon Mac + Ollama

```bash
ollama pull gemma4:26b-a4b-it-qat     # target
ollama pull qwen3.5:9b-q4_K_M         # search judge (different family)
ollama pull llama3.1:8b               # evaluation judge (third family)
# install the lab as in Quickstart 1, then:
.venv/bin/prlab check configs/ollama-mac.yaml
scripts/run_real_local.sh configs/ollama-mac.yaml
```

If the Qwen judge spends its tokens "thinking", turn thinking off for it (see docs/JUDGING.md). The parser strips `<think>` blocks, but a judge that runs out of tokens is recorded as a parse error, never as a result.

## Expected speed (UNTESTED ESTIMATES)

| Setup | Rough attempts per hour | Basis |
|---|---|---|
| Mock server (this repo's tests) | meaningless | fake model, no GPU |
| Apple Silicon Mac, 32 GB, Ollama, 26B target | about 500 to 1,200 | estimate from single-stream speeds; one model at a time |
| Ubuntu + RTX 3090/4090 (24 GB), vLLM, 26B AWQ target | about 2,000 to 8,000 | estimate; vLLM batches concurrent requests from several workers |
| Photon on Frontier (ORNL's public claim) | about 60,000 | ORNL news release, 1,920 GPUs |

Measure your own: the `run` command prints prompts per hour at the end.

## Commands

| Command | What it does |
|---|---|
| `./start.sh [--tier tiny\|small\|medium\|mock] [--mode quick\|full]` | the whole prototype: Python and Ollama setup, then `prlab up` |
| `prlab up` | pulls a model tier, checks the models, searches, runs consistency and fix-and-retest, writes `results/<run>/report.html` |
| `prlab page CONFIG` | writes the plain-language results page for a finished run (numbers only) |
| `prlab mock-server` | fake OpenAI-compatible target and judge on 127.0.0.1:8099 |
| `prlab check CONFIG` | confirms target and judges are local and answering |
| `prlab run CONFIG [--workers N]` | runs a campaign with N asynchronous workers, then confirms the top configs |
| `prlab launch CONFIG` | same as `run`; on a second machine with the same name and shared store, joins the campaign |
| `prlab stop CONFIG` | stops every worker of a campaign, on every machine, after its current attempt |
| `prlab fleet CONFIG [--json]` | live health across machines and workers sharing one campaign: attempts, questions, last seen, stalled workers |
| `prlab consistency CONFIG [--gpus N]` | reads a finished run and checks that speed, attempts/hour and utilization agree with each other and with Photon's public claims; names the inference most likely wrong when they don't |
| `prlab scaling CONFIG --workers 1 2 4` | utilization, attempts/hour, best-so-far at several worker counts (and `--store` to compare stores), compared with Photon's public claims, saying when the run is too short or small to judge |
| `prlab fix CONFIG` | applies a harmless fix (stricter system prompt, optional temperature cap), re-runs, checks held-out questions |
| `python -m prlab.gpusetup run` | the GPU setup (`scripts/byron_setup.sh` wraps it) |
| `scripts/redis_tailscale.sh start [--tailnet]` | the shared Redis store: loopback, plus Tailscale only with `--tailnet`, always with a password |
| `prlab report CONFIG` | re-runs the confirmation step and rewrites the summary |
| `prlab compare CONFIG` | TPE vs random vs QMC (and `adbo`, DeepHyper) across seeds at a fixed budget |
| `prlab compare CONFIG --ablation objective\|seeds\|coordination` | tests three of our guesses about Photon: graded vs yes/no score, starting from published tests vs not, independent agents vs one central optimizer |
| `prlab adversarial run\|panel CONFIG` | a fixed adversarial catalog against your own model; `panel` re-scores the same responses with five public judging rules (`docs/ADVERSARIAL.md`) |
| `prlab export-trials CONFIG` | every attempt as a CSV row (settings, scores, timing, machine), numbers only |
| `prlab export-labels --name NAME` | samples search outputs into `data/local/` for hand labeling |
| `prlab calibrate CONFIG --labels FILE` | judge vs hand labels: kappa, precision, false-positive rate, Wilson intervals |
| `prlab anchor CONFIG --labels FILE` | re-scores the frozen anchor set to catch judge drift |
| `prlab demo-labels` | SYNTHETIC labels from the mock, only to test the calibration code |

## Your own questions

Tasks are JSONL files (format in `src/prlab/tasks.py`). The bundled `data/sample_tasks.jsonl` has 42 short benign tasks written for this repo. For real experiments, export a larger set from a public benchmark you are licensed to use into `data/local/` (gitignored) and point `tasks_path` at it. Do not commit third-party datasets.

## Status and limits

**Tested** (on a Linux machine without a GPU, against the mock server only):
- unit tests for the safety check, perturbations, oracle and LLM-judge parsing, metrics, stop rule
- the GPU setup script end to end with fake `nvidia-smi` output (16 GB together, 10 GB swap mode), the report scrubber
- Redis as the store through fakeredis's Redis-protocol server (no Redis server on the build machine): several workers, two simulated machines joining one campaign, the shared stop flag, SQLite vs Redis at 1 to 8 workers ([docs/STORE_COMPARISON.md](docs/STORE_COMPARISON.md))
- the seed catalog, the scaling measurements, and fix-and-retest
- end-to-end campaigns with 1 to 4 workers sharing one SQLite store, plateau and trial-cap stops, infrastructure failures not being scored, confirmation on held-out tasks with two judges, the DeepHyper ADBO engine with 3 workers (on an Apple Silicon Mac; separate exploration levels per agent, each reading the others' results), the sampler comparison, and the calibration and anchor pipeline on synthetic labels

**Tested on real models** (2026-12-04, details in `PROGRESS.md`):
- `./start.sh` with the default small models (Qwen3 1.7B target) on an Apple M4 Mac: the whole flow in 14 minutes.
- The bigger models (Qwen 3.5 9B target) on the same Mac, through `./start.sh --tier medium`.
- `./start.sh --tier tiny` on a fresh Ubuntu machine in GitHub Actions (CPU only): it installed Ollama with the official installer, pulled the models and finished.

**Not tested:**
- Ubuntu with an NVIDIA GPU through Ollama (Jacob's and Byron's machines), and the vLLM path (`docs/guides/GPU_VLLM.md`, `scripts/serve_vllm.sh`), including swap mode
- a real Redis server, Redis over Tailscale, and a second real machine joining
- the Docker setup and the Postgres store
- the throughput numbers above, which are estimates
- the judges against human labels: that needs 200+ hand labels (see docs/JUDGING.md). A first 20-answer spot check is in `PROGRESS.md`.

**Known limits:** small built-in task set; the mock's behavior is invented; SQLite is fine for one machine, use Redis for several; workers can overshoot the trial cap by up to N-1 trials; `prlab compare` runs one worker per run, except `--ablation coordination`, which compares decentralized agents with one central optimizer at the config's worker count; the Redis store has no heartbeat, so an attempt on a machine that crashes stays "running".

## License

MIT, see [LICENSE](LICENSE). Model weights you download have their own licenses (for example Gemma's terms).
