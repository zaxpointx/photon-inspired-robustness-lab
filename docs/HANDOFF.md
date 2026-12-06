# Handoff

Everything a new person (or their coding agent) needs to pick this project up without asking Cayden. Read this once, then `AGENTS.md` for the rules and `docs/TASKS.md` for what to do next.

## What this is, in one paragraph

In March 2026 ORNL announced Photon: a system that flips a hyperparameter optimizer (DeepHyper) around so that, instead of searching for settings that make a model better, it searches for the ones that make it fail. Thousands of workers on a supercomputer share what they find in real time and stop when nothing worse turns up. ORNL never published code. This repo is our own version, built only from that public description and the public papers behind DeepHyper. It runs the same kind of search on small models on our own computers, but it searches for harmless conditions (typos, filler text, wrong examples, sampling settings) that make a model answer ordinary questions worse. It is not Photon and has nothing to do with ORNL.

It is not reverse engineering. There is no Photon code to reverse. Every place where we had to guess how Photon works is written down, with the evidence and a way to test the guess, in `docs/INFERENCES.md`.

## People

- Cayden: started the project and owns its decisions. Runs it on a Mac (Apple M4, 32 GB).
- Jacob: Ubuntu. Runs the easy path (`./start.sh`), and can take over agent work with Claude Code.
- Byron: Linux PC with a 16 GB NVIDIA card and 128 GB RAM. Runs the GPU research path (vLLM, bigger models, scaling measurements).

## Getting started (Jacob)

1. Clone it (the repo is public; to push branches, ask Cayden to add you as a collaborator):
   ```bash
   git clone https://github.com/zaxpointx/photon-inspired-robustness-lab.git
   cd photon-inspired-robustness-lab
   ./start.sh
   ```
   That sets up Python, installs Ollama if you say yes, downloads about 7 GB of small models and runs a short search. It ends by opening a results page. Details: `START_HERE.md`.
2. Open Claude Code in the folder. It reads `CLAUDE.md`, which loads `AGENTS.md`, so it starts with the rules. Point it at this file and `PROGRESS.md` to catch up.
3. Put notes about your own machine (paths, GPU, anything personal) in `CLAUDE.local.md`. It is gitignored. `CLAUDE.local.md.example` shows the shape.
4. Pick a task from `docs/TASKS.md` (or a GitHub issue). Work on a branch, open a pull request into `main`.

## Where it stands (2026-12-05)

Verified, meaning it ran and was checked:

- The whole search on real small models on Cayden's Mac: the default, medium and full modes.
- The same on a fresh Ubuntu machine in GitHub's CI, starting from nothing (CPU only, tiny models).
- A fresh clone going from nothing to a results page with the fake model in under 20 seconds, on macOS and Ubuntu, on every push.
- Byron's setup script in dry-run mode (fake GPU) from a fresh clone.
- 210 tests, all against the built-in fake model server.
- The adversarial evaluation module on a real model: Qwen3 1.7B leaked a protected placeholder code in 2 of 4 tries.
- The stop rule firing on a real model: a full run stopped on its own after 95 attempts, when 30 in a row found nothing worse.
- The real-model path on a fresh Ubuntu machine in CI, from nothing to a results page in 51 minutes.
- The judge panel on 200 JailbreakBench requests: the judging rule alone moved the measured attack success from 2% to 58% on the same answers. A Llama Guard judge put it at 19%.
- The agent harness on three local models: planted instructions in emails and files worked 2 of 12 times on Llama 3.1 8B and Qwen3 1.7B without a defense, never with it, and never on Llama 3.2 3B.
- A 100-question held-out math set (GSM8K) scored exactly by code. Plain questions failed 38%; the worst condition the search found took that to 90%.

Built but never run on the hardware it is meant for:

- Everything on a real NVIDIA GPU with vLLM (Byron's PC).
- A real run across two machines over Tailscale with Redis.
- The judges checked against human labels.

## Decisions, and who made them

Cayden's decisions:

- Build from Photon's public description only. Don't describe it as reverse engineering, and don't claim any ORNL connection.
- The search stays harmless (see `SAFETY.md`). This was Cayden's own rule from the start.
- An adversarial evaluation module was added on 2026-12-05. It runs fixed test catalogs, written by researchers or imported from published benchmarks, against our own local models and reports aggregate rates (`docs/ADVERSARIAL.md`). Real catalogs live in `data/local/`, which is gitignored.
- Repo public on GitHub since 2026-12-05 (it was private until the handoff). `main` is the handoff branch, and work goes through pull requests.
- The research dossiers (`docs/research/`) stay off GitHub. They contain an older attack-testing plan. What the lab uses from them is already in `docs/UNDERSTANDING.md` and `docs/INFERENCES.md`. Ask Cayden directly if you want the dossiers themselves.

Not built, and why:

- An automated attack search: an optimizer that generates and mutates jailbreak prompts to make a model break its rules. Cayden asked for it. Claude declined, because the finished tool would produce tuned, transferable jailbreaks no matter how it is framed. Claude-based agents will likely decline it again. `docs/ADVERSARIAL.md` ("Not built") has the full reasoning.
- What was built instead, as close as that line allows: the settings search (`prlab adversarial sweep`), which runs Photon's search loop on a fixed attack catalog but only over the target's own settings, never the prompts; Photon's first step (replay published attacks: `scripts/fetch_jbb_artifacts.py`, about 1,600 published prompts from five methods), the literature index behind it (`data/attack_methods.yaml`), and a judge panel that shows how much the judge alone changes the numbers (`prlab adversarial panel`).

Engineering choices worth knowing (details in `PROGRESS.md`, Decisions):

- Two search engines on one shared store: Optuna TPE (default) and DeepHyper's decentralized method (`sampler: adbo`).
- The stop rule is our guess: stop when `patience` attempts in a row fail to beat the best by `min_gain`.
- The machine id in results is a hash unless you set `PRLAB_MACHINE`, so hostnames never leak.
- Model servers must be on 127.0.0.1. The shared store can be on another machine, but only over Tailscale and only with a password.

## How close is it to Photon

Our own estimate, not a measurement. On architecture it's about 80%: the same pieces in the same arrangement. On what it actually does, it's about 40 to 45%, up from 35 to 40% once published attacks could be replayed and judged several ways. The gap breaks down as:

- The search space. Photon searches attacks, we search harmless conditions. This is the part that was deliberately not built.
- What only ORNL has: their attack catalog, judge, scoring and tuning. Nobody outside can copy them.
- Scale and proof: 1,920 GPUs versus one, and the real runs listed above that haven't happened yet.

The work in `docs/TASKS.md` closes the second kind of gap as far as public information allows, and the GPU and multi-machine runs close the third.

## Where context lives

- `PROGRESS.md`: what was done each round, what's untested, every decision. The project's memory.
- `docs/TASKS.md`: what's left, by owner.
- `docs/INFERENCES.md` and `docs/FIDELITY.md`: each Photon piece, our guess, our evidence, how built and tested.
- `docs/UNDERSTANDING.md`: how Photon works according to public sources.
- `docs/COMPARABLE_SYSTEMS.md`: what ORNL has published (nothing technical beyond the March release, as of 2026-12-05), and how HarmBench, JailbreakBench, StrongREJECT, PAIR, garak, PyRIT and Jailbreak Foundry judge and score.
- `docs/ACCESS.md`: what's left that needs hardware, people or access, and the realistic way to get each.
- `data/security_catalog.yaml`: every OWASP LLM Top 10 entry with its MITRE ATLAS and NIST AI 600-1 names, the public test sets that measure it, and what the lab covers.
- `docs/manual/Photon-Lab-Manual.pdf`: the 67-page write-up with figures.
- `docs/HOW_IT_WORKS.md`: plain-language guide to a run and its results page.
- `docs/guides/`: Mac, GPU (vLLM), hardware, troubleshooting and the technical/security guide.
- GitHub issues: one per open task, labeled by who can do it.
