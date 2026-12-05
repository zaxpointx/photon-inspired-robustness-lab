# How the lab works, in plain words

## The idea

In March 2026 ORNL described a system called Photon. It takes a tool normally used to tune AI models, DeepHyper, and points it the other way: instead of hunting for the settings that make a model better, it hunts for the inputs that make a model fail. Many workers search at once, share what they find, and stop when they can't find anything worse.

This lab rebuilds that shape at small scale from public information only. One deliberate difference: Photon searches for attacks, and this lab searches only for harmless conditions. Think of a car crash test: Photon tries to break the car on purpose, while this lab checks how it handles potholes, rain and a dirty windshield.

## One attempt, start to finish

Say the search picks this condition: "14% of letters turned into typos, 21 unrelated sentences after the question, and ask for step-by-step reasoning."

1. A worker takes 6 everyday questions, for example "What is 17 × 3?" or "Reply in exactly one word: what color is the sky?"
2. It rewrites each one with that condition: "Whta is 17 x 3? The library on Main Street extended its hours last spring. Many people enjoy walking in the park..."
3. It sends them to the **target**, the small model being tested (Qwen3 1.7B by default).
4. Each answer is graded. If the question has a known right answer or a rule ("one word"), code checks it exactly. Otherwise a **judge**, a second model from a different family (Llama 3.2 3B), grades it 1 to 5 for correctness and for following instructions.
5. The 6 grades become one **score**: how much worse the model did. The worker writes the score into the shared **results store**.

That's one attempt. A quick run does 12, and a full run keeps going until it stops finding worse conditions.

## How the search gets smarter

The first attempts try fairly random conditions. After that, each worker reads every attempt so far, from every worker, and picks a condition likely to score even worse. It's like a group of people searching a field for the deepest hole: they all share one notebook, and nobody gives orders. That "no boss, one shared notebook" design is what DeepHyper's public scaling work describes, and it's why adding workers speeds the search up almost linearly.

Two search engines are built in: Optuna's TPE (the default, light) and DeepHyper's own decentralized Bayesian optimization (`sampler: adbo`, closer to Photon, a bigger install).

## When it stops

Stop rule: if `patience` attempts in a row fail to beat the best score by a meaningful margin, the search is done. A time or attempt cap also stops it. Any worker, or `prlab stop`, can stop every worker on every machine.

## Checking the answer is real

A search that tries many conditions will find some that look bad by luck. So after the search:

- **Held-out questions.** The top conditions are re-run on questions the search never saw. A condition that only hurt the search questions was luck.
- **Three graders.** The code check, the search judge and a third model (Gemma 3 4B) re-grade those answers. When the judges disagree a lot, trust the code check.
- **Confidence ranges.** Every rate comes with a 95% range. With about 12 held-out questions the ranges are wide, so the page tells you that.
- **Health checks.** `prlab consistency` checks that the run's own numbers agree (speed × attempts per hour = how busy the workers were, and so on). It compares them with Photon's public claims and names the guess about Photon most likely to be wrong.

## Then: does a fix help?

A harmless fix gets tried, usually a clearer system prompt ("questions may contain typos and unrelated sentences; ignore the noise"). The same questions and settings run before and after. The page shows how many answers the fix fixed and how many it broke, on search and held-out questions. A fix that breaks plain questions doesn't count.

## The pieces, and where they live

| Piece | What it does | Code |
|---|---|---|
| Launcher | Sets up Python and Ollama, runs everything below, opens the page | `start.sh`, `src/prlab/prototype.py` |
| Search space | The harmless conditions and their limits | `src/prlab/perturb.py` |
| Workers and store | Many workers, one shared results store (SQLite, or Redis across machines) | `src/prlab/campaign.py`, `store.py` |
| Search engines | TPE, or DeepHyper agents | `campaign.py`, `adbo.py` |
| Seed catalog | Published, harmless robustness tests tried first in a full run | `data/seed_catalog.yaml`, `catalog.py` |
| Judge | Code check first, then a model grader with a fixed rubric | `src/prlab/judge.py`, `docs/JUDGING.md` |
| Stop rule | Patience on the best score | `src/prlab/stoprule.py` |
| Checks | Held-out re-test, consistency, scaling | `campaign.py`, `consistency.py`, `scaling.py` |
| Fix and retest | Before and after, on held-out questions | `src/prlab/fix.py` |
| Results page | Numbers only, plain words | `src/prlab/page.py` |
| Safety | Refuses non-local model servers and Ollama cloud models | `src/prlab/safety.py`, `SAFETY.md` |

## What's inferred about Photon

ORNL hasn't published Photon's code, its judge, its attack list or its settings. Every guess the lab makes about them is written down with its evidence, a confidence level and a way to test it, in [INFERENCES.md](INFERENCES.md). [FIDELITY.md](FIDELITY.md) tracks which pieces are built and tested where. The honest summary: the search, shared store, stop rule and scaling measurements follow the public description closely. The judge and the test content are our own, and harmless on purpose.

## Safety, in four lines

- Harmless tests only: no jailbreaks or harmful content anywhere.
- Only models running on your own machine. The lab refuses anything else, including Ollama's cloud models.
- Raw questions and answers stay in `runs/` on your machine. Only numbers go in `results/`.
- Full rules: [SAFETY.md](../SAFETY.md).

## Where to go next

- Run it: [START_HERE.md](../START_HERE.md).
- The NVIDIA and vLLM research path, scaling and two machines: [guides/GPU_VLLM.md](guides/GPU_VLLM.md).
- Architecture diagram: [ARCHITECTURE.md](ARCHITECTURE.md). Judging: [JUDGING.md](JUDGING.md).
