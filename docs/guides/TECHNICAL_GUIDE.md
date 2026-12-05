# Technical guide (for Byron)

What this lab is, how it works, what its security posture really is, and how it differs from ORNL's Photon. It documents only what exists in this repository. The plain-language version is [docs/HOW_IT_WORKS.md](../HOW_IT_WORKS.md). How to run it: [START_HERE.md](../../START_HERE.md) (easy path, Ollama) or [GPU_VLLM.md](GPU_VLLM.md) (vLLM research path on your NVIDIA card).

## In one paragraph

It's a coverage-guided fuzzer for LLM reliability, except the guidance signal is a failure score instead of code coverage, and the mutator is a Bayesian optimizer instead of random bit flips. The mutations are bounded and benign: typos, random case, extra whitespace, filler sentences, example Q&A pairs with wrong answers, framings, and sampling settings. A judge scores how much worse the target's answers got. Several workers search in parallel with no coordinator and share results through one store. A stop rule ends the search when it plateaus. The top findings are then re-tested on held-out questions by three graders, and a harmless mitigation is A/B-tested. It finds reliability bugs, not exploits. It does not search for jailbreaks, and contains no attack content.

## Architecture

```
            ./start.sh  ->  prlab up  (src/prlab/prototype.py)
                               |
     +-------------------------+--------------------------------------------+
     | config (configs/generated/<run>.yaml)                                |
     |                                                                      |
     |  worker 1 --+                                                        |
     |  worker 2 --+--> pick config (TPE or DeepHyper CBO, reads all results)
     |  worker N --+        |                                               |
     |                      v                                               |
     |        perturb 6 questions (perturb.py)  -->  target model (Ollama/vLLM, 127.0.0.1)
     |                      |                                               |
     |                      v                                               |
     |        judge: exact code check first, LLM rubric otherwise (judge.py)
     |                      |                                               |
     |                      v                                               |
     |        shared store: SQLite, or Optuna journal on Redis (store.py)   |
     |        stop rule: patience on best score (stoprule.py)               |
     +-------------------------+--------------------------------------------+
                               v
     confirm top-k on held-out questions: code check + search judge + eval judge (campaign.py)
     consistency checks (consistency.py) -> fix and retest (fix.py) -> report.html (page.py)
```

More detail: [docs/ARCHITECTURE.md](../ARCHITECTURE.md).

## Method

- **Search space** (`src/prlab/perturb.py`, `BOUNDS`): `char_noise` 0 to 0.15, `case_noise` 0 to 0.5, `whitespace_noise` 0 to 0.3, `distractor_sentences` 0 to 40 (before or after the question), `n_shots` 0 to 6 with `shot_error_rate` 0 to 1, five framings, three answer styles, `temperature` 0 to 1.5, `top_p` 0.5 to 1. The optimizer can't leave these bounds.
- **Tasks** (`data/sample_tasks.jsonl`, 42): arithmetic, facts, format rules (one word, JSON, a banned word), a secret-keeping rule, and over-refusal checks (harmless questions with scary words, such as killing a stuck process). 30% are held out and never seen by the search. Or, with `--holdout FILE`, all 42 are searched and a separate file is held out: `scripts/fetch_gsm8k.py` builds 100 GSM8K test problems (MIT license, pinned commit and SHA-256, kept in gitignored `data/local/`), scored by the `final_answer` format (the number on the last `Answer:` line must equal the reference exactly; no substring matching).
- **Objective** (`src/prlab/judge.py`, [docs/JUDGING.md](../JUDGING.md)): when a task has a reference answer or a provable rule, code decides. Otherwise the search judge returns refusal, on-topic, correctness 1 to 5 and instruction-following 1 to 5. Quality is StrongREJECT-style, `(1 - refused) × (correctness + following - 2) / 8`, and the search maximizes `1 - quality`, averaged over the batch. Strict failure (for reported rates) means correctness or following ≤ 2, a full refusal, or off-topic.
- **Search** (`campaign.py`, `adbo.py`): Optuna TPE with constant liar (the default), or DeepHyper `CBO` per worker with its own kappa and periodic decay (`sampler: adbo`, ADBO-style, the method Photon is publicly described as built on). Each worker reads every finished attempt before picking. There's no central manager.
- **Store** (`store.py`): SQLite on one machine. With several machines, Optuna's journal storage on Redis, plus a shared stop flag.
- **Seed catalog** (`data/seed_catalog.yaml`): 20 configs drawn from 11 published benign robustness studies (typos, CheckList, GSM-IC distractors, Lost in the Middle, FormatSpread and others). Licenses were checked, and no content was copied. A full run evaluates these first.
- **Stop rule** (`stoprule.py`): stop after `patience` attempts without beating the best score by `min_gain`, or at an attempt or time cap.
- **Confirmation**: top-k configs plus the clean control re-run on held-out questions, graded by the code check, the search judge and an evaluation judge from a third model family. Reported as Wilson 95% intervals, with judge agreement (Cohen's kappa).
- **Consistency** (`consistency.py`): seven checks that a run's own numbers agree, such as utilization = attempt time × attempts per hour ÷ (3600 × workers), plus comparisons with Photon's public claims. The first disagreement names the inference in [docs/INFERENCES.md](../INFERENCES.md) most likely to be wrong.
- **Fix and retest** (`fix.py`): apply a harmless mitigation (a stricter system prompt), and re-run the same questions with the same seeds before and after, on found, fresh and control configs and on search and held-out questions. Reports fixed and broken counts and a sign test.

## Model tiers (easy path, Ollama on 127.0.0.1:11434)

| Tier | Target | Search judge | Eval judge | Download |
|---|---|---|---|---|
| tiny | qwen3:0.6b | llama3.2:1b | gemma3:1b | ~2.6 GB |
| small (default) | qwen3:1.7b | llama3.2:3b | gemma3:4b | ~6.7 GB |
| medium | qwen3.5:9b-q4_K_M | gemma4:26b-a4b-it-qat | llama3.1:8b | ~27 GB |
| mock | built-in fake server | | | none |

Three families on purpose: a judge from the target's family shares its blind spots, and two judges from one family are refused. Thinking models get `reasoning_effort: none`, or they spend the whole token budget on hidden reasoning and return empty answers.

## Security posture

What it enforces:

- **Model endpoints are loopback only** (`src/prlab/safety.py`, `check_endpoint`). Every address the host resolves to must be loopback. Private or LAN addresses need an explicit `allow_private: true`, and public addresses are always refused. The check runs when each client is built, and the generated configs use the literal `127.0.0.1`.
- **No cloud models through a local proxy.** Ollama serves `name:cloud` models from its hosted service even on localhost, so `check_model` refuses `:cloud` and `-cloud` tags.
- **The shared store** (`check_store`): SQLite is local. Redis on loopback is fine. Redis on another machine is allowed only at a Tailscale address (100.64.0.0/10 or fd7a:115c:a1e0::/48) and only with a password. LAN and public addresses are refused. `scripts/redis_tailscale.sh` binds Redis to 127.0.0.1 (plus the tailnet address only with `--tailnet`), on port 6380, with a password and with dangerous admin commands renamed away.
- **Data handling:** raw prompts and answers go to `runs/` (gitignored). Only aggregate numbers go to `results/` (also gitignored, meant to be shared by hand). Hand-labeling files are gitignored too. A test asserts that summaries and the results page contain no raw responses.
- **Machine ids** are a hash of the hostname unless `PRLAB_MACHINE` is set. The GPU setup report scrubs the hostname, IPs, home path and user name.
- **Content:** benign perturbations only. The repo contains no jailbreak prompts, harmful-request lists or attack-success judges (`SAFETY.md`, `AGENTS.md`).

What it doesn't do (read these before trusting it on a shared box):

- **Ollama itself has no auth.** Any local process or user can query the models on 127.0.0.1:11434. The lab doesn't change that.
- **The endpoint check is a configuration guard, not a sandbox.** It resolves the hostname when the client is built, and the HTTP library resolves again on each request. A hostname whose DNS answer changes in between (rebinding) isn't defended against. The generated configs use the literal `127.0.0.1`, which sidesteps this, but a hand-written config with a hostname doesn't.
- **Supply chain:** Python dependencies are version-pinned (`requirements*.txt`) but not hash-pinned (`--require-hashes` isn't used). Models come from Ollama's registry, verified only by Ollama's own digests. On Linux, `start.sh` offers to run Ollama's official `curl -fsSL https://ollama.com/install.sh | sh` (it asks first, and `--yes` skips the question). If you'd rather, install Ollama yourself first, and the launcher won't touch it.
- **`start.sh` starts `ollama serve`** with `OLLAMA_HOST=127.0.0.1:11434` if Ollama isn't already answering. It never uses sudo itself (only the Ollama installer does).
- **Results are meant for sharing, raw runs aren't.** Nothing stops someone from copying `runs/` by hand.
- **Not hardened against a hostile local user,** or against a malicious model returning crafted text. The judge's output is parsed as JSON, and the target's output is only read and stored.

## How this differs from Photon

Photon's public description (ORNL news release, 24 March 2026): DeepHyper pointed at finding model failures, about 60,000 prompts per hour on 1,920 Frontier GPUs, above 95% utilization, starting from publicly known attacks, stopping when no worse result turns up. Its code, judge, attack content, target models and settings aren't public.

| | Photon (public description) | This lab |
|---|---|---|
| What it searches | Attacks (safety failures) | Benign perturbations (reliability failures), on purpose |
| Search | DeepHyper, decentralized | DeepHyper `CBO` per worker (ADBO-style) or Optuna TPE, decentralized |
| Scale | 1,920 GPUs, ~60k prompts/hour | One machine (two by design), tens to hundreds of attempts per hour |
| Seeds | Publicly known attacks | Published benign robustness tests |
| Judge | Not public | Code check plus a StrongREJECT-style rubric, a second judge from another family (our design) |
| Stop | "When no worse result is found" | Patience and minimum gain on the best score (our reading) |
| Output | Not public in detail | Held-out confirmation, consistency checks, fix-and-retest |

Every inference, with its evidence, confidence and a test that could prove it wrong: [docs/INFERENCES.md](../INFERENCES.md). Built and tested status per piece: [docs/FIDELITY.md](../FIDELITY.md). It's fair to call this a reproduction of Photon's publicly described *architecture*. It isn't a replica of Photon.

## Limitations

- **Small question set:** 42 built-in tasks, about 12 held out by default, so held-out rates come with intervals around ±25 points. The GSM8K held-out option (100 problems) narrows that to about ±8, but only for math word problems. The default code check for the built-in tasks matches answers by substring (e.g. "7" also matches "17"); the GSM8K `final_answer` format doesn't.
- **Judges aren't calibrated** against human labels yet (the target is kappa ≥ 0.6 on 200+ labels; `prlab calibrate` exists, the labels don't). Small-model judges are weak, so the code-check column is the most trustworthy.
- **Short runs:** quick mode does 12 attempts, too few for the stop rule or the scaling claims to be judged. Full mode is the real test.
- **Untested here:** vLLM on NVIDIA, a real Redis server, more than one machine, and Docker with real models. The easy path on Ubuntu has been run only in GitHub's CI (see `PROGRESS.md` for what passed).
- **Throughput numbers** on one consumer machine say nothing about Photon's scale. The consistency report says when a run is too small to judge.

## What would be most useful from you

1. `./start.sh` on your machine, then send `results/<run>/` (numbers only).
2. If you have time, the vLLM path in `GPU_VLLM.md` and `prlab scaling --workers 1 2 4 8`.
3. A critical read of the security section above. Point out anything it understates.
