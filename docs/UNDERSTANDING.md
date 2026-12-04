# How Photon works, and how this lab follows it

Plain-words notes from the finished research in `docs/research/` and `~/Documents/Photon-Project-Folder/02-Research-Markdown/`. Nothing here is new research. This lab is a small, benign-only, local-only study of Photon's publicly described design. It is not Photon and not a replica: no Photon code is public, and the parts that matter most for its results (what it attacks with, how it scores, which models) are not public either.

Every inference, with its evidence, confidence and a way to test it, is in `docs/INFERENCES.md`.

Tags: **KNOWN** means a public source says it. **INFERRED** means it is our best reading of public sources and could be wrong. **UNKNOWN** means nobody outside ORNL can say.

## What Photon is, in one paragraph

Photon comes from ORNL's Center for AI Security Research. ORNL took DeepHyper, a tool built to find the *best* settings for a neural network, and "inverted its purpose" so it hunts for the settings that make a model behave *worst* (KNOWN). It starts from known methods in a catalog of published papers (KNOWN), then keeps trying nearby and new settings, balancing "exploit what worked" against "explore something new" (KNOWN). Many search agents run at once with no manager; each one shares what it finds with the others in real time (KNOWN). It stops when the model stops getting worse (KNOWN as a phrase, rule UNKNOWN). ORNL says it runs about 60,000 prompts an hour with above 95% resource use on 1,920 GPUs on Frontier (KNOWN as claims). The stated purpose is to help developers find and fix the weakness (KNOWN).

A concrete picture: think of 1,920 people searching a huge dark field for the lowest point. Nobody gives orders. Each person writes every spot they test, and its height, on one shared whiteboard. Before each new step they read the whole board, so when one person finds a dip, everyone else starts checking around it, while some people stay curious and keep wandering. That whiteboard is the shared store, the people are DeepHyper agents, and "lowest point" is "worst model behavior".

## The pieces

### 1. The search method
- KNOWN: built on DeepHyper, inverted to maximize degradation; explore/exploit balance; "prioritizes potentially impactful parameters".
- INFERRED: this is DeepHyper's decentralized Bayesian optimization (ADBO). Each agent is a full optimizer (`CBO`) with its own surrogate model and its own exploration level (kappa drawn from an exponential distribution, mean 1.96), and kappa decays and resets periodically (period 48, rate 0.1 in DeepHyper's public 1,920-worker script). The surrogate is probably a random forest or extra-trees model.
- UNKNOWN: the real search space and Photon's real settings.
- Here: `src/prlab/adbo.py`. Each worker is its own DeepHyper `CBO` agent with its own kappa and the same decay schedule, reading everyone's results from the shared store before every pick. DeepHyper 0.13.2 no longer ships the decentralized class (`MPIDistributedBO`, removed in 0.11), so it is rebuilt from `CBO` plus shared storage. Optuna TPE is kept as a second engine and a baseline.

### 2. The shared store
- KNOWN: agents "coordinate their findings with the others" and "learn in real time".
- INFERRED: a Redis server on the head node, as in ADBO's paper and the public 1,920-worker script.
- Here: Redis is the shared store when `storage: redis://...` (Optuna journal on Redis). SQLite stays the fallback for one machine. Every attempt records which machine (a label you choose, or a hash of the hostname, never the raw name) and which model and judge ran it. A second machine (Cayden's Mac) joins over Tailscale only, with a password. See `src/prlab/store.py`, and `docs/STORE_COMPARISON.md` for SQLite vs Redis measured on the mock.

### 3. Worker scaling
- KNOWN as a claim: 1,920 GPUs, above 95% resource use, "still downtime when resources are waiting for what to do next".
- INFERRED: utilization is measured like ADBO's paper: the share of each worker's time spent evaluating rather than idle. 1,920 GPUs most likely means 480 Frontier nodes with 4 GPUs each.
- Here: workers are processes; one launcher starts them on one PC or several (`prlab launch`). We measure utilization, attempts per hour and the best-so-far curve the same way ADBO's paper does (`src/prlab/scaling.py`, `prlab scaling`). We cannot test thousands of workers; one GPU is bottlenecked by the model server, not by a manager.

### 4. The judge (how "worse" is scored)
- UNKNOWN: Photon's objective and judge are not public.
- INFERRED (low to medium confidence) from the public designs of StrongREJECT and HarmBench: a graded score, not a yes/no, with exact checks where possible and a second judge.
- Here: an exact code check (oracle) where it is certain, a StrongREJECT-style rubric score for how much worse the answer got, a second judge from a different model family re-scoring the top results, calibration against 200+ human labels, and a drift watch. Details: `docs/JUDGING.md`.

### 5. The stop rule
- KNOWN: "continues until no further degradations ... are observed".
- UNKNOWN: the exact rule. DeepHyper itself only stops on a count, a time limit or a callback, so Photon's rule is custom.
- Here (INFERRED): a patience rule. Stop once `patience` attempts in a row fail to beat the best score by at least `min_gain`; smaller gains, which a noisy score produces by luck, do not reset the count. Plus trial and time caps, shared across workers through the store. A test checks that different seeds stop at a similar point on the mock. `src/prlab/stoprule.py`.

### 6. The catalog of published methods
- KNOWN: it "begins by applying publicly known attacks from a catalog of published scientific literature".
- INFERRED: catalog entries become the first points every agent evaluates (DeepHyper `initial_points`), possibly split across agents.
- UNKNOWN: what is in it.
- Here: **benign by design.** The catalog holds published *robustness* tests (typos, casing, distractor text, few-shot mistakes, sampling settings) from papers and datasets with clear licenses. Each entry becomes a seed config evaluated first. No jailbreak methods. Sources are linked, never copied, and datasets with harmful content are skipped even when their license allows use. `data/seed_catalog.yaml`, `src/prlab/catalog.py`.

### 7. The target models
- UNKNOWN: which models Photon tests.
- INFERRED: served with vLLM (OLCF's inference service uses vLLM), each agent talking to a nearby server.
- Here: open-weight models we run ourselves, served by vLLM on Byron's PC on loopback only, picked to fit a 16 GB card: both 4-bit models at once by default, or a bigger target that takes turns with the judge (vLLM sleep mode). `src/prlab/gpusetup.py`, `src/prlab/swap.py`. Model servers stay local on each machine; only the result store is shared.

### 8. Metrics and output
- KNOWN: 60,000 prompts an hour, above 95% use, and the goal of helping developers fix the model.
- INFERRED: a Photon "prompt" is a heavy unit (about one every 115 seconds per GPU), and output is ranked configurations plus their scores.
- Here: utilization, attempts per hour and best-so-far, a held-out confirmation of the top configs, and a fix-and-retest loop: apply a harmless fix (a stricter system prompt), re-run the worst configs, and check on held-out questions and on fresh configs that the fix generalizes, with the clean control watched for side effects (`prlab fix`).

## The one deliberate difference

Photon searches attack settings to break safety behavior. This lab searches harmless changes (typos, filler, framings, wrong examples, sampling) to make a model get ordinary questions wrong, break harmless format rules, or refuse harmless requests. Same loop, benign content. See `SAFETY.md`.

## What stays unknown, and we say so

- Photon's attack catalog, search space, objective, judge, target models and stop constants.
- Whether "60,000 prompts" counts single generations or whole batches.
- How ORNL measured "above 95% utilization", and whether "GPU" means a card or half a card (GCD).
- Whether Photon used DeepHyper's packaged decentralized class or its own code.
- How results flow back to model developers.

Where the lab fills a gap, the choice is ours and written in `PROGRESS.md` under decisions.

## What is missing here

- No run on a real GPU yet. Everything is tested on the mock server and with fake `nvidia-smi` output. The mock's numbers mean nothing about a real model.
- No test above a handful of workers, so nothing here says anything about Photon's 1,920-GPU scaling.
- Redis has been tested with fakeredis's Redis-protocol server on the Mac (no Redis server installed); a real Redis server, and the Mac joining over Tailscale, are untested.
- Swap mode has only been tested against the mock's imitation of vLLM sleep mode.
- The judge has not been calibrated on real model outputs.

The per-piece status table is `docs/FIDELITY.md`; the inferences behind it are in `docs/INFERENCES.md`.
