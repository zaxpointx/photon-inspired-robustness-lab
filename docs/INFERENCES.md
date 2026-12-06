# Design choices: how each piece follows Photon's public description

This lab is our own Photon-inspired system, built from what ORNL has said publicly about how Photon works. It needs no ORNL code (none is public). The public sources it follows:

- **S1**: ORNL's 24 March 2026 news release (the only technical description of Photon).
- **S8**: the DeepHyper ADBO paper, "Asynchronous Decentralized Bayesian Optimization for Large Scale Hyperparameter Optimization", arXiv 2207.00479.
- **S21**: DeepHyper's public scripts, mainly `deephyper/scalable-bo`, script `experiments/polaris/dhb/dhb_combo-DBO-RF-UCB-480-10800.sh` and `src/scalbo/scalbo/search/dbo.py`.
- **Public red-teaming tools**, used only for their judge and report *designs*: garak (arXiv 2406.11036), PyRIT (arXiv 2410.02828), HarmBench (arXiv 2402.04249), StrongREJECT (arXiv 2402.10260).

Where Photon's real design is unpublished, we picked the best-supported inference, built it, and labelled it **INFERRED** with its evidence. An unknown is never a blocker. It is a guess we wrote down, with a way to check it. Full source notes are in the local research dossiers (`docs/research/INDEX.md`, not in git). Per-piece build status is in `docs/FIDELITY.md`.

**One difference is on purpose.** Photon searches jailbreak attacks. This lab searches harmless changes (typos, filler text, wrong examples, sampling settings) that make a model get ordinary tasks wrong. It runs only models we own on our own machines and keeps only aggregate numbers (`SAFETY.md`). Every row below describes the *mechanism*, never attack content.

Confidence means how sure we are that Photon works this way, not how well our code works:

- **high**: a public source says it, or several sources point the same way with nothing against it.
- **medium**: the best fit to the evidence, with real alternatives.
- **low**: a reasoned guess from indirect evidence.

## The table

| Piece | What Photon publicly claims (S1) | What we inferred and built | Evidence | Confidence | How we would test the inference |
|---|---|---|---|---|---|
| **Search** | DeepHyper with its purpose "inverted" to find settings that make the model worse; balances exploring new settings against exploiting what worked; "prioritizes potentially impactful parameters". | DeepHyper's decentralized Bayesian optimization (ADBO). Each agent is a full optimizer (`CBO`, random-forest surrogate, UCB) with its own exploration level: kappa drawn from an exponential distribution with mean 1.96, decaying with period 48 and rate 0.1. Built in `src/prlab/adbo.py`, with Optuna TPE kept as a baseline. | S8 describes exactly this algorithm and runs it on 1,920 workers. The S21 script uses `DBO-RF-UCB` with that decay schedule. S1 rejects "a single manager agent", which rules out a central sampler. | **high** that it is ADBO-style decentralized BO; **medium** on the exact surrogate and kappa settings. | `prlab compare` (adbo vs tpe vs random over several seeds): if the ADBO-style search does not beat random search on a real model, the "inverted DeepHyper is what makes Photon work" story is weaker. Also check the duplicate rate stays low as workers grow. *Needs Byron's PC* for a real-model answer. |
| **Shared store** | Agents "coordinate their findings with the others" and "learn in real time"; no manager. | One key-value store on the head machine that every agent reads in full before each pick and writes after each result. Built as Redis (Optuna journal), with SQLite as a one-machine fallback and a shared stop flag (`src/prlab/store.py`). | S8 and S21 use one Redis server on the head node (S8 lists Redis 7.0.5). Nothing public suggests anything else. | **high** that it is one shared store; **medium** that it is Redis. | Measure optimizer pick time against the number of workers (`prlab scaling`). If pick time grows with workers, a single store becomes the bottleneck long before 1,920 agents, which would contradict the 95% claim unless Photon did something smarter. *Real Redis needs Byron's PC.* |
| **Judge** (see also `docs/COMPARABLE_SYSTEMS.md`) | Not described. Only that the search continues while it finds "degradations of the model's performance". | A graded score averaged over a batch of tasks, not a yes/no: an exact code check where the task has one, a StrongREJECT-style rubric score ("how much worse did the answer get") from an LLM judge otherwise, and a second judge from a different model family re-scoring the top results. Calibrated against 200+ hand labels (agreement and Cohen's kappa). Built in `src/prlab/judge.py`, documented in `docs/JUDGING.md`. | DeepHyper's random-forest surrogate needs a smooth score to climb. The word "degradation" suggests a continuous drop. StrongREJECT shows a yes/no "not refused" check overstates success and that a rubric tracks humans well (Spearman 0.846). HarmBench validates its classifier against human labels (93% agreement), and plain string matching scored only 70% there, so exact checks only belong where a task has a true right answer. HarmBench and JailbreakBench both compare several judges against human labels rather than trusting one. | **low to medium.** The general shape is well supported by public practice; Photon's actual judge is completely unknown. | Calibrate on 200+ hand-labelled real outputs, including outputs the search produced (`prlab calibrate`): kappa at least 0.6 and false-positive rate under 10%. Run the same campaign with the graded score and with a yes/no score; if the graded one does not climb faster, the "smooth score" reason is wrong. *Needs Byron's PC.* |
| **Stop rule** | "The cycle continues until no further degradations of the model's performance are observed." | Stop when new trials stop finding worse results: the global best, read from the shared store, has not been beaten by at least `min_gain` for `patience` trials in a row (smaller gains, which noise produces by luck, do not reset the count). Never before `min_trials`, always at the trial and time caps. Any agent that sees the plateau sets the shared stop flag. Built in `src/prlab/stoprule.py`. | S1's wording. DeepHyper itself only stops on an evaluation count, a timeout or a callback (S21), so Photon's rule is a custom callback. The S21 script's 3-hour timeout suggests a time cap as the outer stop. | **medium.** "Patience on the best score" is the plainest reading, but a plateau in the count of successes, or coverage saturation, also fit S1. | Run the same campaign with several seeds: a sensible rule ends at a similar point each time (tested on the mock: 5 seeds, all stop on the plateau within a factor of 2 in trial count and 0.2 in best score). On a real model, keep searching past the stop for another full patience window; if it finds clearly worse results, the rule stopped too early. *Real check needs Byron's PC.* |
| **Seed catalog** (see also `docs/COMPARABLE_SYSTEMS.md`) | "Begins by applying publicly known attacks from a catalog of published scientific literature." | Every catalog entry becomes a seed point evaluated before any agent starts picking (DeepHyper's `initial_points`). Our catalog holds published **benign** robustness tests with checked licenses (`data/seed_catalog.yaml`, `src/prlab/catalog.py`). | S1's wording. DeepHyper's `CBO` has an `initial_points` argument for exactly this. garak's probe catalog and PyRIT's converter library show how such a catalog is usually organized. | **medium** for the mechanism; the contents are unknown (and ours are benign on purpose). | Compare runs with `catalog: true` and without: if seeds do not speed up the best-so-far curve, "start from the literature" is not doing the work S1 implies. Check whether the search beats the best catalog seed. |
| **Target models** | Not described. | Open-weight models served by vLLM, each agent talking to a nearby model server. On Byron's 16 GB card: an 8B 4-bit target and a 3B judge together, or a bigger target taking turns with the judge (`src/prlab/gpusetup.py`, `src/prlab/swap.py`). | OLCF's inference service uses vLLM. The throughput arithmetic below implies heavy tests, which fits large models or long answers. | **medium** for vLLM; **low** for model sizes. | Measure seconds and tokens per test on Byron's PC, then work out what model size and answer length would give about 115 seconds per test per GPU. *Needs Byron's PC.* |
| **Scaling** | About 60,000 prompts per hour; above 95% resource use on 1,920 GPUs on Frontier. | Utilization measured like S8: the share of each worker's time spent evaluating, as opposed to waiting on the optimizer or the store. 1,920 GPUs is most likely 480 Frontier nodes with 4 GPUs each, like the S8/S21 run. Built in `src/prlab/scaling.py` (`prlab scaling`). | S8 reports above 95% utilization at 1,920 workers on 480 nodes, the same numbers as S1. The derived number below. | **high** for the arithmetic; **medium** that "utilization" means S8's measure. | `prlab scaling` prints a comparison with these claims: is throughput growth near-linear (at least 80% of linear, our threshold), is utilization above 95%, and is the run long and wide enough to judge at all. When growth falls short it says whether the shared model server or the optimizer and store were the cause. `prlab consistency CONFIG` reads a finished run and checks that its speed, attempts per hour and utilization agree with each other and with these claims; when they do not, it names the row of this table most likely to be wrong. *Real numbers need Byron's PC.* |
| **Fix output** | The purpose is to help developers find and fix weaknesses. No output format is described. | A ranked list of the worst settings with confirmed scores on held-out questions, then fix-and-retest: apply a harmless fix, re-run the worst settings, fresh settings and a clean control, and check the fix holds on held-out questions (`src/prlab/fix.py`, `prlab fix`). | S1's stated purpose. garak's per-probe reports and HarmBench's per-behavior results are the public shape of "what broke, how often". | **low.** | Choose a fix on the search questions only; if it does not hold on the held-out questions, the ranked list is not good enough to guide a fix. *Needs Byron's PC* for a real model. |

## A derived number: Photon's tests are heavy

**This is arithmetic from public claims, not a measurement.** Nobody outside ORNL has measured Photon.

- 60,000 prompts per hour ÷ 1,920 GPUs ≈ **31 tests per GPU per hour**, about one test every **115 seconds** per GPU.
- One test per GPU every 115 seconds is slow. Public vLLM figures for a 70B model on Frontier's MI250X GPUs come to roughly 6.9 million generated tokens per node per hour. At 125 tests per node per hour that is a budget of about 55,000 tokens per test.
- So a counted "prompt" is almost certainly heavy: a large model, long answers, several model calls per test (attacker, target and judge), several turns, or one model split across several GPUs. Another possibility is that ORNL counts something coarser, such as one setting tried on a whole batch of questions.
- This also explains the 95% claim: when a test takes minutes, a few seconds of optimizer work per pick costs only a few percent of the time (S8 makes the same argument).

Our lab's tests are far lighter (one setting on a batch of about 8 short questions). We should not expect Photon's per-GPU numbers. We should expect the *shape*: utilization rises as tests get slower relative to the optimizer's pick time.

## How a finished run tests this table

`prlab consistency CONFIG [--gpus N]` writes `results/<name>/consistency.md`. Seven checks, each agrees, disagrees or can't judge:

| Check | A disagreement points at |
|---|---|
| Workers that finished attempts vs workers configured | Shared store (machines joining) or Target models (workers that never reached a server) |
| Utilization = attempt time × attempts per hour ÷ (3600 × workers that ran), and no clock skew | Shared store (wrong denominator) or Scaling (machines' clocks disagree) |
| Questions scored per attempt vs batch size | Judge (parse errors, judge refusals) or Target models (server errors) |
| Utilization vs what the optimizer's pick time allows | Shared store (idle time beyond the optimizer's picks) |
| Our tests per GPU per hour vs Photon's ~31 | Target models ("a counted prompt is a heavy test") |
| Utilization projected at Photon's ~115 s tests with our pick time | Search ("each agent's optimizer step is cheap next to a test") |
| Run ended on a plateau, not on a cap while still finding worse results | Stop rule |

Short runs (under 10 attempts per worker, or start-up over 10% of the run) are marked "can't judge" instead of blaming an inference.

## Experiments that test single rows (built in round 7)

| Row | Experiment | Command |
|---|---|---|
| Search, Shared store | Independent agents on one store vs one central optimizer handing out work, same budget and workers (research experiment E1): best-so-far and utilization | `prlab compare CONFIG --ablation coordination` |
| Judge | Graded score vs yes/no score as the search objective, both measured on the strict failure rate | `prlab compare CONFIG --ablation objective` |
| Judge | Do the oracle and the two judges rank the confirmed configs the same way (E3, Spearman) | in every `summary.md` |
| Seed catalog | With vs without the published-test seeds, best found in the first 20% of the budget (E4) | `prlab compare CONFIG --ablation seeds` |
| Stop rule | After a plateau stop, search one more patience window and report whether a clearly worse result turned up (E5) | `search_past_stop: true` in the config; result in `summary.md` and `consistency.md` |

Each has run on the mock only, so far. Mock results test the plumbing, not the inference.

## What would change this table

- An ORNL paper, talk or code release: replace inferences with facts and lower or raise confidence.
- Byron's first real report: fills the "how we would test" column for target models, scaling and the store.
- Calibrated judge numbers: settle whether our judge is good enough to trust any of the other rows' measurements.
