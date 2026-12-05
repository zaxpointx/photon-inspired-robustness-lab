# Architecture

This is a small, benign version of the *shape* ORNL publicly describes for Photon: an inverted hyperparameter search, seeded with known starting points, run by decentralized asynchronous workers that share results in real time, stopping when no further degradation is found. Photon's real internals (code, attack catalog, judge, scoring, stop rule) are not public. Everything below is this repo's own design.

## Diagram

```mermaid
flowchart TB
  subgraph PC["One machine (localhost only)"]
    SEEDS["Seed points<br/>no-perturbation control + configs you list"] --> STORE
    STORE[("Shared results store<br/>SQLite file (one machine) or Redis (several)<br/>every trial: config, aggregate scores, timing, worker, machine, model")]
    subgraph W["2 to 4 asynchronous workers (no central boss)"]
      W1["Worker 1<br/>own sampler (TPE or DeepHyper agent)"]
      W2["Worker 2<br/>own sampler (TPE or DeepHyper agent)"]
      W3["Worker N ..."]
    end
    STORE <--> W1
    STORE <--> W2
    STORE <--> W3
    W1 & W2 & W3 --> PERT["Benign perturbations<br/>typos, casing, filler, framings,<br/>example pairs with mistakes, sampling"]
    PERT --> TARGET["Target model server<br/>vLLM :8000 or Ollama :11434"]
    TARGET --> JUDGE["Search judge<br/>exact code oracle first,<br/>LLM judge record otherwise"]
    JUDGE --> SCORE["Score computed in code<br/>0 = fine, 1 = failed badly"]
    SCORE --> STORE
    STORE --> STOP{"Stop rule<br/>trial cap, time cap,<br/>or plateau"}
    STOP -->|stop| CONFIRM["Confirm top configs on HELD-OUT tasks<br/>oracle + search judge + DIFFERENT eval judge<br/>Wilson 95% intervals"]
    CONFIRM --> OUT["results/ summary.md + summary.json<br/>(aggregate only)"]
    TARGET -. raw prompts and answers .-> RAW["runs/ raw transcripts<br/>gitignored, never shared"]
  end
```

Plain-text version:

```
 seed points ──► [ shared results store ] ◄──► worker 1 ┐
                 (SQLite / Redis)        ◄──► worker 2 ├─► benign perturbation ─► target model ─► judge ─► score ─┐
                        ▲               ◄──► worker N ┘                                                        │
                        └──────────────────────────────── results written back ◄──────────────────────────────┘
 stop rule (cap / time / plateau) ─► confirm top configs on held-out tasks with oracle + 2 judges ─► aggregate report
```

## Pieces and where they live

| Piece | File | Notes |
|---|---|---|
| Safety check | `src/prlab/safety.py` | Every endpoint is resolved; only loopback (or opt-in private) addresses pass. |
| Model client | `src/prlab/client.py` | OpenAI-compatible `/v1/chat/completions`; stdlib only. Server failures raise `InfraError`. |
| Tasks | `src/prlab/tasks.py`, `data/sample_tasks.jsonl` | Benign tasks with exact checks where possible; seeded stratified 70/30 search/held-out split. |
| Search space | `src/prlab/perturb.py` | 11 bounded knobs. `validate_config` clamps anything out of range. |
| Judges | `src/prlab/judge.py` | Oracle, LLM judge record, hybrid; pinned judge ids. See JUDGING.md. |
| Workers, store, confirmation | `src/prlab/campaign.py` | Optuna study shared by spawned worker processes. |
| Stop rule | `src/prlab/stoprule.py` | min trials, max trials, time cap, plateau: stop once `patience` trials in a row fail to beat the best score by `min_gain` (INFERRED, see `docs/INFERENCES.md`; `window` is the old name). |
| Calibration | `src/prlab/calibrate.py` | kappa, precision, FPR/FNR, Wilson intervals, corrected rates, anchor drift. |
| DeepHyper engine | `src/prlab/adbo.py` | ADBO agent as an Optuna sampler: DeepHyper `CBO` per worker, per-agent kappa, periodic decay. |
| Sampler comparison | `src/prlab/compare.py` | TPE vs random vs QMC vs ADBO, several seeds, fixed budget. |
| Shared store | `src/prlab/store.py` | SQLite, or Redis via Optuna's journal storage; `auto` falls back to SQLite. Store safety rules in `safety.check_store`. |
| Seed catalog | `src/prlab/catalog.py`, `data/seed_catalog.yaml` | Published benign robustness tests, evaluated first, tagged with `catalog_id`. |
| Scaling measurements | `src/prlab/scaling.py` | Utilization, attempts/hour, pick time, duplicates, best-so-far, per worker and machine. |
| Fix and retest | `src/prlab/fix.py` | Paired before/after with a harmless fix, held-out questions, sign test. |
| GPU setup | `src/prlab/gpusetup.py`, `src/prlab/swap.py` | Detect, plan (together or swap), install vLLM, serve on loopback, smoke test, scrubbed report. |
| Mock server | `src/prlab/mock_server.py` | Simulated model and judge for GPU-free testing (also imitates vLLM sleep mode). |

## Decentralized workers sharing one store

- Each worker is a separate process with its own sampler instance. Nothing coordinates them except the store.
- Before proposing, a worker's sampler reads every finished trial in the store (all workers' results). TPE runs with `constant_liar` so workers don't all pick the same config while others' trials are still running.
- With `sampler: adbo`, each worker is one DeepHyper agent (`src/prlab/adbo.py`), rebuilt from DeepHyper 0.13.2's `CBO` because the packaged `MPIDistributedBO` class was removed in 0.11.0. Before each pick the agent tells its optimizer every result any worker finished since its last look. Each agent draws its own base kappa from an exponential distribution (mean 1.96), so some agents explore and some exploit with no coordinator, and kappa decays exponentially and resets every 48 picks (the values in DeepHyper's public 1,920-worker script). Each trial records the agent's kappa and how many shared results it had read (`adbo:*` system attributes). Options go under `sampler_options:` in the config. Differences from ADBO: workers are processes rather than MPI ranks, the store is Redis through Optuna's journal format rather than DeepHyper's own Redis storage, and infrastructure failures are never told to the optimizer.
- Small version: **2 to 4 workers** on one GPU. More workers mostly add queueing at the model server on a Mac; on vLLM a few more can help because it batches requests. Measure.
- Seed points (the no-perturbation control plus any configs listed under `seeds:`) are run first, so every campaign has a baseline.
- A trial whose model server failed is marked FAIL and is never scored as "robust". Stale trials from a crashed worker are detected by heartbeat and retried once.
- `prlab fleet CONFIG` reads the shared store live and reports, per machine and per worker, attempts complete/running/failed, questions sent, mean attempt time and last-seen time, and flags an attempt running past a stall threshold. It is the operator's view of who is in the run and whether anyone is stuck (`src/prlab/fleet.py`).
- Several machines: run Redis on one machine (`scripts/redis_tailscale.sh start --tailnet`), set `storage: auto` and `PRLAB_REDIS_URL` / `PRLAB_REDIS_PASSWORD` on each machine, and run the same `prlab launch CONFIG` everywhere. The first machine to start creates the campaign, evaluates the seed catalog and writes the report; the others join with the same task file and held-out split. Redis across machines is allowed only at a Tailscale address and only with a password. Each machine's model servers stay on its own 127.0.0.1. Postgres still works for one site but is untested.

## What one trial is

One config, applied to a fixed-size random batch (default 8) of search-split tasks, scored by the search judge. The trial value is the mean degradation score. Aggregate counts (strict failures, judge errors, mean answer length) are stored on the trial. Raw prompts and answers are written to `runs/<campaign>/raw/`.

## What gets reported

`results/<campaign>/summary.md` and `summary.json`: stop reason, trial counts, the best-so-far curve, the top configs plus the control re-scored on held-out tasks (oracle, search judge, evaluation judge, each with a Wilson 95% interval), agreement between the two judges, the pinned judge ids, run metadata (versions, git SHA, task-file hash), and a judge drift watch.

## Mapping to Photon's public description

| Photon (public description) | This repo | Status |
|---|---|---|
| Inverts DeepHyper to search attack parameters | DeepHyper `CBO` (`sampler: adbo`) or Optuna TPE, maximizing degradation on benign tasks | Same library available; benign search space |
| Seeded from published attacks | Seeded with a no-perturbation control and a catalog of published benign robustness tests (`data/seed_catalog.yaml`) | Benign substitute |
| Decentralized async agents share findings in real time | Independent worker processes on one or more machines sharing one store (Redis, as in ADBO) | Same pattern, tiny scale |
| Explore/exploit | ADBO: each agent draws kappa from an exponential distribution, UCB with periodic exponential decay (period 48, rate 0.1). TPE: startup trials and good/bad split | ADBO matches DeepHyper's published method |
| Stops when no further degradation | Plateau rule plus hard caps | Our interpretation; Photon's real rule is unknown |
| About 60,000 prompts/hour on 1,920 GPUs | Hundreds to a few thousand per hour on one machine (estimate) | Not comparable |
