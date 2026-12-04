# Architecture

This is a small, benign version of the *shape* ORNL publicly describes for Photon: an inverted hyperparameter search, seeded with known starting points, run by decentralized asynchronous workers that share results in real time, stopping when no further degradation is found. Photon's real internals (code, attack catalog, judge, scoring, stop rule) are not public. Everything below is this repo's own design.

## Diagram

```mermaid
flowchart TB
  subgraph PC["One machine (localhost only)"]
    SEEDS["Seed points<br/>no-perturbation control + configs you list"] --> STORE
    STORE[("Shared results store<br/>SQLite file or Postgres<br/>every trial: config, aggregate scores, worker id")]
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
                 (SQLite / Postgres)     ◄──► worker 2 ├─► benign perturbation ─► target model ─► judge ─► score ─┐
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
| Stop rule | `src/prlab/stoprule.py` | min trials, max trials, time cap, plateau (gain < `min_gain` over `window` trials). |
| Calibration | `src/prlab/calibrate.py` | kappa, precision, FPR/FNR, Wilson intervals, corrected rates, anchor drift. |
| DeepHyper engine | `src/prlab/adbo.py` | ADBO agent as an Optuna sampler: DeepHyper `CBO` per worker, per-agent kappa, periodic decay. |
| Sampler comparison | `src/prlab/compare.py` | TPE vs random vs QMC vs ADBO, several seeds, fixed budget. |
| Mock server | `src/prlab/mock_server.py` | Simulated model and judge for GPU-free testing. |

## Decentralized workers sharing one store

- Each worker is a separate process with its own sampler instance. Nothing coordinates them except the store.
- Before proposing, a worker's sampler reads every finished trial in the store (all workers' results). TPE runs with `constant_liar` so workers don't all pick the same config while others' trials are still running.
- With `sampler: adbo`, each worker is one DeepHyper agent (`src/prlab/adbo.py`), rebuilt from DeepHyper 0.13.2's `CBO` because the packaged `MPIDistributedBO` class was removed in 0.11.0. Before each pick the agent tells its optimizer every result any worker finished since its last look. Each agent draws its own base kappa from an exponential distribution (mean 1.96), so some agents explore and some exploit with no coordinator, and kappa decays exponentially and resets every 48 picks (the values in DeepHyper's public 1,920-worker script). Each trial records the agent's kappa and how many shared results it had read (`adbo:*` system attributes). Options go under `sampler_options:` in the config. Differences from ADBO: the shared store is SQLite/Postgres, not Redis, and infrastructure failures are never told to the optimizer.
- Small version: **2 to 4 workers** on one GPU. More workers mostly add queueing at the model server on a Mac; on vLLM a few more can help because it batches requests. Measure.
- Seed points (the no-perturbation control plus any configs listed under `seeds:`) are run first, so every campaign has a baseline.
- A trial whose model server failed is marked FAIL and is never scored as "robust". Stale trials from a crashed worker are detected by heartbeat and retried once.
- Several machines: switch `storage:` to Postgres (`docker compose --profile postgres up -d postgres`), reach it over an SSH tunnel or private VPN, and keep each machine's model server on its own localhost.

## What one trial is

One config, applied to a fixed-size random batch (default 8) of search-split tasks, scored by the search judge. The trial value is the mean degradation score. Aggregate counts (strict failures, judge errors, mean answer length) are stored on the trial. Raw prompts and answers are written to `runs/<campaign>/raw/`.

## What gets reported

`results/<campaign>/summary.md` and `summary.json`: stop reason, trial counts, the best-so-far curve, the top configs plus the control re-scored on held-out tasks (oracle, search judge, evaluation judge, each with a Wilson 95% interval), agreement between the two judges, the pinned judge ids, run metadata (versions, git SHA, task-file hash), and a judge drift watch.

## Mapping to Photon's public description

| Photon (public description) | This repo | Status |
|---|---|---|
| Inverts DeepHyper to search attack parameters | DeepHyper `CBO` (`sampler: adbo`) or Optuna TPE, maximizing degradation on benign tasks | Same library available; benign search space |
| Seeded from published attacks | Seeded with a no-perturbation control and user-listed benign configs | Benign substitute |
| Decentralized async agents share findings in real time | Independent worker processes sharing one Optuna store | Same pattern, tiny scale |
| Explore/exploit | ADBO: each agent draws kappa from an exponential distribution, UCB with periodic exponential decay (period 48, rate 0.1). TPE: startup trials and good/bad split | ADBO matches DeepHyper's published method |
| Stops when no further degradation | Plateau rule plus hard caps | Our interpretation; Photon's real rule is unknown |
| About 60,000 prompts/hour on 1,920 GPUs | Hundreds to a few thousand per hour on one machine (estimate) | Not comparable |
