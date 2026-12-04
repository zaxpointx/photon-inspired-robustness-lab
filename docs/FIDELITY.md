# Fidelity: Photon's public pieces vs this lab

One row per publicly described piece of Photon. "Public" says how much of the piece ORNL has made public; the rest is our choice. No percentage is given on purpose: the unknown parts are the ones that decide Photon's results. Mock = the built-in fake model server. Real GPU = Byron's PC (not run yet).

| Piece | Public vs unknown | Built here | Tested on mock | Tested on real GPU |
|---|---|---|---|---|
| Search method | KNOWN: inverted DeepHyper, explore/exploit. INFERRED: ADBO (per-agent CBO, kappa ~ Exp(1.96), decay period 48, rate 0.1). UNKNOWN: real settings | Yes: DeepHyper `CBO` per worker (`adbo.py`), plus Optuna TPE as baseline | Yes (3 workers) | No |
| Shared store | KNOWN: agents share findings in real time. INFERRED: Redis | Redis (Optuna journal) with SQLite fallback; Tailscale-only with password for a second machine; shared stop flag (`store.py`) | Yes, with fakeredis's Redis-protocol server: 3 workers, two "machines" joining one campaign, SQLite vs Redis at 1 to 8 workers | No (no real Redis server yet) |
| Worker scaling | KNOWN claim: 1,920 GPUs, >95% use. UNKNOWN: how measured | Workers as processes; one launcher (`prlab launch`) for one PC or several; records machine and model per attempt | 1 to 8 workers, two simulated machines | No |
| Judge / objective | UNKNOWN | Oracle first, LLM judge record, separate eval judge, calibration, drift watch | Yes (mock judges) | No |
| Stop rule | KNOWN: "until no further degradation". UNKNOWN: the rule | Patience on best score plus trial and time caps | Yes | No |
| Seed catalog | KNOWN: starts from published methods. UNKNOWN: contents | 11 published benign robustness tests, 20 seed configs, licenses checked, evaluated first (`seed_catalog.yaml`, `catalog.py`) | Yes | No |
| Target models | UNKNOWN. INFERRED: served by vLLM | vLLM on loopback; on 16 GB both 4-bit models together, or swap mode (vLLM sleep) for a bigger target (`gpusetup.py`, `swap.py`) | Full dry run with fake `nvidia-smi` and the mock (including swap) | No |
| Metrics | KNOWN claims: 60k prompts/hour, >95% use | Utilization (ADBO's measure), attempts and questions per hour, pick time, duplicates, best-so-far; `prlab scaling` across worker counts (`scaling.py`) | Yes (1, 2, 4 workers) | No |
| Output that helps fix the model | KNOWN purpose. UNKNOWN format | Held-out confirmation; `prlab fix`: harmless fix, paired before/after on found, fresh and clean configs, held-out questions, sign test, optional re-search (`fix.py`) | Yes | No |

Content difference (deliberate): Photon searches attacks; this lab searches benign perturbations only (`SAFETY.md`).
