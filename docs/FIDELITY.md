# Fidelity: Photon's public pieces vs this lab

One row per publicly described piece of Photon. This lab is our own Photon-inspired system, built from ORNL's public description. It needs no ORNL code (none is public); where the description leaves a gap, we made a documented design choice. **What we inferred for each piece, the evidence, our confidence and how to test it are in `docs/INFERENCES.md`.** This file only tracks what is built and what has been tested.

No percentage is given on purpose. The unknown parts (Photon's judge, attack content, target models, real settings) are the ones that decide Photon's results, so a "percent complete" number would mislead.

Mock = the built-in fake model server. Real model (Mac) = real open-weight models on Cayden's Mac through Ollama (`guides/MAC.md`; first runs 2026-12-04, short ones). Real GPU = Byron's PC with vLLM (nothing has run there yet).

| Piece | Confidence in the inference (`INFERENCES.md`) | Built here | Tested on mock | Tested on a real model (Mac) | Tested on real GPU |
|---|---|---|---|---|---|
| Search method | high (ADBO-style decentralized BO); medium (exact settings) | DeepHyper `CBO` per worker with its own kappa and decay (`adbo.py`), Optuna TPE as baseline | Yes (3 workers) | Yes: TPE and DeepHyper agents, 2 workers, short runs | No, needs Byron's PC |
| Shared store | high (one shared store); medium (Redis) | Redis (Optuna journal) with SQLite fallback; Tailscale-only with password for a second machine; shared stop flag (`store.py`) | Yes, with fakeredis's Redis-protocol server: 3 workers, two "machines", SQLite vs Redis at 1 to 8 workers | SQLite only | No (no real Redis server yet), needs Byron's PC |
| Judge / objective | low to medium | StrongREJECT-style rubric score for "how much worse", exact code check where certain, second judge from a different model family on the top results, calibration on 200+ hand labels with kappa and graded agreement (`judge.py`, `calibrate.py`, `docs/JUDGING.md`) | Yes (mock judges, synthetic labels) | Yes: Gemma search judge, Llama eval judge, 0 parse errors; not calibrated on hand labels | No, needs Byron's PC and hand labels |
| Stop rule | medium | Patience on the best score with a minimum gain, plus trial and time caps, shared through the store (`stoprule.py`) | Yes, including 5 seeds stopping at a similar point | Trial caps only; no run long enough to plateau yet | No, needs Byron's PC |
| Seed catalog | medium (mechanism); contents unknown and ours are benign | 11 published benign robustness tests, 20 seed configs, licenses checked, evaluated first (`seed_catalog.yaml`, `catalog.py`) | Yes | Yes (one entry, 2 seeds) | No, needs Byron's PC |
| Target models | medium (vLLM); low (sizes) | vLLM on loopback; on 16 GB both 4-bit models together, or swap mode for a bigger target (`gpusetup.py`, `swap.py`) | Full dry run with fake `nvidia-smi` and the mock (including swap) | Yes: Qwen 3.5 9B on Ollama (Apple M4), not vLLM | No, needs Byron's PC |
| Scaling and metrics | high (the arithmetic); medium (how "utilization" was measured) | Utilization like ADBO (also after start-up), attempts and questions per hour, pick time, duplicates, best-so-far; `prlab scaling` with a shape check against the public claims; `prlab consistency` for a finished run (`scaling.py`, `consistency.py`, `claims.py`) | Yes (1, 2, 4 workers) | Yes: 2 workers, 84% utilization, `prlab consistency` run | No, needs Byron's PC |
| Output that helps fix the model | low | Held-out confirmation; `prlab fix`: harmless fix, paired before/after on found, fresh and clean configs, held-out questions, sign test, optional re-search (`fix.py`) | Yes | Yes: worst configs 0.54 to 0.38 failure on held-out questions, too few to be significant | No, needs Byron's PC |

Content difference (deliberate): Photon searches attacks; this lab searches benign perturbations only, on models we own and run locally, and keeps only aggregate numbers (`SAFETY.md`).
