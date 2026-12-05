# Running the lab on Cayden's Mac

This runs the whole lab against real AI models on this Mac. No NVIDIA card needed: Ollama runs the models on the Apple chip. Everything stays on the Mac (models answer on 127.0.0.1 only).

## The three models
- **Target** (the model being tested): Qwen 3.5 9B (`qwen3.5:9b-q4_K_M`).
- **Search judge** (grades answers during the search, only when a code check can't): Gemma 4 26B (`gemma4:26b-a4b-it-qat`).
- **Evaluation judge** (re-grades the final top findings, from a third model family so it doesn't share the others' blind spots): Llama 3.1 8B (`llama3.1:8b`).

Qwen and Gemma have a "thinking" mode that uses up the whole answer budget on hidden reasoning and returns nothing. The configs switch it off (`reasoning_effort: none`). `prlab check` now says so if a model comes back empty.

Ollama's `:cloud` models (for example `qwen3.5:cloud`) run on Ollama's servers even though the address is local, so the lab refuses them.

## Commands
Open Terminal in the `photon` folder.

1. Is everything ready? (seconds)
   `bash scripts/mac_run.sh check`
2. Short real test, 6 attempts (about 10 to 20 minutes):
   `bash scripts/mac_run.sh smoke`
3. Full campaign: the 20 catalog seeds first, then DeepHyper-style agents search (1 to 3 hours; stops early once the worst score stops getting worse):
   `bash scripts/mac_run.sh full`
4. After the full run, try the harmless fix and check it on questions the search never saw:
   `bash scripts/mac_run.sh fix`
5. Stop a running campaign cleanly (or press Ctrl-C):
   `bash scripts/mac_run.sh stop`

The script starts Ollama if it isn't running and downloads any missing model the first time.

## Where results go
- `results/mac-smoke/summary.md`, `results/mac-full/summary.md`, `results/mac-full/fix-robust.md`: numbers only, safe to share.
- `runs/`: raw questions and answers. Stays on the Mac, not in git.

## What this does and doesn't prove
- It proves the whole loop works on a real model: search, shared store, judges, stop rule, held-out check, fix and retest.
- It is not Byron's setup: different models, Ollama instead of vLLM, an Apple chip instead of NVIDIA. Byron's PC is still needed to test vLLM, the 16 GB fit and swap mode.
- The judges are not calibrated against human labels yet. Treat the failure rates as a first look, not a measurement.
