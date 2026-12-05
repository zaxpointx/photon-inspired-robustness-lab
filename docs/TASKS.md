# Open tasks

Short, self-contained tasks a new agent session can pick up. Read `AGENTS.md` first. Each task says what done looks like. Safety rules in `SAFETY.md` apply to all of them.

## Can be done now (no GPU)

1. **Bigger licensed task set.** Partly done: `scripts/fetch_gsm8k.py` (GSM8K test, MIT) gives 100 code-checkable held-out math problems (`--holdout`). Left: non-math held-out sets (short-answer QA, format following) and a bigger search set. 42 bundled tasks is too small for tight held-out error bars and multi-seed sampler comparisons. Pick a public, permissively licensed benchmark with checkable answers (math word problems, short-answer QA, format-following), write an exporter to `data/local/` (gitignored), keep the oracle-checkable share high. Done: exporter, license noted in docs, tests on a tiny fixture.
2. **Reproducibility pins.** Record everything needed to re-run a result months later in run metadata: vLLM version, model revision SHA, quantization, sampling defaults, task-file hash, rubric version, judge ids. Done: fields in `summary.json`, shown in the report, a test that they are present.
3. **Graded vs yes/no score experiment (mock first).** `docs/INFERENCES.md` (Judge row) predicts the graded score climbs faster than a yes/no score. Add a `prlab compare` option to run both objectives and report best-so-far curves. Done: runs on the mock, report shows both curves, mock caveat stated.
4. **Seeds vs no seeds.** The Seed catalog row predicts seeds speed up the best-so-far curve. Add the comparison to `prlab compare`. Done: same as above.
5. **Search past the stop.** The Stop rule row's test: after a plateau stop, keep searching one more patience window and report whether clearly worse results turned up. Done: a flag on the campaign, reported in `summary.json` and the consistency report.
6. **Results write-up shape.** Partly done: `prlab page` writes `results/<name>/report.html` from `summary.json`, `consistency.json` and `fix-*.json` (numbers only, plain words), and `prlab up` makes one after every run. Left: fold in `scaling` and `compare` output, and a markdown version for pasting.
7. **Linux evidence.** Run the `launcher` workflow by hand (Actions tab) so a real tiny model runs on Ubuntu through Ollama, and note the result in `PROGRESS.md`.

## Needs Byron's PC (real GPU)

Follow `guides/GPU_VLLM.md`. These can't be finished by an agent without his machine and his report.

8. **First real setup and smoke run.** vLLM install, both models on 127.0.0.1, `results/setup/report.md` back. Checks memory-fit estimates and swap mode.
9. **Judge calibration on real outputs.** Hand-label 200+ real outputs, including outputs the search produced; `prlab calibrate`. Target: kappa at least 0.6, false-positive rate under 10%. Also check a real Qwen/Gemma pair's disagreement on the top results.
10. **ADBO vs TPE vs random on a real model.** `prlab compare` over several seeds. If ADBO-style search doesn't beat random, the Search row's confidence drops.
11. **Scaling and consistency on real numbers.** `prlab scaling` at 1, 2, 4, 8 workers with 10+ attempts per worker, then `prlab consistency`. Update `docs/INFERENCES.md` confidence from what they show.
12. **Real Redis and the Mac joining over Tailscale.** Store comparison on real hardware.
13. **Fix and retest on a real model.** `prlab fix`, held-out check.

When a task is done, update `PROGRESS.md`, and the relevant rows of `docs/INFERENCES.md` and `docs/FIDELITY.md`.
