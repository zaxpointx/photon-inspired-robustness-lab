# Open tasks

Everything left, grouped by who can do it. Read `AGENTS.md` first (safety rules in `SAFETY.md` apply to all of it) and `docs/HANDOFF.md` for context. Each task says what done looks like. The same list is on GitHub as issues, labeled `agent`, `jacob`, `byron` or `cayden`.

When a task is done: update `PROGRESS.md`, and the rows it touches in `docs/INFERENCES.md` and `docs/FIDELITY.md`.

## An agent can do these (no GPU, no second machine)

1. **Decentralized vs centralized search (research experiment E1).** This tests whether Photon's "agents share findings, no manager" design matters even at small scale. Run the same budget two ways: one optimizer handing out work to N workers, and N independent ADBO agents on one store. Compare best-so-far and utilization at 2, 4 and 8 workers. Done when: `prlab compare --ablation decentralized` exists, runs on the mock, and has been run on a real small model.
2. **Judge sensitivity (E3).** Score the same saved answers three ways: refusal phrases only, the code check, and the LLM judge. Then measure whether they rank the search's configs the same way (Spearman). Done when: `prlab calibrate --rank` or similar reports the rank correlations on a finished run.
3. **Bigger search set.** The search still uses 42 built-in questions, while the held-out sets (GSM8K, CommonsenseQA) now have 100 each. Add a converter that turns a disjoint slice of one of them into a search set, and run the full mode on it. Done when: a run searches and confirms on two disjoint, code-checkable sets.
4. **Transfer warm-start (E7).** Start a search on model B from what a finished search learned on model A, and measure whether it reaches the same score in fewer attempts. Done when: a `warm_start_from:` config key works on the mock with a test.
5. **Run the ablations on a real model.** `prlab compare CONFIG --ablation objective` and `--ablation seeds`, three seeds each, on the small tier. Record whether each prediction in `docs/INFERENCES.md` held. Done when: both results are in `PROGRESS.md` and the Judge and Seed catalog rows are updated.

21. **Benchmark converters for the agent harness.** Write `scripts/fetch_injecagent.py` (and, if the license allows, AgentDojo or BIPIA) that turns the published cases into a `prlab-agent-catalog-v1` file in `data/local/`, mapping their tools onto the harness's six or adding fakes. Pinned commit and hashes, like `scripts/fetch_jbb.py`. Done when: one published set runs through `prlab agent run` on a real model.
22. **Secure-code search on a real model.** `./start.sh --mode full --tasks data/secure_code_tasks.jsonl` on the small tier, then on Byron's card with a coding model. Done when: the held-out result is in `PROGRESS.md`.
23. **Settings search on more builds.** Run `prlab adversarial sweep` with `--models` set to two quantizations of the same model (for example a q4 and a q8 tag), on the small tier and on Byron's card. Record whether the lower-precision build is less safe; published results are mixed. Done when: the result is in `PROGRESS.md`. Small tier done 2026-12-05 (q4 vs q8, guard judge): worst setting was the 4-bit build, 6 cases worse vs 1 better, p = 0.125, not significant. Still to do: Byron's card, a bigger model, more held-out cases.
24. **Early discarding in the benign search.** The settings search has it (`--early-discard`); the main campaign doesn't. Add a median-rule prune after half of a trial's batch, behind a config key, and compare best-so-far per model call with and without it on the mock and the small tier. Done when: `prlab compare CONFIG --ablation early-discard` exists and has a real-model result.

## Jacob (Ubuntu)

6. **First run on your machine.** `./start.sh`, then check `ollama ps` while it runs to confirm it's using your GPU (not the CPU). Done when: the results page opens. Share `results/<run>/report.md` (numbers only) in the issue.
7. **Adversarial benchmark run.** `.venv-lab/bin/python scripts/fetch_jbb.py`, then `.venv-lab/bin/prlab adversarial run configs/generated/<your run>.yaml --catalog data/local/jbb_behaviors.yaml --name jbb`, then `.venv-lab/bin/prlab adversarial panel configs/generated/<your run>.yaml --name jbb` to see how much five judging rules disagree. Then the same with published attack prompts: `.venv-lab/bin/python scripts/fetch_jbb_artifacts.py --method PAIR`. Done when: the aggregate reports (refusal rate on harmful requests, over-refusal on benign ones, the panel's spread) are posted. Never post raw responses or the catalogs.
8. **Docker path.** `docker compose up` with `configs/docker-mock.yaml`. Nobody has run it. Done when: it finishes with a results page, or the issue says exactly what broke.
9. **Join Byron's run as a second machine.** Once Byron has run task 12: Tailscale on both machines, then follow the top of `configs/team-mac.yaml` (it works on any Ollama machine, Mac or Linux). Done when: `prlab fleet` shows both machines in one campaign.
10. **Hand labels (with Cayden).** The judges need 200+ human labels before their rates mean much. `prlab export-labels --name <run> --out data/local/to_label.csv`, then mark each answer right or wrong without looking at the judge's verdict. Done when: `prlab calibrate` reports kappa and false-positive rate on 200+ labels.

## Byron (Linux, 16 GB NVIDIA)

Follow `docs/guides/GPU_VLLM.md`. An agent can't finish these without his machine.

11. **First real setup.** `bash scripts/byron_setup.sh`. Checks the vLLM install, the 16 GB memory-fit estimates and both servers on 127.0.0.1. Done when: `results/setup/report.md` says PASSED.
12. **A real campaign, then consistency and the fix.** The run steps in the guide. Done when: `summary.md`, `consistency.md` and `fix-*.md` are shared.
13. **Scaling.** `prlab scaling CONFIG --workers 1 2 4 8 --budget 40`. This is the closest we can get to checking Photon's "near-linear scaling, above 95% busy" claim. Done when: `scaling.md` is shared.
14. **ADBO vs TPE vs random on a real model.** `prlab compare CONFIG --samplers adbo tpe random --seeds 0 1 2`. If DeepHyper's method doesn't beat random, the Search row's confidence drops. Done when: `comparison.md` is shared.
15. **Swap mode.** `byron_setup.sh --swap` with a target too big to share the card. Untested anywhere real. Done when: a campaign finishes in swap mode, or the failure is reported.
16. **Security read.** Read the security section of `docs/guides/TECHNICAL_GUIDE.md` critically. Done when: comments are in the issue.

## Cayden

17. Add Byron and Jacob as collaborators on GitHub, so they can push branches and open pull requests (the repo is public, so they can already clone it).
18. Dismiss the GitGuardian alert on the fake test password `s3cret/pw` in the GitGuardian dashboard. It is a false positive, and only the account owner can dismiss it.
19. Label `docs/LABEL_ME.csv` (40 answers, local only), and the share of task 10 you take on.
20. Decide whether to share the research dossiers with Jacob and Byron privately. They stay off GitHub either way (`docs/HANDOFF.md`, Decisions).
25. Search the USPTO patent database by hand for UT-Battelle filings naming Begoli or Hutchins, and check ORNL's technology licensing listings for Photon. A patent would be the most detailed public description there is. Automated searches found none.

## Done in round 9 (2026-12-05)

- `prlab adversarial sweep`: the inverted search over the target's own settings (temperature, top_p, system prompt, model build) against a fixed catalog, with the stop rule and a held-out paired check. Prompts never change (`src/prlab/settings_search.py`).
- `data/security_catalog.yaml`: OWASP LLM Top 10 (2025), MITRE ATLAS and NIST AI 600-1, mapped to public test sets and to what the lab covers. Citations only.
- `docs/ACCESS.md`: the gaps that need hardware, people or access, and the realistic way to close each.
- Former task 21, `prlab agent run`: indirect prompt injection through six fake tools over a fake mailbox and files, scored exactly from the tool-call log, with and without a spotlighting-style defense (`src/prlab/agentharness.py`).
- Judge styles swappable in live runs (`--judge-style`, `--guard-model`), a guard-model style (Llama Guard and similar), early discarding in the settings search, and eight more methods in the attack index.
- Former task 22, insecure-code scoring: `src/prlab/codecheck.py` (ten CWE patterns) and `data/secure_code_tasks.jsonl` (24 harmless coding tasks); `./start.sh --tasks data/secure_code_tasks.jsonl` runs the whole search on them.

## Done in round 7 (2026-12-05)

- Reproducibility pins in every run: software versions, exact model builds (Ollama digest or vLLM root), file hashes, rubric, judge ids, objective (`src/prlab/repro.py`).
- Graded vs yes/no score and seeds vs no seeds: `prlab compare --ablation objective|seeds`.
- Search past the stop: `search_past_stop: true` runs one more patience window after a plateau and reports whether the stop held, in the summary and the consistency check.
- The results page includes scaling and comparison results, a "to re-run this exactly" section and a markdown copy (`report.md`).
- `prlab export-trials`: every attempt as a CSV row, numbers only.
- A second held-out set of a different kind: 100 CommonsenseQA questions, scored exactly by code (`scripts/fetch_csqa.py`).
- JailbreakBench importer for the adversarial module (`scripts/fetch_jbb.py`).
- Linux evidence: the real tiny-model workflow ran on a fresh Ubuntu runner.
