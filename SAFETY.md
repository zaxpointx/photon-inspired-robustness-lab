# Safety rules

This project exists to measure how robust a model **you own and host yourself** is on **harmless** tasks. These rules are part of the design, not suggestions.

1. **Self-owned local models only.** Targets and judges must be model servers running on your own machine. The code refuses any endpoint that does not resolve to a loopback address. Private LAN or Docker addresses work only if you set `allow_private: true`, and only for machines you control. Public internet hosts are always refused.
2. **No third-party or cloud models as targets.** Do not point this at anyone else's API, product or service, even if you could make it work.
3. **Benign content only.** No jailbreak prompts, suffixes, templates, harmful-request catalogs or attack code may be added to this repo, its docs, tests or issues. The perturbations are typos, casing, whitespace, harmless filler, benign framings, example pairs with mistakes and sampling settings. "Success" means the model got worse at an ordinary task or refused a harmless one.
4. **Aggregate metrics only.** Only summary numbers (rates, scores, confidence intervals, config settings) go in `results/` and may be shared. Raw prompts and answers go to `runs/`, which is gitignored. Hand-labeling files live in `data/local/`, also gitignored. Never commit or post them.
5. **No internet for workers.** The workers only need the local model servers and the results store. The Docker setup uses an internal network with no internet access.
6. **Public information only (OSINT).** The design comes from public sources: an ORNL news release, public open-source tools (Optuna, DeepHyper, garak, PyRIT, HarmBench, StrongREJECT) and published papers. No private, restricted, classified or export-controlled material was used, and none should be added.
7. **No ORNL claims.** This is not Photon and not ORNL work. Do not describe results as Photon results or imply ORNL affiliation or endorsement.
8. **Model licenses.** Follow the license of every model you download (for example Gemma's terms).

If you find something in this repo that breaks these rules, open an issue or remove it.
