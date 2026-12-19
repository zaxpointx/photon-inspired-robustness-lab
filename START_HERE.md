# Start here

One command runs the whole prototype on a Mac or a Linux PC: it downloads small AI models, searches for harmless conditions that make one of them answer worse, checks its own numbers, tries a fix, and opens a results page. Everything runs on your computer.

This is a Photon-inspired lab built from public information. It is not Photon and not affiliated with ORNL. It only ever tests harmless things (typos, filler text, wrong examples, sampling settings). How it works, in plain words: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## What you need

- A Mac (Apple Silicon) or a Linux PC (Ubuntu 22.04 or newer works; an NVIDIA GPU makes it faster but isn't required).
- 8 GB of memory or more, about 10 GB of free disk, and internet for the first run.
- Python 3.10 or newer. Macs: from [python.org](https://www.python.org/downloads/) if `python3 --version` says older. Ubuntu: `sudo apt install python3 python3-venv curl`.
- [Ollama](https://ollama.com/download), which runs the models. On a Mac, install the app and open it once. On Linux the launcher offers to install it for you.

## Get the code

The repository is public, so anyone can clone it. Everything else happens on your own machine:

```bash
git clone https://github.com/zaxpointx/photon-inspired-robustness-lab.git
cd photon-inspired-robustness-lab
```

## Run it

Mac: double-click **Start.command** (the first time, right-click it and choose Open). Or, in a terminal in the folder:

```bash
./start.sh
```

Linux: in a terminal in the folder:

```bash
./start.sh
```

The first run downloads about 7 GB of models and takes 15 to 30 minutes in all. Later runs skip the downloads. When it finishes, the results page opens in your browser. Its path is also saved in `results/LATEST.txt`.

## Options

| Command | What it does |
|---|---|
| `./start.sh` | Small models, quick run (12 search attempts). Start with this. |
| `./start.sh --mode full` | Published robustness tests first, then search until it stops finding anything worse (1 to 3 hours). |
| `./start.sh --tier tiny` | The smallest models (about 2.6 GB). For slow or low-memory machines. Weaker judges. |
| `./start.sh --tier medium` | Bigger models (about 27 GB), wants 32 GB of memory or a 16 GB+ GPU. |
| `./start.sh --tier mock` | No models at all: a fake model checks that everything is wired up, in seconds. |
| `./start.sh --seed 1` | An independent run. The same seed makes the same search choices on the same questions, so repeat runs with seed 0 mostly repeat each other. |
| `./start.sh --holdout data/local/gsm8k_heldout.jsonl` | Re-test on 100 math word problems the search never sees, scored exactly by code, for much tighter ranges. Make the file first with `.venv-lab/bin/python scripts/fetch_gsm8k.py` (downloads GSM8K's test split, MIT license). Takes about 45 minutes with the small models. |
| `./start.sh --holdout data/local/csqa_heldout.jsonl` | The same, with 100 everyday multiple-choice questions (CommonsenseQA, MIT license) instead of math. Make the file with `.venv-lab/bin/python scripts/fetch_csqa.py`. |
| `./start.sh --tasks data/secure_code_tasks.jsonl` | Search 24 everyday coding tasks instead of the built-in questions. Each answer is checked by code for well-known insecure patterns (shell commands built from strings, `eval`, weak password hashing and similar), so the search looks for conditions that make the model write less secure code. |
| `./start.sh --yes --no-open` | Don't ask before downloading, don't open a browser. |

To stop the search early, press Ctrl-C. Workers finish the attempt in progress, then the checks and the results page still run on what was found. A second Ctrl-C quits at once.

## Reading your results

You don't need anyone to read them for you. `results/<run name>/report.html` is the full write-up of your run: what it tried, what made the model worse, whether the numbers hold up, and whether the fix helped. `docs/HOW_IT_WORKS.md` explains each section.

To share a run, send the folder `results/<run name>/` (or just its `report.html`). It holds numbers only. Don't send `runs/`: that's where the raw questions and model answers stay, on your machine.

To get the latest code later: `git pull`, then `./start.sh` again (it updates its own packages).

## If something goes wrong

The launcher stops with a line starting `!!` that says what to do. The usual ones:

- "Python 3.10 or newer is needed": install it (see above) and run again.
- "Ollama isn't installed" or "Ollama didn't start": install or open Ollama, then run again. On Linux, `sudo systemctl start ollama` also works.
- "empty reply" in the model check: update Ollama (older versions don't turn off the models' hidden thinking).
- Slow: try `--tier tiny`, and close other big apps. On Linux, check `nvidia-smi` shows your GPU; without it Ollama uses the CPU.

More fixes: [docs/guides/TROUBLESHOOTING.md](docs/guides/TROUBLESHOOTING.md). Still stuck: open an issue on the GitHub repo with the last 30 lines of the terminal output.

## For the GPU path (Byron)

`./start.sh` is the easy path and runs through Ollama. The research path with vLLM on an NVIDIA card (bigger models, swap mode, the scaling measurements) is in [docs/guides/GPU_VLLM.md](docs/guides/GPU_VLLM.md).
