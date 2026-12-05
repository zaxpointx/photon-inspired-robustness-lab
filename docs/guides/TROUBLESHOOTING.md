# Troubleshooting

When `./start.sh` stops, its last lines say why. Lines starting with `!!` come from the launcher, and lines starting with `PROBLEMS:` come from the model check. Find the message below.

## Setup

**"Python 3.10 or newer is needed"**
- Mac: install Python from https://www.python.org/downloads/ (or `brew install python@3.12`), then run `./start.sh` again.
- Ubuntu: `sudo apt install python3 python3-venv`.

**"Couldn't create a Python environment"** (Ubuntu): `sudo apt install python3-venv`, then run again.

**"This Python environment has no pip"**: delete the `.venv-lab` folder and run again. It gets rebuilt.

**Package install fails partway** (network drop): run again. The launcher re-installs until it finishes once, and remembers that in `.venv-lab/.prlab-installed`.

**Mac: "Start.command can't be opened"**: right-click it, choose Open, then Open. macOS asks this once for files downloaded from the internet.

**Mac: `permission denied: ./start.sh`**: `chmod +x start.sh Start.command`.

## Ollama

**"Ollama isn't installed"**
- Mac: download it from https://ollama.com/download, move it to Applications, open it once, run again.
- Linux: the launcher offers the official installer (`curl -fsSL https://ollama.com/install.sh | sh`, which asks for your password). Say no if you'd rather install it yourself. If it says `curl is needed`, run `sudo apt install curl`.

**"Ollama didn't start"**
- Mac: open the Ollama app yourself, wait for its menu-bar icon, run again.
- Linux: `sudo systemctl start ollama` (the installer sets up this service), or run `ollama serve` in another terminal. The launcher's own attempt logs to `runs/ollama-serve.log`.

**"Ollama isn't answering on 127.0.0.1:11434"**: Ollama is running somewhere else (a different port, or `OLLAMA_HOST` set to another address). The lab only talks to 127.0.0.1:11434 on purpose. Start Ollama on that address.

**A model download fails** (`ollama pull ... failed`): check your internet and disk space (`df -h .`), then run again. Finished downloads are kept.

## Model check

**"model ... is not on the server"**: the download didn't finish. Run again, or `ollama pull <model name>` yourself.

**"empty reply. A thinking model may be spending its whole token budget..."**: the model is "thinking" before answering, and the lab can't turn that off on your version of Ollama. Update Ollama (Mac: the app updates itself, or re-download it; Linux: re-run the installer), then run again.

**"refused: ... not a self-hosted local address"** or **"refusing model ...:cloud"**: a config points at something that isn't on this computer. The lab refuses on purpose. Use the generated configs, or put `127.0.0.1` and a locally pulled model in your own.

## During the run

**It's slow**
- Try `./start.sh --tier tiny`.
- Linux with an NVIDIA card: `nvidia-smi` should show your GPU, and `ollama ps` should show `GPU` under PROCESSOR while a run is going. If it says CPU, fix the NVIDIA driver (`sudo ubuntu-drivers install`, then reboot).
- Close other big apps. On a Mac with 16 GB, the small tier is the most you should run.

**"model server problem"** in the middle of a run: Ollama crashed or ran out of memory. Run again with a smaller tier. Attempts that failed for this reason aren't scored as model failures.

**Stopping early:** Ctrl-C during the search. Workers finish their current attempt, then the checks, the fix test and the results page still run on what was found. A second Ctrl-C quits at once. From another terminal, `.venv-lab/bin/prlab stop configs/generated/<run>.yaml` does the same.

## Results

**Where's my results page?** `results/LATEST.txt` holds its path. Every run gets its own folder `results/<run name>/`.

**The browser didn't open** (Linux over SSH, or with `--no-open`): copy `results/<run name>/report.html` to a machine with a browser, or run `python3 -m http.server -d results 8000` and open http://127.0.0.1:8000.

**The page says "can't judge" for several health checks:** normal for the quick run, which is too short (12 attempts). `./start.sh --mode full` runs long enough to judge.

**Numbers look different every run:** the quick run is small and the models sample randomly, so expect noise. The page shows 95% ranges for that reason.

## Still stuck

Open an issue on the GitHub repo with the last 40 lines of the terminal output, plus your OS version and `ollama --version`. Don't attach `runs/`: it holds the raw questions and answers.
