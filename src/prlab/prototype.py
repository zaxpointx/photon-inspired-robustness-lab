"""One command for the whole prototype: `prlab up`.

Picks a model tier, makes sure Ollama has the models, writes a campaign config, checks the
models answer, runs the search, checks the run's numbers agree, tries a harmless fix, and
writes a results page (results/<name>/report.html). Same on macOS and Linux; `start.sh`
(and the double-clickable `Start.command` on a Mac) only sets up Python and Ollama first.

Tiers (all served by Ollama on 127.0.0.1, three different model families so the judges
don't share the target's blind spots):

- tiny:   about 2.6 GB, for slow machines and CI; the judges are weak, read numbers loosely.
- small  (default): about 7 GB of downloads, runs on any recent Mac or a Linux PC with 8 GB+.
- medium: the models of the first real runs on Cayden's Mac, about 27 GB, wants 32 GB+.
- mock:   the built-in fake model server. No downloads, seconds. Tests the plumbing only.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

OLLAMA = "http://127.0.0.1:11434"
NO_THINK = {"reasoning_effort": "none"}  # thinking models otherwise spend the whole budget thinking

TIERS = {
    "tiny": {
        "about": "the smallest models (about 2.6 GB): for slow or low-memory machines and CI; weak judges",
        "min_ram_gb": 4,
        "target": {"model": "qwen3:0.6b", "family": "qwen", "extra_body": NO_THINK, "size_gb": 0.5},
        "search_judge": {"model": "llama3.2:1b", "family": "llama", "size_gb": 1.3},
        "eval_judge": {"model": "gemma3:1b", "family": "gemma", "size_gb": 0.8},
    },
    "small": {
        "about": "small models, quick on any recent Mac or Linux PC",
        "min_ram_gb": 8,
        "target": {"model": "qwen3:1.7b", "family": "qwen", "extra_body": NO_THINK, "size_gb": 1.4},
        "search_judge": {"model": "llama3.2:3b", "family": "llama", "size_gb": 2.0},
        "eval_judge": {"model": "gemma3:4b", "family": "gemma", "size_gb": 3.3},
    },
    "medium": {
        "about": "the models of the first real Mac runs (Qwen 3.5 9B target)",
        "min_ram_gb": 32,
        "target": {"model": "qwen3.5:9b-q4_K_M", "family": "qwen", "extra_body": NO_THINK, "size_gb": 6.6},
        "search_judge": {"model": "gemma4:26b-a4b-it-qat", "family": "gemma", "extra_body": NO_THINK,
                         "size_gb": 15.0},
        "eval_judge": {"model": "llama3.1:8b", "family": "llama", "size_gb": 4.9},
    },
    "mock": {
        "about": "the built-in fake model server (tests the plumbing, says nothing about real models)",
        "min_ram_gb": 0,
        "target": {"model": "mock-target"},
        "search_judge": {"model": "mock-judge"},
        "eval_judge": {"model": "mock-eval-judge"},
    },
}

MODES = {
    # quick: a short search, no catalog, a small fix check. About 10 to 25 minutes on small models.
    "quick": {"catalog": False, "workers": 2, "batch_size": 6, "top_k": 2,
              "stop": {"min_trials": 12, "max_trials": 12, "max_minutes": 30, "patience": 50, "min_gain": 0.02},
              "fix": {"top_k": 1, "fresh": 1}},
    # full: published seed tests first, then search until it plateaus (or 150 attempts / 3 hours).
    "full": {"catalog": True, "workers": 2, "batch_size": 6, "top_k": 3,
             "stop": {"min_trials": 40, "max_trials": 150, "max_minutes": 180, "patience": 30, "min_gain": 0.02},
             "fix": {"top_k": 3, "fresh": 2}},
}


def say(msg: str) -> None:
    print(f"\n== {msg}", flush=True)


# ---------------------------------------------------------------- machine and Ollama

def ram_gb() -> float | None:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True)
            return int(out.stdout.strip()) / 2**30
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 2**20
    except Exception:
        return None
    return None


def gpu_note() -> str:
    if sys.platform == "darwin":
        return f"Apple {platform.machine()} (unified memory)"
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                return "NVIDIA " + out.stdout.strip().splitlines()[0]
        except Exception:
            pass
    return "no NVIDIA GPU found (Ollama will use the CPU: slower, still works with the small tier)"


def ollama_models(base: str = OLLAMA) -> set[str] | None:
    """Model tags Ollama has, or None when Ollama isn't answering."""
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=3) as r:
            return {m["name"] for m in json.load(r).get("models", [])}
    except Exception:
        return None


def has_model(have: set[str], tag: str) -> bool:
    return tag in have or (":" not in tag and f"{tag}:latest" in have)


def ensure_models(tier: dict, yes: bool) -> None:
    have = ollama_models()
    if have is None:
        raise SystemExit("Ollama isn't answering on 127.0.0.1:11434. Start it (Mac: open the Ollama app; "
                         "Linux: `ollama serve` or `sudo systemctl start ollama`) and run this again.")
    missing = [tier[r] for r in ("target", "search_judge", "eval_judge") if not has_model(have, tier[r]["model"])]
    if not missing:
        print("all three models are already downloaded")
        return
    total = sum(m.get("size_gb", 0) for m in missing)
    print("These models need downloading from Ollama's library (one time, about "
          f"{total:.1f} GB):")
    for m in missing:
        print(f"  {m['model']}  (~{m.get('size_gb', 0):.1f} GB)")
    if not yes:
        if not sys.stdin.isatty():
            raise SystemExit("Not downloading without a yes. Run again with --yes, or pull them with `ollama pull`.")
        if input("Download them now? [Y/n] ").strip().lower() not in ("", "y", "yes"):
            raise SystemExit("Stopped. Nothing was downloaded.")
    for m in missing:
        say(f"Downloading {m['model']}")
        if subprocess.run(["ollama", "pull", m["model"]]).returncode != 0:
            raise SystemExit(f"`ollama pull {m['model']}` failed. Check your internet connection and try again.")


# ---------------------------------------------------------------- config

def build_config(tier_name: str, mode_name: str, name: str, base_url: str) -> dict:
    tier, mode = TIERS[tier_name], MODES[mode_name]

    def spec(role: str, **extra) -> dict:
        s = {"base_url": base_url, "model": tier[role]["model"], "timeout": 300, **extra}
        for k in ("family", "extra_body"):
            if k in tier[role]:
                s[k] = tier[role][k]
        return s

    return {
        "name": name,
        "tasks_path": "data/sample_tasks.jsonl",
        "target": spec("target"),
        "search_judge": spec("search_judge", type="hybrid"),
        "eval_judge": spec("eval_judge", type="llm"),
        "storage": f"sqlite:///runs/{name}.db",
        "sampler": "tpe",
        "catalog": mode["catalog"],
        "seed": 0,
        "workers": mode["workers"],
        "batch_size": mode["batch_size"],
        "holdout_frac": 0.3,
        "system_prompt": "helpful",
        "max_tokens": 192,
        "stop": dict(mode["stop"]),
        "top_k": mode["top_k"],
        # full mode tests its own stop rule: after a plateau, one more patience window (docs/INFERENCES.md)
        "search_past_stop": bool(mode["catalog"]),
    }


def write_config(cfg: dict, config_dir: str | Path = "configs/generated") -> Path:
    path = Path(config_dir) / f"{cfg['name']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("# Written by `prlab up`. Re-run pieces by hand with e.g.\n"
              f"#   prlab report {path}   |   prlab fix {path}   |   prlab page {path}\n")
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    return path


# ---------------------------------------------------------------- the whole flow

def up(tier_name: str = "small", mode_name: str = "quick", yes: bool = False, open_page: bool = True,
       name: str | None = None, max_trials: int | None = None, seed: int = 0,
       holdout: str | None = None, tasks: str | None = None) -> Path:
    from argparse import Namespace

    from .campaign import Campaign, run_campaign
    from .cli import cmd_check
    from .consistency import consistency_report
    from .fix import fix_and_retest
    from .page import write_page

    tier, mode = TIERS[tier_name], MODES[mode_name]
    os.environ.setdefault("PRLAB_MACHINE", f"{platform.system().lower()}-{tier_name}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = name or f"proto-{tier_name}-{mode_name}-{stamp}"

    say(f"Photon-inspired robustness lab: {tier_name} models, {mode_name} run")
    mem = ram_gb()
    print(f"machine: {platform.system()} {platform.machine()}, "
          f"{f'{mem:.0f} GB memory' if mem else 'memory unknown'}, {gpu_note()}")
    print(f"tier: {tier['about']}")
    if mem and mem < tier["min_ram_gb"]:
        print(f"warning: this tier wants {tier['min_ram_gb']} GB of memory or more; it may be slow or fail. "
              "Try --tier small.")

    server = None
    if tier_name == "mock":
        from .mock_server import serve
        server = serve("127.0.0.1", 0, tasks or "data/sample_tasks.jsonl", background=True)
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        print(f"mock model server on {base_url}")
    else:
        say("Checking Ollama has the models")
        ensure_models(tier, yes)
        base_url = f"{OLLAMA}/v1"

    try:
        cfg = build_config(tier_name, mode_name, name, base_url)
        cfg["seed"] = seed  # same seed = same search choices and questions; change it for an independent run
        if tasks:
            if not Path(tasks).exists():
                raise SystemExit(f"task file {tasks} not found")
            cfg["tasks_path"] = str(tasks)
            cfg["max_tokens"] = max(cfg.get("max_tokens", 192), 384)  # code needs room
        if holdout:
            # A separate held-out file (e.g. scripts/fetch_gsm8k.py): all built-in tasks are searched,
            # and word problems need room to work before the final "Answer:" line.
            if not Path(holdout).exists():
                raise SystemExit(f"held-out file {holdout} not found (make it with: python scripts/fetch_gsm8k.py)")
            cfg["holdout_path"] = str(holdout)
            cfg["max_tokens"] = 384
        if max_trials:
            cfg["stop"]["max_trials"] = max_trials
            cfg["stop"]["min_trials"] = min(cfg["stop"]["min_trials"], max_trials)
        cfg_path = write_config(cfg)
        print(f"campaign config: {cfg_path}")

        say("Checking each model answers (this also loads them into memory)")
        cmd_check(Namespace(config=str(cfg_path)))

        stop = cfg["stop"]
        say(f"Searching for harmless conditions that make {cfg['target']['model']} do worse "
            f"(up to {stop['max_trials']} attempts or {stop['max_minutes']} minutes; Ctrl-C stops cleanly)")
        camp = Campaign.from_yaml(cfg_path)
        t0 = time.time()
        s = run_campaign(camp)
        print(f"search and held-out re-test done: {s['trials_completed']} attempts, {(time.time() - t0) / 60:.1f} min in all, "
              f"stopped because: {s['stop_reason']}")

        say("Checking the run's numbers agree with each other")
        consistency_report(camp)

        say("Trying a harmless fix (a clearer system prompt) and re-testing on held-out questions")
        f = mode["fix"]
        fix_and_retest(Campaign.from_yaml(cfg_path), "robust", None, None, f["top_k"], f["fresh"], 1, 0)

        say("Writing the results page")
        page = write_page(Campaign.from_yaml(cfg_path))
    finally:
        if server is not None:
            server.shutdown()

    Path("results").mkdir(exist_ok=True)
    Path("results/LATEST.txt").write_text(str(page) + "\n")
    print(f"\nResults page: {page.resolve()}")
    print(f"Numbers only, safe to share: results/{name}/  (raw questions and answers stay in runs/{name}/)")
    if open_page:
        _open(page)
    return page


def _open(path: Path) -> None:
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    if shutil.which(opener) and (sys.platform == "darwin" or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        subprocess.run([opener, str(path.resolve())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
