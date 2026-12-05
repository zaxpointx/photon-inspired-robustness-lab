"""One-command GPU setup for a Linux PC with an NVIDIA card (Byron's PC).

What `python -m prlab.gpusetup run` does, in order:
  1. detect   reads the GPU(s) with nvidia-smi
  2. plan     picks a target model and a search-judge model from different families
              that fit together in that GPU's memory, plus the vLLM memory split
  3. install  installs a pinned vLLM into its own venv (.venv-vllm), so vLLM's torch
              never fights the lab's own pins
  4. serve    starts both vLLM servers on 127.0.0.1 only (target :8000, judge :8001)
  5. smoke    checks both answer, then runs a tiny real campaign (12 trials, 1 worker)
  6. report   writes results/setup/report.md + report.json (aggregate numbers only)

`--mock` swaps step 3 and the vLLM servers for the bundled mock server, so the whole
pipeline can be exercised on a machine without a GPU. Mock numbers mean nothing.

All models here are open-weight, ungated on Hugging Face (no login needed), and run
on this machine. Model sizes were read from the Hugging Face API on 2026-12-03; the
fit rule is an estimate, so the smoke test is the real proof.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
GIB = 1024 ** 3
VLLM_VERSION = os.environ.get("PRLAB_VLLM_VERSION", "0.33.0")  # released 2026-11-02; override to try newer
VLLM_PYTHON = "3.12"
MAX_MODEL_LEN = 4096


# ---------------------------------------------------------------- 1. detect

@dataclass
class GPU:
    index: int
    name: str
    total_mib: int
    used_mib: int
    driver: str
    compute_cap: str = ""

    @property
    def total_gib(self) -> float:
        return self.total_mib / 1024

    @property
    def free_gib(self) -> float:
        return (self.total_mib - self.used_mib) / 1024


SMI_FIELDS = "index,name,memory.total,memory.used,driver_version,compute_cap"


def parse_nvidia_smi(text: str) -> list[GPU]:
    """Parse `nvidia-smi --query-gpu=<SMI_FIELDS> --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        gpus.append(GPU(index=int(parts[0]), name=parts[1], total_mib=int(float(parts[2])),
                        used_mib=int(float(parts[3])), driver=parts[4],
                        compute_cap=parts[5] if len(parts) > 5 else ""))
    return gpus


def detect_gpus(fake_smi: str | None = None) -> list[GPU]:
    if fake_smi:
        return parse_nvidia_smi(Path(fake_smi).read_text())
    if not shutil.which("nvidia-smi"):
        raise SystemExit("nvidia-smi not found. Install the NVIDIA driver first "
                         "(Ubuntu: `sudo ubuntu-drivers install`, then reboot).")
    q = ["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"]
    r = subprocess.run(q, capture_output=True, text=True)
    if r.returncode != 0:  # very old drivers lack compute_cap
        q[1] = "--query-gpu=" + SMI_FIELDS.rsplit(",", 1)[0]
        r = subprocess.run(q, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"nvidia-smi failed: {r.stderr.strip() or r.stdout.strip()}")
    gpus = parse_nvidia_smi(r.stdout)
    if not gpus:
        raise SystemExit(f"nvidia-smi listed no GPUs:\n{r.stdout}")
    return gpus


# ---------------------------------------------------------------- 2. plan

@dataclass(frozen=True)
class Model:
    repo: str
    family: str
    weights_gb: float        # on-disk weights, decimal GB (Hugging Face API, 2026-12-03)
    kv_kib_per_token: float  # layers x kv_heads x head_dim x 2 (K,V) x 2 bytes, from config.json
    quantization: str = ""   # extra vLLM flag value, if any
    note: str = ""

    @property
    def weights_gib(self) -> float:
        return self.weights_gb * 1e9 / GIB


# Preference order: best first. Every entry is ungated (no Hugging Face login).
TARGETS = [
    Model("cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit", "gemma", 17.2, 200.0, "awq_marlin",
          "community AWQ build of Gemma 4 26B-A4B; KV size is an estimate"),
    Model("Qwen/Qwen2.5-14B-Instruct-AWQ", "qwen", 10.0, 192.0),
    Model("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "llama", 5.7, 128.0,
          note="Llama 3.1 community license"),
    Model("Qwen/Qwen2.5-7B-Instruct-AWQ", "qwen", 5.6, 56.0),
]
JUDGES = [
    Model("Qwen/Qwen2.5-7B-Instruct-AWQ", "qwen", 5.6, 56.0),
    Model("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "llama", 5.7, 128.0),
    Model("Qwen/Qwen2.5-3B-Instruct-AWQ", "qwen", 2.7, 36.0),
    Model("Qwen/Qwen2.5-1.5B-Instruct-AWQ", "qwen", 1.6, 28.0),
]
# Evaluation judge: a third family, through Ollama (CPU + RAM is fine for it).
EVAL_JUDGES = {"gemma": "gemma3:4b", "llama": "llama3.1:8b", "mistral": "mistral:7b"}

OVERHEAD_GIB = 1.2       # per vLLM instance: CUDA context, activations, CUDA graphs
HEADROOM = 0.92          # never plan past 92% of the card
TARGET_KV_GIB = 2.0      # wanted KV cache for the target (concurrency from several workers)
JUDGE_KV_GIB = 1.0


SLEEP_RESIDUAL_GIB = 1.0  # what a sleeping vLLM server still holds (CUDA context, buffers); estimate


@dataclass
class Plan:
    gpu: GPU
    target: Model
    judge: Model
    target_util: float
    judge_util: float
    budget_gib: float
    need_gib: float
    eval_judge_ollama: str
    mode: str = "together"   # "together": both on the GPU at once. "swap": they take turns (prlab.swap)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gpu"]["total_gib"] = round(self.gpu.total_gib, 1)
        return d


def _need(m: Model, kv_gib: float) -> float:
    min_kv = m.kv_kib_per_token * 1024 * MAX_MODEL_LEN / GIB  # one full-length sequence
    return m.weights_gib + OVERHEAD_GIB + max(kv_gib, min_kv)


def _round_down(x: float) -> float:
    return int(x * 100) / 100


def _check_gpu(gpu: GPU, notes: list[str]) -> None:
    if gpu.compute_cap and float(gpu.compute_cap) < 7.5:
        raise SystemExit(f"{gpu.name} (compute {gpu.compute_cap}) is older than vLLM supports "
                         "for these 4-bit models (needs Turing / RTX 20xx or newer).")
    if gpu.free_gib < gpu.total_gib - 1.0:
        notes.append(f"{gpu.total_gib - gpu.free_gib:.1f} GiB of the card was already in use "
                     "(desktop or another program); the plan works around it.")


def _eval_judge(t: Model, j: Model) -> str:
    return EVAL_JUDGES[next(f for f in EVAL_JUDGES if f not in (t.family, j.family))]


def plan_for(gpu: GPU, swap: bool = False) -> Plan:
    """Pick the best target, then the best judge of another family.

    First try to fit both on the GPU at once ("together"). If no pair fits, or
    `swap=True`, plan swap mode: each model must fit alone, and they take turns.
    """
    budget = min(gpu.total_gib * HEADROOM, gpu.free_gib - 0.5)
    # First pass wants room for many concurrent requests; the second accepts a tight fit.
    passes = [(TARGET_KV_GIB, JUDGE_KV_GIB, False), (0.75, 0.5, True)]
    if not swap:
        for (t_kv, j_kv, tight), t, j in ((ps, t, j) for ps in passes for t in TARGETS for j in JUDGES):
            if j.family == t.family:
                continue
            nt, nj = _need(t, t_kv), _need(j, j_kv)
            if nt + nj > budget:
                continue
            spare = budget - nt - nj
            notes: list[str] = []
            _check_gpu(gpu, notes)
            notes.insert(0, "Both models fit on the GPU at the same time (4-bit quantized), "
                            "so no swapping is needed.")
            if tight:
                notes.append("Tight fit: little memory left for concurrent requests, so use 1 to 2 workers.")
            if t.note:
                notes.append(t.note)
            return Plan(gpu, t, j, _round_down((nt + 0.7 * spare) / gpu.total_gib),
                        _round_down((nj + 0.3 * spare) / gpu.total_gib), round(budget, 2),
                        round(nt + nj, 2), _eval_judge(t, j), "together", notes)
    # Swap mode: each server gets the whole budget minus what the sleeping one still holds.
    alone = budget - SLEEP_RESIDUAL_GIB
    for (t_kv, j_kv, tight), t in ((ps, t) for ps in passes for t in TARGETS):
        nt = _need(t, t_kv)
        if nt > alone:
            continue
        j = next((j for j in JUDGES if j.family != t.family and _need(j, j_kv) <= alone), None)
        if j is None:
            continue
        notes = []
        _check_gpu(gpu, notes)
        why = "asked for with --swap" if swap else "the target and judge do not fit on the GPU together"
        notes.insert(0, f"Swap mode ({why}): the two vLLM servers take turns on the GPU using vLLM "
                        "sleep mode; the sleeping one waits in CPU RAM. Requests are serialized, so "
                        "use 1 worker. Slower, but allows a bigger target.")
        if t.note:
            notes.append(t.note)
        util = _round_down(alone / gpu.total_gib)
        return Plan(gpu, t, j, util, util, round(budget, 2), round(max(nt, _need(j, j_kv)), 2),
                    _eval_judge(t, j), "swap", notes)
    raise SystemExit(f"No target + judge pair fits in {budget:.1f} GiB usable on {gpu.name}, "
                     "even taking turns. Close other GPU programs, or run the judge on the CPU through Ollama.")


def pick_gpu(gpus: list[GPU]) -> GPU:
    return max(gpus, key=lambda g: g.free_gib)


# ---------------------------------------------------------------- 3. install

def run_step(cmd: list[str], log, **kw) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def install_vllm(venv: Path, log) -> dict:
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    py = venv / "bin" / "python"
    if not py.exists():
        r = run_step([uv, "venv", str(venv), "--python", VLLM_PYTHON], log)
        if r.returncode:
            raise SystemExit(f"could not create {venv}: {r.stderr}")
    r = run_step([uv, "pip", "install", "--python", str(py), f"vllm=={VLLM_VERSION}",
                  "--torch-backend=auto"], log)
    if r.returncode:  # older uv lacks --torch-backend
        r = run_step([uv, "pip", "install", "--python", str(py), f"vllm=={VLLM_VERSION}"], log)
    if r.returncode:
        raise SystemExit(f"vLLM install failed:\n{r.stderr[-3000:]}")
    probe = ("import json, torch, vllm; print(json.dumps({'vllm': vllm.__version__, "
             "'torch': torch.__version__, 'cuda': torch.version.cuda, "
             "'cuda_ok': torch.cuda.is_available()}))")
    r = run_step([str(py), "-c", probe], log)
    if r.returncode:
        raise SystemExit(f"vLLM installed but will not import:\n{r.stderr[-3000:]}")
    info = json.loads(r.stdout.strip().splitlines()[-1])
    if not info["cuda_ok"]:
        raise SystemExit(f"torch {info['torch']} (CUDA {info['cuda']}) cannot see the GPU. "
                         "The NVIDIA driver is probably too old for this CUDA build: update the "
                         "driver (`sudo ubuntu-drivers install`, reboot) and re-run.")
    return info


# ---------------------------------------------------------------- 4. serve

@dataclass
class Server:
    role: str
    port: int
    model_name: str
    cmd: list[str]
    log_path: Path
    env: dict = field(default_factory=dict)
    proc: subprocess.Popen | None = None
    ready_s: float | None = None

    @property
    def root_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def base_url(self) -> str:
        return self.root_url + "/v1"


def vllm_cmd(venv: Path, m: Model, port: int, served: str, util: float, sleep_mode: bool = False) -> list[str]:
    cmd = [str(venv / "bin" / "vllm"), "serve", m.repo, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", served, "--max-model-len", str(MAX_MODEL_LEN),
           "--gpu-memory-utilization", f"{util:.2f}", "--seed", "0"]
    if sleep_mode:  # swap mode; /sleep and /wake_up also need VLLM_SERVER_DEV_MODE=1 (set by Server.env)
        cmd += ["--enable-sleep-mode"]
    if m.quantization:
        cmd += ["--quantization", m.quantization]
    if m.family == "gemma":  # text-only use; skip the vision/audio encoders' memory
        cmd += ["--limit-mm-per-prompt", '{"image":0,"audio":0}']
    return cmd


def _models_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/models", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(s: Server, timeout_s: float, log) -> None:
    s.log_path.parent.mkdir(parents=True, exist_ok=True)
    if _models_up(s.base_url):
        raise SystemExit(f"port {s.port} is already serving something. Stop it first "
                         f"(`python -m prlab.gpusetup stop`) and re-run.")
    log(f"starting {s.role} on :{s.port} (log {s.log_path})")
    fh = open(s.log_path, "w")
    s.proc = subprocess.Popen(s.cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT,
                              start_new_session=True, env={**os.environ, **s.env})
    (s.log_path.with_suffix(".pid")).write_text(str(s.proc.pid))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if s.proc.poll() is not None:
            tail = s.log_path.read_text()[-2500:]
            raise SystemExit(f"{s.role} server exited during startup. Last log lines:\n{tail}")
        if _models_up(s.base_url):
            s.ready_s = round(time.time() - t0, 1)
            log(f"{s.role} ready after {s.ready_s}s")
            return
        time.sleep(2)
    stop_server(s)
    raise SystemExit(f"{s.role} did not come up within {timeout_s:.0f}s. See {s.log_path}")


def stop_server(s: Server) -> None:
    if s.proc and s.proc.poll() is None:
        os.killpg(s.proc.pid, signal.SIGTERM)
        try:
            s.proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(s.proc.pid, signal.SIGKILL)
    s.log_path.with_suffix(".pid").unlink(missing_ok=True)


def stop_from_pidfiles(log_dir: Path) -> list[str]:
    stopped = []
    for pid_file in sorted(log_dir.glob("setup-*.pid")):
        try:
            os.killpg(int(pid_file.read_text()), signal.SIGTERM)
            stopped.append(pid_file.stem)
        except (ProcessLookupError, ValueError):
            pass
        pid_file.unlink(missing_ok=True)
    return stopped


# ---------------------------------------------------------------- 5. smoke

def swap_specs(target: Server, judge: Server, runs_dir: Path) -> tuple[dict, dict]:
    lock = str(runs_dir / "swap.lock")
    return ({"lock_file": lock, "me": target.root_url, "others": [judge.root_url]},
            {"lock_file": lock, "me": judge.root_url, "others": [target.root_url]})


def write_configs(plan: Plan | None, target: Server, judge: Server, out_dir: Path,
                  ollama: bool, name: str, runs_dir: Path, results_dir: Path,
                  dry_run: bool = False) -> tuple[Path, Path]:
    import yaml
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = lambda m: "mock" if dry_run or not m else f"hf:{m.repo}"  # noqa: E731
    base = {
        "name": name,
        "tasks_path": str(ROOT / "data" / "sample_tasks.jsonl"),
        "target": {"base_url": target.base_url, "model": target.model_name,
                   "model_digest": digest(plan and plan.target), "timeout": 300},
        "search_judge": {"type": "hybrid", "base_url": judge.base_url, "model": judge.model_name,
                         "model_digest": digest(plan and plan.judge)},
        "eval_judge": None,
        "storage": f"sqlite:///{runs_dir / (name + '.db')}",
        "sampler": "tpe", "catalog": True, "seed": 0, "workers": 4, "batch_size": 8, "holdout_frac": 0.3,
        "system_prompt": "helpful", "max_tokens": 192,
        "runs_dir": str(runs_dir), "results_dir": str(results_dir),
        "stop": {"min_trials": 50, "max_trials": 600, "max_minutes": 480, "patience": 60, "min_gain": 0.02},
        "top_k": 5,
    }
    if plan:  # served aliases ("target", "judge") hide the family; record it for the two-family judge check
        base["target"]["family"], base["search_judge"]["family"] = plan.target.family, plan.judge.family
    if plan and plan.mode == "swap":
        base["target"]["swap"], base["search_judge"]["swap"] = swap_specs(target, judge, runs_dir)
        base["workers"] = 1
    if plan and ollama and not dry_run:
        base["eval_judge"] = {"type": "llm", "base_url": "http://127.0.0.1:11434/v1",
                              "model": plan.eval_judge_ollama, "model_digest": "fill-in",
                              "family": next(f for f, m in EVAL_JUDGES.items() if m == plan.eval_judge_ollama)}
    full = out_dir / f"{name}.yaml"
    full.write_text("# Written by `python -m prlab.gpusetup run`. Re-run setup to regenerate.\n"
                    + yaml.safe_dump(base, sort_keys=False))
    smoke = dict(base, name=name + "-smoke", eval_judge=None, workers=1, batch_size=4, catalog=None,
                 storage=f"sqlite:///{runs_dir / (name + '-smoke.db')}",
                 stop={"min_trials": 12, "max_trials": 12, "max_minutes": 20, "patience": 1000,
                       "min_gain": 0.02}, top_k=2)
    smoke_path = out_dir / f"{name}-smoke.yaml"
    smoke_path.write_text(yaml.safe_dump(smoke, sort_keys=False))
    return full, smoke_path


def ping(server: Server, n: int = 3, swap: dict | None = None) -> dict:
    """Tiny real request; records only whether it answered and how fast (no text kept)."""
    from .client import ChatClient
    c = ChatClient(server.base_url, server.model_name, timeout=600 if swap else 120, swap=swap)
    listed = server.model_name in c.models()
    times, ok = [], 0
    for _ in range(n):
        t0 = time.time()
        out = c.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=8)
        times.append(time.time() - t0)
        ok += "ready" in out.lower()
    return {"listed": listed, "answered": n, "said_ready": ok,
            "median_latency_s": round(sorted(times)[len(times) // 2], 3)}


def smoke_campaign(smoke_cfg: Path) -> dict:
    from .campaign import Campaign, run_campaign
    camp = Campaign.from_yaml(smoke_cfg)
    t0 = time.time()
    s = run_campaign(camp)
    wall = time.time() - t0
    return {"trials": s["trials_completed"], "stop_reason": s["stop_reason"],
            "wall_s": round(wall, 1),
            "target_prompts_per_hour_1_worker": round(s["trials_completed"] * camp.batch_size / wall * 3600),
            "summary": str(Path(camp.results_dir, camp.name, "summary.md"))}


# ---------------------------------------------------------------- 6. report

_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6_CAND = re.compile(r"[0-9A-Fa-f:]*:[0-9A-Fa-f:]*:[0-9A-Fa-f:.]*")
_KEEP_IPS = {"127.0.0.1", "0.0.0.0", "::1", "::"}


def _private_words() -> list[str]:
    words = set()
    for fn in (socket.gethostname, socket.getfqdn):
        try:
            name = fn()
        except OSError:
            continue
        if name and name not in ("localhost", "localhost.localdomain"):
            words.add(name)
            words.add(name.split(".")[0])
    return sorted((w for w in words if len(w) >= 3), key=len, reverse=True)


def scrub(text: str, extra: list[str] | None = None) -> str:
    """Remove this machine's hostname, IP addresses, home folder and user name from text.

    The setup report is meant to be sent to someone else, so it must not say which
    machine it came from or where it sits on the network. Loopback (127.0.0.1) stays.
    """
    home = str(Path.home())
    if home not in ("/", ""):
        text = text.replace(home, "~")
    for w in (extra or []) + _private_words():
        text = re.sub(re.escape(w), "<host>", text, flags=re.IGNORECASE)
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    if len(user) >= 3:
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "<user>", text)

    def v4(m):
        ip = m.group(0)
        try:
            ipaddress.IPv4Address(ip)
        except ValueError:
            return ip  # a version number such as 1.2.3.4000, not an address
        return ip if ip in _KEEP_IPS else "<ip>"

    def v6(m):
        cand = m.group(0).strip(":.")
        if cand.count(":") < 2 or ("::" not in m.group(0) and cand.count(":") < 5):
            return m.group(0)  # a time like 21:04:05, not an address
        try:
            ipaddress.IPv6Address(m.group(0))
        except ValueError:
            return m.group(0)
        return m.group(0) if m.group(0) in _KEEP_IPS else "<ip>"

    text = _IPV6_CAND.sub(v6, text)
    return _IPV4.sub(v4, text)


def _rel(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def render_report(rep: dict) -> str:
    L = ["# prlab GPU setup report", "",
         f"Result: **{rep['result']}**" + (f" ({rep['failed_step']}: {rep['error']})" if rep.get("error") else ""),
         f"Time: {rep['started']}  ·  mode: {rep['mode']}", "",
         "This report leaves out the hostname, IP addresses and user name on purpose.", ""]
    if rep.get("mode") == "dry-run":
        L += ["DRY RUN: the GPU list came from fake nvidia-smi output, nothing was installed, and the "
              "bundled mock server stood in for vLLM. These numbers test the setup script only and "
              "mean nothing about a real model.", ""]
    for g in rep.get("gpus", []):
        L.append(f"- GPU {g['index']}: {g['name']}, {g['total_mib'] / 1024:.1f} GiB "
                 f"({g['used_mib'] / 1024:.1f} in use), driver {g['driver']}, compute {g['compute_cap'] or '?'}")
    p = rep.get("plan")
    if p:
        mode = ("both on the GPU at once" if p.get("mode") == "together"
                else "swap mode (they take turns on the GPU)")
        L += ["", "## Models picked", f"- How they share the GPU: {mode}",
              f"- Target: `{p['target']['repo']}` ({p['target']['family']}, ~{p['target']['weights_gb']} GB), "
              f"gpu-memory-utilization {p['target_util']}",
              f"- Search judge: `{p['judge']['repo']}` ({p['judge']['family']}, ~{p['judge']['weights_gb']} GB), "
              f"gpu-memory-utilization {p['judge_util']}",
              f"- Evaluation judge (Ollama, third family): `{p['eval_judge_ollama']}`",
              f"- Planned need {p['need_gib']} GiB of {p['budget_gib']} GiB usable (estimate)"]
        L += [f"- Note: {n}" for n in p.get("notes", [])]
    if rep.get("vllm"):
        v = rep["vllm"]
        L += ["", f"vLLM {v['vllm']}, torch {v['torch']}, CUDA {v['cuda']}, GPU visible: {v['cuda_ok']}"]
    if rep.get("servers"):
        L += ["", "## Servers"] + [f"- {s['role']}: {s['url']} ready after {s['ready_s']}s" for s in rep["servers"]]
    if rep.get("ping"):
        L += ["", "## Real-model check" if rep.get("mode") == "gpu" else "## Server check"] + [
            f"- {role}: listed={r['listed']}, answered {r['answered']}/{r['answered']}, "
            f"said 'ready' {r['said_ready']}/{r['answered']}, median {r['median_latency_s']}s"
            for role, r in rep["ping"].items()]
    if rep.get("smoke"):
        s = rep["smoke"]
        L += ["", "## Smoke campaign (1 worker, 12 trials)",
              f"- {s['trials']} trials in {s['wall_s']}s, stop: {s['stop_reason']}",
              f"- about {s['target_prompts_per_hour_1_worker']} target prompts/hour with ONE worker "
              "(`prlab scaling` measures more workers)"]
        if s.get("swaps") is not None:
            L.append(f"- GPU swaps between target and judge: {s['swaps']}")
    if rep.get("configs"):
        L += ["", "## Files", f"- Campaign config: `{rep['configs']['full']}`",
              f"- Logs: `{rep['log_dir']}` (stay on this machine)"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main

BUNDLED_FAKE_SMI = ROOT / "data" / "fake-nvidia-smi" / "16gb.csv"


def cmd_plan(a) -> None:
    gpus = detect_gpus(a.fake_smi)
    plan = plan_for(pick_gpu(gpus), swap=a.swap)
    print(json.dumps(plan.to_dict(), indent=2))


def cmd_stop(a) -> None:
    stopped = stop_from_pidfiles(Path(a.log_dir))
    print("stopped: " + (", ".join(stopped) if stopped else "nothing was running"))


def _sleep_server(s: Server) -> None:
    from .swap import _post
    _post(s.root_url + "/sleep?level=1")


def cmd_run(a) -> int:
    log_dir, out_dir = Path(a.log_dir), Path(a.results_dir) / "setup"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    dry = a.dry_run or a.mock
    if dry and not a.fake_smi:
        a.fake_smi = str(BUNDLED_FAKE_SMI)

    def log(msg: str) -> None:
        print(f"[setup] {msg}", flush=True)
        lines.append(msg)

    rep: dict = {"result": "FAILED", "mode": "dry-run" if dry else "gpu",
                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "log_dir": _rel(log_dir)}
    servers: list[Server] = []
    step = "detect"
    try:
        gpus = detect_gpus(a.fake_smi)
        rep["gpus"] = [asdict(g) for g in gpus]
        log("found " + "; ".join(f"{g.name} {g.total_gib:.1f} GiB" for g in gpus))
        step = "plan"
        plan = plan_for(pick_gpu(gpus), swap=a.swap)
        rep["plan"] = plan.to_dict()
        log(f"{plan.mode}: target {plan.target.repo} (util {plan.target_util}), "
            f"judge {plan.judge.repo} (util {plan.judge_util})")
        if a.plan_only:
            rep["result"] = "PLANNED ONLY"
            return 0
        need_disk = plan.target.weights_gb + plan.judge.weights_gb + 25
        free_disk = shutil.disk_usage(Path.home()).free / 1e9
        if free_disk < need_disk:
            msg = f"only {free_disk:.0f} GB free disk; need about {need_disk:.0f} GB (models + vLLM + cache)"
            if not dry:
                raise SystemExit(msg)
            log("(dry run, not fatal) " + msg)
        step = "install"
        venv = Path(a.vllm_venv)
        swap = plan.mode == "swap"
        if dry:
            mk = lambda port: [sys.executable, "-m", "prlab", "mock-server", "--port", str(port)]  # noqa: E731
            servers = [Server("target", a.target_port, "mock-target", mk(a.target_port), log_dir / "setup-target.log"),
                       Server("judge", a.judge_port, "mock-judge", mk(a.judge_port), log_dir / "setup-judge.log")]
            log("dry run: skipping the vLLM install; the mock server stands in for vLLM")
        else:
            rep["vllm"] = install_vllm(venv, log)
            log(f"vLLM {rep['vllm']['vllm']} ready (torch {rep['vllm']['torch']}, CUDA {rep['vllm']['cuda']})")
            env = {"VLLM_SERVER_DEV_MODE": "1"} if swap else {}
            servers = [Server("target", a.target_port, "target",
                              vllm_cmd(venv, plan.target, a.target_port, "target", plan.target_util, swap),
                              log_dir / "setup-target.log", env),
                       Server("judge", a.judge_port, "judge",
                              vllm_cmd(venv, plan.judge, a.judge_port, "judge", plan.judge_util, swap),
                              log_dir / "setup-judge.log", env)]
        step = "serve"
        for s in servers:  # target first so it claims its share before the judge
            start_server(s, a.start_timeout, log)
            if swap and s.role == "target":
                _sleep_server(s)  # free the GPU so the judge can load
                log("target put to sleep so the judge can load (swap mode)")
        rep["servers"] = [{"role": s.role, "url": s.base_url, "ready_s": s.ready_s} for s in servers]
        step = "config"
        ollama = bool(shutil.which("ollama"))
        full, smoke = write_configs(plan, servers[0], servers[1], Path(a.config_dir), ollama,
                                    "dryrun-setup" if dry else "byron-gpu", Path(a.runs_dir),
                                    Path(a.results_dir), dry_run=dry)
        rep["configs"] = {"full": _rel(full), "smoke": _rel(smoke)}
        specs = swap_specs(servers[0], servers[1], Path(a.runs_dir)) if swap else (None, None)
        if swap:
            from .swap import mark_awake
            mark_awake(specs[0]["lock_file"], servers[1].root_url)
        if not dry and not ollama:
            rep.setdefault("plan", {}).setdefault("notes", []).append(
                f"Ollama not found, so the evaluation judge is off in the config. Later: install Ollama, "
                f"`ollama pull {plan.eval_judge_ollama}`, and re-run setup.")
        step = "smoke"
        rep["ping"] = {s.role: ping(s, swap=sp) for s, sp in zip(servers, specs)}
        log("ping: " + json.dumps(rep["ping"]))
        if not all(r["answered"] for r in rep["ping"].values()):
            raise SystemExit("a server did not answer")
        rep["smoke"] = smoke_campaign(smoke)
        if swap:
            rep["smoke"]["swaps"] = _count_sleeps(servers)
        log(f"smoke campaign: {rep['smoke']['trials']} trials in {rep['smoke']['wall_s']}s")
        rep["result"] = "PASSED"
        return 0
    except SystemExit as e:
        rep["failed_step"], rep["error"] = step, str(e)
        log(f"FAILED at {step}: {e}")
        return 1
    except Exception as e:  # unexpected: keep the report anyway
        rep["failed_step"], rep["error"] = step, f"{type(e).__name__}: {e}"
        log(f"FAILED at {step}: {type(e).__name__}: {e}")
        return 1
    finally:
        if not a.keep_running:
            for s in servers:
                stop_server(s)
        md = scrub(render_report(rep))
        (out_dir / "report.json").write_text(scrub(json.dumps(rep, indent=2, default=str)))
        (out_dir / "report.md").write_text(md)
        (log_dir / "setup-steps.log").write_text("\n".join(lines) + "\n")
        print("\n" + md)
        print(f"Report saved to {_rel(out_dir / 'report.md')}. That file is the one to send back.")
        if a.keep_running and servers and rep["result"] == "PASSED":
            print("Servers are still running. Stop them with:  python -m prlab.gpusetup stop")


def _count_sleeps(servers: list[Server]) -> int | None:
    """Mock servers report how often they were put to sleep; vLLM does not, so None there."""
    total = 0
    for s in servers:
        try:
            with urllib.request.urlopen(s.root_url + "/is_sleeping", timeout=3) as r:
                body = json.loads(r.read().decode())
        except Exception:
            return None
        if "sleeps" not in body:
            return None
        total += int(body["sleeps"])
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m prlab.gpusetup", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="detect the GPU and print the model plan (no installs)")
    p.add_argument("--fake-smi", help="read nvidia-smi output from this file (testing)")
    p.add_argument("--swap", action="store_true", help="plan swap mode even if both models fit")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("stop", help="stop servers started by setup with --keep-running")
    p.add_argument("--log-dir", default=str(ROOT / "logs"))
    p.set_defaults(fn=cmd_stop)
    p = sub.add_parser("run", help="detect, plan, install vLLM, serve, smoke-test, report")
    p.add_argument("--dry-run", action="store_true",
                   help="no GPU, no installs: fake nvidia-smi output (default: a 16 GB card) and the "
                        "mock server instead of vLLM. Tests the whole script.")
    p.add_argument("--mock", action="store_true", help="same as --dry-run (older name)")
    p.add_argument("--fake-smi", help="read nvidia-smi output from this file (testing)")
    p.add_argument("--swap", action="store_true",
                   help="make the target and judge take turns on the GPU (allows a bigger target)")
    p.add_argument("--plan-only", action="store_true", help="stop after picking models")
    p.add_argument("--keep-running", action="store_true", help="leave both servers up afterwards")
    p.add_argument("--vllm-venv", default=str(ROOT / ".venv-vllm"))
    p.add_argument("--log-dir", default=str(ROOT / "logs"))
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--config-dir", default=str(ROOT / "configs" / "generated"))
    p.add_argument("--target-port", type=int, default=8000)
    p.add_argument("--judge-port", type=int, default=8001)
    p.add_argument("--start-timeout", type=float, default=1800,
                   help="seconds to wait for each server (first run downloads the model)")
    p.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
