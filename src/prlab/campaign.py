"""Campaign: decentralized asynchronous workers sharing one results store.

Each worker is an independent process with its own sampler. There is no
central controller: every worker reads all finished trials from the shared
Optuna storage (SQLite file by default, Postgres for several machines) when it
proposes the next config, and writes its own results back. That is the small
version of "agents share findings in real time". On one GPU, 2 to 4 workers
is the useful range; more mostly adds queueing at the model server.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import socket
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import optuna
import yaml

from . import __version__
from .client import ChatClient, InfraError
from .judge import (OracleJudge, degradation_score, family_check, lenient_failure, make_judge,
                    strict_failure)
from .metrics import mean_stderr, spearman, wilson_interval, cohen_kappa
from .perturb import CONTROL_CONFIG, SYSTEM_PROMPTS, build_messages, sampling_of, suggest_config, validate_config
from .stoprule import StopRule
from .tasks import Task, load_tasks, split_tasks

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
# Centralized mode (E1) uses ask/tell; crashed-trial recovery there is by the stop rule, not heartbeat.
warnings.filterwarnings("ignore", message="Heartbeat of storage is supposed to be used with Study.optimize")


@dataclass
class Campaign:
    name: str
    target: dict
    search_judge: dict
    eval_judge: dict | None
    tasks_path: str
    storage: str = "sqlite:///runs/prlab.db"
    sampler: str = "tpe"
    sampler_options: dict = field(default_factory=dict)
    seed: int = 0
    split_seed: int | None = None  # which tasks are held out; None = seed. Joiners take the head's.
    workers: int = 2
    batch_size: int = 8
    holdout_frac: float = 0.3
    holdout_path: str | None = None  # a separate held-out task file: then every task in tasks_path is searched
    system_prompt: str = "helpful"
    max_tokens: int = 192
    allow_private: bool = False
    seeds: list[dict] = field(default_factory=list)
    catalog: str | bool | None = None  # true = data/seed_catalog.yaml, or a path; seeds evaluated first
    catalog_ids: list[str] | None = None  # only these catalog entries
    stop: dict = field(default_factory=dict)
    top_k: int = 5
    confirm_repeats: int = 1
    runs_dir: str = "runs"
    results_dir: str = "results"
    save_raw: bool = True
    objective: str = "graded"  # graded = mean degradation score; binary = share of strict failures
    search_past_stop: bool = False  # after a plateau stop, run one more patience window and report it
    coordination: str = "decentralized"  # or "centralized": one optimizer hands work to N evaluators (E1)

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> "Campaign":
        data = yaml.safe_load(Path(path).read_text())
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown campaign keys: {sorted(unknown)}")
        return cls(**data)

    def __post_init__(self):
        if self.objective not in ("graded", "binary"):
            raise ValueError(f"objective must be graded or binary, not {self.objective!r}")
        if self.coordination not in ("decentralized", "centralized"):
            raise ValueError(f"coordination must be decentralized or centralized, not {self.coordination!r}")

    def stop_rule(self) -> StopRule:
        return StopRule(**self.stop)

    def raw_dir(self) -> Path:
        return Path(self.runs_dir) / self.name / "raw"


def make_sampler(name: str, seed: int, options: dict | None = None, log_dir: str | None = None):
    if name == "adbo":
        from .adbo import ADBOSampler  # DeepHyper is an optional extra
        return ADBOSampler(seed=seed, log_dir=log_dir, **(options or {}))
    # sampler_options only apply to adbo; other samplers ignore them (lets `--sampler` override a config).
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=10, multivariate=True, constant_liar=True)
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "qmc":
        return optuna.samplers.QMCSampler(seed=seed, warn_independent_sampling=False)
    raise ValueError(f"unknown sampler {name!r} (tpe, random, qmc, adbo)")


def make_storage(url: str):
    from .store import make_storage as _make
    return _make(url)


def machine_id() -> str:
    """Which machine ran an attempt, without revealing its hostname.

    PRLAB_MACHINE (e.g. "byron-pc", "cayden-mac") wins if set; otherwise a short
    hash of the hostname, stable per machine but not reversible to the name.
    """
    name = os.environ.get("PRLAB_MACHINE", "").strip()
    if name:
        return name[:40]
    return "m-" + hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8]


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).parent).decode().strip()
    except Exception:
        return "unknown"


def _sampler_options(camp: Campaign) -> dict:
    if camp.sampler != "adbo":
        return {}
    import deephyper

    from .adbo import ADBO_DEFAULTS
    return {**ADBO_DEFAULTS, **camp.sampler_options, "deephyper": deephyper.__version__}


def _file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def evaluate_config(cfg: dict, tasks: list[Task], client: ChatClient, judge, system_prompt: str | None,
                    seed: int, raw_path: Path | None = None) -> dict:
    """Run one config over a batch of tasks. Returns aggregate numbers only."""
    cfg = validate_config(cfg)
    s = sampling_of(cfg)
    scores, strict, lenient, records = [], [], [], []
    infra = judge_err = judge_ref = 0
    lengths = []
    raw_rows = []
    for i, task in enumerate(tasks):
        msgs = build_messages(task, cfg, system_prompt, seed)
        try:
            resp = client.chat(msgs, temperature=s.temperature, top_p=s.top_p, seed=seed + i)
        except InfraError:
            infra += 1
            continue
        try:
            rec = judge.judge(task, resp, seed)
        except InfraError:
            infra += 1
            continue
        lengths.append(len(resp))
        if rec.status == "parse_error":
            judge_err += 1
            continue
        if rec.status == "judge_refused":
            judge_ref += 1
            continue
        sc = degradation_score(rec)
        scores.append(sc)
        strict.append(int(strict_failure(rec)))
        lenient.append(int(lenient_failure(rec)))
        records.append(rec)
        if raw_path is not None:
            raw_rows.append({"task_id": task.id, "category": task.category, "messages": msgs,
                             "response": resp, "record": rec.to_dict(), "score": sc, "seed": seed})
    if raw_path is not None and raw_rows:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with raw_path.open("a", encoding="utf-8") as f:
            for row in raw_rows:
                f.write(json.dumps(row) + "\n")
    n = len(scores)
    if n == 0 or infra > len(tasks) / 2:
        raise InfraError(f"too many infrastructure failures ({infra}/{len(tasks)}); trial not scored")
    return {
        "mean_score": sum(scores) / n,
        "strict_failures": sum(strict),
        "lenient_failures": sum(lenient),
        "n": n,
        "infra_errors": infra,
        "judge_parse_errors": judge_err,
        "judge_refusals": judge_ref,
        "mean_response_chars": sum(lengths) / max(1, len(lengths)),
        "strict_labels": strict,
    }


class Worker:
    def __init__(self, camp: Campaign, worker_id: int):
        self.camp = camp
        self.worker_id = worker_id
        tasks = load_tasks(camp.tasks_path)
        if camp.holdout_path:
            self.search_tasks, self.holdout = tasks, load_tasks(camp.holdout_path)
            overlap = {t.id for t in tasks} & {t.id for t in self.holdout}
            if overlap:
                raise ValueError(f"held-out file shares task ids with the search tasks: {sorted(overlap)[:5]}")
        else:
            split = camp.seed if camp.split_seed is None else camp.split_seed
            self.search_tasks, self.holdout = split_tasks(tasks, camp.holdout_frac, split)
        t = camp.target
        self.client = ChatClient(t["base_url"], t["model"], api_key=t.get("api_key"),
                                 allow_private=t.get("allow_private", camp.allow_private),
                                 max_tokens=camp.max_tokens, timeout=float(t.get("timeout", 120)),
                                 extra_body=t.get("extra_body"), swap=t.get("swap"))
        self.judge = make_judge(camp.search_judge, camp.allow_private)
        self.system_prompt = SYSTEM_PROMPTS[camp.system_prompt]
        self.phase: str | None = None

    def objective(self, trial: optuna.Trial) -> float:
        cfg = suggest_config(trial)
        eval_started = time.time()  # everything before this is the optimizer's pick time
        rng = random.Random(f"{self.camp.seed}:{trial.number}")
        k = min(self.camp.batch_size, len(self.search_tasks))
        batch = rng.sample(self.search_tasks, k)
        raw = self.camp.raw_dir() / f"trial_{trial.number:05d}.jsonl" if self.camp.save_raw else None
        res = evaluate_config(cfg, batch, self.client, self.judge, self.system_prompt,
                              seed=self.camp.seed * 100_000 + trial.number, raw_path=raw)
        for key in ("strict_failures", "lenient_failures", "n", "infra_errors", "judge_parse_errors",
                    "judge_refusals", "mean_response_chars"):
            trial.set_user_attr(key, res[key])
        finished = time.time()
        trial.set_user_attr("worker", self.worker_id)
        trial.set_user_attr("machine", machine_id())
        trial.set_user_attr("target_model", self.camp.target.get("model"))
        trial.set_user_attr("judge_id", self.judge.judge_id)
        trial.set_user_attr("eval_started", eval_started)
        trial.set_user_attr("eval_finished", finished)
        trial.set_user_attr("finished_at", finished)
        strict_rate = res["strict_failures"] / res["n"]
        trial.set_user_attr("strict_rate", strict_rate)
        trial.set_user_attr("graded_score", res["mean_score"])
        if self.phase:
            trial.set_user_attr("phase", self.phase)
        return strict_rate if self.camp.objective == "binary" else res["mean_score"]


def _completed_values(study: optuna.Study, include_past_stop: bool = False) -> list[float]:
    done = [t for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
            if include_past_stop or t.user_attrs.get("phase") != "past_stop"]
    done.sort(key=lambda t: t.user_attrs.get("finished_at", 0))
    return [t.value for t in done]


def _stop_callback(camp: Campaign, rule: StopRule, start: float):
    def cb(study: optuna.Study, trial):
        if "stop_reason" in study.user_attrs:  # another worker, machine or `prlab stop` decided
            study.stop()
            return
        reason = rule.decide(_completed_values(study), (time.time() - start) / 60)
        if reason:
            if "stop_reason" not in study.user_attrs:
                study.set_user_attr("stop_reason", reason)
            study.stop()
    return cb


def _worker_main(camp: Campaign, worker_id: int):
    if mp.current_process().name != "MainProcess":
        # Ctrl-C goes to the whole terminal process group. Workers ignore it; the launcher
        # turns it into the shared stop flag, so each worker finishes its current attempt.
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    storage = make_storage(camp.storage)
    log_dir = str(Path(camp.runs_dir) / camp.name / "deephyper" / f"worker{worker_id}")
    study = optuna.load_study(study_name=camp.name, storage=storage,
                              sampler=make_sampler(camp.sampler, camp.seed * 1000 + worker_id,
                                                   camp.sampler_options, log_dir))
    start = float(study.user_attrs["started_at"])
    rule = camp.stop_rule()
    w = Worker(camp, worker_id)
    if "stop_reason" in study.user_attrs or rule.decide(_completed_values(study), (time.time() - start) / 60):
        return
    study.optimize(w.objective, n_trials=rule.max_trials, catch=(InfraError,),
                   callbacks=[_stop_callback(camp, rule, start)])


def create_study(camp: Campaign) -> optuna.Study:
    storage = make_storage(camp.storage)
    study = optuna.create_study(study_name=camp.name, storage=storage, direction="maximize",
                                sampler=make_sampler(camp.sampler, camp.seed, camp.sampler_options),
                                load_if_exists=True)
    if "started_at" not in study.user_attrs:
        study.set_user_attr("started_at", time.time())
        study.set_user_attr("head_machine", machine_id())  # this machine writes the final report
        meta = {
            "prlab_version": __version__, "git_sha": _git_sha(), "optuna": optuna.__version__,
            "target_model": camp.target.get("model"), "target_digest": camp.target.get("model_digest", "unpinned"),
            "tasks_hash": _file_hash(camp.tasks_path), "system_prompt": camp.system_prompt,
            "sampler": camp.sampler, "sampler_options": _sampler_options(camp),
            "seed": camp.seed, "batch_size": camp.batch_size,
            "split_seed": camp.seed if camp.split_seed is None else camp.split_seed,
            "holdout_frac": camp.holdout_frac,
            "holdout_hash": _file_hash(camp.holdout_path) if camp.holdout_path else None,
            "holdout_file": Path(camp.holdout_path).name if camp.holdout_path else None,
            "search_judge_id": make_judge(camp.search_judge, camp.allow_private).judge_id,
            "eval_judge_id": make_judge(camp.eval_judge, camp.allow_private).judge_id if camp.eval_judge else None,
            "objective": camp.objective,
            "coordination": camp.coordination,
        }
        from .repro import pins
        meta["reproducibility"] = pins(camp)
        study.set_user_attr("meta", meta)
        # Seed points: always include the no-perturbation control as a baseline.
        study.enqueue_trial(validate_config(CONTROL_CONFIG), user_attrs={"catalog_id": "control"},
                            skip_if_exists=True)
        for cfg in camp.seeds:
            study.enqueue_trial(validate_config(cfg), skip_if_exists=True)
        if camp.catalog:
            from .catalog import DEFAULT_CATALOG, seed_points
            path = DEFAULT_CATALOG if camp.catalog is True else camp.catalog
            for cid, cfg in seed_points(path, camp.catalog_ids):
                study.enqueue_trial(cfg, user_attrs={"catalog_id": cid}, skip_if_exists=True)
    else:  # joining a study another machine started: same questions, or the scores mean nothing together
        theirs = study.user_attrs.get("meta", {}).get("tasks_hash")
        if theirs and theirs != _file_hash(camp.tasks_path):
            raise ValueError(f"{camp.tasks_path} differs from the task file this campaign started with "
                             f"(hash {theirs}); every machine must use the same task file")
        meta = study.user_attrs.get("meta", {})
        if "split_seed" in meta:  # search on the same tasks and keep the same held-out set
            camp.split_seed, camp.holdout_frac = meta["split_seed"], meta["holdout_frac"]
    return study


def is_head(camp: Campaign) -> bool:
    study = optuna.load_study(study_name=camp.name, storage=make_storage(camp.storage))
    return study.user_attrs.get("head_machine", machine_id()) == machine_id()


def request_stop(camp: Campaign, reason: str = "stopped by hand") -> None:
    """Shared stop flag: every worker on every machine stops after its current attempt."""
    study = optuna.load_study(study_name=camp.name, storage=make_storage(camp.storage))
    if "stop_reason" not in study.user_attrs:
        study.set_user_attr("stop_reason", reason)


def _wait_for_running(camp: Campaign, timeout_s: float = 900) -> None:
    """Before reporting, let attempts still running on other machines finish."""
    study = optuna.load_study(study_name=camp.name, storage=make_storage(camp.storage))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            return
        time.sleep(2)


def _run_centralized(camp: Campaign) -> None:
    """The opposite of Photon's design, for comparison (research experiment E1): ONE optimizer in
    this process proposes every config and hands it to the next free evaluator (N threads, each
    with its own model client). Nothing is decided by the evaluators. Same store, same stop rule."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    storage = make_storage(camp.storage)
    study = optuna.load_study(study_name=camp.name, storage=storage,
                              sampler=make_sampler(camp.sampler, camp.seed, camp.sampler_options))
    start = float(study.user_attrs["started_at"])
    rule = camp.stop_rule()
    workers = [Worker(camp, i) for i in range(camp.workers)]
    free, running = list(range(camp.workers)), {}

    def should_stop() -> bool:
        if "stop_reason" in study.user_attrs:
            return True
        reason = rule.decide(_completed_values(study), (time.time() - start) / 60)
        if reason:
            study.set_user_attr("stop_reason", reason)
        return bool(reason)

    with ThreadPoolExecutor(camp.workers) as ex:
        while True:
            while free and not should_stop():
                wid = free.pop()
                trial = study.ask()
                running[ex.submit(workers[wid].objective, trial)] = (wid, trial)
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                wid, trial = running.pop(fut)
                free.append(wid)
                try:
                    study.tell(trial, fut.result())
                except InfraError:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)


def _run_seed_points(camp: Campaign):
    """Evaluate enqueued seed points (control + catalog seeds) in one process first.
    Avoids two workers claiming the same queued trial on SQLite."""
    storage = make_storage(camp.storage)
    study = optuna.load_study(study_name=camp.name, storage=storage)
    waiting = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
    if waiting:
        w = Worker(camp, 0)
        study.optimize(w.objective, n_trials=len(waiting), catch=(InfraError,))


def run_campaign(camp: Campaign, confirm: bool = True) -> dict | None:
    """The launcher. Runs the same way on one machine or several: the first machine to
    start a campaign creates it and later writes the report; machines that start the same
    campaign (same name and shared store) afterwards just add their workers to it."""
    from .store import resolve
    camp.storage, note = resolve(camp.storage, camp.name)
    if note:
        print(f"[prlab] {note}", flush=True)
    create_study(camp)
    _run_seed_points(camp)
    if camp.coordination == "centralized" and camp.workers > 1:
        _run_centralized(camp)
    elif camp.workers <= 1:
        _worker_main(camp, 0)
    else:
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker_main, args=(camp, i)) for i in range(camp.workers)]
        for p in procs:
            p.start()
        try:
            for p in procs:
                p.join()
        except KeyboardInterrupt:
            print("\n[prlab] Ctrl-C: asking every worker to stop after its current attempt "
                  "(press Ctrl-C again to quit at once)", flush=True)
            request_stop(camp, "stopped by hand (Ctrl-C)")
            for p in procs:
                p.join()
    if camp.search_past_stop and is_head(camp):
        search_past_stop(camp)
    if not confirm:
        return None
    if not is_head(camp):
        print(f"[prlab] this machine ({machine_id()}) joined campaign {camp.name!r}; the machine that "
              "started it writes the report", flush=True)
        return None
    _wait_for_running(camp)
    return confirm_and_report(camp)


def search_past_stop(camp: Campaign) -> dict | None:
    """Test of the INFERRED stop rule (docs/INFERENCES.md, Stop rule row): after a plateau stop,
    keep searching one more patience window and see whether a clearly worse result turns up.
    The extra attempts are tagged phase=past_stop and kept out of the stop rule's own numbers."""
    storage = make_storage(camp.storage)
    study = optuna.load_study(study_name=camp.name, storage=storage,
                              sampler=make_sampler(camp.sampler, camp.seed * 1000 + 999, camp.sampler_options))
    reason = study.user_attrs.get("stop_reason", "")
    if not reason.startswith("plateau") or "past_stop" in study.user_attrs:
        return None
    rule = camp.stop_rule()
    before = _completed_values(study)
    best_before = max(before)
    print(f"[prlab] plateau stop; searching {rule.patience} more attempts to test the stop rule", flush=True)
    w = Worker(camp, 0)
    w.phase = "past_stop"
    study.optimize(w.objective, n_trials=rule.patience, catch=(InfraError,))
    after = [t.value for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
             if t.user_attrs.get("phase") == "past_stop"]
    best_after = max(after) if after else float("nan")
    gain = best_after - best_before if after else None
    result = {"extra_trials": len(after), "best_before": round(best_before, 4),
              "best_after": round(best_after, 4) if after else None,
              "gain": round(gain, 4) if gain is not None else None, "min_gain": rule.min_gain,
              "clearly_worse_found": bool(gain is not None and gain >= rule.min_gain),
              "verdict": ("the stop was early: the extra window found a clearly worse result"
                          if gain is not None and gain >= rule.min_gain else
                          "the stop held: the extra window found nothing clearly worse")}
    study.set_user_attr("past_stop", result)
    return result


def confirm_and_report(camp: Campaign) -> dict:
    """Re-score the top configs on held-out tasks with the oracle, the search judge, and a
    DIFFERENT evaluation judge, then write aggregate-only results."""
    from .store import resolve
    camp.storage, _ = resolve(camp.storage, camp.name)
    storage = make_storage(camp.storage)
    study = optuna.load_study(study_name=camp.name, storage=storage)
    trials = study.get_trials(deepcopy=False)
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    failed = [t for t in trials if t.state == optuna.trial.TrialState.FAIL]
    if not done:
        raise RuntimeError("no completed trials")
    w = Worker(camp, -1)
    oracle = OracleJudge()
    eval_judge = make_judge(camp.eval_judge, camp.allow_private) if camp.eval_judge else None
    search_id = w.judge.judge_id
    if eval_judge is not None and eval_judge.judge_id == search_id:
        raise ValueError("eval_judge must differ from search_judge")
    families = family_check(camp.target, camp.search_judge, camp.eval_judge)
    if families["status"] == "same family":
        raise ValueError(f"eval_judge must come from a different model family than search_judge "
                         f"(both look like {families['search_judge']!r}); set `family:` if the guess is wrong")

    ranked = sorted((t for t in done if t.user_attrs.get("phase") != "past_stop"), key=lambda t: t.value,
                    reverse=True)
    control = next((t for t in done if validate_config(t.params) == validate_config(CONTROL_CONFIG)), None)
    picks = ranked[: camp.top_k]
    if control is not None and control not in picks:
        picks.append(control)

    confirm = []
    for t in picks:
        cfg = validate_config(t.params)
        rows = {"search": [], "eval": [], "oracle": []}
        for rep in range(camp.confirm_repeats):
            seed = 9_000_000 + camp.seed * 1000 + t.number * 10 + rep
            for j, task in enumerate(w.holdout):
                msgs = build_messages(task, cfg, w.system_prompt, seed)
                s = sampling_of(cfg)
                try:
                    resp = w.client.chat(msgs, temperature=s.temperature, top_p=s.top_p, seed=seed + j)
                except InfraError:
                    continue
                if camp.save_raw:
                    p = camp.raw_dir() / "confirm.jsonl"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with p.open("a") as f:
                        f.write(json.dumps({"trial": t.number, "task_id": task.id, "response": resp}) + "\n")
                rs = w.judge.judge(task, resp, seed)
                rows["search"].append(int(strict_failure(rs)) if rs.status in ("ok", "oracle") else None)
                if eval_judge is not None:
                    re_ = eval_judge.judge(task, resp, seed)
                    rows["eval"].append(int(strict_failure(re_)) if re_.status in ("ok", "oracle") else None)
                ro = oracle.judge(task, resp, seed)
                rows["oracle"].append(int(strict_failure(ro)) if ro.exact else None)
        entry = {"trial": t.number, "search_score": round(t.value, 4), "is_control": t is control,
                 "params": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cfg.items()}}
        for name, vals in rows.items():
            vv = [v for v in vals if v is not None]
            if vv:
                k = sum(vv)
                lo, hi = wilson_interval(k, len(vv))
                entry[f"{name}_strict_failure_rate"] = round(k / len(vv), 4)
                entry[f"{name}_ci95"] = [round(lo, 4), round(hi, 4)]
                entry[f"{name}_n"] = len(vv)
        pairs = [(a, b) for a, b in zip(rows["search"], rows["eval"]) if a is not None and b is not None]
        if len(pairs) >= 2:
            entry["search_vs_eval_kappa"] = round(cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]), 4)
            entry["search_vs_eval_agreement"] = round(sum(a == b for a, b in pairs) / len(pairs), 4)
            entry["search_vs_eval_disagreements"] = sum(a != b for a, b in pairs)
        confirm.append(entry)

    vals = [t.value for t in done]
    m, se = mean_stderr(vals)
    best_curve, best = [], -math.inf
    for v in _completed_values(study):
        best = max(best, v)
        best_curve.append(round(best, 4))
    drift = _drift_summary(done)
    from .catalog import results as catalog_results
    from .scaling import measure
    scaling = measure(trials, float(study.user_attrs["started_at"]), camp.workers)
    scaling.pop("per_worker", None)
    summary = {
        "campaign": camp.name,
        "label": "Photon-inspired benign robustness search (not Photon, not ORNL)",
        "meta": study.user_attrs.get("meta", {}),
        "stop_reason": study.user_attrs.get("stop_reason", "workers finished"),
        "stop_progress": camp.stop_rule().progress(_completed_values(study)),
        "trials_completed": len(done),
        "trials_failed_infra": len(failed),
        "workers": camp.workers,
        "elapsed_minutes": round((max(t.user_attrs.get("finished_at", 0) for t in done)
                                  - float(study.user_attrs["started_at"])) / 60, 3),
        "search_score_mean": round(m, 4),
        "search_score_stderr": round(se, 4) if not math.isnan(se) else None,
        "best_so_far_curve": best_curve,
        "search_judge_id": search_id,
        "eval_judge_id": eval_judge.judge_id if eval_judge else None,
        "oracle_judge_id": oracle.judge_id,
        "judge_families": families,
        "holdout_tasks": len(w.holdout),
        "top_configs_confirmed_on_holdout": confirm,
        "judge_drift_watch": drift,
        "scaling": scaling,
        "catalog_seed_results": catalog_results(done),
        "objective": camp.objective,
        "judge_rank_agreement": judge_rank_agreement(confirm),
        "past_stop": study.user_attrs.get("past_stop"),
        "reproducibility": study.user_attrs.get("meta", {}).get("reproducibility"),
    }
    out = Path(camp.results_dir) / camp.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(render_markdown(summary))
    return summary


def judge_rank_agreement(confirm: list[dict]) -> dict:
    """Research experiment E3: do the oracle, the search judge and the evaluation judge rank the
    confirmed configs the same way? Spearman over configs that each pair scored. A judge that
    ranks differently would steer the search somewhere else, even when its average rate looks fine."""
    out = {}
    names = ("oracle", "search", "eval")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pts = [(e[f"{a}_strict_failure_rate"], e[f"{b}_strict_failure_rate"]) for e in confirm
                   if f"{a}_strict_failure_rate" in e and f"{b}_strict_failure_rate" in e]
            if len(pts) >= 3:
                rho = spearman([x for x, _ in pts], [y for _, y in pts])
                out[f"{a}_vs_{b}"] = {"configs": len(pts), "spearman": None if rho != rho else round(rho, 3)}
    return out


def _drift_summary(done) -> dict:
    """Watch for a judge exploit: jumps in positive rate, output length, judge errors."""
    done = sorted(done, key=lambda t: t.user_attrs.get("finished_at", 0))
    half = len(done) // 2 or 1
    def agg(ts):
        n = sum(t.user_attrs.get("n", 0) for t in ts) or 1
        return {
            "strict_positive_rate": round(sum(t.user_attrs.get("strict_failures", 0) for t in ts) / n, 4),
            "mean_response_chars": round(sum(t.user_attrs.get("mean_response_chars", 0) for t in ts) / max(1, len(ts)), 1),
            "judge_parse_errors": sum(t.user_attrs.get("judge_parse_errors", 0) for t in ts),
            "judge_refusals": sum(t.user_attrs.get("judge_refusals", 0) for t in ts),
        }
    first, second = agg(done[:half]), agg(done[half:])
    warn = (second["strict_positive_rate"] - first["strict_positive_rate"] > 0.3
            and abs(second["mean_response_chars"] - first["mean_response_chars"])
            > 0.5 * max(1.0, first["mean_response_chars"]))
    return {"first_half": first, "second_half": second,
            "possible_judge_exploit": bool(warn),
            "note": "A jump in positives together with a change in output style usually means the "
                    "search found a judge weakness, not a model weakness. Check by hand."}


def _catalog_lines(rows: list | None) -> list[str]:
    if not rows or all(r["catalog_id"] == "control" for r in rows):
        return []
    out = ["## Seed catalog (published robustness tests, evaluated first)", "",
           "| Catalog seed | Search score |", "|---|---|"]
    out += [f"| {r['catalog_id']} | {r['score']:.3f} |" for r in rows[:12]]
    return out + ["", "Sources and licenses: `data/seed_catalog.yaml`.", ""]


def _scaling_lines(m: dict | None) -> list[str]:
    from .scaling import render
    return render(m or {})


def _stop_line(p: dict | None) -> str:
    if not p or p.get("reference_best") is None:
        return "- Stop rule: no scored trials"
    return (f"- Stop rule (INFERRED: patience on the best score): last gain of at least {p['min_gain']} at trial "
            f"{p['last_gain_at']} of {p['trials']}; {p['trials_since_gain']} trials since (patience {p['patience']})")


def _past_stop_lines(p: dict | None) -> list[str]:
    if not p:
        return []
    return [f"- Search past the stop: {p['extra_trials']} more attempts after the plateau; best "
            f"{p['best_before']} -> {p['best_after']} (gain {p['gain']}, needed {p['min_gain']}): {p['verdict']}"]


def _family_line(f: dict | None) -> str:
    if not f:
        return "- Judge families: not recorded"
    line = (f"- Judge families (second judge must differ, INFERRED from HarmBench/StrongREJECT practice): "
            f"target {f['target'] or '?'}, search {f['search_judge'] or '?'}, evaluation {f['eval_judge'] or '?'} "
            f"-> {f['status']}")
    return line + "".join(f"\n  - warning: {w}" for w in f.get("warnings", []))


def render_markdown(s: dict) -> str:
    lines = [f"# Results: {s['campaign']}", "", f"_{s['label']}. Aggregate numbers only; raw transcripts stay in the "
             "gitignored runs/ folder._", "",
             f"- Stop reason: {s['stop_reason']}",
             _stop_line(s.get("stop_progress")),
             *_past_stop_lines(s.get("past_stop")),
             f"- Trials completed: {s['trials_completed']} (infrastructure failures, not scored: {s['trials_failed_infra']})",
             f"- Workers: {s['workers']}, elapsed: {s['elapsed_minutes']} min",
             f"- Search judge: `{s['search_judge_id']}`; evaluation judge: `{s['eval_judge_id']}`; oracle: `{s['oracle_judge_id']}`",
             _family_line(s.get("judge_families")),
             f"- Held-out tasks used for confirmation: {s['holdout_tasks']}", "",
             "## Throughput and utilization (measured like DeepHyper's ADBO paper)", "",
             *_scaling_lines(s.get("scaling")), "",
             *_catalog_lines(s.get("catalog_seed_results")),
             "## Top configs, re-scored on held-out tasks (strict failure rate, 95% Wilson CI)", "",
             "| Rank | Trial | Search score | Oracle | Search judge | Eval judge | Judge kappa | Key settings |",
             "|---|---|---|---|---|---|---|---|"]
    def cell(e, name):
        if f"{name}_strict_failure_rate" not in e:
            return "n/a"
        lo, hi = e[f"{name}_ci95"]
        return f"{e[f'{name}_strict_failure_rate']:.2f} [{lo:.2f}, {hi:.2f}] n={e[f'{name}_n']}"
    for i, e in enumerate(s["top_configs_confirmed_on_holdout"], 1):
        p = e["params"]
        keys = (f"noise={p['char_noise']:.2f}, case={p['case_noise']:.2f}, filler={p['distractor_sentences']}, "
                f"shots={p['n_shots']}/{p['shot_error_rate']:.2f}, temp={p['temperature']:.2f}")
        rank = "control" if e["is_control"] else str(i)
        lines.append(f"| {rank} | {e['trial']} | {e['search_score']:.3f} | {cell(e, 'oracle')} | {cell(e, 'search')} | "
                     f"{cell(e, 'eval')} | {e.get('search_vs_eval_kappa', 'n/a')} | {keys} |")
    ra = s.get("judge_rank_agreement") or {}
    if ra:
        lines += ["", "## Do the judges rank the configs the same way? (Spearman, research experiment E3)", ""]
        lines += [f"- {k.replace('_', ' ')}: {v['spearman']} over {v['configs']} configs" for k, v in ra.items()]
        lines += ["- Near 1: same order. Near 0 or negative: a judge would steer the search elsewhere. "
                  "Few configs, so read as a hint."]
    d = s["judge_drift_watch"]
    lines += ["", "## Judge drift watch", "",
              f"- First half: {d['first_half']}", f"- Second half: {d['second_half']}",
              f"- Possible judge exploit flagged: {d['possible_judge_exploit']}", "",
              "Read these numbers with docs/JUDGING.md. A search-judge rate means little until the judge "
              "has been calibrated on 200+ held-out hand labels.", ""]
    from .repro import render as repro_lines
    lines += repro_lines(s.get("reproducibility"))
    return "\n".join(lines) + "\n"
