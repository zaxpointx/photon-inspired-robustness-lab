"""Measurements in the style of DeepHyper's decentralized-search scaling paper (ADBO).

ADBO reports, for each number of workers: worker utilization (the share of each
worker's time spent evaluating rather than waiting for the optimizer or the
store), evaluations per hour, the best-so-far curve over time, and how often a
configuration was evaluated twice. Photon's public claims ("above 95% resource
utilization", "60,000 prompts per hour") are the same kind of number. This module
computes them from what every trial records in the shared store:

  eval_started / eval_finished   wall-clock seconds around the model + judge work
  worker, machine                who ran it
  n                              questions asked in the attempt

Time a worker spends outside [eval_started, eval_finished] is overhead: the
optimizer picking the next config, reading the store, writing results.

`prlab scaling CONFIG --workers 1 2 4` runs the same campaign at several worker
counts and writes a comparison table (`scaling.md`, `.json`, `.csv`).
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import optuna


def _round(x, n=4):
    return None if x is None else round(x, n)


def measure(trials: list, started_at: float, workers: int | None = None) -> dict:
    """Scaling numbers for one campaign from its trials (Optuna FrozenTrials)."""
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE
            and "eval_started" in t.user_attrs and "eval_finished" in t.user_attrs]
    failed = [t for t in trials if t.state == optuna.trial.TrialState.FAIL]
    if not done:
        return {"attempts": 0}
    done.sort(key=lambda t: t.user_attrs["eval_finished"])
    end = done[-1].user_attrs["eval_finished"]
    window = max(1e-9, end - started_at)

    per_worker: dict[str, dict] = {}
    for t in done:
        key = f"{t.user_attrs.get('machine', 'local')}/{t.user_attrs.get('worker', '?')}"
        w = per_worker.setdefault(key, {"attempts": 0, "busy_s": 0.0, "questions": 0})
        w["attempts"] += 1
        w["busy_s"] += t.user_attrs["eval_finished"] - t.user_attrs["eval_started"]
        w["questions"] += int(t.user_attrs.get("n", 0))
    n_workers = workers or len(per_worker)
    busy = sum(w["busy_s"] for w in per_worker.values())
    for w in per_worker.values():
        w["utilization"] = _round(w["busy_s"] / window)
        w["busy_s"] = _round(w["busy_s"], 2)

    # Time from a trial being opened to its evaluation starting = the optimizer's pick time.
    picks = [t.user_attrs["eval_started"] - t.datetime_start.timestamp()
             for t in done if t.datetime_start is not None]

    best, curve = float("-inf"), []
    for i, t in enumerate(done, 1):
        if t.value > best:
            best = t.value
            curve.append({"t_s": _round(t.user_attrs["eval_finished"] - started_at, 2),
                          "attempt": i, "best": _round(best)})

    seen, dupes = set(), 0
    for t in done:
        sig = json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in sorted(t.params.items())})
        dupes += sig in seen
        seen.add(sig)

    questions = sum(int(t.user_attrs.get("n", 0)) for t in done)
    machines = sorted({str(t.user_attrs.get("machine", "local")) for t in done})
    models = sorted({str(t.user_attrs.get("target_model", "?")) for t in done})
    return {
        "workers": n_workers,
        "machines": machines,
        "target_models": models,
        "attempts": len(done),
        "attempts_failed_infra": len(failed),
        "window_s": _round(window, 2),
        "utilization": _round(busy / (n_workers * window)),
        "attempts_per_hour": _round(len(done) / window * 3600, 1),
        "questions_per_hour": _round(questions / window * 3600, 1),
        "mean_attempt_s": _round(busy / len(done), 3),
        "mean_pick_overhead_s": _round(sum(picks) / len(picks), 4) if picks else None,
        "duplicate_rate": _round(dupes / len(done)),
        "best": _round(best),
        "best_so_far": curve,
        "per_worker": per_worker,
    }


def render(m: dict) -> list[str]:
    if not m.get("attempts"):
        return ["- No timed attempts."]
    return [
        f"- Utilization (share of worker time spent evaluating, ADBO's measure): {m['utilization']:.1%}",
        f"- Attempts per hour: {m['attempts_per_hour']}; questions to the target per hour: {m['questions_per_hour']}",
        f"- Mean attempt time {m['mean_attempt_s']}s; mean optimizer pick time {m['mean_pick_overhead_s']}s",
        f"- Duplicate configs: {m['duplicate_rate']:.1%}; machines: {', '.join(m['machines'])}; "
        f"target model: {', '.join(m['target_models'])}",
        f"- Best-so-far (time s -> best score): "
        + ", ".join(f"{p['t_s']}->{p['best']}" for p in m["best_so_far"][-8:]),
    ]


def scaling_experiment(base, worker_counts: list[int], budget: int, out_dir: Path,
                       store_urls: dict[str, str] | None = None) -> list[dict]:
    """Run the same campaign at several worker counts (and optionally several stores).

    `store_urls` maps a label to a storage URL template containing `{name}`, e.g.
    {"sqlite": "sqlite:///runs/{name}.db", "redis": "redis://127.0.0.1:6379/0"}.
    """
    from .campaign import make_storage, run_campaign
    from .stoprule import StopRule  # noqa: F401  (stop settings come from the config)

    store_urls = store_urls or {"store": base.storage}
    rows = []
    for label, url in store_urls.items():
        for n in worker_counts:
            name = f"{base.name}-{label}-w{n}-{int(time.time())}"
            stop = {k: v for k, v in base.stop.items() if k != "window"}
            stop.update(min_trials=budget, max_trials=budget, patience=10 ** 6)
            camp = replace(base, name=name, workers=n, storage=url.format(name=name), stop=stop)
            run_campaign(camp, confirm=False)
            study = optuna.load_study(study_name=name, storage=make_storage(camp.storage))
            m = measure(study.get_trials(deepcopy=False), float(study.user_attrs["started_at"]), n)
            m.update({"store": label, "campaign": name})
            rows.append(m)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scaling.json").write_text(json.dumps(rows, indent=2))
    cols = ["store", "workers", "attempts", "utilization", "attempts_per_hour", "questions_per_hour",
            "mean_attempt_s", "mean_pick_overhead_s", "duplicate_rate", "best"]
    with (out_dir / "scaling.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    with (out_dir / "best_so_far.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["store", "workers", "t_s", "attempt", "best"])
        for r in rows:
            for p in r.get("best_so_far", []):
                wr.writerow([r["store"], r["workers"], p["t_s"], p["attempt"], p["best"]])
    md = ["# Scaling measurements", "",
          "Same campaign, same attempt budget, different worker counts (and stores). Measured like DeepHyper's "
          "ADBO paper: utilization is the share of each worker's time spent evaluating. Aggregate numbers only.", "",
          "| Store | Workers | Attempts | Utilization | Attempts/hour | Questions/hour | Attempt s | Pick s | Duplicates | Best |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['store']} | {r['workers']} | {r['attempts']} | {r['utilization']:.1%} | "
                  f"{r['attempts_per_hour']} | {r['questions_per_hour']} | {r['mean_attempt_s']} | "
                  f"{r['mean_pick_overhead_s']} | {r['duplicate_rate']:.1%} | {r['best']} |")
    md += ["", "Best-so-far curves are in `best_so_far.csv` (time in seconds since start, best score)."]
    (out_dir / "scaling.md").write_text("\n".join(md) + "\n")
    return rows
