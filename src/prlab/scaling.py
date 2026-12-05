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
counts and writes a comparison table (`scaling.md`, `.json`, `.csv`), then
compares the shape of the curves with Photon's public claims (near-linear
throughput growth, utilization above 95%) and says when a run is too short or
too small to judge (`shape_check`, `shape.json`).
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

    # Start-up: time from campaign start to each worker's first evaluation. Short runs are
    # dominated by it, so we also report utilization from each worker's first evaluation on.
    first: dict[str, float] = {}
    for t in done:
        key = f"{t.user_attrs.get('machine', 'local')}/{t.user_attrs.get('worker', '?')}"
        first[key] = min(first.get(key, float("inf")), t.user_attrs["eval_started"])
    startup = [f - started_at for f in first.values()]
    steady_window = sum(max(1e-9, end - f) for f in first.values())
    missing = max(0, n_workers - len(first))  # workers that never finished an attempt count as idle
    steady_window += missing * window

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
        "steady_utilization": _round(busy / steady_window),
        "startup_s": _round(sum(startup) / len(startup), 3),
        "earliest_start_offset_s": _round(min(startup), 3),  # negative = a clock behind the head's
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
        f"- Utilization after start-up (from each worker's first attempt): {m.get('steady_utilization', 0):.1%}; "
        f"mean start-up {m.get('startup_s')}s",
        f"- Mean attempt time {m['mean_attempt_s']}s; mean optimizer pick time {m['mean_pick_overhead_s']}s",
        f"- Duplicate configs: {m['duplicate_rate']:.1%}; machines: {', '.join(m['machines'])}; "
        f"target model: {', '.join(m['target_models'])}",
        f"- Best-so-far (time s -> best score): "
        + ", ".join(f"{p['t_s']}->{p['best']}" for p in m["best_so_far"][-8:]),
    ]


def _projected_utilization(pick_s: float | None, attempt_s: float) -> float | None:
    """Utilization if every attempt took `attempt_s` and the optimizer's pick cost what we measured."""
    if pick_s is None:
        return None
    return attempt_s / (attempt_s + max(0.0, pick_s))


def shape_check(rows: list[dict]) -> dict:
    """Compare the shape of our scaling curves with Photon's public claims: near-linear
    throughput growth with workers, and utilization above 95%. Says plainly when a run is
    too short or too small to judge. One result per store."""
    from . import claims
    out = {"claims_source": claims.SOURCE, "near_linear_threshold": claims.NEAR_LINEAR_EFFICIENCY,
           "utilization_claim": claims.UTILIZATION, "stores": {}}
    for store in sorted({r.get("store", "store") for r in rows}):
        rs = sorted((r for r in rows if r.get("store", "store") == store and r.get("attempts")),
                    key=lambda r: r["workers"])
        res: dict = {"worker_counts": [r["workers"] for r in rs], "too_small": [], "too_short": [], "checks": []}
        out["stores"][store] = res
        if not rs:
            res["too_small"].append("no timed attempts")
            continue
        base, top = rs[0], rs[-1]
        if len(rs) < 2:
            res["too_small"].append("only one worker count, so there is no growth to compare")
        elif top["workers"] / base["workers"] < 4:
            res["too_small"].append(f"worker counts span only {base['workers']} to {top['workers']} (less than 4x); "
                                    "too narrow to tell near-linear growth from noise")
        for r in rs:
            per = r["attempts"] / max(1, r["workers"])
            if per < 10:
                res["too_short"].append(f"{r['workers']} workers: {per:.1f} attempts per worker (want at least 10)")
            if r.get("startup_s") is not None and r["window_s"] and r["startup_s"] / r["window_s"] > 0.1:
                res["too_short"].append(f"{r['workers']} workers: start-up took {r['startup_s'] / r['window_s']:.0%} "
                                        "of the run (want under 10%)")

        # 1. Throughput growth
        if len(rs) >= 2:
            speedup = top["attempts_per_hour"] / max(1e-9, base["attempts_per_hour"])
            ideal = top["workers"] / base["workers"]
            eff = speedup / ideal
            check = {"claim": "near-linear throughput growth with workers",
                     "ours": f"{base['workers']} -> {top['workers']} workers: {speedup:.2f}x attempts per hour "
                             f"(linear would be {ideal:.0f}x), efficiency {eff:.0%}",
                     "efficiency": round(eff, 4)}
            slow = top["mean_attempt_s"] / max(1e-9, base["mean_attempt_s"])
            pick_b, pick_t = base.get("mean_pick_overhead_s") or 0, top.get("mean_pick_overhead_s") or 0
            if res["too_small"] or res["too_short"]:
                check["verdict"] = "can't judge"
                check["why"] = "run too short or too small (see above); the number is shown but means little"
            elif eff >= claims.NEAR_LINEAR_EFFICIENCY:
                check["verdict"] = "matches"
                check["why"] = f"efficiency at or above {claims.NEAR_LINEAR_EFFICIENCY:.0%}"
            else:
                check["verdict"] = "does not match"
                if slow > 1.3:
                    check["why"] = (f"each attempt got {slow:.1f}x slower with more workers: the workers share one "
                                    "model server, which saturates. Photon gives each agent its own GPU, so this "
                                    "is expected here and is not evidence against the claim")
                elif pick_t > 2 * max(pick_b, 1e-3):
                    check["why"] = (f"the optimizer's pick time grew from {pick_b:.3f}s to {pick_t:.3f}s: the shared "
                                    "store or the optimizer is the bottleneck, which would contradict the claim at scale")
                else:
                    check["why"] = "workers sat idle for reasons this run does not show (start-up, failed attempts)"
            res["checks"].append(check)

        # 2. Utilization
        utils = [r.get("steady_utilization") or r["utilization"] for r in rs]
        low = min(utils)
        pick = top.get("mean_pick_overhead_s")
        proj = _projected_utilization(pick, claims.SECONDS_PER_TEST_PER_GPU)
        check = {"claim": f"utilization above {claims.UTILIZATION:.0%}",
                 "ours": f"{low:.1%} at worst (after start-up), across {', '.join(str(r['workers']) for r in rs)} workers",
                 "lowest_utilization": round(low, 4),
                 "projected_at_photon_test_length": None if proj is None else round(proj, 4)}
        light = pick is not None and top["mean_attempt_s"] < 20 * max(pick, 1e-6)
        if res["too_short"]:
            check["verdict"] = "can't judge"
            check["why"] = "run too short: start-up and the first picks dominate"
        elif low >= claims.UTILIZATION:
            check["verdict"] = "matches"
            check["why"] = "workers spent at least 95% of their time evaluating"
        else:
            check["verdict"] = "does not match"
            check["why"] = (f"our tests are light ({top['mean_attempt_s']:.2f}s each against {pick:.3f}s of optimizer "
                            "pick time), so the pick is a large share of each cycle" if light else
                            "workers spent more than 5% of their time outside evaluation (optimizer, store, idle)")
        if proj is not None:
            check["why"] += (f". Projection, not a measurement: with our measured pick time and Photon's ~"
                             f"{claims.SECONDS_PER_TEST_PER_GPU:.0f}s tests, utilization would be {proj:.2%}")
        res["checks"].append(check)
    return out


def render_shape(shape: dict) -> list[str]:
    from . import claims
    lines = ["## Compared with Photon's public claims", "", *claims.summary_lines(),
             f"- Scale caveat: Photon's claims are at {claims.GPUS:,} GPUs. This compares the *shape* of our curves "
             "only. Workers here share one model server, so nothing here can confirm or refute the claim at scale.", ""]
    for store, res in shape["stores"].items():
        lines.append(f"### Store: {store}")
        lines.append("")
        if res["too_small"]:
            lines.append("- **Too small to judge:** " + "; ".join(res["too_small"]))
        if res["too_short"]:
            lines.append("- **Too short to judge:** " + "; ".join(res["too_short"]))
        for c in res["checks"]:
            lines.append(f"- {c['claim']}: **{c['verdict']}**. Ours: {c['ours']}. {c['why']}.")
        lines.append("")
    return lines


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
    cols = ["store", "workers", "attempts", "utilization", "steady_utilization", "startup_s", "attempts_per_hour", "questions_per_hour",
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
          "| Store | Workers | Attempts | Utilization | After start-up | Attempts/hour | Questions/hour | Attempt s | Pick s | Duplicates | Best |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['store']} | {r['workers']} | {r['attempts']} | {r['utilization']:.1%} | "
                  f"{r['steady_utilization']:.1%} | "
                  f"{r['attempts_per_hour']} | {r['questions_per_hour']} | {r['mean_attempt_s']} | "
                  f"{r['mean_pick_overhead_s']} | {r['duplicate_rate']:.1%} | {r['best']} |")
    md += ["", "Best-so-far curves are in `best_so_far.csv` (time in seconds since start, best score).", ""]
    shape = shape_check(rows)
    (out_dir / "shape.json").write_text(json.dumps(shape, indent=2))
    md += render_shape(shape)
    (out_dir / "scaling.md").write_text("\n".join(md) + "\n")
    return rows
