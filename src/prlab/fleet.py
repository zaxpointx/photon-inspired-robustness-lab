"""Fleet health: who is working on a shared campaign, and is anyone stuck.

The distributed pieces already exist: the shared store (`store.py`), many workers
sharing one Optuna study (`campaign.py`), per-attempt metadata (worker, machine,
model, judge, timings), Optuna's heartbeat and failed-trial retry for recovery, and
the consolidated report and consistency check. What was missing is a live view across
machines while a run is going, and a quick after-the-fact breakdown per machine.

`prlab fleet CONFIG [--name NAME] [--stale-after S] [--json]` reads the shared store
and reports, per machine and per worker: attempts completed, failed and running, the
questions sent, mean attempt time, and when each was last seen. An attempt that has
been running longer than `--stale-after` (default: 3x the store's grace period, so a
crashed worker shows up after Optuna would have given up on its heartbeat) is flagged.
Numbers only; no prompt or response text is read.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

DEFAULT_STALE_AFTER = 270.0  # 3x Optuna's 90 s grace_period in store.make_storage


def _attempt_seconds(t) -> float | None:
    a, b = t.user_attrs.get("eval_started"), t.user_attrs.get("eval_finished")
    if a and b:
        return b - a
    return None


def health(trials: list, *, now: float | None = None, workers_configured: int | None = None,
           stale_after: float = DEFAULT_STALE_AFTER) -> dict:
    """Pure function over a study's trials. Returns per-machine/worker counts, last-seen and stalls.

    Each trial is an Optuna FrozenTrial (or anything with .state.name, .user_attrs,
    .datetime_start). RUNNING trials older than stale_after are flagged as stalled.
    """
    now = time.time() if now is None else now
    machines: dict[str, dict] = {}
    stalled: list[dict] = []
    running_total = failed_total = complete_total = 0

    for t in trials:
        state = getattr(t.state, "name", str(t.state))
        attrs = t.user_attrs
        machine = attrs.get("machine", "unknown")
        worker = attrs.get("worker", "?")
        m = machines.setdefault(machine, {
            "machine": machine, "workers": {}, "complete": 0, "failed": 0, "running": 0,
            "questions": 0, "attempt_seconds": [], "last_seen": 0.0, "models": set()})
        w = m["workers"].setdefault(worker, {"worker": worker, "complete": 0, "failed": 0, "running": 0,
                                             "last_seen": 0.0})
        if attrs.get("target_model"):
            m["models"].add(attrs["target_model"])

        if state == "COMPLETE":
            complete_total += 1
            m["complete"] += 1
            w["complete"] += 1
            m["questions"] += attrs.get("n", 0) or 0
            secs = _attempt_seconds(t)
            if secs is not None:
                m["attempt_seconds"].append(secs)
            seen = attrs.get("finished_at") or attrs.get("eval_finished") or 0.0
            m["last_seen"] = max(m["last_seen"], seen)
            w["last_seen"] = max(w["last_seen"], seen)
        elif state == "FAIL":
            failed_total += 1
            m["failed"] += 1
            w["failed"] += 1
        elif state == "RUNNING":
            running_total += 1
            m["running"] += 1
            w["running"] += 1
            start = t.datetime_start.timestamp() if getattr(t, "datetime_start", None) else None
            age = (now - start) if start else None
            m["last_seen"] = max(m["last_seen"], start or 0.0)
            w["last_seen"] = max(w["last_seen"], start or 0.0)
            if age is not None and age > stale_after:
                stalled.append({"machine": machine, "worker": worker,
                                "trial": getattr(t, "number", None), "age_s": round(age, 1)})

    out_machines = []
    for m in machines.values():
        secs = m["attempt_seconds"]
        out_machines.append({
            "machine": m["machine"],
            "workers_seen": len(m["workers"]),
            "complete": m["complete"], "failed": m["failed"], "running": m["running"],
            "questions": m["questions"],
            "mean_attempt_s": round(sum(secs) / len(secs), 2) if secs else None,
            "models": sorted(m["models"]),
            "last_seen": round(m["last_seen"], 1) if m["last_seen"] else None,
            "last_seen_ago_s": round(now - m["last_seen"], 1) if m["last_seen"] else None,
            "workers": sorted(m["workers"].values(), key=lambda x: str(x["worker"])),
        })
    out_machines.sort(key=lambda x: x["machine"])

    return {
        "now": round(now, 1),
        "machines": out_machines,
        "totals": {"machines": len(out_machines),
                   "workers_seen": sum(mm["workers_seen"] for mm in out_machines),
                   "complete": complete_total, "failed": failed_total, "running": running_total},
        "workers_configured_here": workers_configured,
        "stale_after_s": stale_after,
        "stalled": sorted(stalled, key=lambda x: -x["age_s"]),
    }


def _ago(seconds: float | None) -> str:
    if seconds is None:
        return "never"
    if seconds < 90:
        return f"{int(seconds)}s ago"
    if seconds < 5400:
        return f"{int(seconds / 60)}m ago"
    return f"{seconds / 3600:.1f}h ago"


def render(h: dict, campaign: str, stop_reason: str | None = None) -> str:
    t = h["totals"]
    lines = [f"# Fleet: {campaign}", ""]
    if stop_reason:
        lines.append(f"Stop flag set: {stop_reason}. Workers finish their current attempt, then stop.")
        lines.append("")
    lines.append(f"{t['machines']} machine(s), {t['workers_seen']} worker(s) seen. "
                 f"Attempts: {t['complete']} complete, {t['running']} running, {t['failed']} failed.")
    cfg = h.get("workers_configured_here")
    if cfg is not None:
        lines.append(f"This machine's config asks for {cfg} worker(s).")
    lines += ["", "| Machine | Workers | Complete | Running | Failed | Questions | Mean attempt | Last seen |",
              "|---|---|---|---|---|---|---|---|"]
    for m in h["machines"]:
        mean = f"{m['mean_attempt_s']:.1f}s" if m["mean_attempt_s"] is not None else "-"
        lines.append(f"| {m['machine']} | {m['workers_seen']} | {m['complete']} | {m['running']} | "
                     f"{m['failed']} | {m['questions']} | {mean} | {_ago(m['last_seen_ago_s'])} |")
    if h["stalled"]:
        lines += ["", f"**Stalled attempts** (running over {int(h['stale_after_s'])}s; a crashed or wedged "
                  "worker. Optuna's heartbeat lets another worker retry the trial):"]
        for s in h["stalled"]:
            lines.append(f"- {s['machine']} worker {s['worker']} trial {s['trial']}: running {_ago(s['age_s'])}")
    elif t["running"]:
        lines += ["", "No stalled attempts."]
    lines.append("")
    return "\n".join(lines)


__all__ = ["health", "render", "DEFAULT_STALE_AFTER"]
