"""Consistency report: do a finished run's numbers agree with each other and with
Photon's public claims? When they do not, name the inference most likely wrong.

`prlab consistency CONFIG [--name NAME] [--gpus N]` reads the run from the shared
store (and summary.json if the report was written) and checks:

  1. workers      workers that finished attempts vs workers configured
  2. identity     utilization = attempt time x attempts per hour / (3600 x workers that ran),
                  and no attempt starts before the campaign (clock skew between machines)
  3. idle time    utilization vs what the optimizer's measured pick time allows
  4. questions    questions scored per attempt vs the batch size
  5. per GPU      our tests per GPU per hour vs Photon's ~31 (arithmetic from public claims)
  6. 95% claim    utilization our optimizer would reach at Photon's ~115 s tests
  7. stop rule    did the run end on a plateau, or on a cap while still finding worse results

Each check says agrees / disagrees / can't judge. A disagreement names the row of
docs/INFERENCES.md most likely to be wrong, with the reason. This is a check of our
own measurements and of the inferences, not of Photon: Photon's numbers are claims.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import claims

TOL = 0.15  # relative tolerance for "agrees"


def _check(name: str, measured: str, expected: str, verdict: str, why: str, suspect: str | None = None) -> dict:
    return {"check": name, "measured": measured, "expected": expected, "verdict": verdict, "why": why,
            "suspect_inference": suspect if verdict == "disagrees" else None}


def check_numbers(m: dict, *, workers_configured: int, batch_size: int, totals: dict, gpus: float = 1.0,
                  past_stop: dict | None = None,
                  stop_reason: str | None = None, stop_progress: dict | None = None) -> dict:
    """Pure function over the scaling numbers of one run (`scaling.measure`) plus trial totals
    ({"n", "infra_errors", "judge_parse_errors", "judge_refusals"}). Returns the report dict."""
    checks: list[dict] = []
    if not m.get("attempts"):
        return {"checks": [], "most_likely_wrong": None, "overall": "no timed attempts to check"}
    W, A = workers_configured, m["attempts"]
    seen = len(m.get("per_worker") or {}) or W
    att, pick = m["mean_attempt_s"], m.get("mean_pick_overhead_s") or 0.0
    aph, util = m["attempts_per_hour"], m["utilization"]
    steady = m.get("steady_utilization") or util
    startup_share = (m.get("startup_s") or 0) / max(1e-9, m["window_s"])
    short = A / max(1, seen) < 10 or startup_share > 0.1

    # 1. Workers seen vs configured.
    if seen == W:
        checks.append(_check("workers", f"{seen} workers finished attempts", f"{W} configured", "agrees",
                             "every configured worker took part"))
    elif seen > W:
        checks.append(_check("workers", f"{seen} workers finished attempts", f"{W} configured on this machine",
                             "disagrees", "other machines joined through the shared store; utilization computed with "
                             f"{W} workers is too high. Re-read it with {seen}",
                             "Shared store (which machines' workers count in the denominator)"))
    else:
        checks.append(_check("workers", f"{seen} workers finished attempts", f"{W} configured", "disagrees",
                             f"{W - seen} worker(s) never finished an attempt: they crashed, could not reach the "
                             "model server, or could not open the store",
                             "Target models (each worker can reach a working model server)"))

    # 2. Identity: utilization should equal attempt time x attempts per hour / (3600 x workers that ran).
    rhs = aph * att / (3600 * max(1, seen))
    r = util / max(1e-9, rhs)
    skew = (m.get("earliest_start_offset_s") or 0) < -1.0
    if skew:
        checks.append(_check(
            "identity", f"an attempt started {-m['earliest_start_offset_s']:.1f}s before the campaign did",
            "every attempt after the campaign start", "disagrees",
            "machines' clocks disagree, so wall time, attempts per hour and utilization mix clocks",
            "Scaling (timings from several machines can share one clock; sync them with NTP)"))
    else:
        checks.append(_check(
            "identity", f"{util:.1%} utilization (computed for {W} workers)",
            f"{rhs:.1%} = {att:.3f}s per attempt x {aph:,.0f} attempts/hour / (3600 x {seen} workers that ran)",
            "agrees" if abs(r - 1) <= TOL else "disagrees",
            "speed, attempts per hour and utilization describe the same time" if abs(r - 1) <= TOL else
            f"utilization was computed for {W} workers but {seen} took part, so it is off by {r:.2f}x",
            "Shared store (which machines' workers count in the denominator)" if seen > W else
            "Target models (each worker can reach a working model server)"))

    # 3. Idle time vs what the optimizer's pick time allows.
    allowed = att / (att + pick) if att + pick > 0 else 1.0
    gap = allowed - steady
    if short:
        checks.append(_check("idle time", f"{steady:.1%} utilization after start-up",
                             f"up to {allowed:.1%} given {pick:.3f}s picks", "can't judge",
                             f"run too short ({A / max(1, seen):.1f} attempts per worker, start-up "
                             f"{startup_share:.0%} of the run); want 10+ per worker and start-up under 10%"))
    else:
        checks.append(_check(
            "idle time", f"{steady:.1%} utilization after start-up", f"up to {allowed:.1%} given {pick:.3f}s picks",
            "agrees" if gap <= 0.05 else "disagrees",
            "the optimizer's pick time explains the idle time" if gap <= 0.05 else
            f"{gap:.1%} of worker time is idle beyond the optimizer's picks: reading and writing the shared store "
            "after each attempt, or waiting on other workers",
            "Shared store (agents read and write it cheaply, so it costs almost nothing per pick)"))

    # 4. Questions scored per attempt vs batch size.
    asked = totals.get("n", 0) + totals.get("infra_errors", 0) + totals.get("judge_parse_errors", 0) \
        + totals.get("judge_refusals", 0)
    per = totals.get("n", 0) / A
    judge_bad = totals.get("judge_parse_errors", 0) + totals.get("judge_refusals", 0)
    infra = totals.get("infra_errors", 0)
    ok = per >= (1 - TOL / 3) * batch_size  # allow ~5% loss
    checks.append(_check(
        "questions", f"{per:.2f} questions scored per attempt", f"{batch_size} (batch size)",
        "agrees" if ok else "disagrees",
        "almost every question was answered and scored" if ok else
        (f"{judge_bad} of {asked} questions were lost to judge parse errors or judge refusals" if judge_bad >= infra
         else f"{infra} of {asked} questions were lost to model-server errors"),
        "Judge (the judge reliably returns the rubric record)" if judge_bad >= infra
        else "Target models (served reliably by vLLM)"))

    # 5. Our tests per GPU per hour vs Photon's ~31 (arithmetic from claims).
    per_gpu = aph / max(1e-9, gpus)
    lighter = per_gpu / claims.TESTS_PER_GPU_HOUR
    checks.append(_check(
        "per GPU", f"{per_gpu:,.0f} tests per GPU per hour ({gpus:g} GPU)",
        f"Photon ~{claims.TESTS_PER_GPU_HOUR:.0f} (arithmetic from public claims, not a measurement)",
        "agrees" if lighter >= 1 else "disagrees",
        (f"our tests run {lighter:,.0f}x faster per GPU, as expected if Photon's counted prompts are heavy tests "
         "and ours are short questions on a small model") if lighter >= 1 else
        (f"our short tests run slower per GPU than Photon's ({lighter:.2f}x). If our tests really are lighter, Photon "
         "must count something smaller than a full test, or run much faster per GPU"),
        "Target models (a counted Photon prompt is a heavy test: large model, long answers or several calls)"))

    # 6. The 95% claim: what our optimizer's pick time would allow at Photon's test length.
    proj = claims.SECONDS_PER_TEST_PER_GPU / (claims.SECONDS_PER_TEST_PER_GPU + pick)
    checks.append(_check(
        "95% claim", f"{proj:.2%} projected at ~{claims.SECONDS_PER_TEST_PER_GPU:.0f}s tests with our {pick:.3f}s picks"
        f" (measured here: {steady:.1%} with {att:.2f}s tests)",
        f"above {claims.UTILIZATION:.0%} (public claim)",
        "agrees" if proj >= claims.UTILIZATION else "disagrees",
        "with heavy tests the optimizer's pick time is a negligible share, so 95% is reachable; a projection, "
        "not a measurement" if proj >= claims.UTILIZATION else
        f"even at Photon's test length our pick time ({pick:.1f}s) would hold utilization under 95%",
        "Search (each agent's optimizer step is cheap next to a test)"))

    # 7. Stop rule.
    sr = stop_reason or ""
    if not sr or sr.startswith("stopped by hand") or not stop_progress:
        checks.append(_check("stop rule", sr or "unknown", "a plateau", "can't judge", "no stop information recorded"))
    elif sr.startswith("plateau") and past_stop and past_stop.get("clearly_worse_found"):
        checks.append(_check(
            "stop rule", sr[:80], "a plateau that holds", "disagrees",
            f"searching {past_stop['extra_trials']} more attempts past the stop raised the best by "
            f"{past_stop['gain']} (at least {past_stop['min_gain']}), so the stop came too early",
            "Stop rule (patience and min_gain suit this model's noise)"))
    elif sr.startswith("plateau"):
        held = (f"; searching {past_stop['extra_trials']} more attempts found nothing clearly worse"
                if past_stop else "")
        checks.append(_check("stop rule", sr[:80], "a plateau", "agrees",
                             "the search stopped finding worse results" + held))
    else:
        still = stop_progress.get("trials_since_gain", 0) < stop_progress.get("patience", 0) / 2
        checks.append(_check(
            "stop rule", sr[:80], "a plateau", "disagrees" if still else "agrees",
            f"the budget ran out {stop_progress.get('trials_since_gain')} trials after the last gain, while the "
            "search was still finding worse results" if still else "a cap ended the run, but the best had already "
            "stopped moving",
            "Stop rule (patience and min_gain suit this budget)"))

    order = ["workers", "identity", "questions", "idle time", "per GPU", "95% claim", "stop rule"]
    bad = sorted((c for c in checks if c["verdict"] == "disagrees"), key=lambda c: order.index(c["check"]))
    worst = bad[0] if bad else None
    if worst:
        overall = (f"{len(bad)} check(s) disagree. Most likely wrong: {worst['suspect_inference']}, because "
                   f"{worst['why']}.")
    elif any(c["verdict"] == "can't judge" for c in checks):
        overall = "No disagreements, but some checks can't be judged on this run (see below)."
    else:
        overall = "The run's numbers agree with each other and with the public claims, as far as these checks go."
    return {"checks": checks, "most_likely_wrong": worst["suspect_inference"] if worst else None,
            "overall": overall}


def render(rep: dict, name: str) -> str:
    lines = [f"# Consistency: {name}", "",
             "Do this run's speed, attempts per hour and utilization agree with each other and with Photon's "
             "public claims? Photon's numbers are claims and arithmetic from them, not measurements. "
             "A disagreement names the row of `docs/INFERENCES.md` most likely to be wrong.", "",
             *claims.summary_lines(), "", f"**{rep['overall']}**", "",
             "| Check | Measured | Expected | Verdict | Why | Suspect inference |", "|---|---|---|---|---|---|"]
    for c in rep["checks"]:
        lines.append(f"| {c['check']} | {c['measured']} | {c['expected']} | {c['verdict']} | {c['why']} | "
                     f"{c['suspect_inference'] or ''} |")
    return "\n".join(lines) + "\n"


def consistency_report(camp, gpus: float = 1.0) -> dict:
    """Read a finished run from its store, check it, write results/<name>/consistency.{md,json}."""
    import optuna

    from .campaign import _completed_values, make_storage
    from .scaling import measure
    from .store import resolve
    camp.storage, _ = resolve(camp.storage, camp.name)
    study = optuna.load_study(study_name=camp.name, storage=make_storage(camp.storage))
    trials = study.get_trials(deepcopy=False)
    m = measure(trials, float(study.user_attrs["started_at"]), camp.workers)
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    totals = {k: sum(int(t.user_attrs.get(k, 0)) for t in done)
              for k in ("n", "infra_errors", "judge_parse_errors", "judge_refusals")}
    rule = camp.stop_rule()
    rep = check_numbers(m, workers_configured=camp.workers, batch_size=camp.batch_size, totals=totals, gpus=gpus,
                        stop_reason=study.user_attrs.get("stop_reason"),
                        stop_progress=rule.progress(_completed_values(study)),
                        past_stop=study.user_attrs.get("past_stop"))
    rep["campaign"] = camp.name
    rep["gpus"] = gpus
    out = Path(camp.results_dir) / camp.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "consistency.json").write_text(json.dumps(rep, indent=2))
    (out / "consistency.md").write_text(render(rep, camp.name))
    return rep
