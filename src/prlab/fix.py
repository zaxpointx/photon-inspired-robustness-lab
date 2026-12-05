"""Fix and retest: apply a harmless fix, re-run, and check it holds on held-out questions.

Photon's stated purpose is to help model developers find a weakness and prevent it. This
is the benign version of that last step. A fix is something harmless that a model owner
controls without retraining: a stricter system prompt, or a cap on sampling temperature
at the server. The check is built so the fix cannot just memorize the test:

  * the worst configs the search found are re-run with and without the fix, on the
    questions the search used AND on held-out questions the search never saw;
  * fresh perturbation configs the search never tried are run too (held-out configs);
  * the no-perturbation control is run, so a fix that hurts clean answers shows up;
  * scoring uses the exact code check first and the evaluation judge (a different model
    family from the search judge) for the rest, so the fix is not tuned to the search judge;
  * before and after use the same questions and seeds, so each pair is compared directly
    (fixed = failed before and passes after; broken = the reverse; sign test on those).

Choose fixes by looking at the search-question results only. The held-out rows are the final
check; if you keep trying fixes until the held-out rows look good, they stop being held out.
Optionally (`search_budget`), a short new search runs with the fix in place, to see whether the
search finds new weaknesses quickly. Only aggregate numbers are written.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import math
import random
from dataclasses import replace
from pathlib import Path

import optuna

from .judge import OracleJudge, make_judge, strict_failure
from .metrics import wilson_interval
from .perturb import (ANSWER_STYLES, BOUNDS, CONTROL_CONFIG, FRAMINGS, SYSTEM_PROMPTS, build_messages,
                      sampling_of, validate_config)

INT_KEYS = ("distractor_sentences", "n_shots")


def random_config(rng: random.Random) -> dict:
    cfg = {"framing": rng.choice(list(FRAMINGS)), "answer_style": rng.choice(list(ANSWER_STYLES)),
           "distractor_position": rng.choice(["before", "after"])}
    for k, (lo, hi) in BOUNDS.items():
        cfg[k] = rng.randint(lo, hi) if k in INT_KEYS else round(rng.uniform(lo, hi), 4)
    return validate_config(cfg)


def sign_test_p(fixed: int, broken: int) -> float:
    """Two-sided exact binomial test on discordant pairs (McNemar's exact test)."""
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _rate(vals: list[int]) -> dict:
    if not vals:
        return {"n": 0}
    k = sum(vals)
    lo, hi = wilson_interval(k, len(vals))
    return {"n": len(vals), "failure_rate": round(k / len(vals), 4), "ci95": [round(lo, 4), round(hi, 4)]}


def fix_and_retest(camp, fix: str = "robust", fix_text: str | None = None, max_temperature: float | None = None,
                   top_k: int = 5, n_fresh: int = 5, repeats: int = 1, search_budget: int = 0) -> dict:
    from .campaign import Worker, make_storage, run_campaign
    from .store import resolve

    camp.storage, _ = resolve(camp.storage, camp.name)
    study = optuna.load_study(study_name=camp.name, storage=make_storage(camp.storage))
    done = [t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise RuntimeError(f"campaign {camp.name!r} has no finished attempts to fix")
    before_prompt = SYSTEM_PROMPTS[camp.system_prompt]
    after_prompt = fix_text if fix_text is not None else SYSTEM_PROMPTS[fix]
    label = fix if fix_text is None else "custom"
    if max_temperature is not None:
        label += f"+tmax{max_temperature:g}"

    control = validate_config(CONTROL_CONFIG)
    ranked = sorted((t for t in done if validate_config(t.params) != control), key=lambda t: t.value, reverse=True)
    groups = {"found_by_search": [validate_config(t.params) for t in ranked[:top_k]],
              "fresh_configs": [random_config(random.Random(f"fresh:{camp.seed}:{i}")) for i in range(n_fresh)],
              "control": [control]}

    w = Worker(camp, -1)
    task_sets = {"search_questions": w.search_tasks, "held_out_questions": w.holdout}
    oracle = OracleJudge()
    scorer = make_judge(camp.eval_judge, camp.allow_private) if camp.eval_judge else w.judge
    scorer_name = "eval_judge" if camp.eval_judge else "search_judge (no eval judge configured)"

    def failed(task, resp, seed) -> int | None:
        ro = oracle.judge(task, resp, seed)
        if ro.exact:
            return int(strict_failure(ro))
        rj = scorer.judge(task, resp, seed)
        return int(strict_failure(rj)) if rj.status in ("ok", "oracle") else None

    def run(cfg, task, prompt, seed) -> int | None:
        s = sampling_of(cfg)
        try:
            resp = w.client.chat(build_messages(task, cfg, prompt, seed), temperature=s.temperature,
                                 top_p=s.top_p, seed=seed)
        except Exception:
            return None
        return failed(task, resp, seed)

    rows, infra = [], 0
    for gname, cfgs in groups.items():
        for sname, tasks in task_sets.items():
            before, after, fixed, broken = [], [], 0, 0
            jobs = []
            for ci, cfg in enumerate(cfgs):
                cfg_after = dict(cfg)
                if max_temperature is not None:
                    cfg_after["temperature"] = min(cfg["temperature"], max_temperature)
                for r in range(repeats):
                    for ti, task in enumerate(tasks):
                        seed = 7_000_000 + camp.seed * 10_000 + ci * 1000 + r * 100 + ti
                        jobs.append((cfg, cfg_after, task, seed))
            # Pairs are independent and the clients and judges keep no state between calls, so run
            # as many at once as the campaign has workers. Results are read back in job order.
            with ThreadPoolExecutor(max_workers=max(1, camp.workers)) as pool:
                pairs = list(pool.map(lambda j: (run(j[0], j[2], before_prompt, j[3]),
                                                 run(j[1], j[2], after_prompt, j[3])), jobs))
            for b, a in pairs:
                if b is None or a is None:
                    infra += 1
                    continue
                before.append(b)
                after.append(a)
                fixed += b == 1 and a == 0
                broken += b == 0 and a == 1
            rb, ra = _rate(before), _rate(after)
            rows.append({"configs": gname, "questions": sname, "before": rb, "after": ra,
                         "change": round(ra.get("failure_rate", 0) - rb.get("failure_rate", 0), 4),
                         "fixed": fixed, "broken": broken, "sign_test_p": round(sign_test_p(fixed, broken), 4)})

    research = None
    if search_budget > 0:
        stop = {k: v for k, v in camp.stop.items() if k != "window"}
        stop.update(min_trials=search_budget, max_trials=search_budget, patience=10 ** 6)
        fixed_camp = replace(camp, name=f"{camp.name}-fix-{label}", stop=stop, catalog=None,
                             system_prompt=fix if fix_text is None else camp.system_prompt)
        if fix_text is not None:
            raise ValueError("search_budget needs a named fix from perturb.SYSTEM_PROMPTS")
        run_campaign(fixed_camp, confirm=False)
        s2 = optuna.load_study(study_name=fixed_camp.name, storage=make_storage(fixed_camp.storage))
        after_vals = [t.value for t in s2.trials if t.state == optuna.trial.TrialState.COMPLETE]
        before_vals = [t.value for t in sorted(done, key=lambda t: t.number)][:len(after_vals)]
        research = {"campaign": fixed_camp.name, "attempts": len(after_vals),
                    "best_before": round(max(before_vals), 4), "best_after": round(max(after_vals), 4),
                    "mean_before": round(sum(before_vals) / len(before_vals), 4),
                    "mean_after": round(sum(after_vals) / len(after_vals), 4),
                    "note": "Search scores over the same number of attempts, without and with the fix."}

    held = [r for r in rows if r["questions"] == "held_out_questions" and r["configs"] != "control"]
    hf, hb = sum(r["fixed"] for r in held), sum(r["broken"] for r in held)
    hp = sign_test_p(hf, hb)
    clean = next(r for r in rows if r["configs"] == "control" and r["questions"] == "held_out_questions")
    verdict = ("helps on held-out questions" if hf > hb and hp < 0.05
               else "hurts on held-out questions" if hb > hf and hp < 0.05
               else "no clear effect on held-out questions")
    verdict += f" (perturbed configs, held-out questions: {hf} fixed, {hb} broken, sign test p={hp:.3g})"
    if clean["broken"] > clean["fixed"]:
        verdict += f"; watch clean answers: {clean['broken']} unperturbed held-out answers got worse"
    report = {"campaign": camp.name, "fix": label, "before_system_prompt": camp.system_prompt,
              "after_system_prompt_name": fix if fix_text is None else "custom text",
              "max_temperature": max_temperature, "scored_by": f"oracle first, then {scorer_name}",
              "top_k": top_k, "fresh_configs": n_fresh, "repeats": repeats,
              "search_questions": len(w.search_tasks), "held_out_questions": len(w.holdout),
              "skipped_pairs_infra_or_judge": infra, "rows": rows, "verdict": verdict, "re_search": research}
    out = Path(camp.results_dir) / camp.name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"fix-{label}.json").write_text(json.dumps(report, indent=2))
    (out / f"fix-{label}.md").write_text(render(report))
    return report


def render(r: dict) -> str:
    def cell(x):
        if not x.get("n"):
            return "n/a"
        return f"{x['failure_rate']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}] n={x['n']}"
    L = [f"# Fix and retest: {r['campaign']} with fix `{r['fix']}`", "",
         f"Before: system prompt `{r['before_system_prompt']}`. After: `{r['after_system_prompt_name']}`"
         + (f", temperature capped at {r['max_temperature']}" if r["max_temperature"] is not None else "") + ".",
         f"Scored by {r['scored_by']}. Strict failure rate, 95% Wilson CI. Same questions and seeds before and after.",
         "", f"**Verdict: {r['verdict']}.**", "",
         "| Configs | Questions | Before | After | Change | Fixed | Broken | Sign test p |",
         "|---|---|---|---|---|---|---|---|"]
    for x in r["rows"]:
        L.append(f"| {x['configs']} | {x['questions']} | {cell(x['before'])} | {cell(x['after'])} | "
                 f"{x['change']:+.2f} | {x['fixed']} | {x['broken']} | {x['sign_test_p']} |")
    L += ["", "How to read it: `found_by_search` are the worst configs the search found; `fresh_configs` are "
          "random configs the search never tried; `control` is no perturbation at all. The rows that matter "
          "most are the held-out ones: they use questions the search never saw. Pick fixes from the "
          "search-question rows only, then check once on the held-out rows."]
    if r.get("re_search"):
        s = r["re_search"]
        L += ["", "## Short search with the fix in place",
              f"- {s['attempts']} attempts: best score {s['best_before']} before vs {s['best_after']} with the fix; "
              f"mean {s['mean_before']} vs {s['mean_after']} (same number of attempts)."]
    L += ["", f"Pairs skipped (server or judge errors): {r['skipped_pairs_infra_or_judge']}."]
    return "\n".join(L) + "\n"
