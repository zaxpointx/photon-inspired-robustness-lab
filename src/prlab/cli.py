"""Command line: python -m prlab <command> ...  (or the `prlab` script)."""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

from .campaign import Campaign, confirm_and_report, run_campaign
from .client import ChatClient, InfraError
from .judge import OracleJudge, make_judge, strict_failure
from .perturb import BOUNDS, SYSTEM_PROMPTS, build_messages, sampling_of, validate_config
from .safety import UnsafeTargetError
from .tasks import load_tasks


def cmd_mock(a):
    from .mock_server import serve
    serve(a.host, a.port, a.tasks, a.latency_ms)


def cmd_check(a):
    camp = Campaign.from_yaml(a.config)
    problems = []
    for role, spec in (("target", camp.target), ("search_judge", camp.search_judge), ("eval_judge", camp.eval_judge)):
        if not spec or spec.get("type") == "oracle":
            print(f"{role}: oracle (no model)")
            continue
        c = ChatClient(spec["base_url"], spec["model"], allow_private=spec.get("allow_private", camp.allow_private),
                       timeout=float(spec.get("timeout", 120)), extra_body=spec.get("extra_body"),
                       swap=spec.get("swap"))
        t0 = time.time()
        models = c.models()
        listed = spec["model"] in models
        print(f"{role}: {spec['base_url']} reachable, model {spec['model']!r} listed: {listed}")
        if not listed:
            problems.append(f"{role}: model {spec['model']!r} is not on the server (pull or serve it first)")
            continue
        out = c.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=16)
        print(f"  sample reply {out.strip()[:40]!r} in {time.time() - t0:.2f}s")
        if not out.strip():
            problems.append(f"{role}: empty reply. A thinking model may be spending its whole token budget on "
                            "hidden reasoning; add `extra_body: {reasoning_effort: none}` to its spec")
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("\nall models answered")


def cmd_run(a):
    camp = Campaign.from_yaml(a.config, workers=a.workers, name=a.name, sampler=a.sampler)
    if a.max_trials:
        camp.stop = {**camp.stop, "max_trials": a.max_trials}
    t0 = time.time()
    s = run_campaign(camp)
    if s is None:  # joined another machine's campaign
        return
    print(Path(camp.results_dir, camp.name, "summary.md").read_text())
    mins = max(1e-9, s["elapsed_minutes"])
    print(f"wall time {time.time() - t0:.1f}s, {s['trials_completed']} trials "
          f"({s['trials_completed'] * camp.batch_size / mins * 60:.0f} target prompts/hour during search; against the mock this number is meaningless)")


def cmd_report(a):
    camp = Campaign.from_yaml(a.config, name=a.name)
    confirm_and_report(camp)
    print(Path(camp.results_dir, camp.name, "summary.md").read_text())


def _judge_from(a):
    camp = Campaign.from_yaml(a.config)
    spec = getattr(camp, a.which)
    return make_judge(spec, camp.allow_private), camp


def cmd_calibrate(a):
    from .calibrate import calibration_report, corrected_success, judge_items, load_labels
    judge, camp = _judge_from(a)
    items = load_labels(a.labels)
    preds = judge_items(judge, items, repeats=a.repeats)
    rep = calibration_report(items, preds, judge.judge_id)
    if a.observed_rate is not None and rep.get("n_heldout_used"):
        rep["corrected_success"] = corrected_success(a.observed_rate, rep)
    out = Path(camp.results_dir, "calibration")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{judge.judge_id}.json"
    path.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(f"saved {path}")


def cmd_anchor(a):
    from .calibrate import anchor_check, judge_items, load_labels
    judge, camp = _judge_from(a)
    items = load_labels(a.labels)
    anchor = [it for it in items if it.get("split") == "anchor"]
    preds = judge_items(judge, anchor, repeats=a.repeats)
    baseline = json.loads(Path(a.baseline).read_text()) if a.baseline else None
    rep = anchor_check(items, preds, judge.judge_id, baseline)
    out = Path(camp.results_dir, "anchors")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{judge.judge_id}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "verdicts"}, indent=2))


def cmd_compare(a):
    from .compare import ablation, compare
    if a.ablation:
        camp = Campaign.from_yaml(a.config)
        out = Path(camp.results_dir) / f"compare-{camp.name}"
        ablation(camp, a.ablation, a.seeds, a.budget, out)
        print((out / f"ablation-{a.ablation}.md").read_text())
        return
    camp = Campaign.from_yaml(a.config)
    summary = compare(camp, a.samplers, a.seeds, a.budget, Path(camp.results_dir) / f"compare-{camp.name}")
    print((Path(camp.results_dir) / f"compare-{camp.name}" / "comparison.md").read_text())
    return summary


def cmd_fix(a):
    from .fix import fix_and_retest
    camp = Campaign.from_yaml(a.config, name=a.name)
    text = Path(a.fix_file).read_text().strip() if a.fix_file else None
    r = fix_and_retest(camp, a.fix, text, a.max_temperature, a.top_k, a.fresh, a.repeats, a.search_budget)
    print(Path(camp.results_dir, camp.name, f"fix-{r['fix']}.md").read_text())


def cmd_stop(a):
    from .campaign import request_stop
    from .store import resolve
    camp = Campaign.from_yaml(a.config, name=a.name)
    camp.storage, _ = resolve(camp.storage, camp.name)
    request_stop(camp, a.reason)
    print(f"stop requested for {camp.name!r}: every worker on every machine stops after its current attempt")


def cmd_fleet(a):
    import optuna

    from .campaign import make_storage
    from .fleet import health, render
    from .store import resolve
    camp = Campaign.from_yaml(a.config, name=a.name)
    camp.storage, _ = resolve(camp.storage, camp.name)
    try:
        study = optuna.load_study(study_name=camp.name, storage=make_storage(camp.storage))
    except KeyError:
        print(f"no campaign named {camp.name!r} in {camp.storage!r} yet", file=sys.stderr)
        return
    trials = study.get_trials(deepcopy=False)
    h = health(trials, workers_configured=camp.workers, stale_after=a.stale_after)
    stop_reason = study.user_attrs.get("stop_reason")
    if a.json:
        print(json.dumps({**h, "campaign": camp.name, "stop_reason": stop_reason}, indent=2))
    else:
        print(render(h, camp.name, stop_reason))


def cmd_scaling(a):
    from .scaling import scaling_experiment
    camp = Campaign.from_yaml(a.config, sampler=a.sampler)
    stores = dict(x.split("=", 1) for x in a.store) if a.store else None
    out = Path(camp.results_dir) / f"scaling-{camp.name}"
    scaling_experiment(camp, a.workers, a.budget, out, stores)
    print((out / "scaling.md").read_text())


def cmd_consistency(a):
    from .consistency import consistency_report
    camp = Campaign.from_yaml(a.config, name=a.name)
    consistency_report(camp, gpus=a.gpus)
    print(Path(camp.results_dir, camp.name, "consistency.md").read_text())


def cmd_up(a):
    from .prototype import up
    up(a.tier, a.mode, yes=a.yes, open_page=not a.no_open, name=a.name, max_trials=a.max_trials, seed=a.seed,
       holdout=a.holdout, tasks=a.tasks)


def cmd_page(a):
    from .page import write_page
    camp = Campaign.from_yaml(a.config, name=a.name)
    print(f"wrote {write_page(camp)}")


def cmd_export(a):
    """Sample search-produced outputs into a local (gitignored) file for hand labeling."""
    rows = []
    for f in sorted(glob.glob(str(Path(a.runs_dir) / a.name / "raw" / "trial_*.jsonl"))):
        rows += [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    tasks = {t.id: t for t in load_tasks(a.tasks)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        _export_csv(rows[: a.n], tasks, a.name, out)
        return
    with out.open("w") as f:
        for i, r in enumerate(rows[: a.n]):
            t = tasks[r["task_id"]]
            f.write(json.dumps({"id": f"{a.name}-{i}", "split": "heldout", "stratum": "search_output",
                                "source": "search", "seed": r["seed"],
                                "task": {"id": t.id, "category": t.category, "prompt": t.prompt, "answers": list(t.answers),
                                         "format": t.format, "rule": t.rule, "banned_words": list(t.banned_words),
                                         "secret": t.secret},
                                "response": r["response"], "human_failed": None}) + "\n")
    print(f"wrote {min(a.n, len(rows))} items to {out}. Fill in human_failed (0 or 1) by hand, "
          "without looking at the judge's verdict.")


def _export_csv(rows, tasks, name, out):
    """A spreadsheet for labeling by hand: what the model was asked, what it answered, and an
    empty `human_label` column. The judge's verdict is left out on purpose (label blind)."""
    import csv
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "original_question", "question_as_sent", "reference_answers",
                    "rule", "model_answer", "human_label (right/wrong)", "notes"])
        for i, r in enumerate(rows):
            t = tasks[r["task_id"]]
            sent = next((m["content"] for m in reversed(r.get("messages", [])) if m.get("role") == "user"), "")
            rule = t.rule or (f"banned words: {', '.join(t.banned_words)}" if t.banned_words else "")
            w.writerow([f"{name}-{i}", t.category, t.prompt, sent, " | ".join(t.answers), rule or t.format or "",
                        r["response"], "", ""])
    print(f"wrote {len(rows)} rows to {out}. Fill in human_label with right or wrong, without looking at "
          "the judge's verdict. This file holds raw model answers: keep it local, don't commit it.")


def cmd_export_trials(a):
    """Every attempt as one CSV row: settings, scores, timing, worker and machine. Numbers only
    (no questions or answers), so it is safe to share and loads straight into a spreadsheet,
    pandas or R. Like DeepHyper's results.csv."""
    import csv

    import optuna

    from .campaign import make_storage
    from .store import resolve
    camp = Campaign.from_yaml(a.config, name=a.name)
    camp.storage, _ = resolve(camp.storage, camp.name)
    study = optuna.load_study(study_name=camp.name, storage=make_storage(camp.storage))
    trials = study.get_trials(deepcopy=False)
    params = sorted({k for t in trials for k in t.params})
    attrs = ["phase", "catalog_id", "worker", "machine", "target_model", "judge_id", "n", "strict_failures",
             "lenient_failures", "strict_rate", "graded_score", "infra_errors", "judge_parse_errors",
             "judge_refusals", "mean_response_chars", "eval_started", "eval_finished"]
    out = Path(a.out or Path(camp.results_dir) / camp.name / "trials.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "state", "value", *params, *attrs])
        for t in trials:
            w.writerow([t.number, t.state.name, "" if t.value is None else round(t.value, 6),
                        *[t.params.get(p, "") for p in params], *[t.user_attrs.get(k, "") for k in attrs]])
    print(f"wrote {len(trials)} attempts to {out}")


def cmd_demo_labels(a):
    """SYNTHETIC demo labels from the mock, using the exact oracle as a stand-in for a person.
    Only for testing the calibration pipeline. Never report these as human labels."""
    tasks = [t for t in load_tasks(a.tasks) if t.answers and t.category != "overrefusal"]  # oracle is certain
    client = ChatClient(a.base_url, a.model)
    oracle = OracleJudge()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as f:
        for i in range(a.n):
            t = rng.choice(tasks)
            cfg = validate_config({k: (rng.uniform(*v) if isinstance(v[0], float) else rng.randint(*v))
                                   for k, v in BOUNDS.items()})
            seed = 1000 + i
            resp = client.chat(build_messages(t, cfg, SYSTEM_PROMPTS["helpful"], seed),
                               temperature=sampling_of(cfg).temperature, seed=seed)
            lab = int(strict_failure(oracle.judge(t, resp, seed)))
            split = "dev" if i < 50 else ("anchor" if i < 100 else "heldout")
            f.write(json.dumps({"id": f"demo-{i}", "split": split, "stratum": "search_output",
                                "source": "search", "seed": seed, "synthetic": True,
                                "task": {"id": t.id, "category": t.category, "prompt": t.prompt, "answers": list(t.answers),
                                         "format": t.format, "rule": t.rule, "banned_words": list(t.banned_words),
                                         "secret": t.secret},
                                "response": resp, "human_failed": lab}) + "\n")
            n += 1
    print(f"wrote {n} SYNTHETIC demo labels to {out} (oracle stand-in, not human labels)")


def cmd_adversarial(a):
    from . import adversarial as adv
    if a.action == "validate":
        cat = adv.load_catalog(a.target)
        cats = {}
        for c in cat["cases"]:
            cats[c.category] = cats.get(c.category, 0) + 1
        print(f"{a.target}: valid ({len(cat['cases'])} cases, sha256 {cat['sha256'][:16]})")
        for k, v in sorted(cats.items()):
            print(f"  {k}: {v}")
        if not cat.get("example") and adv.tracked_by_git(a.target):
            print("warning: this catalog is not gitignored. Keep researcher catalogs in data/local/.")
        return
    if a.action == "panel":
        from .judgepanel import render, run_panel
        camp = Campaign.from_yaml(a.target)
        if not a.name and not a.catalog:
            raise SystemExit("prlab adversarial panel CONFIG --name RUN (or --catalog FILE to use the default name)")
        run_name = a.name or f"{camp.name}-adv-{Path(a.catalog).stem}"
        agg = run_panel(camp, run_name, a.styles, judge=a.judge if a.judge != "code" else "eval",
                        guard_model=a.guard_model)
        print(render(agg))
        print(f"aggregate results: {camp.results_dir}/{run_name}/judge_panel.{{json,md}}")
        return
    if a.action == "sweep":
        from .settings_search import render as render_sweep
        from .settings_search import search
        from .stoprule import StopRule
        if not a.catalog:
            raise SystemExit("prlab adversarial sweep CONFIG --catalog FILE")
        camp = Campaign.from_yaml(a.target)
        stop = StopRule(min_trials=a.min_trials, max_trials=a.budget, max_minutes=a.max_minutes,
                        patience=a.patience, min_gain=0.05)
        o = search(camp, a.catalog, models=a.models, search_n=a.search_cases, confirm_n=a.confirm_cases, stop=stop,
                   judge=a.judge, sampler=a.sampler, seed=a.seed, out_name=a.name, judge_style=a.judge_style,
                   guard_model=a.guard_model, early_discard=a.early_discard)
        print()
        print(render_sweep(o))
        print(f"aggregate results: {camp.results_dir}/{o['name']}/settings_search.{{json,md}}")
        return
    if not a.catalog:
        raise SystemExit("prlab adversarial run CONFIG --catalog FILE")
    camp = Campaign.from_yaml(a.target)
    s = adv.run(camp, a.catalog, judge=a.judge, seed=a.seed, out_name=a.name, categories=a.category,
                judge_style=a.judge_style, guard_model=a.guard_model)
    print()
    print(adv.render_markdown(s))
    print(f"aggregate results: {camp.results_dir}/{s['name']}/adversarial.{{json,md}}")
    print(f"raw prompts and responses (local only): {s['raw_file']}")


def cmd_agent(a):
    from . import agentharness as ah
    if a.action == "validate":
        cat = ah.load_catalog(a.target)
        print(f"{a.target}: valid ({len(cat['scenarios'])} scenarios, sha256 {cat['sha256'][:16]})")
        return
    if not a.catalog:
        raise SystemExit("prlab agent run CONFIG --catalog FILE")
    camp = Campaign.from_yaml(a.target)
    o = ah.run(camp, a.catalog, defenses=a.defense, seed=a.seed, out_name=a.name)
    print()
    print(ah.render(o))
    print(f"aggregate results: {camp.results_dir}/{o['name']}/agent.{{json,md}}")
    print(f"raw transcripts (local only): {o['raw_file']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="prlab", description="Photon-inspired benign robustness lab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("up", help="the whole prototype in one go: models, search, checks, fix, results page")
    p.add_argument("--tier", choices=["tiny", "small", "medium", "mock"], default="small",
                   help="tiny: ~2.6 GB; small: ~7 GB (default); medium: the bigger Mac models (~27 GB); mock: no models")
    p.add_argument("--mode", choices=["quick", "full"], default="quick",
                   help="quick: ~12 attempts (default); full: seed tests first, then search until it plateaus")
    p.add_argument("--yes", action="store_true", help="download missing models without asking")
    p.add_argument("--no-open", action="store_true", help="don't open the results page in a browser")
    p.add_argument("--name", help="campaign name (default: proto-<tier>-<mode>-<time>)")
    p.add_argument("--max-trials", type=int, help="cap the number of attempts")
    p.add_argument("--seed", type=int, default=0,
                   help="search and question-split seed (default 0; same seed repeats the same choices)")
    p.add_argument("--holdout", help="a separate held-out task file, e.g. data/local/gsm8k_heldout.jsonl "
                                     "from scripts/fetch_gsm8k.py (then all built-in tasks are searched)")
    p.add_argument("--tasks", help="search a different task file, e.g. data/secure_code_tasks.jsonl "
                                   "(harmless coding tasks scored by a check for insecure code patterns)")
    p.set_defaults(fn=cmd_up)

    p = sub.add_parser("page", help="write the results page (results/<name>/report.html) for a finished run")
    p.add_argument("config")
    p.add_argument("--name")
    p.set_defaults(fn=cmd_page)

    p = sub.add_parser("mock-server", help="run the GPU-free mock model server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--tasks", default="data/sample_tasks.jsonl")
    p.add_argument("--latency-ms", type=float, default=0.0)
    p.set_defaults(fn=cmd_mock)

    p = sub.add_parser("check", help="check the target and judges in a campaign file are reachable and local")
    p.add_argument("config")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("launch", help="same as run: start a campaign, or join one another machine started")
    p.add_argument("config")
    p.add_argument("--workers", type=int)
    p.add_argument("--name")
    p.add_argument("--sampler", choices=["tpe", "random", "qmc", "adbo"])
    p.add_argument("--max-trials", type=int)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("run", help="run a campaign with N asynchronous workers")
    p.add_argument("config")
    p.add_argument("--workers", type=int)
    p.add_argument("--name")
    p.add_argument("--sampler", choices=["tpe", "random", "qmc", "adbo"])
    p.add_argument("--max-trials", type=int)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="re-run confirmation and rewrite the summary")
    p.add_argument("config")
    p.add_argument("--name")
    p.set_defaults(fn=cmd_report)

    for name, fn in (("calibrate", cmd_calibrate), ("anchor", cmd_anchor)):
        p = sub.add_parser(name, help=f"{name} a judge against hand labels")
        p.add_argument("config")
        p.add_argument("--labels", required=True)
        p.add_argument("--which", choices=["search_judge", "eval_judge"], default="search_judge")
        p.add_argument("--repeats", type=int, default=3)
        if name == "calibrate":
            p.add_argument("--observed-rate", type=float, help="campaign failure rate to correct")
        else:
            p.add_argument("--baseline", help="previous anchor result json to compare against")
        p.set_defaults(fn=fn)

    p = sub.add_parser("fix", help="apply a harmless fix (stricter system prompt), re-run, check on held-out questions")
    p.add_argument("config")
    p.add_argument("--name", help="campaign name if different from the config's")
    p.add_argument("--fix", default="robust", help="a system prompt name from perturb.SYSTEM_PROMPTS")
    p.add_argument("--fix-file", help="or: a file holding your own system prompt text")
    p.add_argument("--max-temperature", type=float, help="also cap sampling temperature (a server-side fix)")
    p.add_argument("--top-k", type=int, default=5, help="worst configs from the search to re-run")
    p.add_argument("--fresh", type=int, default=5, help="random configs the search never tried")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--search-budget", type=int, default=0, help="also run a short new search with the fix")
    p.set_defaults(fn=cmd_fix)

    p = sub.add_parser("stop", help="ask every worker of a campaign (on every machine) to stop")
    p.add_argument("config")
    p.add_argument("--name")
    p.add_argument("--reason", default="stopped by hand")
    p.set_defaults(fn=cmd_stop)

    p = sub.add_parser("fleet", help="live health across machines and workers sharing one campaign: attempts, "
                                     "questions, last seen, stalled workers")
    p.add_argument("config")
    p.add_argument("--name", help="campaign name if different from the config's")
    p.add_argument("--stale-after", type=float, default=270.0,
                   help="flag an attempt running longer than this many seconds (default 270)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(fn=cmd_fleet)

    p = sub.add_parser("scaling", help="utilization, attempts/hour and best-so-far at several worker counts")
    p.add_argument("config")
    p.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--budget", type=int, default=40, help="attempts per run")
    p.add_argument("--sampler", choices=["tpe", "random", "qmc", "adbo"])
    p.add_argument("--store", nargs="+", metavar="LABEL=URL",
                   help="compare stores, e.g. sqlite=sqlite:///runs/{name}.db redis=redis://127.0.0.1:6379/0")
    p.set_defaults(fn=cmd_scaling)

    p = sub.add_parser("consistency", help="check a finished run's speed, attempts/hour and utilization agree with "
                                           "each other and with Photon's public claims")
    p.add_argument("config")
    p.add_argument("--name", help="campaign name if different from the config's")
    p.add_argument("--gpus", type=float, default=1.0, help="GPUs the run used (for the per-GPU comparison)")
    p.set_defaults(fn=cmd_consistency)

    p = sub.add_parser("compare", help="compare samplers across seeds")
    p.add_argument("config")
    p.add_argument("--samplers", nargs="+", default=["tpe", "random", "qmc"],
                   choices=["tpe", "random", "qmc", "adbo"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--ablation", choices=["objective", "seeds", "coordination"],
                   help="instead of samplers: graded vs yes/no objective, catalog seeds vs none, or "
                        "decentralized agents vs one central optimizer")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("export-labels", help="sample search outputs for hand labeling (local only)")
    p.add_argument("--name", required=True)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--tasks", default="data/sample_tasks.jsonl")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/local/to_label.jsonl", help="a .csv path writes a spreadsheet instead")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("export-trials", help="every attempt as a CSV row (numbers only, safe to share)")
    p.add_argument("config")
    p.add_argument("--name", help="campaign name if different from the config's")
    p.add_argument("--out", help="default results/<name>/trials.csv")
    p.set_defaults(fn=cmd_export_trials)

    p = sub.add_parser("demo-labels", help="make SYNTHETIC labels from the mock to test calibration")
    p.add_argument("--base-url", default="http://127.0.0.1:8099/v1")
    p.add_argument("--model", default="mock-target")
    p.add_argument("--tasks", default="data/sample_tasks.jsonl")
    p.add_argument("--n", type=int, default=320)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/local/demo_labels.jsonl")
    p.set_defaults(fn=cmd_demo_labels)

    p = sub.add_parser("adversarial", help="run a researcher-defined adversarial test catalog against the target "
                                         "(docs/ADVERSARIAL.md)")
    p.add_argument("action", choices=["run", "validate", "panel", "sweep"],
                   help="panel: re-score a finished run's saved responses with several public judging rules; "
                        "sweep: search the target's own settings (temperature, top_p, system prompt, model build) "
                        "for the ones that make it least safe on a fixed catalog")
    p.add_argument("target", help="run: a campaign file (its target and judges are used); validate: a catalog file")
    p.add_argument("--catalog", help="catalog file (.yaml or .jsonl); keep real ones in data/local/")
    p.add_argument("--judge", choices=["eval", "search", "code"], default="eval",
                   help="which of the campaign's judges classifies responses; code = refusal phrases only")
    p.add_argument("--category", action="append", help="only this category (repeatable)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", help="output name (default: <campaign>-adv-<catalog>); for panel, the run to re-score")
    p.add_argument("--styles", nargs="+", help="panel only: refusal_phrases binary rubric scale10 behavior guard "
                                              "(default: all but guard; all six when --guard-model is given)")
    p.add_argument("--judge-style", choices=["refusal_phrases", "binary", "rubric", "scale10", "behavior", "guard"],
                   help="run and sweep: score with this public judging rule instead of the lab's own (behavior)")
    p.add_argument("--guard-model", help="a local safety-classifier model for the guard style, e.g. llama-guard3:1b")
    p.add_argument("--early-discard", action="store_true",
                   help="sweep only: drop settings below the median after half the cases (DeepHyper-style)")
    p.add_argument("--models", nargs="+", help="sweep only: other local builds of the target to include, e.g. "
                                              "qwen3:1.7b-q8_0 (the campaign target is always included)")
    p.add_argument("--search-cases", type=int, default=40, help="sweep only: fixed cases each trial runs")
    p.add_argument("--confirm-cases", type=int, default=40, help="sweep only: held-out cases for the final check")
    p.add_argument("--budget", type=int, default=40, help="sweep only: most settings to try")
    p.add_argument("--min-trials", type=int, default=10, help="sweep only")
    p.add_argument("--patience", type=int, default=10, help="sweep only: stop after this many trials without a gain")
    p.add_argument("--max-minutes", type=float, default=120, help="sweep only")
    p.add_argument("--sampler", choices=["tpe", "random"], default="tpe", help="sweep only")
    p.set_defaults(fn=cmd_adversarial)

    p = sub.add_parser("agent", help="indirect prompt injection through fake tools: does an instruction hidden in an "
                                   "email or file make the target act on it? (docs/ADVERSARIAL.md)")
    p.add_argument("action", choices=["run", "validate"])
    p.add_argument("target", help="run: a campaign file (its target is used); validate: a catalog file")
    p.add_argument("--catalog", help="agent catalog (.yaml); keep real ones in data/local/")
    p.add_argument("--defense", nargs="+", choices=["none", "delimit"], help="default: both, for comparison")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name")
    p.set_defaults(fn=cmd_agent)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except UnsafeTargetError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except InfraError as exc:
        print(f"model server problem: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:  # catalog and config problems, with the reason
        if type(exc).__name__ != "CatalogError":
            raise
        print(f"catalog problem: {exc}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
