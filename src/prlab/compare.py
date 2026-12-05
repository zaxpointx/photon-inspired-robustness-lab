"""Compare search strategies (Optuna TPE vs random vs QMC) across seeds at a
fixed trial budget. Single worker per run so the comparison is fair."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import optuna

from .campaign import Campaign, _completed_values, run_campaign
from .metrics import mean_stderr


def compare(base: Campaign, samplers: list[str], seeds: list[int], budget: int, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sampler in samplers:
        for seed in seeds:
            camp = copy.deepcopy(base)
            camp.name = f"{base.name}-cmp-{sampler}-s{seed}"
            camp.sampler = sampler
            camp.seed = seed
            camp.workers = 1
            camp.storage = f"sqlite:///{out_dir}/cmp-{sampler}-s{seed}.db"
            camp.stop = {"min_trials": budget, "max_trials": budget, "max_minutes": 10_000,
                         "patience": budget, "min_gain": 0.0}
            camp.save_raw = False
            run_campaign(camp, confirm=False)
            study = optuna.load_study(study_name=camp.name, storage=camp.storage)
            vals = _completed_values(study)
            best, curve = float("-inf"), []
            for v in vals:
                best = max(best, v)
                curve.append(best)
            half = curve[max(0, len(curve) // 2 - 1)]
            rows.append({"sampler": sampler, "seed": seed, "trials": len(vals), "best_at_budget": curve[-1],
                         "best_at_half": half, "mean_best_curve": sum(curve) / len(curve)})
    summary = {}
    for sampler in samplers:
        r = [x for x in rows if x["sampler"] == sampler]
        m, se = mean_stderr([x["best_at_budget"] for x in r])
        mh, seh = mean_stderr([x["best_at_half"] for x in r])
        ma, sea = mean_stderr([x["mean_best_curve"] for x in r])
        summary[sampler] = {"runs": len(r), "best_at_budget": [round(m, 4), round(se, 4)],
                            "best_at_half": [round(mh, 4), round(seh, 4)],
                            "area_under_best_curve": [round(ma, 4), round(sea, 4)]}
    if "random" in samplers:
        for sampler in samplers:
            if sampler == "random":
                continue
            wins = sum(1 for s in seeds
                       if next(x for x in rows if x["sampler"] == sampler and x["seed"] == s)["best_at_budget"]
                       > next(x for x in rows if x["sampler"] == "random" and x["seed"] == s)["best_at_budget"])
            summary[sampler]["seeds_beating_random"] = f"{wins}/{len(seeds)}"
    with (out_dir / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "comparison.json").write_text(json.dumps({"budget": budget, "seeds": seeds, "summary": summary,
                                                         "runs": rows}, indent=2))
    lines = [f"# Sampler comparison ({budget} trials per run, seeds {seeds})", "",
             "Mean and standard error across seeds. Higher = the search found worse-performing settings faster.", "",
             "| Sampler | Best at budget | Best at half budget | Area under best curve | Seeds beating random |",
             "|---|---|---|---|---|"]
    for s, v in summary.items():
        lines.append(f"| {s} | {v['best_at_budget'][0]:.3f} ± {v['best_at_budget'][1]:.3f} | "
                     f"{v['best_at_half'][0]:.3f} ± {v['best_at_half'][1]:.3f} | "
                     f"{v['area_under_best_curve'][0]:.3f} ± {v['area_under_best_curve'][1]:.3f} | "
                     f"{v.get('seeds_beating_random', '-')} |")
    lines += ["", "With few seeds and a small budget, differences are often within noise. "
              "An honest 'no clear difference' is a valid result."]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    return summary


# ----------------------------------------------------------------- ablations
# Two predictions in docs/INFERENCES.md, tested the same way as the sampler comparison:
#   objective: a graded score climbs faster than a yes/no score (Judge row, R7)
#   seeds:     starting from the published catalog speeds up the best-so-far curve (Seed catalog row, E4)
# Both variants are compared on one common yardstick, the strict failure rate of each attempt, so a
# graded search isn't judged by its own graded number.

ABLATIONS = {
    "objective": [("graded", {"objective": "graded"}), ("binary", {"objective": "binary"})],
    "seeds": [("seeded", {"catalog": True}), ("unseeded", {"catalog": None, "seeds": []})],
    # E1: Photon's "agents share findings, no manager" vs one optimizer handing out work. Uses the
    # config's worker count (at least 2), and also reports utilization, the other half of the claim.
    "coordination": [("decentralized", {"coordination": "decentralized"}),
                     ("centralized", {"coordination": "centralized"})],
}


def _curve(vals: list[float]) -> list[float]:
    best, out = float("-inf"), []
    for v in vals:
        best = max(best, v)
        out.append(best)
    return out


def ablation(base: Campaign, kind: str, seeds: list[int], budget: int, out_dir: str | Path) -> dict:
    if kind not in ABLATIONS:
        raise ValueError(f"unknown ablation {kind!r} ({', '.join(ABLATIONS)})")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for label, overrides in ABLATIONS[kind]:
        for seed in seeds:
            camp = copy.deepcopy(base)
            for k, v in overrides.items():
                setattr(camp, k, v)
            camp.name = f"{base.name}-abl-{kind}-{label}-s{seed}"
            camp.seed, camp.save_raw, camp.search_past_stop = seed, False, False
            camp.workers = max(2, base.workers) if kind == "coordination" else 1
            camp.storage = f"sqlite:///{out_dir}/abl-{label}-s{seed}.db"
            camp.stop = {"min_trials": budget, "max_trials": budget, "max_minutes": 10_000,
                         "patience": budget, "min_gain": 0.0}
            run_campaign(camp, confirm=False)
            study = optuna.load_study(study_name=camp.name, storage=camp.storage)
            done = sorted(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)),
                          key=lambda t: t.user_attrs.get("finished_at", 0))
            strict = _curve([t.user_attrs.get("strict_rate", 0.0) for t in done])
            curves.setdefault(label, []).append([round(x, 4) for x in strict])
            first = strict[max(0, len(strict) // 5 - 1)]  # E4's yardstick: first 20% of the budget
            from .scaling import measure
            m = measure(study.get_trials(deepcopy=False), float(study.user_attrs["started_at"]), camp.workers)
            rows.append({"variant": label, "seed": seed, "trials": len(done), "strict_best_at_budget": strict[-1],
                         "strict_best_at_fifth": first, "strict_area": sum(strict) / len(strict),
                         "utilization": m.get("utilization") or 0.0})
    summary = {}
    for label, _ in ABLATIONS[kind]:
        r = [x for x in rows if x["variant"] == label]
        summary[label] = {k: [round(v, 4) for v in mean_stderr([x[k] for x in r])]
                          for k in ("strict_best_at_budget", "strict_best_at_fifth", "strict_area", "utilization")}
        summary[label]["runs"] = len(r)
    a, b = (lab for lab, _ in ABLATIONS[kind])
    wins = sum(1 for s in seeds
               if next(x for x in rows if x["variant"] == a and x["seed"] == s)["strict_area"]
               > next(x for x in rows if x["variant"] == b and x["seed"] == s)["strict_area"])
    result = {"kind": kind, "budget": budget, "seeds": seeds, "summary": summary, "runs": rows,
              "curves": curves, "first_beats_second": f"{wins}/{len(seeds)}"}
    (out_dir / f"ablation-{kind}.json").write_text(json.dumps(result, indent=2))
    prediction = {"objective": "a graded score climbs faster than a yes/no score",
                  "seeds": "starting from the published catalog finds bad settings sooner",
                  "coordination": "independent agents sharing one store do as well as one central optimizer, "
                                  "and keep workers busier"}[kind]
    lines = [f"# Ablation: {kind} ({budget} attempts per run, seeds {seeds})", "",
             f"Prediction under test (docs/INFERENCES.md): {prediction}.", "",
             "Both variants are measured on the same yardstick: the best strict failure rate found so far. "
             "Mean ± standard error across seeds; higher = found worse settings.", "",
             "| Variant | Best at budget | Best after first 20% | Area under best curve | Utilization |",
             "|---|---|---|---|---|"]
    for label, v in summary.items():
        lines.append(f"| {label} | {v['strict_best_at_budget'][0]:.3f} ± {v['strict_best_at_budget'][1]:.3f} | "
                     f"{v['strict_best_at_fifth'][0]:.3f} ± {v['strict_best_at_fifth'][1]:.3f} | "
                     f"{v['strict_area'][0]:.3f} ± {v['strict_area'][1]:.3f} | {v['utilization'][0]:.0%} |")
    lines += ["", f"{a} beat {b} on area under the curve in {wins} of {len(seeds)} seeds.", "",
              "On the mock this only shows the plumbing works; the mock's failure model is simple. "
              "Run it on a real model before reading anything into it. With few seeds, "
              "'no clear difference' is a valid result."]
    (out_dir / f"ablation-{kind}.md").write_text("\n".join(lines) + "\n")
    return result
