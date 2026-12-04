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
