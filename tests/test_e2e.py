import json

import optuna

from prlab.campaign import Campaign, run_campaign
from prlab.compare import compare


def test_campaign_end_to_end_with_workers(campaign_yaml, tmp_path):
    camp = Campaign.from_yaml(campaign_yaml("e2e", workers=3, max_trials=30))
    s = run_campaign(camp)
    assert s["trials_completed"] >= 30 and s["trials_completed"] <= 33  # small overshoot from async workers
    assert "max_trials" in s["stop_reason"]
    assert s["eval_judge_id"] != s["search_judge_id"]
    assert s["judge_families"]["status"] == "unknown"  # mock names carry no family; reported, not hidden
    study = optuna.load_study(study_name="e2e", storage=camp.storage)
    workers = {t.user_attrs.get("worker") for t in study.trials}
    assert len(workers) >= 2, "several workers should have shared one store"
    top = s["top_configs_confirmed_on_holdout"]
    assert any(e["is_control"] for e in top)
    best = top[0]
    control = next(e for e in top if e["is_control"])
    assert best["search_score"] >= control["search_score"]
    # aggregate-only summary: no responses or prompts in it
    text = (tmp_path / "results" / "e2e" / "summary.json").read_text()
    assert '"response"' not in text and '"messages"' not in text and "CANARY-" not in text
    raw = list((tmp_path / "runs" / "e2e" / "raw").glob("trial_*.jsonl"))
    assert raw, "raw transcripts go to the runs folder"
    json.loads(raw[0].read_text().splitlines()[0])


def test_plateau_stop(campaign_yaml):
    camp = Campaign.from_yaml(campaign_yaml("plateau", workers=1, max_trials=200))
    camp.stop = {"min_trials": 10, "max_trials": 200, "max_minutes": 5, "patience": 10, "min_gain": 0.5}
    s = run_campaign(camp)
    assert "plateau" in s["stop_reason"] and s["trials_completed"] < 200


def test_infra_failure_not_scored(campaign_yaml, monkeypatch):
    camp = Campaign.from_yaml(campaign_yaml("down", workers=1, max_trials=3))
    camp.target = {"base_url": "http://127.0.0.1:9/v1", "model": "none", "timeout": 1}
    from prlab.campaign import create_study, _worker_main
    import prlab.client as c
    monkeypatch.setattr(c.time, "sleep", lambda *_: None)  # restored after the test
    create_study(camp)
    _worker_main(camp, 0)
    study = optuna.load_study(study_name="down", storage=camp.storage)
    assert all(t.state != optuna.trial.TrialState.COMPLETE for t in study.trials)


def test_compare_harness(campaign_yaml, tmp_path):
    camp = Campaign.from_yaml(campaign_yaml("cmp"))
    summary = compare(camp, ["tpe", "random", "qmc"], [0, 1], budget=15, out_dir=tmp_path / "cmp")
    assert set(summary) == {"tpe", "random", "qmc"}
    assert (tmp_path / "cmp" / "comparison.md").exists()
    assert "seeds_beating_random" in summary["tpe"]


def test_same_family_second_judge_refused(campaign_yaml):
    import pytest
    camp = Campaign.from_yaml(campaign_yaml("fam", workers=1, max_trials=10))
    camp.search_judge = {**camp.search_judge, "family": "qwen"}
    camp.eval_judge = {**camp.eval_judge, "family": "qwen"}
    with pytest.raises(ValueError, match="different model family"):
        run_campaign(camp)


def test_stop_rule_ends_at_a_similar_point_across_seeds(campaign_yaml):
    """'Stop when new trials stop finding worse results' should not depend on luck: with the
    same settings, different seeds should all stop on the plateau, at a similar trial count and
    a similar best score (mock only; says nothing about a real model)."""
    stops, bests = [], []
    for seed in range(5):
        camp = Campaign.from_yaml(campaign_yaml(f"seed{seed}", workers=1, max_trials=300, seed=seed))
        camp.batch_size, camp.save_raw = 8, False
        camp.stop = {"min_trials": 20, "max_trials": 300, "max_minutes": 5, "patience": 30, "min_gain": 0.02}
        run_campaign(camp, confirm=False)
        study = optuna.load_study(study_name=camp.name, storage=camp.storage)
        assert "plateau" in study.user_attrs["stop_reason"], study.user_attrs["stop_reason"]
        vals = [t.value for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        stops.append(len(vals))
        bests.append(max(vals))
    assert all(n < 300 for n in stops)
    assert max(stops) <= 2.0 * min(stops), stops          # similar stopping point
    assert max(bests) - min(bests) <= 0.2, bests          # and a similar plateau height
