import json

from prlab.campaign import Campaign, run_campaign
from prlab.fix import fix_and_retest, random_config, sign_test_p
from prlab.perturb import BOUNDS


def test_sign_test():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(10, 0) < 0.01
    assert sign_test_p(5, 5) == 1.0


def test_fresh_configs_are_valid_and_reproducible():
    import random
    a = random_config(random.Random("x"))
    assert a == random_config(random.Random("x"))
    for k, (lo, hi) in BOUNDS.items():
        assert lo <= a[k] <= hi


def test_fix_and_retest_on_mock(campaign_yaml):
    camp = Campaign.from_yaml(campaign_yaml(name="fx", workers=2, max_trials=30))
    run_campaign(camp, confirm=False)
    r = fix_and_retest(Campaign.from_yaml(campaign_yaml(name="fx")), fix="robust", top_k=3, n_fresh=2,
                       search_budget=12)
    rows = {(x["configs"], x["questions"]): x for x in r["rows"]}
    assert set(rows) == {(c, q) for c in ("found_by_search", "fresh_configs", "control")
                         for q in ("search_questions", "held_out_questions")}
    held = rows[("found_by_search", "held_out_questions")]
    assert held["before"]["n"] == held["after"]["n"] > 0
    # the mock is built to respond to the robust prompt, so across all rows the fix helps more than it hurts
    assert sum(x["fixed"] for x in r["rows"]) > sum(x["broken"] for x in r["rows"]), r["rows"]
    assert r["re_search"]["attempts"] >= 12
    md = open(f"{camp.results_dir}/fx/fix-robust.md").read()
    assert "Verdict" in md and "held_out_questions" in md
    # aggregate numbers only: no question or answer text in the report
    assert "capital of" not in json.dumps(r).lower()


def test_temperature_cap_label(campaign_yaml):
    camp = Campaign.from_yaml(campaign_yaml(name="fx2", workers=1, max_trials=12))
    run_campaign(camp, confirm=False)
    r = fix_and_retest(camp, fix="robust", max_temperature=0.5, top_k=2, n_fresh=1)
    assert r["fix"] == "robust+tmax0.5" and r["max_temperature"] == 0.5
