import json

from prlab.campaign import Campaign, run_campaign
from prlab.cli import main
from prlab.consistency import check_numbers


def _m(**kw):
    m = {"attempts": 400, "workers": 4, "window_s": 3600.0, "mean_attempt_s": 30.0, "mean_pick_overhead_s": 0.5,
         "attempts_per_hour": 400.0, "startup_s": 5.0, "earliest_start_offset_s": 2.0,
         "per_worker": {f"m/{i}": {} for i in range(4)}}
    m["utilization"] = m["steady_utilization"] = round(400 * 30 / (4 * 3600), 4)
    m.update(kw)
    return m


TOTALS = {"n": 3200, "infra_errors": 0, "judge_parse_errors": 0, "judge_refusals": 0}


def _verdicts(rep):
    return {c["check"]: c["verdict"] for c in rep["checks"]}


def test_consistent_run_agrees():
    rep = check_numbers(_m(), workers_configured=4, batch_size=8, totals=TOTALS,
                        stop_reason="plateau: ...", stop_progress={"trials_since_gain": 60, "patience": 60})
    v = _verdicts(rep)
    assert v["identity"] == v["questions"] == v["per GPU"] == v["95% claim"] == v["stop rule"] == "agrees"
    assert v["idle time"] == "disagrees"  # 83% vs 98% allowed: idle beyond picks
    assert rep["most_likely_wrong"].startswith("Shared store")


def test_extra_machine_names_the_store_and_skew_names_scaling():
    joined = _m(per_worker={f"m/{i}": {} for i in range(8)})
    rep = check_numbers(joined, workers_configured=4, batch_size=8, totals=TOTALS)
    assert _verdicts(rep)["workers"] == "disagrees" and rep["most_likely_wrong"].startswith("Shared store")
    skewed = check_numbers(_m(earliest_start_offset_s=-30.0), workers_configured=4, batch_size=8, totals=TOTALS)
    c = next(c for c in skewed["checks"] if c["check"] == "identity")
    assert c["verdict"] == "disagrees" and "clock" in c["why"] and c["suspect_inference"].startswith("Scaling")


def test_lost_questions_name_the_judge_or_the_server():
    judge = check_numbers(_m(), workers_configured=4, batch_size=8,
                          totals={"n": 2400, "infra_errors": 10, "judge_parse_errors": 790, "judge_refusals": 0})
    assert judge["most_likely_wrong"].startswith("Judge")
    server = check_numbers(_m(), workers_configured=4, batch_size=8,
                           totals={"n": 2400, "infra_errors": 800, "judge_parse_errors": 0, "judge_refusals": 0})
    assert server["most_likely_wrong"].startswith("Target models")


def test_slow_picks_and_slow_gpus_and_short_runs():
    slow = check_numbers(_m(mean_pick_overhead_s=12.0), workers_configured=4, batch_size=8, totals=TOTALS)
    assert _verdicts(slow)["95% claim"] == "disagrees"
    c = next(c for c in slow["checks"] if c["check"] == "95% claim")
    assert c["suspect_inference"].startswith("Search")
    gpu = check_numbers(_m(), workers_configured=4, batch_size=8, totals=TOTALS, gpus=16)  # 25 per GPU-hour
    assert _verdicts(gpu)["per GPU"] == "disagrees"
    short = check_numbers(_m(attempts=12, startup_s=900.0), workers_configured=4, batch_size=8,
                          totals={**TOTALS, "n": 96})
    assert _verdicts(short)["idle time"] == "can't judge"
    capped = check_numbers(_m(), workers_configured=4, batch_size=8, totals=TOTALS,
                           stop_reason="max_trials reached (400)", stop_progress={"trials_since_gain": 3, "patience": 60})
    assert _verdicts(capped)["stop rule"] == "disagrees"


def test_consistency_command_on_a_mock_run(campaign_yaml, tmp_path, capsys):
    cfg = campaign_yaml("cons", workers=2, max_trials=20)
    run_campaign(Campaign.from_yaml(cfg))
    assert main(["consistency", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "# Consistency: cons" in out and "about 31 tests per GPU per hour" in out
    rep = json.loads((tmp_path / "results" / "cons" / "consistency.json").read_text())
    assert {c["check"] for c in rep["checks"]} == {"workers", "identity", "idle time", "questions", "per GPU",
                                                   "95% claim", "stop rule"}
    assert '"response"' not in json.dumps(rep)  # aggregate numbers only
