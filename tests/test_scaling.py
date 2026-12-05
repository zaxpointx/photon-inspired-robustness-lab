import json
import socket

import optuna

from prlab.campaign import Campaign, make_storage, run_campaign
from prlab.scaling import measure, scaling_experiment


def test_campaign_records_timing_machine_and_model(campaign_yaml, slow_mock_url, monkeypatch):
    monkeypatch.delenv("PRLAB_MACHINE", raising=False)
    camp = Campaign.from_yaml(campaign_yaml(name="sc", workers=2, max_trials=16, url=slow_mock_url))
    summary = run_campaign(camp)
    m = summary["scaling"]
    assert m["attempts"] >= 16 and m["workers"] == 2
    assert 0 < m["utilization"] <= 1.0
    assert m["attempts_per_hour"] > 0 and m["questions_per_hour"] > m["attempts_per_hour"]
    assert m["mean_attempt_s"] > 0.015, m  # each attempt makes several 15 ms calls
    assert m["target_models"] == ["mock-target"]
    # machine is a hash, never the raw hostname
    assert len(m["machines"]) == 1 and m["machines"][0].startswith("m-")
    assert socket.gethostname() not in json.dumps(summary)
    bests = [p["best"] for p in m["best_so_far"]]
    assert bests == sorted(bests)
    md = (camp.results_dir and open(f"{camp.results_dir}/{camp.name}/summary.md").read())
    assert "Utilization" in md


def test_machine_label_can_be_set(campaign_yaml, monkeypatch):
    monkeypatch.setenv("PRLAB_MACHINE", "byron-pc")
    camp = Campaign.from_yaml(campaign_yaml(name="lbl", workers=1, max_trials=10))
    run_campaign(camp, confirm=False)
    study = optuna.load_study(study_name="lbl", storage=make_storage(camp.storage))
    assert {t.user_attrs["machine"] for t in study.trials if t.state.name == "COMPLETE"} == {"byron-pc"}


def test_measure_counts_duplicates_and_overhead():
    from datetime import datetime
    t0 = 1000.0

    def tr(num, worker, start, end, x):
        t = optuna.trial.create_trial(params={"x": x}, distributions={"x": optuna.distributions.FloatDistribution(0, 1)},
                                      value=x, user_attrs={"worker": worker, "eval_started": start,
                                                           "eval_finished": end, "n": 4})
        t.datetime_start = datetime.fromtimestamp(start - 0.5)
        return t

    trials = [tr(0, 0, 1000, 1010, 0.1), tr(1, 1, 1000, 1010, 0.5), tr(2, 0, 1011, 1020, 0.5),
              tr(3, 1, 1011, 1020, 0.3)]
    m = measure(trials, t0, workers=2)
    assert m["utilization"] == round(38 / 40, 4)
    assert m["duplicate_rate"] == 0.25
    assert m["mean_pick_overhead_s"] == 0.5
    assert m["attempts_per_hour"] == round(4 / 20 * 3600, 1)
    assert [p["best"] for p in m["best_so_far"]] == [0.1, 0.5]


def test_scaling_experiment_writes_table(campaign_yaml, slow_mock_url, tmp_path):
    camp = Campaign.from_yaml(campaign_yaml(name="sx", url=slow_mock_url))
    rows = scaling_experiment(camp, [1, 2], 8, tmp_path / "out")
    assert [r["workers"] for r in rows] == [1, 2]
    assert all(r["attempts"] >= 8 for r in rows)
    md = (tmp_path / "out" / "scaling.md").read_text()
    assert "| store | 2 |" in md
    assert (tmp_path / "out" / "best_so_far.csv").read_text().startswith("store,workers,t_s")
    assert "Compared with Photon's public claims" in md and "about 31 tests per GPU per hour" in md
    assert "Too small to judge" in md  # 1 -> 2 workers is too narrow to call near-linear


def _row(workers, aph, attempts, attempt_s=100.0, pick=0.1, util=0.99, startup=1.0, window=36000.0, store="s"):
    return {"store": store, "workers": workers, "attempts": attempts, "attempts_per_hour": aph,
            "mean_attempt_s": attempt_s, "mean_pick_overhead_s": pick, "utilization": util,
            "steady_utilization": util, "startup_s": startup, "window_s": window}


def test_shape_check_matches_near_linear_and_high_utilization():
    from prlab.scaling import shape_check
    rows = [_row(1, 36, 100), _row(2, 71, 200), _row(4, 140, 400), _row(8, 270, 800)]
    res = shape_check(rows)["stores"]["s"]
    assert not res["too_small"] and not res["too_short"]
    assert [c["verdict"] for c in res["checks"]] == ["matches", "matches"]
    assert res["checks"][1]["projected_at_photon_test_length"] > 0.99


def test_shape_check_names_a_saturated_model_server():
    from prlab.scaling import shape_check
    rows = [_row(1, 36, 100, attempt_s=1.0), _row(8, 72, 800, attempt_s=4.0)]  # attempts 4x slower
    c = shape_check(rows)["stores"]["s"]["checks"][0]
    assert c["verdict"] == "does not match" and "model server" in c["why"]


def test_shape_check_says_when_a_run_is_too_short_or_small():
    from prlab.scaling import shape_check
    short = shape_check([_row(1, 36, 5, startup=30, window=60), _row(4, 140, 12, startup=30, window=60)])
    res = short["stores"]["s"]
    assert res["too_short"] and all(c["verdict"] == "can't judge" for c in res["checks"])
    one = shape_check([_row(4, 140, 400)])["stores"]["s"]
    assert "only one worker count" in one["too_small"][0]
    light = shape_check([_row(1, 3600, 400, attempt_s=0.05, pick=0.02, util=0.7),
                         _row(4, 14000, 1600, attempt_s=0.05, pick=0.02, util=0.7)])["stores"]["s"]["checks"][1]
    assert light["verdict"] == "does not match" and "light" in light["why"] and "Projection" in light["why"]
