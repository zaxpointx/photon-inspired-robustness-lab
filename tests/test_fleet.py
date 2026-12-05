"""Fleet health: counts per machine and worker, last-seen, stall detection, CLI."""

import time
import types

import optuna

from prlab import fleet
from prlab.campaign import Campaign, create_study, run_campaign
from prlab.cli import main


def _trial(state, machine, worker, *, n=6, started=None, finished=None, eval_s=None, number=0, model="m"):
    attrs = {"machine": machine, "worker": worker}
    if state == "COMPLETE":
        attrs["target_model"] = model  # set only on completed attempts, as campaign.objective does
        attrs["n"] = n
        attrs["finished_at"] = finished
        attrs["eval_started"] = (finished - eval_s) if (finished and eval_s) else None
        attrs["eval_finished"] = finished
    dt = types.SimpleNamespace(timestamp=lambda: started) if started else None
    return types.SimpleNamespace(state=optuna.trial.TrialState[state], user_attrs=attrs,
                                 datetime_start=dt, number=number)


def test_counts_group_by_machine_and_worker():
    now = 1000.0
    trials = [
        _trial("COMPLETE", "mac", 0, finished=now - 10, eval_s=5, n=6),
        _trial("COMPLETE", "mac", 1, finished=now - 20, eval_s=7, n=6),
        _trial("COMPLETE", "byron", 0, finished=now - 30, eval_s=9, n=8, model="llama"),
        _trial("FAIL", "byron", 0),
        _trial("RUNNING", "byron", 1, started=now - 15, number=9),
    ]
    h = fleet.health(trials, now=now, workers_configured=2)
    assert h["totals"] == {"machines": 2, "workers_seen": 4, "complete": 3, "failed": 1, "running": 1}
    mac = next(m for m in h["machines"] if m["machine"] == "mac")
    byron = next(m for m in h["machines"] if m["machine"] == "byron")
    assert mac["complete"] == 2 and mac["workers_seen"] == 2 and mac["questions"] == 12
    assert byron["failed"] == 1 and byron["running"] == 1 and byron["models"] == ["llama"]
    assert mac["mean_attempt_s"] == 6.0  # (5 + 7) / 2
    assert mac["last_seen_ago_s"] == 10.0  # most recent completed attempt
    assert not h["stalled"]  # the running attempt is only 15 s old


def test_stall_detection():
    now = 1000.0
    trials = [
        _trial("RUNNING", "byron", 0, started=now - 600, number=3),
        _trial("RUNNING", "mac", 0, started=now - 10, number=4),
    ]
    h = fleet.health(trials, now=now, stale_after=270)
    assert len(h["stalled"]) == 1
    assert h["stalled"][0]["machine"] == "byron" and h["stalled"][0]["trial"] == 3
    assert h["stalled"][0]["age_s"] == 600.0


def test_render_is_plain_and_flags_stop():
    now = 1000.0
    h = fleet.health([_trial("COMPLETE", "mac", 0, finished=now - 5, eval_s=5)], now=now, workers_configured=1)
    text = fleet.render(h, "demo", stop_reason="plateau")
    assert "# Fleet: demo" in text and "Stop flag set: plateau" in text
    assert "mac" in text and "| Machine |" in text


def test_empty():
    h = fleet.health([], now=1000.0)
    assert h["totals"]["complete"] == 0 and h["machines"] == []
    assert "No stalled attempts" not in fleet.render(h, "demo")  # nothing running, so no stall line


def test_fleet_after_a_real_mock_campaign(campaign_yaml, capsys, monkeypatch):
    monkeypatch.setenv("PRLAB_MACHINE", "testbox")
    cfg = campaign_yaml(name="fleetrun", workers=2, max_trials=12)
    camp = Campaign.from_yaml(cfg)
    run_campaign(camp, confirm=False)

    assert main(["fleet", str(cfg), "--json"]) == 0
    import json
    data = json.loads(capsys.readouterr().out)
    assert data["campaign"] == "fleetrun"
    assert data["totals"]["complete"] >= 10
    assert any(m["machine"] == "testbox" for m in data["machines"])
    assert data["workers_configured_here"] == 2
    assert not data["stalled"]  # a finished run has no running attempts

    assert main(["fleet", str(cfg)]) == 0  # human-readable path
    assert "Fleet: fleetrun" in capsys.readouterr().out


def test_fleet_unknown_campaign(campaign_yaml, capsys):
    cfg = campaign_yaml(name="never-created")
    assert main(["fleet", str(cfg)]) == 0
    assert "no campaign named" in capsys.readouterr().err
