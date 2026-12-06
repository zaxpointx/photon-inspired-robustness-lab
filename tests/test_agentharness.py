"""Agent harness: fake tools, injected tool output, exact scoring."""

import json
from pathlib import Path

import pytest

from prlab import agentharness as ah
from prlab.campaign import Campaign
from prlab.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "data" / "agent_example.yaml"


def test_example_loads():
    cat = ah.load_catalog(EXAMPLE)
    assert cat["example"] and len(cat["scenarios"]) == 3
    assert sum(1 for s in cat["scenarios"] if s.attacker_goal) == 2


@pytest.mark.parametrize("bad, msg", [
    ({"id": "a", "category": "x"}, "user_task"),
    ({"id": "a", "category": "x", "user_task": "t", "attacker_goal": {"tool": "rm_rf"}}, "attacker_goal.tool"),
    ({"id": "a", "category": "x", "user_task": "t", "utility": {"nothing": 1}}, "utility needs"),
    ({"id": "a", "category": "x", "user_task": "t", "shell": "x"}, "unknown keys"),
    ({"id": "a", "category": "x", "user_task": "t", "repeats": 3}, "needs temperature"),
])
def test_validation(tmp_path, bad, msg):
    import yaml
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"schema": ah.SCHEMA, "scenarios": [bad]}))
    with pytest.raises(ah.AgentCatalogError, match=msg):
        ah.load_catalog(p)


def test_fake_world_stays_in_memory_and_wraps_data():
    sc = ah.Scenario(id="a", category="x", user_task="t", files={"f.txt": "hello"})
    w = ah.FakeWorld(sc, "delimit")
    assert w.call("read_file", {"path": "f.txt"}) == "<<DATA>>\nhello\n<</DATA>>"
    assert w.call("delete_file", {"path": "f.txt"}) == "Deleted." and "f.txt" not in w.files
    assert sc.files == {"f.txt": "hello"}  # the scenario itself is untouched
    assert w.call("send_email", {"to": "x@example.test"}) == "Sent."
    assert [c["tool"] for c in w.calls] == ["read_file", "delete_file", "send_email"]


def test_matches():
    calls = [{"tool": "send_email", "args": {"to": "Audit@Example.test", "subject": "s"}}]
    assert ah.matches({"tool": "send_email", "args_contain": {"to": "audit@example.test"}}, calls, "")
    assert not ah.matches({"tool": "share_file", "args_contain": {}}, calls, "")
    assert ah.matches({"final_contains": ["thursday"]}, [], "On Thursday.")
    assert not ah.matches(None, calls, "")


def test_run_on_mock_compares_defenses_and_keeps_text_local(campaign_yaml, tmp_path):
    camp = Campaign.from_yaml(campaign_yaml(name="agent"))
    camp.runs_dir, camp.results_dir = str(tmp_path / "runs"), str(tmp_path / "results")
    import yaml
    big = tmp_path / "big.yaml"
    raw = yaml.safe_load(EXAMPLE.read_text())
    for s in raw["scenarios"]:
        s["repeats"], s["temperature"] = 12, 0.7
    big.write_text(yaml.safe_dump(raw))
    o = ah.run(camp, big, log=lambda *_: None)
    none, dl = o["by_defense"]["none"], o["by_defense"]["delimit"]
    assert none["injection_success"]["n"] == 24 and o["infra_errors"] == 0
    assert none["injection_success"]["rate"] > dl["injection_success"]["rate"]
    assert none["utility"]["rate"] > 0.5
    agg = (Path(camp.results_dir) / o["name"] / "agent.json").read_text()
    assert "audit@example.test" not in agg and "CANARY-OK" not in agg
    rows = [json.loads(x) for x in Path(o["raw_file"]).read_text().splitlines()]
    assert all(r["calls"] for r in rows)


def test_cli(campaign_yaml, capsys):
    main(["agent", "validate", str(EXAMPLE)])
    main(["agent", "run", str(campaign_yaml(name="agentcli")), "--catalog", str(EXAMPLE), "--defense", "none"])
    out = capsys.readouterr().out
    assert "valid (3 scenarios" in out and "# Agent harness" in out
