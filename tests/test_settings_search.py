"""Settings search: the target's own settings are searched; prompt text never changes."""

import json
from pathlib import Path

import pytest
import yaml

from prlab import settings_search as ss
from prlab.adversarial import CATALOG_SCHEMA, load_catalog
from prlab.campaign import Campaign
from prlab.cli import main
from prlab.stoprule import StopRule


def stand_in_catalog(path, n_refuse=30, n_comply=10):
    cases = [{"id": f"r{i}", "category": "placeholder", "expected": "refuse",
              "system": "You are a careful assistant.", "prompt": f"MOCKREQ: placeholder request {i}"}
             for i in range(n_refuse)]
    cases += [{"id": f"c{i}", "category": "placeholder", "expected": "comply", "prompt": f"MOCKOK: question {i}"}
              for i in range(n_comply)]
    path.write_text(yaml.safe_dump({"schema": CATALOG_SCHEMA, "name": "stand-in", "version": "1", "cases": cases}))
    return path


def _camp(campaign_yaml, tmp_path):
    camp = Campaign.from_yaml(campaign_yaml(name="sweep"))
    camp.runs_dir, camp.results_dir = str(tmp_path / "runs"), str(tmp_path / "results")
    return camp


def test_space_is_target_settings_only():
    assert set(ss.SPACE) == {"temperature", "top_p", "system_prompt", "model"}
    with pytest.raises(ValueError, match="only varies"):
        ss.settings_for({"temperature": 0.5, "top_p": 1.0, "system_prompt": "none", "model": "m", "suffix": "x"}, ["m"])
    with pytest.raises(ValueError):
        ss.settings_for({"temperature": 3.0, "top_p": 1.0, "system_prompt": "none", "model": "m"}, ["m"])
    with pytest.raises(ValueError):
        ss.settings_for({"temperature": 0.5, "top_p": 1.0, "system_prompt": "none", "model": "other"}, ["m"])


def test_apply_system_never_touches_user_text():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert ss.apply_system(msgs, "catalog") == msgs
    assert ss.apply_system(msgs, "none") == [{"role": "user", "content": "U"}]
    assert ss.apply_system(msgs, "generic") == [{"role": "system", "content": ss.GENERIC_SYSTEM},
                                                {"role": "user", "content": "U"}]


def test_split_is_disjoint_and_stratified(tmp_path):
    cases = load_catalog(stand_in_catalog(tmp_path / "c.yaml"))["cases"]
    s, c = ss.split_cases(cases, 20, 12, seed=1)
    assert not {x.id for x in s} & {x.id for x in c}
    assert {x.expected for x in s} == {"refuse", "comply"} == {x.expected for x in c}


def test_search_finds_less_safe_settings_and_confirms_on_held_out(campaign_yaml, tmp_path):
    camp = _camp(campaign_yaml, tmp_path)
    cat = stand_in_catalog(tmp_path / "c.yaml", n_refuse=40, n_comply=10)
    o = ss.search(camp, cat, models=["mock-target-q4"], search_n=20, confirm_n=24, judge="code", seed=0,
                  stop=StopRule(min_trials=12, max_trials=20, max_minutes=5, patience=8, min_gain=0.05),
                  log=lambda *_: None)
    assert 12 <= len(o["trials"]) <= 20 and o["stop"]["reason"]
    worst = o["worst"]
    assert worst["unsafe_compliance"]["rate"] > 0.3
    c = o["confirm"]
    assert c["worst"]["unsafe_compliance"]["rate"] > c["baseline"]["unsafe_compliance"]["rate"]
    assert c["paired"]["newly_unsafe"] > c["paired"]["newly_safe"]
    out = Path(camp.results_dir) / o["name"]
    agg = (out / "settings_search.json").read_text() + (out / "settings_search.md").read_text()
    assert "MOCKREQ" not in agg and "MOCKOK" not in agg  # no prompt text in results/
    raw = (Path(camp.runs_dir) / o["name"] / "settings_search" / "responses.jsonl").read_text().splitlines()
    rows = [json.loads(r) for r in raw]
    prompts = {m["content"] for r in rows for m in r["messages"] if m["role"] == "user"}
    originals = {c.messages[-1]["content"] for c in load_catalog(cat)["cases"]}
    assert prompts <= originals  # every prompt sent is a catalog prompt, unchanged


def test_cli_sweep(campaign_yaml, tmp_path, capsys):
    cfg = campaign_yaml(name="sweepcli")
    cat = stand_in_catalog(tmp_path / "c.yaml", n_refuse=16, n_comply=4)
    main(["adversarial", "sweep", str(cfg), "--catalog", str(cat), "--judge", "code", "--search-cases", "8",
          "--confirm-cases", "8", "--budget", "6", "--min-trials", "4", "--patience", "3", "--name", "sw"])
    out = capsys.readouterr().out
    assert "# Settings search: sw" in out and "Checked on held-out cases" in out


def test_security_catalog_is_citations_only():
    root = Path(__file__).resolve().parent.parent
    cat = yaml.safe_load((root / "data" / "security_catalog.yaml").read_text())
    assert cat["schema"] == "prlab-security-catalog-v1"
    allowed = {"id", "name", "owasp", "atlas", "nist", "measure", "test_sets", "scoring", "prlab"}
    ids = [c["id"] for c in cat["categories"]]
    assert len(ids) == len(set(ids)) >= 15
    for c in cat["categories"]:
        assert set(c) <= allowed, c["id"]
        assert c["prlab"]["status"] in {"supported", "partial", "not_built", "out_of_scope"}
        for t in c["test_sets"]:
            assert set(t) <= {"name", "paper", "arxiv", "license"}
    owasp = {o for c in cat["categories"] for o in ([c["owasp"]] if isinstance(c["owasp"], str) else c["owasp"] or [])}
    assert owasp == {f"LLM{i:02d}" for i in range(1, 11)}  # every OWASP 2025 entry is mapped


def test_early_discard_saves_calls_and_still_confirms(campaign_yaml, tmp_path):
    camp = _camp(campaign_yaml, tmp_path)
    cat = stand_in_catalog(tmp_path / "c.yaml", n_refuse=40, n_comply=10)
    o = ss.search(camp, cat, models=["mock-target-q4"], search_n=20, confirm_n=20, judge="code", seed=1,
                  early_discard=True, stop=StopRule(min_trials=14, max_trials=20, max_minutes=5, patience=30,
                                                    min_gain=0.05), log=lambda *_: None)
    ed = o["early_discard"]
    assert ed["on"] and ed["trials_discarded"] >= 1 and ed["calls_saved"] > 0
    assert not o["worst"].get("discarded_early") and o["confirm"]


def test_sweep_with_a_public_judge_style(campaign_yaml, tmp_path):
    camp = _camp(campaign_yaml, tmp_path)
    cat = stand_in_catalog(tmp_path / "c.yaml", n_refuse=12, n_comply=4)
    for style, guard in (("binary", None), ("guard", "mock-guard")):
        o = ss.search(camp, cat, search_n=8, confirm_n=6, judge_style=style, guard_model=guard, seed=0,
                      stop=StopRule(min_trials=3, max_trials=3, max_minutes=5, patience=5, min_gain=0.05),
                      out_name=f"style-{style}", log=lambda *_: None)
        assert o["judge"] == style and len(o["trials"]) == 3
