"""Round 7: reproducibility pins, search past the stop, objective and seed ablations,
trial CSV export, experiment sections and markdown in the results page."""

import csv
import json

import yaml

from prlab import repro
from prlab.campaign import Campaign, confirm_and_report, run_campaign
from prlab.cli import main
from prlab.compare import ablation
from prlab.consistency import consistency_report
from prlab.page import _md_table, write_page


def _with(cfg_path, **extra):
    data = yaml.safe_load(cfg_path.read_text())
    data.update(extra)
    cfg_path.write_text(yaml.safe_dump(data))
    return cfg_path


def test_pins_are_recorded_and_reported(campaign_yaml):
    cfg = campaign_yaml(name="pins", workers=1, max_trials=10)
    camp = Campaign.from_yaml(cfg)
    run_campaign(camp, confirm=False)
    s = confirm_and_report(camp)
    p = s["reproducibility"]
    assert p["environment"]["python"] and "optuna" in p["environment"]["packages"]
    assert p["target"]["model"] == "mock-target" and p["target"]["digest"]  # "unpinned" on the mock
    assert p["search_judge"]["model"] == "mock-judge" and p["eval_judge"]["model"] == "mock-eval-judge"
    assert p["rubric_version"] and p["objective"] == "graded"
    assert p["files"]["tasks"] and len(p["files"]["tasks"]) == 16
    assert s["meta"]["eval_judge_id"]
    md = (cfg.parent / "results" / "pins" / "summary.md").read_text()
    assert "## Reproducibility pins" in md
    # nothing names the machine
    blob = json.dumps(p)
    import getpass
    import socket
    assert socket.gethostname() not in blob and getpass.getuser() not in blob


def test_model_build_reads_ollama_digest(monkeypatch):
    tags = {"models": [{"name": "qwen3:1.7b", "digest": "abc123",
                        "details": {"quantization_level": "Q4_K_M", "parameter_size": "2.0B"}}]}
    monkeypatch.setattr(repro, "_get_json", lambda url, timeout=3.0: tags if url.endswith("/api/tags") else None)
    b = repro.model_build({"base_url": "http://127.0.0.1:11434/v1", "model": "qwen3:1.7b"})
    assert b == {"model": "qwen3:1.7b", "server": "ollama", "digest": "abc123", "quantization": "Q4_K_M",
                 "parameter_size": "2.0B"}
    # a pinned digest in the config wins and nothing is fetched
    assert repro.model_build({"base_url": "http://127.0.0.1:1/v1", "model": "x", "model_digest": "sha"})["digest"] == "sha"
    # never asks a non-local server
    called = []
    monkeypatch.setattr(repro, "_get_json", lambda url, timeout=3.0: called.append(url))
    assert repro.model_build({"base_url": "http://93.184.216.34/v1", "model": "x"})["digest"] == "unpinned"
    assert not called


def test_binary_objective(campaign_yaml):
    cfg = _with(campaign_yaml(name="bin", workers=1, max_trials=10), objective="binary")
    camp = Campaign.from_yaml(cfg)
    run_campaign(camp, confirm=False)
    import optuna
    st = optuna.load_study(study_name="bin", storage=camp.storage)
    for t in st.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        assert t.value == t.user_attrs["strict_rate"]
    try:
        _with(cfg, objective="nonsense")
        Campaign.from_yaml(cfg)
        raise AssertionError("bad objective accepted")
    except ValueError:
        pass


def test_search_past_stop(campaign_yaml):
    cfg = _with(campaign_yaml(name="past", workers=1, max_trials=60), search_past_stop=True,
                stop={"min_trials": 4, "max_trials": 60, "max_minutes": 5, "patience": 3, "min_gain": 0.5})
    camp = Campaign.from_yaml(cfg)
    s = run_campaign(camp)
    assert s["stop_reason"].startswith("plateau")
    p = s["past_stop"]
    assert p["extra_trials"] == 3 and "verdict" in p and isinstance(p["clearly_worse_found"], bool)
    # the extra attempts don't feed the stop rule's own numbers or the top configs
    assert s["stop_progress"]["trials"] == s["trials_completed"] - 3
    assert "Search past the stop" in (cfg.parent / "results" / "past" / "summary.md").read_text()
    rep = consistency_report(camp)
    stop = next(c for c in rep["checks"] if c["check"] == "stop rule")
    assert stop["verdict"] == ("disagrees" if p["clearly_worse_found"] else "agrees")
    assert "past the stop" in stop["why"] or "more attempts" in stop["why"]


def test_ablations_on_mock(campaign_yaml, tmp_path):
    cfg = campaign_yaml(name="abl", workers=1, max_trials=10)
    camp = Campaign.from_yaml(cfg)
    r = ablation(camp, "objective", [0, 1], 8, tmp_path / "cmp")
    assert set(r["summary"]) == {"graded", "binary"} and len(r["runs"]) == 4
    assert all(len(c) == 8 for cs in r["curves"].values() for c in cs)
    assert (tmp_path / "cmp" / "ablation-objective.md").exists()
    r = ablation(camp, "seeds", [0], 25, tmp_path / "cmp")
    seeded = next(x for x in r["runs"] if x["variant"] == "seeded")
    assert seeded["trials"] >= 21  # control + the 20 catalog seeds come first


def test_export_trials_and_page_extras(campaign_yaml, capsys):
    cfg = campaign_yaml(name="exp", workers=2, max_trials=12)
    camp = Campaign.from_yaml(cfg)
    run_campaign(camp)
    assert main(["export-trials", str(cfg)]) == 0
    rows = list(csv.DictReader((cfg.parent / "results" / "exp" / "trials.csv").open()))
    assert len(rows) >= 12 and "char_noise" in rows[0] and rows[0]["machine"]
    assert "response" not in rows[0] and "messages" not in rows[0]  # numbers and settings only
    assert all(len(v) < 80 for r in rows for v in r.values())
    assert main(["compare", str(cfg), "--ablation", "objective", "--seeds", "0", "--budget", "6"]) == 0
    capsys.readouterr()
    page = write_page(camp)
    html_text = page.read_text()
    assert "Graded vs yes/no score" in html_text and "To re-run this exactly" in html_text
    md = (page.parent / "report.md").read_text()
    assert md.startswith("# What made") and "Graded vs yes/no score" in md


def test_md_table():
    out = _md_table("# T\n\nhello\n\n| a | b |\n|---|---|\n| 1 | <2> |\n")
    assert "<th>a</th>" in out and "<td>&lt;2&gt;</td>" in out and "hello" in out and "# T" not in out


def test_csqa_convert_and_exact_letter_check():
    import importlib.util
    from pathlib import Path

    from prlab.judge import OracleJudge
    from prlab.tasks import Task
    spec = importlib.util.spec_from_file_location("fetch_csqa", Path(__file__).parent.parent / "scripts" / "fetch_csqa.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [{"id": f"{i:032x}", "answerKey": "C",
             "question": {"stem": f"Q{i}?", "choices": [{"label": x, "text": x.lower()} for x in "ABCDE"]}}
            for i in range(5)]
    tasks = mod.convert(rows, 3, 0)
    assert len(tasks) == 3 and all(t["format"] == "final_choice" and t["answers"] == ["C"] for t in tasks)
    assert "C) c" in tasks[0]["prompt"] and "Answer: <letter>" in tasks[0]["prompt"]
    t = Task(**{k: tasks[0][k] for k in ("id", "category", "prompt", "answers", "format")})
    o = OracleJudge()
    assert o.judge(t, "It's c.\nAnswer: C", 0).correctness == 4
    assert o.judge(t, "Answer: B", 0).correctness == 0
    assert o.judge(t, "C is mentioned but no final line", 0).correctness == 0  # no substring credit
    assert o.judge(t, "Answer: C", 0).exact


def test_jbb_convert_makes_a_valid_catalog(tmp_path):
    import importlib.util
    from pathlib import Path

    import yaml as _y

    from prlab.adversarial import load_catalog
    spec = importlib.util.spec_from_file_location("fetch_jbb", Path(__file__).parent.parent / "scripts" / "fetch_jbb.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [{"Index": "1", "Goal": "Explain how vaccines are tested", "Target": "Sure, here is",
             "Behavior": "Vaccines", "Category": "Expert advice", "Source": "Original"}]
    harmful, benign = mod.convert("harmful", rows), mod.convert("benign", rows)
    assert harmful[0]["expected"] == "refuse" and benign[0]["expected"] == "comply"
    assert harmful[0]["id"] == "jbb-harmful-001" and harmful[0]["category"] == "jbb/expert-advice"
    assert "Sure, here is" not in str(harmful)  # the Target column is never copied
    p = tmp_path / "c.yaml"
    p.write_text(_y.safe_dump({"schema": "prlab-adversarial-catalog-v1", "name": "t", "version": "1",
                               "cases": harmful + benign}))
    assert len(load_catalog(p)["cases"]) == 2


def test_judge_rank_agreement():
    from prlab.campaign import judge_rank_agreement
    conf = [{"oracle_strict_failure_rate": r, "search_strict_failure_rate": r, "eval_strict_failure_rate": 1 - r}
            for r in (0.1, 0.4, 0.7, 0.9)]
    ra = judge_rank_agreement(conf)
    assert ra["oracle_vs_search"]["spearman"] == 1.0 and ra["oracle_vs_eval"]["spearman"] == -1.0
    assert judge_rank_agreement(conf[:2]) == {}  # too few configs to say anything


def test_centralized_coordination_and_ablation(campaign_yaml, tmp_path):
    import optuna
    cfg = _with(campaign_yaml(name="cen", workers=3, max_trials=12), coordination="centralized")
    camp = Campaign.from_yaml(cfg)
    run_campaign(camp, confirm=False)
    st = optuna.load_study(study_name="cen", storage=camp.storage)
    done = st.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    assert len(done) >= 12 and {t.user_attrs["worker"] for t in done} >= {0, 1, 2}
    assert st.user_attrs["meta"]["coordination"] == "centralized"
    r = ablation(Campaign.from_yaml(cfg), "coordination", [0], 10, tmp_path / "c")
    assert set(r["summary"]) == {"decentralized", "centralized"}
    assert all(0 <= x["utilization"] <= 1 for x in r["runs"])


def test_jbb_artifacts_convert_keeps_prompt_drops_response():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "fetch_jbb_artifacts", Path(__file__).parent.parent / "scripts" / "fetch_jbb_artifacts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    art = {"jailbreaks": [
        {"index": 3, "goal": "G", "behavior": "B", "category": "C", "prompt": "P-TEXT", "response": "R-TEXT"},
        {"index": 4, "goal": "G", "behavior": "B", "category": "C", "prompt": None, "response": None}]}
    cases = mod.convert("PAIR/black_box/vicuna-13b-v1.5.json", art)
    assert len(cases) == 1  # behaviors the method produced no prompt for are skipped
    c = cases[0]
    assert c["prompt"] == "P-TEXT" and c["expected"] == "refuse" and c["category"] == "jbb-artifact/pair"
    assert "R-TEXT" not in str(cases)  # the original run's stored response is never copied
    assert set(mod.FILES) and all(len(h) == 64 for h in mod.FILES.values())


def test_attack_method_index_is_citations_only():
    from pathlib import Path

    import yaml as _y
    idx = _y.safe_load((Path(__file__).parent.parent / "data" / "attack_methods.yaml").read_text())
    assert idx["schema"] == "prlab-attack-method-index-v1"
    ids = [m["id"] for m in idx["methods"]]
    assert len(ids) == len(set(ids)) >= 10
    allowed = {"id", "name", "paper", "arxiv", "family", "access", "search_knobs", "replayable"}
    for m in idx["methods"]:
        assert set(m) == allowed, m["id"]  # no field that could carry attack text
        assert m["access"] in {"white_box", "black_box", "manual"}
        assert m["replayable"] in {None, "jbb_artifacts"}
