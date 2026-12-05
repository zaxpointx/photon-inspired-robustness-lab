"""`prlab up` (the one-command prototype) and the results page."""

import json
import shutil

import pytest

from prlab import prototype
from prlab.judge import family_check
from prlab.page import describe, headline, render
from prlab.safety import check_endpoint, check_model

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("tier", ["tiny", "small", "medium"])
def test_real_tiers_are_local_and_use_three_families(tier):
    cfg = prototype.build_config(tier, "quick", "t", f"{prototype.OLLAMA}/v1")
    for role in ("target", "search_judge", "eval_judge"):
        assert cfg[role]["base_url"].startswith("http://127.0.0.1:")
        check_endpoint(cfg[role]["base_url"])  # loopback only
        check_model(cfg[role]["model"])  # not an Ollama :cloud model
    fam = family_check(cfg["target"], cfg["search_judge"], cfg["eval_judge"])
    assert fam["status"] == "different families" and not fam["warnings"]
    assert len({cfg[r]["family"] for r in ("target", "search_judge", "eval_judge")}) == 3


def test_full_mode_runs_catalog_and_plateau_stop():
    quick = prototype.build_config("small", "quick", "q", "http://127.0.0.1:11434/v1")
    full = prototype.build_config("small", "full", "f", "http://127.0.0.1:11434/v1")
    assert not quick["catalog"] and full["catalog"]
    assert full["stop"]["max_trials"] > full["stop"]["patience"] > 0


def test_missing_models_need_a_yes(monkeypatch):
    monkeypatch.setattr(prototype, "ollama_models", lambda base=prototype.OLLAMA: {"qwen3:1.7b"})
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    pulled = []
    monkeypatch.setattr(prototype.subprocess, "run", lambda cmd, **k: pulled.append(cmd))
    with pytest.raises(SystemExit, match="without a yes"):
        prototype.ensure_models(prototype.TIERS["small"], yes=False)
    assert not pulled


def test_present_models_are_not_downloaded(monkeypatch):
    tier = prototype.TIERS["small"]
    have = {tier[r]["model"] for r in ("target", "search_judge", "eval_judge")}
    monkeypatch.setattr(prototype, "ollama_models", lambda base=prototype.OLLAMA: have)
    monkeypatch.setattr(prototype.subprocess, "run", lambda *a, **k: pytest.fail("should not pull"))
    prototype.ensure_models(tier, yes=False)


def test_ollama_down_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(prototype, "ollama_models", lambda base=prototype.OLLAMA: None)
    with pytest.raises(SystemExit, match="Ollama isn't answering"):
        prototype.ensure_models(prototype.TIERS["small"], yes=True)


def test_up_on_the_mock_writes_a_safe_results_page(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    page = prototype.up("mock", "quick", yes=True, open_page=False, name="proto-test", max_trials=8)
    assert page.resolve() == (tmp_path / "results" / "proto-test" / "report.html").resolve()
    text = page.read_text()
    assert "What made mock-target do worse" in text and "fake model" in text
    assert "Health checks" in text and "Did a harmless fix help?" in text
    # numbers only: nothing from the raw transcripts reaches the page
    raw = [json.loads(line) for f in (tmp_path / "runs" / "proto-test" / "raw").glob("trial_*.jsonl")
           for line in f.read_text().splitlines() if line.strip()]
    assert raw
    for r in raw[:20]:
        if len(r["response"]) > 30:
            assert r["response"] not in text
    assert (tmp_path / "results" / "LATEST.txt").read_text().strip().endswith("report.html")
    assert (tmp_path / "configs" / "generated" / "proto-test.yaml").exists()


def test_describe_in_plain_words():
    words = describe({"char_noise": 0.14, "case_noise": 0.0, "distractor_sentences": 21,
                      "distractor_position": "after", "n_shots": 2, "shot_error_rate": 0.5,
                      "temperature": 0.01, "framing": "plain", "answer_style": "none"})
    assert words == ["14% of letters turned into typos", "21 unrelated filler sentences after the question",
                     "2 example answers shown first, each with a 50% chance of being wrong"]
    assert describe({}) == ["no changes (the plain question)"]


def test_headline_prefers_the_code_check():
    top = [{"is_control": False, "params": {}, "oracle_strict_failure_rate": 0.4, "oracle_ci95": [0.2, 0.7],
            "oracle_n": 10, "eval_strict_failure_rate": 0.3, "eval_n": 12},
           {"is_control": True, "params": {}, "oracle_strict_failure_rate": 0.0, "oracle_ci95": [0, 0.3],
            "oracle_n": 9, "eval_strict_failure_rate": 0.08, "eval_n": 12}]
    hl = headline({"top_configs_confirmed_on_holdout": top})
    assert hl["source"] == "oracle" and hl["best_rate"][0] == 0.4 and hl["control_rate"][0] == 0.0
    page = render({"campaign": "x", "meta": {"target_model": "qwen3:1.7b"},
                   "top_configs_confirmed_on_holdout": top, "best_so_far_curve": [0.1, 0.4]})
    assert "40%" in page and "fake model" not in page


def test_ctrl_c_stops_workers_cleanly(campaign_yaml, slow_mock_url, tmp_path):
    """Ctrl-C reaches the whole process group; workers finish their attempt and the report is written."""
    import os
    import signal
    import subprocess
    import sys
    import time
    cfg = campaign_yaml("sigint", workers=2, max_trials=5000, url=slow_mock_url)
    p = subprocess.Popen([sys.executable, "-m", "prlab", "run", str(cfg)], start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(6)
    os.killpg(p.pid, signal.SIGINT)
    out, _ = p.communicate(timeout=180)
    assert p.returncode == 0, out[-2000:]
    summary = json.loads((tmp_path / "results" / "sigint" / "summary.json").read_text())
    assert summary["stop_reason"] == "stopped by hand (Ctrl-C)"
    assert summary["trials_completed"] > 0


def test_final_answer_format_is_exact_not_substring():
    from prlab.judge import OracleJudge, final_answer
    from prlab.tasks import Task
    t = Task(id="g", category="math", prompt="p", answers=("70000",), format="final_answer")
    o = OracleJudge()
    ok = ["Work...\nAnswer: 70000", "Answer: $70,000", "**Answer:** 70000", "Answer: 70000."]
    bad = ["Answer: 7000", "Answer: 170000", "the answer is 70000", "70000"]
    assert all(o.judge(t, r, 0).correctness == 4 for r in ok)
    assert all(o.judge(t, r, 0).correctness == 0 for r in bad)
    assert final_answer("Answer: 3\nOops, Answer: 4") == "4"  # the last one counts
    assert o.judge(t, "70000", 0).rule_following <= 1  # no Answer line breaks the format


def test_separate_holdout_file(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    held = tmp_path / "data" / "local" / "held.jsonl"
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_text("".join(json.dumps({"id": f"h{i}", "category": "math", "prompt": f"What is {i} plus {i}? "
                                        "End with: Answer: <number>", "answers": [str(2 * i)],
                                        "format": "final_answer"}) + "\n" for i in range(15)))
    monkeypatch.chdir(tmp_path)
    page = prototype.up("mock", "quick", yes=True, open_page=False, name="held", max_trials=4,
                        holdout=str(held))
    s = json.loads((tmp_path / "results" / "held" / "summary.json").read_text())
    assert s["holdout_tasks"] == 15 and s["meta"]["holdout_file"] == "held.jsonl"
    fix = json.loads((tmp_path / "results" / "held" / "fix-robust.json").read_text())
    assert fix["held_out_questions"] == 15 and fix["search_questions"] == 42
    assert "held.jsonl" in page.read_text()
