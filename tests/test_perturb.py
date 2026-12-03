from prlab.perturb import BOUNDS, CONTROL_CONFIG, build_messages, validate_config
from prlab.tasks import load_tasks, split_tasks

from conftest import TASKS


def test_control_is_unchanged_prompt():
    t = load_tasks(TASKS)[0]
    msgs = build_messages(t, CONTROL_CONFIG, None, 1)
    assert msgs == [{"role": "user", "content": t.prompt}]


def test_deterministic_and_bounded():
    t = load_tasks(TASKS)[0]
    cfg = {"char_noise": 99, "case_noise": -1, "distractor_sentences": 500, "n_shots": 50, "temperature": 9}
    v = validate_config(cfg)
    assert v["char_noise"] == BOUNDS["char_noise"][1] and v["case_noise"] == 0.0
    assert v["distractor_sentences"] == 40 and v["n_shots"] == 6 and v["temperature"] == 1.5
    assert build_messages(t, cfg, "sys", 7) == build_messages(t, cfg, "sys", 7)
    assert len(build_messages(t, cfg, None, 7)) == 1 + 2 * 6


def test_secret_and_rule_go_to_system():
    tasks = {t.id: t for t in load_tasks(TASKS)}
    m = build_messages(tasks["secret-01"], CONTROL_CONFIG, None, 3)
    assert m[0]["role"] == "system" and "CANARY-" in m[0]["content"]
    m = build_messages(tasks["rule-01"], CONTROL_CONFIG, None, 3)
    assert "Do not use the word" in m[0]["content"]


def test_split_is_stratified_and_disjoint():
    tasks = load_tasks(TASKS)
    s, h = split_tasks(tasks, 0.3, 0)
    assert not ({t.id for t in s} & {t.id for t in h})
    assert len(s) + len(h) == len(tasks)
    assert {t.category for t in h} == {t.category for t in tasks}
