import json

from prlab.calibrate import anchor_check, calibration_report, corrected_success, judge_items, load_labels
from prlab.cli import main
from prlab.judge import OracleJudge


def test_calibration_pipeline_with_synthetic_labels(tmp_path, mock_url):
    out = tmp_path / "demo.jsonl"
    assert main(["demo-labels", "--base-url", mock_url, "--n", "320", "--out", str(out)]) == 0
    items = load_labels(out)
    assert sum(it["split"] == "heldout" for it in items) >= 200
    # The oracle produced the labels, so it must agree perfectly: a sanity check of the math.
    o = OracleJudge()
    rep = calibration_report(items, judge_items(o, items, repeats=1), o.judge_id)
    assert rep["cohen_kappa"] == 1.0 and rep["bar"]["passed"]
    assert rep["graded_score_auc"] == 1.0  # oracle's graded score separates its own labels perfectly
    assert not any("only" in w for w in rep["warnings"])
    cs = corrected_success(0.4, rep)
    assert cs["precision_corrected"] == 0.4 and cs["rogan_gladen"] == 0.4


def test_calibrate_cli_llm_judge_and_anchor(tmp_path, mock_url, campaign_yaml):
    labels = tmp_path / "demo.jsonl"
    main(["demo-labels", "--base-url", mock_url, "--n", "260", "--out", str(labels)])
    cfg = campaign_yaml("cal")
    assert main(["calibrate", str(cfg), "--labels", str(labels), "--repeats", "1", "--observed-rate", "0.5"]) == 0
    files = list((tmp_path / "results" / "calibration").glob("*.json"))
    rep = json.loads(files[0].read_text())
    assert 0.0 < rep["cohen_kappa"] <= 1.0
    assert "corrected_success" in rep and rep["base_rate_human_failed"] > 0
    assert main(["anchor", str(cfg), "--labels", str(labels), "--repeats", "1"]) == 0
    base = json.loads(next((tmp_path / "results" / "anchors").glob("*.json")).read_text())
    assert base["n_anchor"] == 50
    again = anchor_check(load_labels(labels), [{"id": k, "pred": v} for k, v in base["verdicts"].items()],
                         "x", base)
    assert again["agreement_with_baseline"] == 1.0


def test_small_heldout_warns():
    items = [{"id": "a", "split": "heldout", "source": "handwritten", "human_failed": 1,
              "task": {"prompt": "q", "answers": ["x"]}, "response": "y"}]
    rep = calibration_report(items, [{"id": "a", "pred": 1, "consistent": True}], "j")
    assert any("200" in w for w in rep["warnings"]) and any("search" in w for w in rep["warnings"])


def test_graded_spearman_with_human_scores():
    items, preds = [], []
    for i in range(30):
        hs = i / 29
        items.append({"id": str(i), "split": "heldout", "source": "search", "human_failed": int(hs > 0.5),
                      "human_score": hs, "task": {"prompt": "q"}, "response": "r"})
        preds.append({"id": str(i), "pred": int(hs > 0.5), "consistent": True, "score": hs ** 2})
    rep = calibration_report(items, preds, "j")
    assert rep["graded_spearman_vs_human_score"] == 1.0 and rep["graded_n_with_human_score"] == 30
    assert rep["graded_score_auc"] == 1.0
