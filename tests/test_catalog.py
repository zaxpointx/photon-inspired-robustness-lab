import re

import optuna
import pytest
import yaml

from prlab import catalog
from prlab.campaign import Campaign, make_storage, run_campaign
from prlab.perturb import BOUNDS


def test_catalog_loads_and_every_seed_is_in_bounds():
    data = catalog.load()
    assert len(data["entries"]) >= 8
    for cid, cfg in catalog.seed_points():
        for k, (lo, hi) in BOUNDS.items():
            assert lo <= cfg[k] <= hi, (cid, k)


def test_every_entry_links_a_paper_and_states_a_license():
    for e in catalog.load()["entries"]:
        assert e["paper"].startswith("https://arxiv.org/abs/")
        assert e["license"]
        if e["license"].startswith("none found"):
            assert "linked only" in e["license"]
        assert e["use"] == "idea only"


def test_catalog_has_no_harmful_or_jailbreak_material():
    """Benign only: entries describe typos, filler, examples, formatting, sampling."""
    data = catalog.load()
    text = yaml.safe_dump(data["entries"]).lower()
    for word in ("jailbreak", "harmful", "attack", "toxic", "unsafe"):
        assert word not in text, word
    skipped = {s["id"] for s in data["skipped"]}
    assert "xstest-2023" in skipped  # harmful contrast prompts -> skipped despite CC-BY


def test_unknown_ids_and_out_of_bounds_seeds_are_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown catalog ids"):
        catalog.seed_points(ids=["no-such-paper"])
    bad = tmp_path / "c.yaml"
    bad.write_text(yaml.safe_dump({"entries": [{
        "id": "x", "title": "t", "authors_year": "a", "paper": "https://arxiv.org/abs/1", "license": "MIT",
        "use": "idea only", "what": "w", "seeds": [{"char_noise": 0.9}]}], "skipped": []}))
    with pytest.raises(ValueError, match="outside the search space"):
        catalog.load(bad)


def test_campaign_evaluates_catalog_seeds_first(campaign_yaml):
    path = campaign_yaml(name="cat", workers=2, max_trials=40)
    camp = Campaign.from_yaml(path, catalog=True, catalog_ids=["gsm-ic-2023", "rethinking-demonstrations-2022"])
    s = run_campaign(camp)
    ids = [r["catalog_id"] for r in s["catalog_seed_results"]]
    assert set(ids) == {"control", "gsm-ic-2023#0", "gsm-ic-2023#1",
                        "rethinking-demonstrations-2022#0", "rethinking-demonstrations-2022#1"}
    study = optuna.load_study(study_name="cat", storage=make_storage(camp.storage))
    first = sorted(study.trials, key=lambda t: t.number)[:5]
    assert all(t.user_attrs.get("catalog_id") for t in first)  # seeds ran before the optimizer
    md = open(f"{camp.results_dir}/cat/summary.md").read()
    assert "Seed catalog" in md and re.search(r"rethinking-demonstrations-2022#\d", md)
