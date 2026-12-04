"""DeepHyper ADBO sampler: one decentralized agent per worker, sharing one store."""

import optuna
import pytest

pytest.importorskip("deephyper")

from prlab.adbo import ADBOSampler, search_space  # noqa: E402
from prlab.campaign import Campaign, run_campaign  # noqa: E402
from prlab.compare import compare  # noqa: E402
from prlab.perturb import CONTROL_CONFIG, suggest_config, validate_config  # noqa: E402


def test_search_space_matches_suggest_config():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    suggest_config(trial)
    assert trial.distributions == search_space()


def test_each_agent_draws_its_own_kappa():
    kappas = [ADBOSampler(seed=s).kappa for s in range(8)]
    assert len(set(kappas)) == 8, "agents should differ in how much they explore"
    assert ADBOSampler(seed=3).kappa == ADBOSampler(seed=3).kappa, "same seed, same agent"
    with pytest.raises(ValueError):
        ADBOSampler(seed=0, not_an_option=1)


def test_agent_reads_other_workers_results(tmp_path):
    study = optuna.create_study(direction="maximize", sampler=ADBOSampler(seed=1, log_dir=str(tmp_path)))
    dists = search_space()
    # Results written by "other workers" into the shared store.
    for i in range(12):
        cfg = validate_config({**CONTROL_CONFIG, "char_noise": 0.01 * i, "distractor_sentences": i})
        study.add_trial(optuna.trial.create_trial(params=cfg, distributions=dists, value=i / 12))
    trial = study.ask()
    cfg = suggest_config(trial)
    assert validate_config(cfg) == cfg, "proposals stay inside the bounds"
    attrs = study.trials[-1].system_attrs
    assert attrs["adbo:results_seen"] == 12
    assert attrs["adbo:kappa_agent"] > 0


def test_adbo_campaign_end_to_end(campaign_yaml):
    camp = Campaign.from_yaml(campaign_yaml("adbo", workers=3, max_trials=30, sampler="adbo"))
    camp.sampler_options = {"n_initial_points": 6}
    s = run_campaign(camp)
    assert 30 <= s["trials_completed"] <= 33
    assert s["meta"]["sampler"] == "adbo"
    assert s["meta"]["sampler_options"]["deephyper"] == "0.13.2"
    study = optuna.load_study(study_name="adbo", storage=camp.storage)
    agent = {}
    for t in study.trials:
        if "adbo:kappa_agent" in t.system_attrs:
            agent.setdefault(t.user_attrs.get("worker"), set()).add(t.system_attrs["adbo:kappa_agent"])
    assert len(agent) >= 2, "several ADBO agents should have proposed configs"
    assert all(len(k) == 1 for k in agent.values()), "each agent keeps one base kappa"
    assert len({next(iter(k)) for k in agent.values()}) == len(agent), "agents explore differently"
    # Sharing: some agent saw more finished results than it produced itself.
    own = {w: sum(1 for t in study.trials if t.user_attrs.get("worker") == w) for w in agent}
    seen = {}
    for t in study.trials:
        w = t.user_attrs.get("worker")
        if w in agent and "adbo:results_seen" in t.system_attrs:  # seed points have no agent attrs
            seen[w] = max(seen.get(w, 0), t.system_attrs["adbo:results_seen"])
    assert any(seen[w] > own[w] for w in agent), "agents should read each other's results"


def test_compare_includes_adbo(campaign_yaml, tmp_path):
    camp = Campaign.from_yaml(campaign_yaml("cmpadbo"))
    camp.sampler_options = {"n_initial_points": 5}
    summary = compare(camp, ["adbo", "random"], [0], budget=12, out_dir=tmp_path / "cmp")
    assert set(summary) == {"adbo", "random"}
    assert "seeds_beating_random" in summary["adbo"]
