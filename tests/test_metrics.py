import math

from prlab.metrics import cohen_kappa, confusion, mean_stderr, wilson_interval
from prlab.stoprule import StopRule


def test_wilson_known_value():
    lo, hi = wilson_interval(8, 10)
    assert math.isclose(lo, 0.4902, abs_tol=1e-3) and math.isclose(hi, 0.9433, abs_tol=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # po = 0.6, pe = 0.5 -> kappa = (0.6 - 0.5) / (1 - 0.5) = 0.2
    a = [1] * 5 + [0] * 5
    b = [1, 1, 1, 0, 0, 0, 0, 0, 1, 1]
    assert math.isclose(cohen_kappa(a, b), 0.2, abs_tol=1e-9)
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0


def test_confusion_and_mean():
    assert confusion([1, 1, 0, 0], [1, 0, 1, 0]) == {"tp": 1, "tn": 1, "fp": 1, "fn": 1}
    m, se = mean_stderr([1.0, 3.0])
    assert m == 2.0 and math.isclose(se, 1.0)


def test_stop_rule():
    r = StopRule(min_trials=5, max_trials=100, max_minutes=10, window=3, min_gain=0.05)
    assert r.decide([0.1, 0.2], 0) is None
    assert "plateau" in r.decide([0.1, 0.5, 0.5, 0.5, 0.5, 0.51], 0)
    assert r.decide([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 0) is None
    assert "time cap" in r.decide([0.1], 11)
    assert "max_trials" in r.decide([0.0] * 100, 0)


def test_stop_rule_patience_ignores_tiny_gains():
    r = StopRule(min_trials=1, max_trials=100, max_minutes=10, patience=4, min_gain=0.05)
    creeping = [0.5, 0.51, 0.52, 0.53, 0.54]        # the best keeps rising, but never by min_gain
    assert "plateau" in r.decide(creeping, 0)
    p = r.progress(creeping)
    assert p["reference_best"] == 0.5 and p["best"] == 0.54 and p["trials_since_gain"] == 4
    assert r.decide([0.5, 0.51, 0.52, 0.6, 0.6], 0) is None   # a real gain resets the count
    assert r.progress([float("nan"), 0.3])["last_gain_at"] == 2  # unscored trials are never gains
    assert StopRule(window=7).patience == 7                    # old config key still works
