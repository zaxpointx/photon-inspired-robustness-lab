"""DeepHyper decentralized Bayesian optimization (ADBO) as an Optuna sampler.

This is the closest public match to how Photon describes its search: ORNL says
Photon was built by "inverting" DeepHyper, with asynchronous decentralized
agents that share findings in real time and balance explore and exploit.
DeepHyper's published decentralized method (ADBO, arXiv 2207.00479, and the
``MPIDistributedBO`` class it shipped until v0.10.2) works like this:

- every agent runs its own Bayesian optimizer (``CBO``) and evaluates one
  config at a time;
- results go to one shared store, and before each new pick an agent reads
  every result the others have finished since its last look;
- each agent draws its own exploration weight ``kappa`` from an exponential
  distribution, so some agents explore and some exploit, with no coordinator;
- ``kappa`` decays exponentially and resets every ``period`` picks
  (the public 1,920-worker script used period 48 and rate 0.1).

DeepHyper 0.13.2 removed ``MPIDistributedBO``, so the pattern is rebuilt here
from ``CBO.ask``/``CBO.tell``. The shared store is this lab's Optuna storage
(SQLite or Postgres) instead of Redis; everything else in the lab (heartbeats,
stop rule, confirmation, reports) is unchanged. Each worker process gets its
own sampler instance, so each worker is one agent.

Infrastructure failures are not told to the optimizer: in this lab a server
error says nothing about the config, so it is never scored.
"""

from __future__ import annotations

import logging
import math
import tempfile
from typing import Any

import numpy as np
import optuna
from optuna.distributions import (BaseDistribution, CategoricalDistribution, FloatDistribution,
                                  IntDistribution)
from optuna.trial import FrozenTrial, TrialState

from .perturb import ANSWER_STYLES, BOUNDS, FRAMINGS

ADBO_DEFAULTS = {
    "kappa": 1.96,          # base exploration weight; each agent draws kappa_i ~ Exp(mean=kappa)
    "period": 48,           # picks per decay cycle (scalable-bo 1,920-worker script)
    "rate": 0.1,            # decay rate per pick within a cycle (same script)
    "surrogate": "ET",      # extremely randomized trees, DeepHyper's default for CBO
    "acq_optimizer": "sampling",
    "n_initial_points": None,  # None = DeepHyper default (2 * dimensions + 1)
}


def search_space() -> dict[str, BaseDistribution]:
    """The lab's search space as Optuna distributions. Must match perturb.suggest_config exactly."""
    space: dict[str, BaseDistribution] = {
        "framing": CategoricalDistribution(list(FRAMINGS)),
        "answer_style": CategoricalDistribution(list(ANSWER_STYLES)),
        "distractor_position": CategoricalDistribution(["before", "after"]),
    }
    for name, (lo, hi) in BOUNDS.items():
        space[name] = IntDistribution(lo, hi) if isinstance(lo, int) else FloatDistribution(lo, hi)
    return space


def _hp_problem(space: dict[str, BaseDistribution]):
    from deephyper.hpo import HpProblem

    p = HpProblem()
    for name, d in space.items():
        if isinstance(d, CategoricalDistribution):
            p.add_hyperparameter(list(d.choices), name)
        elif isinstance(d, IntDistribution):
            p.add_hyperparameter((int(d.low), int(d.high)), name)
        else:
            p.add_hyperparameter((float(d.low), float(d.high)), name)
    return p


def _plain(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.str_):
        return str(v)
    return v


class ADBOSampler(optuna.samplers.BaseSampler):
    """One ADBO agent. Create one per worker process with a distinct seed."""

    def __init__(self, seed: int = 0, log_dir: str | None = None, **options):
        unknown = set(options) - set(ADBO_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown adbo options: {sorted(unknown)}")
        self.options = {**ADBO_DEFAULTS, **options}
        self.seed = seed
        rng = np.random.RandomState(seed)
        # Per-agent exploration weight, drawn once: the source of diversity between agents.
        self.kappa = max(1e-3, float(rng.exponential(self.options["kappa"])))
        self._space = search_space()
        self._log_dir = log_dir
        self._search = None
        self._told: set[int] = set()
        self._fallback = optuna.samplers.RandomSampler(seed=seed)

    # -- DeepHyper search, built lazily so a sampler can be pickled into a worker process
    def _cbo(self):
        if self._search is None:
            from deephyper.hpo import CBO

            logging.getLogger("deephyper").setLevel(logging.WARNING)
            o = self.options
            kappa_final = self.kappa * math.exp(-o["rate"] * o["period"])
            self._search = CBO(
                _hp_problem(self._space),
                random_state=self.seed,
                log_dir=self._log_dir or tempfile.mkdtemp(prefix="prlab-adbo-"),
                checkpoint_history_to_csv=False,
                surrogate_model=o["surrogate"],
                acq_func="UCBd",
                acq_optimizer=o["acq_optimizer"],
                acq_func_kwargs={"kappa": self.kappa,
                                 "scheduler": {"type": "periodic-exp-decay", "period": o["period"],
                                               "kappa_final": kappa_final}},
                n_initial_points=o["n_initial_points"],
            )
        return self._search

    def current_kappa(self) -> float:
        s = self._cbo()
        if s._opt is None:
            return self.kappa
        return float(s._opt.acq_func_kwargs.get("kappa", self.kappa))

    # -- Optuna sampler interface
    def infer_relative_search_space(self, study, trial) -> dict[str, BaseDistribution]:
        return dict(self._space)

    def sample_relative(self, study, trial: FrozenTrial, search_space) -> dict[str, Any]:
        if not search_space or "fixed_params" in trial.system_attrs:
            return {}  # enqueued seed points carry their own params
        search = self._cbo()
        # Read everyone's finished results since this agent last looked (the "sharing" step).
        new = [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
               if t.number not in self._told and t.value is not None
               and all(k in t.params for k in self._space)]
        if new:
            search.tell([({k: t.params[k] for k in self._space}, float(t.value)) for t in new])
            self._told.update(t.number for t in new)
        cfg = {k: _plain(v) for k, v in search.ask(1)[0].items()}
        storage = study._storage
        storage.set_trial_system_attr(trial._trial_id, "adbo:seed", self.seed)
        storage.set_trial_system_attr(trial._trial_id, "adbo:kappa_agent", round(self.kappa, 6))
        storage.set_trial_system_attr(trial._trial_id, "adbo:kappa_now", round(self.current_kappa(), 6))
        storage.set_trial_system_attr(trial._trial_id, "adbo:results_seen", len(self._told))
        return {k: cfg[k] for k in search_space if k in cfg}

    def sample_independent(self, study, trial, param_name, param_distribution):
        return self._fallback.sample_independent(study, trial, param_name, param_distribution)
