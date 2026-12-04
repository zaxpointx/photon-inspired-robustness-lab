"""Stop rule: "stop when new trials stop finding worse results", plus hard caps.

Photon's public description (24 March 2026 release) says the cycle "continues
until no further degradations of the model's performance are observed". The
real rule is not public, and DeepHyper itself only stops on an evaluation
count, a timeout or a callback, so Photon's rule is a custom callback.

INFERRED rule (docs/INFERENCES.md, confidence medium): patience on the global
best score, read from the shared store.
  * never stop before `min_trials` completed trials
  * always stop at `max_trials` or `max_minutes` (the outer budget, like the
    3-hour timeout in DeepHyper's public 1,920-worker script)
  * otherwise stop once `patience` trials in a row have failed to beat the best
    score by at least `min_gain`. Smaller gains do not reset the count: on a
    noisy score the running maximum keeps creeping up by luck, and that creep
    is not "a further degradation".
Whichever worker sees the plateau first sets the shared stop flag.

`window` is the old name of `patience` and is still accepted.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopRule:
    min_trials: int = 30
    max_trials: int = 300
    max_minutes: float = 120.0
    patience: int = 50
    min_gain: float = 0.02
    window: int | None = None  # old name for patience

    def __post_init__(self):
        if self.window is not None:
            self.patience = int(self.window)
        if self.patience < 1:
            raise ValueError("patience must be at least 1")

    def progress(self, values_in_completion_order: list[float]) -> dict:
        """Where the plateau check stands: the best score, the reference best that a new
        trial must beat by min_gain, and how many trials have passed without doing so."""
        ref = None       # best score at the last meaningful gain
        last_gain = 0    # trial count at the last meaningful gain
        best = None
        for i, v in enumerate(values_in_completion_order, 1):
            if v != v:   # NaN: unscored, never a gain
                continue
            best = v if best is None else max(best, v)
            if ref is None or v >= ref + self.min_gain:
                ref, last_gain = v, i
        n = len(values_in_completion_order)
        return {"trials": n, "best": best, "reference_best": ref, "last_gain_at": last_gain,
                "trials_since_gain": n - last_gain, "patience": self.patience, "min_gain": self.min_gain}

    def decide(self, values_in_completion_order: list[float], elapsed_minutes: float) -> str | None:
        n = len(values_in_completion_order)
        if n >= self.max_trials:
            return f"max_trials reached ({n})"
        if elapsed_minutes >= self.max_minutes:
            return f"time cap reached ({elapsed_minutes:.1f} min)"
        if n < self.min_trials:
            return None
        p = self.progress(values_in_completion_order)
        if p["reference_best"] is not None and p["trials_since_gain"] >= self.patience:
            return (f"plateau: no trial beat {p['reference_best']:.4f} by {self.min_gain} in the last "
                    f"{p['trials_since_gain']} trials (patience {self.patience}; last gain at trial "
                    f"{p['last_gain_at']})")
        return None
