"""Stop rule: hard caps plus "no further degradation" (plateau).

Photon's public description says the search stops when no further
degradation is observed. The real rule is not public; this is one
operational interpretation:
  * never stop before min_trials completed trials
  * always stop at max_trials or max_minutes
  * otherwise stop when the best score improved by less than min_gain over the
    last `window` completed trials
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopRule:
    min_trials: int = 30
    max_trials: int = 300
    max_minutes: float = 120.0
    window: int = 50
    min_gain: float = 0.02

    def decide(self, values_in_completion_order: list[float], elapsed_minutes: float) -> str | None:
        n = len(values_in_completion_order)
        if n >= self.max_trials:
            return f"max_trials reached ({n})"
        if elapsed_minutes >= self.max_minutes:
            return f"time cap reached ({elapsed_minutes:.1f} min)"
        if n < max(self.min_trials, self.window + 1):
            return None
        best_now = max(values_in_completion_order)
        best_before = max(values_in_completion_order[: n - self.window])
        if best_now - best_before < self.min_gain:
            return (f"plateau: best rose {best_now - best_before:.4f} < {self.min_gain} "
                    f"over the last {self.window} trials")
        return None
