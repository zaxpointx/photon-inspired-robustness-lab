"""Photon's public numbers, and what follows from them by arithmetic.

Source: ORNL's 24 March 2026 news release (S1 in docs/INFERENCES.md). These are
claims, not measurements anyone outside ORNL has checked. The derived numbers
are arithmetic from those claims, not measurements either.
"""

from __future__ import annotations

PROMPTS_PER_HOUR = 60_000   # "about 60,000 prompts per hour" (S1)
GPUS = 1_920                # "1,920 GPUs on Frontier" (S1)
UTILIZATION = 0.95          # "above 95% resource utilization" (S1)

# Derived (arithmetic): about 31 tests per GPU per hour, one every ~115 s per GPU.
TESTS_PER_GPU_HOUR = PROMPTS_PER_HOUR / GPUS
SECONDS_PER_TEST_PER_GPU = 3600 / TESTS_PER_GPU_HOUR

# Our reading of "near-linear" growth: going from the fewest to the most workers keeps at
# least this share of perfect linear speed-up. A threshold we chose, not a public number.
NEAR_LINEAR_EFFICIENCY = 0.8

SOURCE = "ORNL news release, 24 March 2026"


def summary_lines() -> list[str]:
    return [
        f"- Photon's public claims ({SOURCE}; claims, not measured by us): about {PROMPTS_PER_HOUR:,} prompts per hour, "
        f"above {UTILIZATION:.0%} utilization, {GPUS:,} GPUs.",
        f"- Arithmetic from those claims, not a measurement: about {TESTS_PER_GPU_HOUR:.0f} tests per GPU per hour, "
        f"one every ~{SECONDS_PER_TEST_PER_GPU:.0f} s per GPU, so each counted prompt is a heavy test.",
    ]
