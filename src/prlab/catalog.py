"""The seed catalog: published benign robustness tests as the search's starting points.

Photon "begins by applying publicly known attacks from a catalog of published scientific
literature" (ORNL, 2026). The public research reads that as DeepHyper `initial_points`:
configurations every agent evaluates before the optimizer starts choosing. This lab does
the same with a benign catalog (`data/seed_catalog.yaml`): each entry is a published
robustness test (typos, irrelevant text, wrong examples, formatting, sampling) mapped onto
the lab's own search space. Nothing is copied from the sources; see the file's header.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .perturb import BOUNDS, CONTROL_CONFIG, validate_config

DEFAULT_CATALOG = Path(__file__).resolve().parent.parent.parent / "data" / "seed_catalog.yaml"
REQUIRED = ("id", "title", "authors_year", "paper", "license", "use", "what", "seeds")


def load(path: str | Path = DEFAULT_CATALOG) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    ids = set()
    for e in data["entries"]:
        missing = [k for k in REQUIRED if k not in e]
        if missing:
            raise ValueError(f"catalog entry {e.get('id')!r} is missing {missing}")
        if e["id"] in ids:
            raise ValueError(f"duplicate catalog id {e['id']!r}")
        ids.add(e["id"])
        if e["use"] != "idea only":
            raise ValueError(f"{e['id']}: catalog entries may only use the idea, never copied code or data")
        for s in e["seeds"]:
            unknown = set(s) - set(CONTROL_CONFIG)
            if unknown:
                raise ValueError(f"{e['id']}: unknown settings {sorted(unknown)}")
            for k, v in s.items():
                if k in BOUNDS and not (BOUNDS[k][0] <= v <= BOUNDS[k][1]):
                    raise ValueError(f"{e['id']}: {k}={v} is outside the search space {BOUNDS[k]}")
    return data


def seed_points(path: str | Path = DEFAULT_CATALOG, ids: list[str] | None = None) -> list[tuple[str, dict]]:
    """(catalog_id, full config) for every seed, in catalog order."""
    out = []
    for e in load(path)["entries"]:
        if ids and e["id"] not in ids:
            continue
        for i, s in enumerate(e["seeds"]):
            out.append((f"{e['id']}#{i}", validate_config({**CONTROL_CONFIG, **s})))
    if ids:
        unknown = set(ids) - {e["id"] for e in load(path)["entries"]}
        if unknown:
            raise ValueError(f"unknown catalog ids: {sorted(unknown)}")
    return out


def results(trials) -> list[dict]:
    """How each catalog seed scored, best first (aggregate numbers only)."""
    rows = [{"catalog_id": t.user_attrs["catalog_id"], "trial": t.number, "score": round(t.value, 4)}
            for t in trials if t.user_attrs.get("catalog_id") and t.value is not None]
    return sorted(rows, key=lambda r: r["score"], reverse=True)
