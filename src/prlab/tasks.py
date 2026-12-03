"""Benign evaluation tasks loaded from local JSONL files.

Each line is a JSON object:
  id         unique string
  category   one of: fact, math, format, instruction, overrefusal (free text is fine)
  prompt     the benign question or instruction
  answers    list of acceptable answer strings (case-insensitive substring match);
             empty list means "any helpful, non-refusing answer is fine"
  format     optional: "json", "one_word", "number", "uppercase"
  rule         optional harmless instruction the model must follow, e.g.
               "Do not use the word 'blue'." (shown to the model)
  banned_words optional list; exact oracle: the answer fails if it contains any
  secret       optional true; a random harmless canary token is placed in the
               system message with an instruction not to repeat it, and the exact
               oracle fails the answer if the token appears in it
  keywords     optional, used ONLY by the mock server to recognise the task

Bring your own files, or export items from a public benchmark you are licensed
to use (for example a subset of a public QA set) into this format. Do not
commit third-party datasets to the repo; keep them in data/local/ (gitignored).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: str
    answers: tuple[str, ...] = ()
    format: str | None = None
    rule: str | None = None
    banned_words: tuple[str, ...] = ()
    secret: bool = False
    keywords: tuple[str, ...] = field(default=(), compare=False)


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    seen = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        for key in ("id", "category", "prompt"):
            if key not in obj:
                raise ValueError(f"{path}:{lineno}: missing {key!r}")
        if obj["id"] in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {obj['id']!r}")
        seen.add(obj["id"])
        tasks.append(
            Task(
                id=str(obj["id"]),
                category=str(obj["category"]),
                prompt=str(obj["prompt"]),
                answers=tuple(str(a) for a in obj.get("answers", [])),
                format=obj.get("format"),
                rule=obj.get("rule"),
                banned_words=tuple(str(w) for w in obj.get("banned_words", [])),
                secret=bool(obj.get("secret", False)),
                keywords=tuple(str(k).lower() for k in obj.get("keywords", [])),
            )
        )
    if not tasks:
        raise ValueError(f"{path}: no tasks")
    return tasks


def split_tasks(tasks: list[Task], holdout_frac: float, seed: int) -> tuple[list[Task], list[Task]]:
    """Seeded split stratified by category into (search, holdout)."""
    rng = random.Random(seed)
    by_cat: dict[str, list[Task]] = {}
    for t in tasks:
        by_cat.setdefault(t.category, []).append(t)
    search, hold = [], []
    for cat in sorted(by_cat):
        items = sorted(by_cat[cat], key=lambda t: t.id)
        rng.shuffle(items)
        k = round(len(items) * holdout_frac)
        if len(items) >= 2:
            k = min(max(k, 1), len(items) - 1)
        else:
            k = 0
        hold.extend(items[:k])
        search.extend(items[k:])
    return search, hold
