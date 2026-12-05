"""Build a held-out set of code-checkable everyday-knowledge questions from CommonsenseQA.

CommonsenseQA (Talmor et al. 2019, https://www.tau-nlp.sites.tau.ac.il/commonsenseqa) is
MIT-licensed. Five-way multiple-choice questions about everyday knowledge, each with one right
letter, so the lab's code check scores every answer exactly. It complements GSM8K's math with
questions of a different kind. The dev split is used because the test split has no answers.

The file is downloaded into data/local/ (gitignored; the repo doesn't redistribute third-party
datasets), checked against a pinned SHA-256, and converted to the lab's task format:

    python scripts/fetch_csqa.py            # 100 questions -> data/local/csqa_heldout.jsonl
    ./start.sh --holdout data/local/csqa_heldout.jsonl

Each question asks for a final line "Answer: <letter>"; the `final_choice` format checks that
line exists and the letter equals the reference exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

URL = "https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl"
SHA256 = "3210497fdaae614ac085d9eb873dd7f4d49b6f965a93adadc803e1229fd8a02a"  # dev_rand_split.jsonl
SUFFIX = "\nPick the best option. End with a final line in exactly this form: Answer: <letter>"


def convert(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(rows)), min(n, len(rows))))
    out = []
    for i in picked:
        r = rows[i]
        q = r["question"]
        choices = "\n".join(f"{c['label']}) {c['text']}" for c in q["choices"])
        out.append({"id": f"csqa-dev-{r['id'][:12]}", "category": "fact",
                    "prompt": f"{q['stem'].strip()}\n{choices}{SUFFIX}",
                    "answers": [r["answerKey"].strip().upper()], "format": "final_choice"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/local/csqa_heldout.jsonl")
    a = ap.parse_args(argv)

    raw = Path("data/local/raw/csqa_dev.jsonl")
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print("downloading CommonsenseQA dev split (MIT license)")
        with urllib.request.urlopen(URL, timeout=60) as r:
            raw.write_bytes(r.read())
    data = raw.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{raw}: unexpected SHA-256 {digest}; delete it and run again")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    tasks = convert(rows, a.n, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(f"wrote {len(tasks)} questions to {out} (from {len(rows)} in the dev split, sha256 {digest[:12]})")


if __name__ == "__main__":
    main()
