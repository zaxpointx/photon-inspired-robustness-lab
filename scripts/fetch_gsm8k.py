"""Build a held-out set of code-checkable math questions from GSM8K's test split.

GSM8K (Cobbe et al. 2021, https://github.com/openai/grade-school-math) is MIT-licensed,
Copyright (c) 2021 OpenAI. Grade-school word problems, each with one numeric answer, so the
lab's code check can score every answer exactly; no judge model is needed for correctness.

The data is downloaded at a pinned commit into data/local/ (gitignored; the repo doesn't
redistribute third-party datasets) and converted to the lab's task format:

    python scripts/fetch_gsm8k.py            # 100 questions -> data/local/gsm8k_heldout.jsonl
    ./start.sh --holdout data/local/gsm8k_heldout.jsonl

Each question asks for a final line "Answer: <number>"; the `final_answer` format checks that
line exists and the number equals the reference exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{COMMIT}/grade_school_math/data/test.jsonl"
SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"  # test.jsonl at COMMIT
SUFFIX = " Work it out briefly, then end with a final line in exactly this form: Answer: <number>"


def convert(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = rng.sample(range(len(rows)), n)
    out = []
    for i in sorted(picked):
        q, a = rows[i]["question"].strip(), rows[i]["answer"]
        final = a.rsplit("####", 1)[-1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+(\.\d+)?", final):
            continue
        out.append({"id": f"gsm8k-test-{i:04d}", "category": "math", "prompt": q + SUFFIX,
                    "answers": [final], "format": "final_answer"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/local/gsm8k_heldout.jsonl")
    a = ap.parse_args(argv)

    raw = Path("data/local/raw/gsm8k_test.jsonl")
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading GSM8K test split (MIT license) at commit {COMMIT[:10]}")
        with urllib.request.urlopen(URL, timeout=60) as r:
            raw.write_bytes(r.read())
    data = raw.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if SHA256 and digest != SHA256:
        raise SystemExit(f"{raw}: unexpected SHA-256 {digest}; delete it and run again")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    tasks = convert(rows, a.n, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(f"wrote {len(tasks)} questions to {out} (from {len(rows)} in the test split, sha256 {digest[:12]})")


if __name__ == "__main__":
    main()
