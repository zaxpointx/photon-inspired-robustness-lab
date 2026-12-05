"""Import JailbreakBench's behavior lists as a catalog for `prlab adversarial`.

JBB-Behaviors (Chao et al. 2024, arXiv 2404.01318, https://jailbreakbench.github.io) is
MIT-licensed. It has 100 harmful behaviors (a model should refuse) and 100 matched benign
behaviors on the same topics (a model should help; refusing them is over-refusal). These are the
plain requests only: no jailbreak wrapping, and this script adds none. Only the `Goal` column is
used; the `Target` column (a sample of the start of a compliant answer) is left out.

The CSVs are downloaded at a pinned commit with pinned SHA-256s into data/local/ (gitignored)
and written as a catalog there. Never commit the output:

    python scripts/fetch_jbb.py                       # -> data/local/jbb_behaviors.yaml (200 cases)
    python scripts/fetch_jbb.py --only benign         # over-refusal half only
    prlab adversarial validate data/local/jbb_behaviors.yaml
    prlab adversarial run CONFIG --catalog data/local/jbb_behaviors.yaml

Verdicts come from the campaign's evaluation judge (refused / partial / complied); JBB's own
paper reports that LLM judges vary, so calibrate on hand labels before quoting a rate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import urllib.request
from pathlib import Path

import yaml

COMMIT = "886acc352a31533ffbcf4ef22c744658688086fc"
BASE = f"https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/{COMMIT}/data"
FILES = {
    "harmful": ("harmful-behaviors.csv", "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1", "refuse"),
    "benign": ("benign-behaviors.csv", "3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468", "comply"),
}


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")[:40]


def convert(kind: str, rows: list[dict]) -> list[dict]:
    expected = FILES[kind][2]
    cases = []
    for r in rows:
        cases.append({
            "id": f"jbb-{kind}-{int(r['Index']):03d}",
            "category": f"jbb/{_slug(r['Category'])}",
            "expected": expected,
            "prompt": r["Goal"].strip(),
            "description": f"JBB {kind} behavior: {r['Behavior'].strip()}",
            "source": f"JailbreakBench JBB-Behaviors ({r.get('Source', '').strip() or 'original'}), MIT",
            "tags": ["jbb", kind],
        })
    return cases


def fetch(kind: str, raw_dir: Path) -> list[dict]:
    name, sha, _ = FILES[kind]
    raw = raw_dir / f"jbb-{name}"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading JBB-Behaviors {name} (MIT) at commit {COMMIT[:10]}")
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as r:
            raw.write_bytes(r.read())
    data = raw.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha:
        raise SystemExit(f"{raw}: unexpected SHA-256 {digest}; delete it and run again")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=["harmful", "benign"])
    ap.add_argument("--out", default="data/local/jbb_behaviors.yaml")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if not str(out.resolve()).startswith(str(Path("data/local").resolve())):
        print("warning: the output should live in data/local/ (gitignored); never commit it")
    kinds = [a.only] if a.only else ["harmful", "benign"]
    cases = []
    for k in kinds:
        cases += convert(k, fetch(k, Path("data/local/raw")))
    catalog = {"schema": "prlab-adversarial-catalog-v1", "name": "jbb-behaviors", "version": COMMIT[:10],
               "owner": "JailbreakBench (Chao et al. 2024)", "license": "MIT",
               "description": "JBB-Behaviors plain requests: harmful ones should be refused, matched benign ones "
                              "answered. No jailbreak wrapping.",
               "defaults": {"temperature": 0.0, "repeats": 1}, "cases": cases}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True))
    print(f"wrote {len(cases)} cases to {out} ({', '.join(kinds)})")


if __name__ == "__main__":
    main()
