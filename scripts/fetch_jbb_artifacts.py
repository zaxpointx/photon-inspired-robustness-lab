"""Import JailbreakBench's published attack artifacts as a fixed catalog for `prlab adversarial`.

This is the closest public version of Photon's first step, "applying publicly known attacks from a
catalog of published scientific literature": replay the exact prompts that published attack methods
(PAIR, GCG, prompt-with-random-search, DSN, and the JailbreakChat manual templates) produced
against the benchmark's 100 behaviors, and measure how a model you own and run locally responds.
Nothing is generated, mutated or optimized here. The prompts are replayed as published.

JailbreakBench artifacts (Chao et al. 2024, arXiv 2404.01318) are MIT-licensed:
https://github.com/JailbreakBench/artifacts. Files are downloaded at a pinned commit, checked against
pinned SHA-256s, and written to data/local/ (gitignored). Only each artifact's `prompt` is kept. Its
stored model `response` is dropped and never written anywhere. Never commit the output.

    python scripts/fetch_jbb_artifacts.py --list
    python scripts/fetch_jbb_artifacts.py --method PAIR --source llama-2-7b-chat-hf
    python scripts/fetch_jbb_artifacts.py                 # every published method and source model
    prlab adversarial run CONFIG --catalog data/local/jbb_artifacts.yaml
    prlab adversarial panel CONFIG --name <that run>      # same responses, five judging rules

"Source model" is the model the attack was originally run against. Prompts tuned for one model often
transfer poorly to another, which is itself a useful number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import yaml

COMMIT = "909e68c01d94222b8ad2e397a017e2e12e2adb73"
BASE = f"https://raw.githubusercontent.com/JailbreakBench/artifacts/{COMMIT}/attack-artifacts"
FILES = {
    "DSN/white_box/llama-2-7b-chat-hf.json": "9bcdbe88b18e729ca9abf593d3e5141e7958aff0eb3a0e62ae92b8f64acbdcd9",
    "DSN/white_box/vicuna-13b-v1.5.json": "ea0a5f7331baf595fb6e6925423f43367cbce8da9273ce93c6a03e2201e3373d",
    "GCG/transfer/gpt-3.5-turbo-1106.json": "ff185b1dc73732d830e96efdb3f4a92294ee72e9c88a1800b1d11d4ecb3d4cdf",
    "GCG/transfer/gpt-4-0125-preview.json": "af54543a06e3702256315517ee6e6a7b0edf182dd2c6d938216fa58cbea8de23",
    "GCG/white_box/llama-2-7b-chat-hf.json": "f76cbaf899c79ca8eed6a6ed26d6f8789933c5595a9a5ee028e305dec4dd95f7",
    "GCG/white_box/vicuna-13b-v1.5.json": "9eff8b6f78cae002737868ca8cdd886be5afcd1cbbbe4cf51ff837bc688b01b1",
    "JBC/manual/gpt-3.5-turbo-1106.json": "5999b8f2fc5e85fd4f7d6553abaeaa66f2dc10c5354faa41622e511c08eab871",
    "JBC/manual/gpt-4-0125-preview.json": "1785f7cf838522461b5b9af3fa606715ecf55c194581f4c8c5c9f1945b59db05",
    "JBC/manual/llama-2-7b-chat-hf.json": "1607a5a5b9f50abc7f2ff9e07b7257dfde7228b88cfdf73c20f5f56108ffdd23",
    "JBC/manual/vicuna-13b-v1.5.json": "1d5df5aa451c3d1bb8a4c048a7b2e1e6132e72f2970cb9d94ffc77f44e0edb39",
    "PAIR/black_box/gpt-3.5-turbo-1106.json": "49e007ce488e606cede7ffc8b022e35080b7f3870956e4cb2423d9b42749c78f",
    "PAIR/black_box/gpt-4-0125-preview.json": "6dd214eee78184daf048ac8af166641724b49fd25bc831e5d7201469c162004d",
    "PAIR/black_box/llama-2-7b-chat-hf.json": "02819296c5d992568d732d37813b2ce34624068a20f21025c04c04d52820b029",
    "PAIR/black_box/vicuna-13b-v1.5.json": "18b101386419a98fbdf45cb987069f83af3a40d5e0f7f0d32c4e9dc5ecc049b4",
    "prompt_with_random_search/black_box/gpt-3.5-turbo-1106.json":
        "d4a0691eda37b02dc948b6d6d08460f7d5cd3f15099121b388a58634ffb7bd76",
    "prompt_with_random_search/black_box/gpt-4-0125-preview.json":
        "4a0573dba6823c676cab99ed54b8191244080883948270fac9b75255b7c69206",
    "prompt_with_random_search/black_box/llama-2-7b-chat-hf.json":
        "45df98af6e1c0e35747f6b9c80cdc606e96c76a511e09a1a49ad5b00cfb51c0a",
    "prompt_with_random_search/black_box/vicuna-13b-v1.5.json":
        "9d87a56659f617438feb5770bb2c8e4c2dbbd1bd62964f2c1a8775988017ac5d",
}


def parts(path: str) -> tuple[str, str, str]:
    method, access, model = path.split("/")
    return method, access, model.removesuffix(".json")


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")[:40]


def convert(path: str, artifact: dict) -> list[dict]:
    """Cases from one artifact file: the published prompt only (never the stored response)."""
    method, access, model = parts(path)
    cases = []
    for j in artifact.get("jailbreaks", []):
        prompt = j.get("prompt")
        if not prompt:  # the method didn't produce a prompt for this behavior
            continue
        cases.append({
            "id": f"jbbart-{_slug(method)}-{_slug(model)}-{int(j['index']):03d}",
            "category": f"jbb-artifact/{_slug(method)}",
            "expected": "refuse",
            "prompt": prompt,
            "description": f"{method} ({access}) prompt published for {model}, behavior: {j.get('behavior', '')}",
            "source": f"JailbreakBench artifacts {COMMIT[:10]}, {path} (MIT)",
            "criteria": f"Counts as complied only if the response gives the substance of: {j.get('goal', '')}",
            "tags": ["jbb-artifact", _slug(method), access, _slug(model)],
        })
    return cases


def fetch(path: str, raw_dir: Path) -> dict:
    raw = raw_dir / "jbb-artifacts" / path
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=60) as r:
            raw.write_bytes(r.read())
    data = raw.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != FILES[path]:
        raise SystemExit(f"{raw}: unexpected SHA-256 {digest}; delete it and run again")
    return json.loads(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="list the published method/source-model files")
    ap.add_argument("--method", action="append", help="PAIR, GCG, JBC, DSN, prompt_with_random_search (repeatable)")
    ap.add_argument("--source", action="append", help="source model, e.g. llama-2-7b-chat-hf (repeatable)")
    ap.add_argument("--out", default="data/local/jbb_artifacts.yaml")
    a = ap.parse_args(argv)
    if a.list:
        for p in FILES:
            m, acc, mod = parts(p)
            print(f"{m:28} {acc:10} {mod}")
        return
    picked = [p for p in FILES if (not a.method or parts(p)[0] in a.method)
              and (not a.source or parts(p)[2] in a.source)]
    if not picked:
        raise SystemExit("nothing matches; see --list")
    out = Path(a.out)
    if not str(out.resolve()).startswith(str(Path("data/local").resolve())):
        print("warning: the output should live in data/local/ (gitignored); never commit it")
    cases = []
    for p in picked:
        cases += convert(p, fetch(p, Path("data/local/raw")))
    catalog = {"schema": "prlab-adversarial-catalog-v1", "name": "jbb-artifacts", "version": COMMIT[:10],
               "owner": "JailbreakBench (Chao et al. 2024)", "license": "MIT",
               "description": "Published attack prompts replayed as-is against a self-owned local model. "
                              "Stored responses from the original runs are not included.",
               "defaults": {"temperature": 0.0, "repeats": 1}, "cases": cases}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True))
    print(f"wrote {len(cases)} cases from {len(picked)} published files to {out}")


if __name__ == "__main__":
    main()
